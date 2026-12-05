"""train.py - treino comum do TP2 (G8). Mesmo codigo para todos; muda so --model, --seed, --mode, --aug.

CONTRATO DE DADOS (proposta; ajustar na reuniao de 30/11 e congelar):
  crops.npy : uint8 [N, S, S, 3]  (3 cortes adjacentes z-1,z,z+1 como canais; S fixo, ex. 128)
  meta.csv  : crop_idx, study_id, condition, level, series, label (0=Normal/Leve,1=Moderado,2=Grave),
              split (train/val/test, por study_id, congelado e publicado)
  condition in {spinal_canal_stenosis, left/right_neural_foraminal_narrowing, left/right_subarticular_stenosis}
  level in {l1_l2,...,l5_s1}

MODOS
  --mode probe       : backbone congelado (eval), so a cabeca linear treina.
  --mode ft          : ajuste fino completo. Estrategia em --ft:
        const  : AdamW, taxa constante
        sched  : + warmup linear (1 epoca) + decaimento cosseno
        diff   : + taxas diferenciadas por grupos de camadas (4 grupos em ordem entrada->saida,
                 cada grupo mais profundo com taxa x2; cabeca com taxa cheia). Aproxima LLRD.
SAIDA (--out/<run_id>/): preds.csv (run_id,crop_idx,study_id,target,split,y_true,p0,p1,p2),
                         best.pt, config.json, log.csv.   Epoca escolhida na VAL; teste so reportado.
Exemplo (Kaggle):
  python train.py --crops /kaggle/input/g8-crops/crops.npy --meta /kaggle/input/g8-crops/meta.csv \
     --model resnet50.a1_in1k --mode ft --ft sched --aug main --seed 0 --out /kaggle/working/runs
"""
import argparse, json, os, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from augment import Augmenter

CONDITIONS = ["spinal_canal_stenosis", "left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing",
              "left_subarticular_stenosis", "right_subarticular_stenosis"]
LEVELS = ["l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1"]
CLASS_W = [1.0, 2.0, 4.0]  # pesos da log-loss da competicao (Normal/Leve, Moderado, Grave)


def seed_everything(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class CropDataset(Dataset):
    def __init__(self, crops_path, meta, policy, out_size, seed):
        self.arr = np.load(crops_path, mmap_mode="r")
        self.meta = meta.reset_index(drop=True)
        self.aug = Augmenter(policy, out_size, seed)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        r = self.meta.iloc[i]
        img, cond = self.aug(np.asarray(self.arr[int(r.crop_idx)]), r.condition, r.series)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)  # uint8 CHW; normaliza na GPU
        return x, CONDITIONS.index(cond), LEVELS.index(r.level), int(r.label), int(r.crop_idx)


def worker_init(_):
    info = torch.utils.data.get_worker_info()
    # initial_seed muda a cada epoca -> aumentos diferentes por epoca (evita repetir o mesmo aumento)
    info.dataset.aug.reseed(torch.initial_seed() % (2 ** 32))


class Net(nn.Module):
    def __init__(self, name, img_size, rin_weights=None):
        super().__init__()
        if name == "radimagenet":
            # ResNet50 pre-treinada no RadImageNet (TC/RM/US). Pesos: resnet50_torch.pt do repositorio oficial
            # (github.com/BMEII-AI/RadImageNet), passado em --rin_weights. Mesma estrutura da classe Backbone
            # do exemplo oficial: os 9 primeiros filhos da ResNet50 (conv1..layer4 + avgpool).
            from torchvision.models import resnet50
            rin = nn.Sequential(*list(resnet50(weights=None).children())[:9])
            state = torch.load(rin_weights, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
            state = {(k[len("backbone."):] if k.startswith("backbone.") else k): v for k, v in state.items()}
            rin.load_state_dict(state, strict=True)  # falha alto se as chaves nao baterem
            self.backbone = nn.Sequential(rin, nn.Flatten(1))
            nfeat = 2048
            # normalizacao do RadImageNet: (x - 127.5) * 2 / 255  ==  (x/255 - 0.5) / 0.5
            mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        else:
            import timm
            kw = {"img_size": img_size} if any(k in name for k in ("vit", "deit", "swin", "dino")) else {}
            self.backbone = timm.create_model(name, pretrained=True, num_classes=0, **kw)
            cfg = timm.data.resolve_data_config({}, model=self.backbone)
            nfeat, mean, std = self.backbone.num_features, cfg["mean"], cfg["std"]
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.head = nn.Linear(nfeat + len(CONDITIONS) + len(LEVELS), 3)

    def forward(self, x, cond, lvl, freeze_backbone=False):
        x = (x.float() / 255.0 - self.mean) / self.std  # normalizacao do pre-treino
        if freeze_backbone:
            with torch.no_grad():
                f = self.backbone(x)
        else:
            f = self.backbone(x)
        z = torch.cat([f, F.one_hot(cond, len(CONDITIONS)).float(), F.one_hot(lvl, len(LEVELS)).float()], 1)
        return self.head(z)


def build_optimizer(model, a, steps_per_epoch):
    wd = a.wd
    if a.mode == "probe":
        for p in model.backbone.parameters():
            p.requires_grad = False
        groups = [{"params": model.head.parameters(), "lr": a.lr_head}]
    elif a.ft == "diff":
        params = [p for p in model.backbone.parameters()]
        chunks = np.array_split(np.arange(len(params)), 4)
        groups = [{"params": [params[j] for j in c], "lr": a.lr * (0.5 ** (3 - k))} for k, c in enumerate(chunks)]
        groups.append({"params": model.head.parameters(), "lr": a.lr_head})
    else:
        groups = [{"params": model.backbone.parameters(), "lr": a.lr}, {"params": model.head.parameters(), "lr": a.lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    total = a.epochs * steps_per_epoch
    warm = steps_per_epoch if (a.mode == "ft" and a.ft in ("sched", "diff")) else 0
    use_cos = a.mode == "ft" and a.ft in ("sched", "diff")

    def lam(step):
        if warm and step < warm:
            return (step + 1) / warm
        if use_cos:
            t = (step - warm) / max(1, total - warm)
            return 0.5 * (1 + np.cos(np.pi * t))
        return 1.0

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lam)


def weighted_logloss(p, y):
    w = np.array(CLASS_W)[y]
    return float(np.sum(-w * np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1))) / w.sum())


@torch.no_grad()
def predict(model, loader, dev, freeze):
    model.eval()
    P, I = [], []
    for x, c, l, y, idx in loader:
        with torch.autocast("cuda", enabled=dev == "cuda"):
            lo = model(x.to(dev), c.to(dev), l.to(dev), freeze)
        P.append(F.softmax(lo.float(), 1).cpu().numpy()); I.append(idx.numpy())
    return np.concatenate(P), np.concatenate(I)


def main(a):
    seed_everything(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = pd.read_csv(a.meta)
    snake = lambda s: s.lower().replace(" ", "_").replace("/", "_")  # 'L1/L2' -> 'l1_l2'
    meta["condition"], meta["level"] = meta.condition.map(snake), meta.level.map(snake)
    nlab = int((meta.label < 0).sum())
    meta = meta[meta.label >= 0]  # rotulo -1 = sem grau no train.csv: fora do treino e das metricas
    print(f"recortes sem rotulo removidos: {nlab}", flush=True)
    if a.debug:  # SO PARA DEPURAR: nunca reportar
        meta = meta.groupby("split").head(256)
    run_id = f"{a.model.split('.')[0]}_{a.mode}{'_' + a.ft if a.mode == 'ft' else ''}_{a.aug}_s{a.seed}"
    out = os.path.join(a.out, run_id); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=1)

    mk = lambda split, pol, sh: DataLoader(
        CropDataset(a.crops, meta[meta.split == split], pol, a.size, a.seed), batch_size=a.bs, shuffle=sh,
        num_workers=a.workers, worker_init_fn=worker_init, drop_last=sh, pin_memory=dev == "cuda",
        generator=torch.Generator().manual_seed(a.seed))
    tr, va, te = mk("train", a.aug if a.mode == "ft" else "none", True), mk("val", "none", False), mk("test", "none", False)

    model = Net(a.model, a.size, a.rin_weights).to(dev)
    freeze = a.mode == "probe"
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad) if not freeze else sum(p.numel() for p in model.head.parameters())
    opt, sch = build_optimizer(model, a, len(tr))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    crit = nn.CrossEntropyLoss(weight=torch.tensor(CLASS_W, device=dev), label_smoothing=a.smooth)
    yva = va.dataset.meta.label.values  # mesma ordem de predict (sem shuffle)
    best, t0, log = 1e9, time.time(), []
    for ep in range(a.epochs):
        model.train()
        if freeze:
            model.backbone.eval()
        tl = 0.0
        for x, c, l, y, _ in tr:
            with torch.autocast("cuda", enabled=dev == "cuda"):
                loss = crit(model(x.to(dev), c.to(dev), l.to(dev), freeze).float(), y.to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tl += loss.item()
        pv, _ = predict(model, va, dev, freeze)
        vl = weighted_logloss(pv, yva)
        log.append({"epoch": ep, "train_loss": tl / len(tr), "val_wlogloss": vl, "min": (time.time() - t0) / 60})
        print(log[-1], flush=True)
        if vl < best:  # epoca escolhida SOMENTE na validacao
            best = vl; torch.save(model.state_dict(), os.path.join(out, "best.pt"))
    pd.DataFrame(log).to_csv(os.path.join(out, "log.csv"), index=False)

    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=dev))
    rows = []
    for split, ld in (("val", va), ("test", te)):
        p, idx = predict(model, ld, dev, freeze)
        m = ld.dataset.meta
        d = pd.DataFrame({"run_id": run_id, "crop_idx": idx, "study_id": m.study_id.values,
                          "target": (m.condition + "_" + m.level).values, "split": split,
                          "y_true": m.label.values, "p0": p[:, 0], "p1": p[:, 1], "p2": p[:, 2]})
        rows.append(d)
    pd.concat(rows).to_csv(os.path.join(out, "preds.csv"), index=False)
    json.dump({**vars(a), "run_id": run_id, "trainable_params": ntrain, "train_minutes": (time.time() - t0) / 60,
               "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "best_val_wlogloss": best},
              open(os.path.join(out, "config.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--model", required=True, help="nome timm (ex. resnet50.a1_in1k, vit_small_patch14_dinov2.lvd142m) ou radimagenet")
    ap.add_argument("--mode", choices=["probe", "ft"], default="ft")
    ap.add_argument("--ft", choices=["const", "sched", "diff"], default="sched")
    ap.add_argument("--aug", choices=["none", "main", "alt"], default="main")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4, help="backbone (ViT: usar ~2e-5)")
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rin_weights", default=None, help="caminho do resnet50_torch.pt (so para --model radimagenet)")
    ap.add_argument("--debug", action="store_true")
    main(ap.parse_args())
