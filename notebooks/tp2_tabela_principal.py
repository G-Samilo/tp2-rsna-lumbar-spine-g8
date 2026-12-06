#!/usr/bin/env python3
"""tp2_tabela_principal.py - tabela principal do TP2 (G8): media +- dp das sementes, IC 95% por bootstrap
em nivel de exame (study_id) e testes pareados.

ENTRADA: todos os preds.csv do train.py (colunas run_id,crop_idx,study_id,target,split,y_true,p0,p1,p2).
         Procura recursivamente em cada pasta passada em --runs. Os baselines do TP1 entram na mesma tabela
         se gerarem preds.csv no mesmo formato (run_id 'baseline_trivial_s0', 'tp1_svm_rbf_s0', ...).
RUN_ID:  <config>_s<semente>. A configuracao e o run_id sem o sufixo _sN.

METRICAS (mesma agregacao do TP1: calcula por alvo e faz a media dos alvos, exceto a primeira):
  wlogloss       log-loss ponderada (pesos 1/2/4 pela classe verdadeira), agrupando todos os recortes.
                 E a metrica usada pelo train.py para escolher a epoca e pelo grupo para escolher o modelo.
  wlogloss_alvo  a mesma log-loss, calculada em cada um dos 25 alvos e depois mediada.
  bal_acc        acuracia balanceada por alvo (argmax), mediada nos alvos.
  f1_macro       F1 macro por alvo (argmax), mediado nos alvos.

IC / TESTES: cada sorteio do bootstrap reamostra EXAMES (com reposicao) e e o mesmo para todas as
configuracoes, entao as comparacoes sao pareadas. Para cada configuracao a metrica do sorteio e a media
das sementes. O IC mede so a incerteza da amostra de exames; a variacao entre sementes aparece no desvio.
p-valor bilateral = 2 * min(P(dif <= 0), P(dif >= 0)) sobre os sorteios, com correcao (+1).

USO:  python tp2_tabela_principal.py --runs /caminho/pasta1 /caminho/pasta2 --out saida
"""
import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_W = np.array([1.0, 2.0, 4.0])
METRICAS = ["wlogloss", "wlogloss_alvo", "bal_acc", "f1_macro"]
MENOR_MELHOR = {"wlogloss": True, "wlogloss_alvo": True, "bal_acc": False, "f1_macro": False}
COLS = ["run_id", "crop_idx", "study_id", "target", "split", "y_true", "p0", "p1", "p2"]

D = "vit_small_patch14_dinov2"
R50 = "resnet50"
RIN = "radimagenet"
# (nome, A, B): diferenca = A - B. Se faltar alguma configuracao, a comparacao sai como "pendente".
COMPARACOES = [
    ("Congelado x ajuste fino, CNN (aumento none)", f"{R50}_probe_none", f"{R50}_ft_sched_none"),
    ("Congelado x ajuste fino, CNN (aumento main)", f"{R50}_probe_none", f"{R50}_ft_sched_main"),
    ("Congelado x ajuste fino, DINOv2 (aumento none)", f"{D}_probe_none", f"{D}_ft_sched_none"),
    ("Congelado x ajuste fino, DINOv2 (aumento main)", f"{D}_probe_none", f"{D}_ft_sched_main"),
    ("CNN x DINOv2 (ajustados, main)", f"{R50}_ft_sched_main", f"{D}_ft_sched_main"),
    ("Pre-treino geral x medico (ResNet50 ImageNet x RadImageNet, main)", f"{R50}_ft_sched_main", f"{RIN}_ft_sched_main"),
    ("Melhor modelo (DINOv2 ajustado) x RadImageNet (main)", f"{D}_ft_sched_main", f"{RIN}_ft_sched_main"),
    ("Ablacao de ajuste fino (DINOv2): cosseno x constante", f"{D}_ft_sched_main", f"{D}_ft_const_main"),
    ("Ablacao de ajuste fino (DINOv2): cosseno x taxas por camada", f"{D}_ft_sched_main", f"{D}_ft_diff_main"),
    ("Ablacao de aumento (DINOv2): main x none", f"{D}_ft_sched_main", f"{D}_ft_sched_none"),
    ("Ablacao de aumento (DINOv2): alt x main", f"{D}_ft_sched_alt", f"{D}_ft_sched_main"),
    ("Extra, aumento (CNN ImageNet): main x none", f"{R50}_ft_sched_main", f"{R50}_ft_sched_none"),
    ("Extra, aumento (CNN ImageNet): alt x main", f"{R50}_ft_sched_alt", f"{R50}_ft_sched_main"),
    ("Extra, aumento (RadImageNet): main x none", f"{RIN}_ft_sched_main", f"{RIN}_ft_sched_none"),
    ("Extra, aumento (RadImageNet): alt x main", f"{RIN}_ft_sched_alt", f"{RIN}_ft_sched_main"),
    ("Melhor modelo x baseline trivial", f"{D}_ft_sched_main", "baseline_trivial"),
    ("Melhor modelo x melhor pipeline classico do TP1", f"{D}_ft_sched_main", "tp1_svm_rbf"),
]


# ---------------------------------------------------------------- leitura
def carregar(pastas):
    arquivos = []
    for p in pastas:
        p = Path(p)
        arquivos += [p] if p.is_file() else sorted(p.rglob("preds.csv"))
    if not arquivos:
        raise SystemExit("Nenhum preds.csv encontrado.")
    vistos, dfs = {}, []
    for f in arquivos:
        d = pd.read_csv(f, usecols=COLS)
        for rid in d.run_id.unique():
            if rid in vistos:
                print(f"[aviso] {rid} aparece em mais de um arquivo; mantendo {vistos[rid]}")
                d = d[d.run_id != rid]
            else:
                vistos[rid] = f
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["config"] = df.run_id.str.replace(r"_s\d+$", "", regex=True)
    df["semente"] = df.run_id.str.extract(r"_s(\d+)$")[0].astype(int)
    return df


def preparar_split(df, split):
    """Restringe todas as execucoes aos mesmos recortes e devolve os arrays comuns."""
    d = df[df.split == split]
    runs = sorted(d.run_id.unique())
    comum = None
    for r in runs:
        ids = d.loc[d.run_id == r, "crop_idx"]
        if ids.duplicated().any():
            raise SystemExit(f"{r}: crop_idx repetido no split {split}.")
        s = set(ids)
        comum = s if comum is None else comum & s
    for r in runs:
        n = (d.run_id == r).sum()
        if n != len(comum):
            print(f"[aviso] {split}: {r} tem {n} recortes; usando os {len(comum)} comuns a todas as execucoes")
    ref = d[(d.run_id == runs[0]) & d.crop_idx.isin(comum)].sort_values("crop_idx")
    crop = ref.crop_idx.to_numpy()
    y = ref.y_true.to_numpy().astype(int)
    alvos = sorted(ref.target.unique())
    t = ref.target.map({a: i for i, a in enumerate(alvos)}).to_numpy()
    exame = pd.factorize(ref.study_id)[0]
    P = {}
    for r in runs:
        x = d[(d.run_id == r) & d.crop_idx.isin(comum)].sort_values("crop_idx")
        if not (x.y_true.to_numpy().astype(int) == y).all():
            raise SystemExit(f"{r}: y_true diferente das outras execucoes (meta.csv/split diferentes?).")
        if not (x.target.to_numpy() == ref.target.to_numpy()).all():
            raise SystemExit(f"{r}: alvos diferentes das outras execucoes.")
        P[r] = x[["p0", "p1", "p2"]].to_numpy()
    return dict(crop=crop, y=y, t=t, T=len(alvos), exame=exame, E=exame.max() + 1, P=P, runs=runs)


# ---------------------------------------------------------------- metricas
def matriz_base(S, P):
    """Matriz N x K; multiplicada por pesos de exame (B x N) devolve todas as somas necessarias."""
    y, t, T = S["y"], S["t"], S["T"]
    N = len(y)
    w = CLASS_W[y]
    loss = w * -np.log(np.clip(P[np.arange(N), y], 1e-7, 1.0))
    k = P.argmax(1)
    A = np.zeros((N, T), np.float32); A[np.arange(N), t] = 1
    conf = np.zeros((N, T * 9), np.float32); conf[np.arange(N), t * 9 + y * 3 + k] = 1
    return np.column_stack([loss, w, A * loss[:, None], A * w[:, None], conf]).astype(np.float32)


def metricas_de_somas(R, T):
    B = R.shape[0]
    out = {"wlogloss": R[:, 0] / R[:, 1]}
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["wlogloss_alvo"] = np.nanmean(R[:, 2:2 + T] / R[:, 2 + T:2 + 2 * T], axis=1)
        conf = R[:, 2 + 2 * T:].reshape(B, T, 3, 3)  # [y_verdadeiro, y_previsto]
        tp = np.einsum("btii->bti", conf)
        lin, col = conf.sum(3), conf.sum(2)
        rec = np.where(lin > 0, tp / lin, np.nan)
        f1 = np.where(lin + col > 0, 2 * tp / (lin + col), np.nan)
        out["bal_acc"] = np.nanmean(np.nanmean(rec, axis=2), axis=1)
        out["f1_macro"] = np.nanmean(np.nanmean(f1, axis=2), axis=1)
    return out


def calcular(S, n_boot, rng, chunk=250):
    N, E, T = len(S["y"]), S["E"], S["T"]
    X = {r: matriz_base(S, S["P"][r]) for r in S["runs"]}
    pontual = {r: {m: float(v[0]) for m, v in metricas_de_somas((np.ones((1, N), np.float32) @ X[r]), T).items()}
               for r in S["runs"]}
    contagens = rng.multinomial(E, np.full(E, 1.0 / E), size=n_boot)
    boot = {r: {m: np.empty(n_boot) for m in METRICAS} for r in S["runs"]}
    for i in range(0, n_boot, chunk):
        C = contagens[i:i + chunk][:, S["exame"]].astype(np.float32)
        for r in S["runs"]:
            for m, v in metricas_de_somas(C @ X[r], T).items():
                boot[r][m][i:i + chunk] = v
    return pontual, boot


# ---------------------------------------------------------------- tabelas
def fmt(x, casas=4):
    return f"{x:.{casas}f}".replace(".", ",")


def agregar_configs(df, S, pontual, boot):
    linhas = []
    for cfg in sorted({r.rsplit("_s", 1)[0] for r in S["runs"]}):
        runs = [r for r in S["runs"] if r.rsplit("_s", 1)[0] == cfg]
        linha = {"config": cfg, "n_sementes": len(runs)}
        for m in METRICAS:
            pt = np.array([pontual[r][m] for r in runs])
            bs = np.mean([boot[r][m] for r in runs], axis=0)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            linha.update({f"{m}_media": pt.mean(), f"{m}_dp": pt.std(ddof=1) if len(pt) > 1 else np.nan,
                          f"{m}_ic_lo": lo, f"{m}_ic_hi": hi})
        linhas.append(linha)
    return pd.DataFrame(linhas)


def formatada(tab):
    f = pd.DataFrame({"config": tab.config, "n_sementes": tab.n_sementes})
    for m in METRICAS:
        f[m] = [f"{fmt(a)} ± {fmt(b) if not np.isnan(b) else '-'} [{fmt(lo)}; {fmt(hi)}]"
                for a, b, lo, hi in zip(tab[f"{m}_media"], tab[f"{m}_dp"], tab[f"{m}_ic_lo"], tab[f"{m}_ic_hi"])]
    return f


def comparar(S, boot, split):
    cfgs = {r.rsplit("_s", 1)[0]: [] for r in S["runs"]}
    for r in S["runs"]:
        cfgs[r.rsplit("_s", 1)[0]].append(r)
    linhas = []
    for nome, a, b in COMPARACOES:
        if a not in cfgs or b not in cfgs:
            faltam = [c for c in (a, b) if c not in cfgs]
            linhas.append({"comparacao": nome, "A": a, "B": b, "split": split, "metrica": "-",
                           "resultado": "pendente: faltam " + ", ".join(faltam)})
            continue
        for m in METRICAS:
            ba = np.mean([boot[r][m] for r in cfgs[a]], axis=0)
            bb = np.mean([boot[r][m] for r in cfgs[b]], axis=0)
            d = ba - bb
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
            if lo <= 0 <= hi:
                res = "dentro do ruido (IC inclui 0)"
            else:
                a_melhor = (d.mean() < 0) == MENOR_MELHOR[m]
                res = f"{'A' if a_melhor else 'B'} melhor"
            linhas.append({"comparacao": nome, "A": a, "B": b, "split": split, "metrica": m,
                           "dif_A_menos_B": d.mean(), "ic_lo": lo, "ic_hi": hi, "p_valor": p,
                           "n_sementes_A": len(cfgs[a]), "n_sementes_B": len(cfgs[b]), "resultado": res})
    return pd.DataFrame(linhas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="pastas (ou preds.csv) das execucoes")
    ap.add_argument("--out", default="saida_tabela")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = carregar(a.runs)
    print(f"{df.run_id.nunique()} execucoes, {df.config.nunique()} configuracoes")
    print(df.groupby("config").semente.nunique().to_string())
    for split in ("test", "val"):
        if split not in set(df.split):
            continue
        S = preparar_split(df, split)
        print(f"\n[{split}] {len(S['y'])} recortes, {S['E']} exames, {S['T']} alvos")
        pontual, boot = calcular(S, a.n_boot, np.random.default_rng(a.seed))
        tab = agregar_configs(df, S, pontual, boot)
        tab.to_csv(out / f"tabela_principal_{split}.csv", index=False)
        formatada(tab).to_csv(out / f"tabela_principal_{split}_formatada.csv", index=False)
        if split == "test":
            comparar(S, boot, split).to_csv(out / "comparacoes_pareadas_test.csv", index=False)
        print(formatada(tab)[["config", "n_sementes", "wlogloss", "f1_macro"]].to_string(index=False))
    print(f"\nArquivos em {out}/")


if __name__ == "__main__":
    main()
