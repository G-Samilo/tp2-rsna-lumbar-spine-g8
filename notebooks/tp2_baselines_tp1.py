#!/usr/bin/env python3
"""tp2_baselines_tp1.py - baselines do TP1 retreinados no treino completo do TP2 (G8).

Gera preds.csv no formato do train.py (run_id,crop_idx,study_id,target,split,y_true,p0,p1,p2) para:
  baseline_trivial_s0  classe majoritaria / prevalencia do treino, por alvo (mesma regra do script 05 do TP1)
  tp1_svm_rbf_s0       melhor pipeline do TP1: descritores GLCM+LBP+HOG+INT (357) + one-hot do nivel,
                       SVM RBF com pesos balanceados, um modelo por condicao, imputacao+padronizacao+PCA(95%)
                       dentro do Pipeline, GridSearchCV (F1 macro) com StratifiedGroupKFold(3) por study_id.

Mesmos dados dos modelos profundos: crops.npy/meta.csv do Samuel, split fixo (train/val/test) em meta.csv,
rotulo -1 removido. O ajuste usa SO o split 'train' (mesmo orcamento de dados dos modelos profundos, que usam
'val' apenas para escolher a epoca); --treino train+val treina tambem com a validacao.
O recorte e o centro 64x64 do canal central (indice 1) do recorte 128x128, equivalente ao ROI do TP1.
Os descritores sao copias literais das funcoes dos scripts 09 e 10 do TP1.

USO (Kaggle, CPU; copie antes o crops.npy: !cp /kaggle/input/tp2-g8-crops/crops.npy /tmp/crops.npy):
  python tp2_baselines_tp1.py --crops /tmp/crops.npy --meta /kaggle/input/tp2-g8-crops/meta.csv --out /kaggle/working/runs
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import skimage
from joblib import Parallel, delayed
from scipy import stats
from skimage import feature
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 42
CONDITIONS = ["spinal_canal_stenosis", "left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing",
              "left_subarticular_stenosis", "right_subarticular_stenosis"]
LEVELS = ["l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1"]
NIVEL_COLS = [f"nivel_{lv}" for lv in LEVELS]
GRADE_SVM = {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01]}  # igual ao TP1 (experimentos.py)


# ---------------------------------------------------------------- descritores (copiados do TP1, scripts 09 e 10)
DISTANCES = [1, 3]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
LBP_POINTS, LBP_RADIUS = 8, 1
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys",
                  feature_vector=True)
PERCENTIS = [5, 10, 25, 50, 75, 90, 95]
N_BINS_ENTROPIA = 32


def intensidade(img):
    v = img.astype(np.float64).ravel() / 255.0
    hist, _ = np.histogram(v, bins=N_BINS_ENTROPIA, range=(0, 1))
    p = hist / hist.sum()
    p_pos = p[p > 0]
    feats = {
        "int_mean": v.mean(), "int_std": v.std(),
        "int_skew": stats.skew(v) if v.std() > 0 else 0.0,
        "int_kurtosis": stats.kurtosis(v) if v.std() > 0 else 0.0,
        "int_entropy": float(-(p_pos * np.log2(p_pos)).sum()), "int_energy": float((p ** 2).sum()),
        "int_min": v.min(), "int_max": v.max(),
    }
    pct = np.percentile(v, PERCENTIS)
    for q, val in zip(PERCENTIS, pct):
        feats[f"int_p{q}"] = val
    feats["int_iqr"] = pct[PERCENTIS.index(75)] - pct[PERCENTIS.index(25)]
    c = img[16:48, 16:48].astype(np.float64) / 255.0
    feats["int_centro_mean"] = c.mean()
    feats["int_centro_menos_borda"] = c.mean() - v.mean()
    return feats


def descritores(img):
    """img uint8 64x64 -> dict ordenado: 5 GLCM, 10 LBP, 324 HOG, 18 intensidade (357)."""
    d = {}
    glcm = feature.graycomatrix(img, distances=DISTANCES, angles=ANGLES, levels=256, symmetric=True, normed=True)
    for prop in GLCM_PROPS:
        d[f"glcm_{prop}"] = feature.graycoprops(glcm, prop).mean()
    lbp = feature.local_binary_pattern(img, LBP_POINTS, LBP_RADIUS, method="uniform")
    n_bins = LBP_POINTS + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    for i, h in enumerate(hist):
        d[f"lbp_bin_{i}"] = h
    d.update({f"hog_{k}": v for k, v in enumerate(feature.hog(img, **HOG_PARAMS))})
    d.update(intensidade(img))
    return d


NOMES = list(descritores(np.zeros((64, 64), np.uint8)).keys())
assert len(NOMES) == 357, len(NOMES)


def lote(imgs):
    return np.array([list(descritores(np.array(i, dtype=np.uint8)).values()) for i in imgs], dtype=np.float64)


def extrair(crops_path, idx, workers, passo=500):
    arr = np.load(crops_path, mmap_mode="r")
    pedacos = [np.asarray(arr[idx[i:i + passo], 32:96, 32:96, 1]) for i in range(0, len(idx), passo)]
    res = Parallel(n_jobs=workers, verbose=5)(delayed(lote)(p) for p in pedacos)
    return np.vstack(res)


# ---------------------------------------------------------------- modelos
def pipeline_svm():
    img = Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler()),
                    ("pca", PCA(n_components=0.95, random_state=SEED))])
    pre = ColumnTransformer([("img", img, NOMES), ("nivel", "passthrough", NIVEL_COLS)], remainder="drop")
    return Pipeline([("pre", pre), ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=SEED))])


def proba3(modelo, X):
    p = modelo.predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, c in enumerate(modelo.classes_):
        out[:, int(c)] = p[:, j]
    return out


def saida(run_id, ev, P, out):
    d = pd.DataFrame({"run_id": run_id, "crop_idx": ev.crop_idx.values, "study_id": ev.study_id.values,
                      "target": ev.target.values, "split": ev.split.values, "y_true": ev.label.values,
                      "p0": P[:, 0], "p1": P[:, 1], "p2": P[:, 2]})
    (out / run_id).mkdir(parents=True, exist_ok=True)
    d.to_csv(out / run_id / "preds.csv", index=False)
    return d


def wll(d):
    w = np.array([1.0, 2.0, 4.0])[d.y_true.values]
    p = d[["p0", "p1", "p2"]].to_numpy()[np.arange(len(d)), d.y_true.values]
    return float((-w * np.log(np.clip(p, 1e-7, 1))).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--treino", choices=["train", "train+val"], default="train")
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--cache", default=None, help="features .npz para reaproveitar entre execucoes")
    ap.add_argument("--debug", action="store_true", help="SO PARA DEPURAR: nunca reportar")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    snake = lambda s: s.lower().replace(" ", "_").replace("/", "_")
    meta = pd.read_csv(a.meta)
    meta["condition"], meta["level"] = meta.condition.map(snake), meta.level.map(snake)
    meta = meta[(meta.label >= 0) & meta.split.isin(["train", "val", "test"])].reset_index(drop=True)
    if a.debug:
        meta = meta.groupby("split").head(300).reset_index(drop=True)
    meta["target"] = meta.condition + "_" + meta.level
    print({s: len(g) for s, g in meta.groupby("split")}, flush=True)

    cache = Path(a.cache) if a.cache else None
    if cache and cache.exists():
        z = np.load(cache)
        assert (z["crop_idx"] == meta.crop_idx.values).all(), "cache de outro meta.csv"
        F = z["F"]
    else:
        F = extrair(a.crops, meta.crop_idx.values, a.workers)
        if cache:
            np.savez_compressed(cache, F=F, crop_idx=meta.crop_idx.values)
    print(f"descritores: {F.shape} em {(time.time() - t0) / 60:.1f} min", flush=True)

    X = pd.DataFrame(F, columns=NOMES)
    for lv, col in zip(LEVELS, NIVEL_COLS):
        X[col] = (meta.level.values == lv).astype(float)
    cols = NOMES + NIVEL_COLS
    treino = ["train"] if a.treino == "train" else ["train", "val"]
    is_tr = meta.split.isin(treino).to_numpy()
    is_ev = meta.split.isin(["val", "test"]).to_numpy()
    ev = meta[is_ev].reset_index(drop=True)

    # ---- baseline trivial: prevalencia do treino por alvo; classe majoritaria
    Pt = np.zeros((len(ev), 3))
    for alvo, g in meta[is_tr].groupby("target"):
        pr = np.bincount(g.label, minlength=3) / len(g)
        Pt[(ev.target == alvo).to_numpy()] = pr
    assert (Pt.sum(1) > 0).all(), "alvo sem treino"
    dt = saida("baseline_trivial_s0", ev, Pt, out)

    # ---- TP1: SVM RBF por condicao
    Ps = np.zeros((len(ev), 3)); best = []
    for cond in CONDITIONS:
        tr = is_tr & (meta.condition == cond).to_numpy()
        ec = (ev.condition == cond).to_numpy()
        pipe = pipeline_svm()
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        busca = GridSearchCV(pipe, GRADE_SVM, scoring="f1_macro", cv=cv, n_jobs=-1, refit=False, error_score="raise")
        busca.fit(X[tr][cols], meta.label[tr], groups=meta.study_id[tr])
        final = clone(pipe).set_params(**busca.best_params_, clf__probability=True)
        final.fit(X[tr][cols], meta.label[tr])
        Ps[ec] = proba3(final, X.loc[meta.index[is_ev][ec], cols])
        best.append({"condition": cond, "n_treino": int(tr.sum()), "cv_interno_f1_macro": busca.best_score_,
                     **{k.replace("clf__", ""): v for k, v in busca.best_params_.items()}})
        print(f"{cond:<34} n={int(tr.sum()):5d} f1(CV)={busca.best_score_:.3f} {busca.best_params_}", flush=True)
    ds = saida("tp1_svm_rbf_s0", ev, Ps, out)

    for nome, d in (("baseline_trivial", dt), ("tp1_svm_rbf", ds)):
        print(nome, {s: round(wll(d[d.split == s]), 4) for s in ("val", "test")})
    cfg = {"treino": a.treino, "semente": SEED, "grade_svm": GRADE_SVM, "n_descritores": len(NOMES),
           "melhores_hiperparametros": best, "minutos": (time.time() - t0) / 60,
           "versoes": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                       "skimage": skimage.__version__}}
    for r in ("baseline_trivial_s0", "tp1_svm_rbf_s0"):
        json.dump({"run_id": r, **cfg}, open(out / r / "config.json", "w"), indent=1, default=str)
    pd.DataFrame(best).to_csv(out / "tp1_svm_hiperparametros.csv", index=False)
    print(f"ok em {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
