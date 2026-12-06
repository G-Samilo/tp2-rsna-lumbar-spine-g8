#!/usr/bin/env python3
"""tp2_estratificada.py - analise estratificada por subgrupo + analise de erro (TP2 G8), no conjunto de TESTE.

ESTRATOS: condicao (5), nivel vertebral (5), serie de imagem (3), fabricante do equipamento e tamanho da imagem.
  Cada estrato: n de recortes/exames, n de Moderate/Severe, log-loss ponderada e acuracia balanceada de cada modelo,
  com IC 95% por bootstrap de EXAMES (mesmos sorteios para todos os modelos e estratos) e, para o modelo de
  referencia, a diferenca pareada contra cada comparador em cada estrato.
ERRO (modelo de referencia, probabilidades medias das 3 sementes): matriz de confusao, recall por classe,
  os recortes mais dificeis (maior perda) e quantos sao errados tambem na CNN e no pipeline do TP1.

USO: python tp2_estratificada.py --runs /kaggle/working/preds --meta <meta.csv do tp2-g8-crops> \
        --split <split_g8.csv> --out /kaggle/working/estrat
Requer tp2_tabela_principal.py (procura na mesma pasta ou em /kaggle/input).
"""
import argparse
import glob
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

REF = "vit_small_patch14_dinov2_ft_sched_main"
CONFIGS = [REF, "resnet50_ft_sched_main", "radimagenet_ft_sched_main", "tp1_svm_rbf", "baseline_trivial"]
COMPARADORES = ["resnet50_ft_sched_main", "radimagenet_ft_sched_main", "tp1_svm_rbf"]
METRICAS = ["wlogloss", "bal_acc"]
MENOR_MELHOR = {"wlogloss": True, "bal_acc": False}
GRUPOS = ["condicao", "nivel", "serie", "fabricante", "tamanho"]
W = np.array([1.0, 2.0, 4.0])


def carregar_tab():
    cand = [Path(__file__).with_name("tp2_tabela_principal.py")] if "__file__" in globals() else []
    cand += [Path(p) for p in glob.glob("/kaggle/input/**/tp2_tabela_principal.py", recursive=True)]
    for c in cand:
        if c.exists():
            spec = importlib.util.spec_from_file_location("tab", c)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
    raise SystemExit("tp2_tabela_principal.py nao encontrado.")


def estratos(S, ref_df, meta, split_csv):
    info = pd.DataFrame({"study_id": ref_df.study_id.values, "target": ref_df.target.values}, index=S["crop"])
    info["condicao"] = info.target.str.replace(r"_l\d_[ls]\d$", "", regex=True)
    info["nivel"] = info.target.str.extract(r"(l\d_[ls]\d)$")[0].values
    info["serie"] = meta.loc[S["crop"], "series"].values
    sz = (meta.loc[S["crop"], "img_h"].astype(int).astype(str) + "x" + meta.loc[S["crop"], "img_w"].astype(int).astype(str)).values
    top = pd.Series(sz).value_counts().index[:4]
    info["tamanho"] = np.where(pd.Series(sz).isin(top), sz, "outros")
    fab = split_csv.drop_duplicates("study_id").set_index("study_id").fabricante
    info["fabricante"] = info.study_id.map(fab).fillna("desconhecido").values
    info["y"] = S["y"]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default="estrat")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_exames", type=int, default=15, help="estratos menores sao omitidos")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tab = carregar_tab()

    df = tab.carregar([a.runs])
    df = df[df.config.isin(CONFIGS)]
    faltam = [c for c in CONFIGS if c not in set(df.config)]
    if faltam:
        print("[aviso] configuracoes ausentes:", faltam)
    S = tab.preparar_split(df, "test")
    cfgs = [c for c in CONFIGS if c in set(df.config)]
    runs = {c: [r for r in S["runs"] if r.rsplit("_s", 1)[0] == c] for c in cfgs}
    ref_df = df[(df.split == "test") & (df.run_id == S["runs"][0])].set_index("crop_idx").loc[S["crop"]]
    meta = pd.read_csv(a.meta).set_index("crop_idx")
    info = estratos(S, ref_df.reset_index(), meta, pd.read_csv(a.split))
    N, E, T = len(S["y"]), S["E"], S["T"]

    lista = [("geral", "todos", np.arange(N))]
    for g in GRUPOS:
        for v in sorted(info[g].dropna().unique()):
            idx = np.flatnonzero((info[g] == v).to_numpy())
            if len(set(S["exame"][idx])) >= a.min_exames:
                lista.append((g, v, idx))
    print(f"{len(lista)} estratos, {len(cfgs)} configuracoes", flush=True)

    X = {r: tab.matriz_base(S, S["P"][r]) for r in S["runs"]}
    rng = np.random.default_rng(a.seed)
    contagens = rng.multinomial(E, np.full(E, 1.0 / E), size=a.n_boot)
    pontual, boot = {}, {}
    for k, (g, v, idx) in enumerate(lista):
        for r in S["runs"]:
            p = tab.metricas_de_somas(np.ones((1, len(idx)), np.float32) @ X[r][idx], T)
            pontual[(r, k)] = {m: float(p[m][0]) for m in METRICAS}
            boot[(r, k)] = {m: np.empty(a.n_boot) for m in METRICAS}
    for i in range(0, a.n_boot, 250):
        C = contagens[i:i + 250][:, S["exame"]].astype(np.float32)
        for k, (g, v, idx) in enumerate(lista):
            Cs = C[:, idx]
            for r in S["runs"]:
                m = tab.metricas_de_somas(Cs @ X[r][idx], T)
                for nome in METRICAS:
                    boot[(r, k)][nome][i:i + 250] = m[nome]
        print(f"bootstrap {min(i + 250, a.n_boot)}/{a.n_boot}", flush=True)

    def media_boot(c, k, m):
        return np.mean([boot[(r, k)][m] for r in runs[c]], axis=0)

    linhas, difs = [], []
    for k, (g, v, idx) in enumerate(lista):
        y = S["y"][idx]
        base = dict(grupo=g, estrato=v, n_recortes=len(idx), n_exames=len(set(S["exame"][idx])),
                    n_moderate=int((y == 1).sum()), n_severe=int((y == 2).sum()))
        for c in cfgs:
            linha = dict(base, config=c, n_sementes=len(runs[c]))
            for m in METRICAS:
                lo, hi = np.percentile(media_boot(c, k, m), [2.5, 97.5])
                linha.update({m: np.mean([pontual[(r, k)][m] for r in runs[c]]), f"{m}_ic_lo": lo, f"{m}_ic_hi": hi})
            linhas.append(linha)
        if REF in cfgs:
            for c in COMPARADORES:
                if c not in cfgs:
                    continue
                for m in METRICAS:
                    d = media_boot(REF, k, m) - media_boot(c, k, m)
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
                    res = "dentro do ruido" if lo <= 0 <= hi else (
                        "referencia melhor" if (d.mean() < 0) == MENOR_MELHOR[m] else "comparador melhor")
                    difs.append(dict(base, A=REF, B=c, metrica=m, dif_A_menos_B=d.mean(), ic_lo=lo, ic_hi=hi,
                                     p_valor=p, resultado=res))
    est = pd.DataFrame(linhas)
    est.to_csv(out / "estratificacao.csv", index=False)
    pd.DataFrame(difs).to_csv(out / "estratificacao_diferencas.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nLog-loss ponderada por estrato (teste):")
    print(est.pivot_table(index=["grupo", "estrato", "n_exames", "n_severe"], columns="config", values="wlogloss",
                          sort=False).round(4).to_string())

    # ------------------------------------------------------------------ erro
    if REF in cfgs:
        P = {c: np.mean([S["P"][r] for r in runs[c]], axis=0) for c in cfgs}
        y = S["y"]
        ped = P[REF].argmax(1)
        cm = pd.crosstab(pd.Series(y, name="verdadeiro"), pd.Series(ped, name="previsto")).reindex(
            index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
        cm.to_csv(out / "erro_matriz_confusao.csv")
        rec = (np.diag(cm.to_numpy()) / cm.sum(axis=1).to_numpy())
        pd.DataFrame({"classe": ["Normal/Mild", "Moderate", "Severe"], "n": cm.sum(axis=1).to_numpy(), "recall": rec}).to_csv(
            out / "erro_recall_por_classe.csv", index=False)
        print("\nMatriz de confusao (linhas = verdadeiro; colunas = previsto):\n", cm.to_string())
        print("recall por classe:", dict(zip(["Normal/Mild", "Moderate", "Severe"], np.round(rec, 3))))
        perda = W[y] * -np.log(np.clip(P[REF][np.arange(N), y], 1e-7, 1))
        errado = {c: P[c].argmax(1) != y for c in cfgs if c != "baseline_trivial"}
        d = info.assign(crop_idx=S["crop"], y_verdadeiro=y, prev_ref=ped, perda=perda,
                        p0=P[REF][:, 0], p1=P[REF][:, 1], p2=P[REF][:, 2])
        for c, e in errado.items():
            d[f"errado_{c}"] = e
        d["errado_em_todos"] = np.all([e for e in errado.values()], axis=0)
        d.sort_values("perda", ascending=False).head(50).to_csv(out / "casos_dificeis.csv", index=False)
        print(f"\nErrados pelo modelo de referencia: {errado[REF].sum()} de {N}; "
              f"errados tambem em TODOS os modelos comparados: {int(d.errado_em_todos.sum())}")
        graves = d[(d.y_verdadeiro == 2) & (d.prev_ref == 0)]
        print("Severe previstos como Normal/Mild:", len(graves))
    print(f"\nArquivos em {out}/")


if __name__ == "__main__":
    main()
