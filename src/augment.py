"""augment.py - politicas de aumento de dados do TP2 (G8, RSNA 2024 Lumbar Spine).

Entrada: recorte (ROI) uint8 HxWx3 = 3 cortes adjacentes (z-1, z, z+1) como canais (2.5D).
A MESMA transformacao e aplicada aos 3 canais (exigencia do enunciado para multissequencia).
Saida: uint8 out_size x out_size x 3 + nome da condicao (pode mudar so no flip lateral).

Politicas
  none : so redimensiona (referencia da ablacao).
  main : politica principal, usada em TODOS os ajustes finos.
  alt  : alternativa da ablacao = main + flip lateral do corte axial com troca de rotulo E/D + gama.

Justificativa por transformacao (o artigo precisa de uma frase por item, com referencia):
  rotacao +-10 graus, escala 0.9-1.1, translacao +-5%: o recorte e centrado na coordenada do anotador,
      que tem erro de posicao; pequenas variacoes simulam angulacao do paciente e imprecisao do ponto
      sem alterar o grau de estenose. Valores pequenos para nao trocar o nivel vertebral nem cortar o canal.
  brilho/contraste +-10%: RM nao tem unidade absoluta e o protocolo muda entre instituicoes. Mantido leve
      porque o sinal util (LCR brilhante em T2 reduzido pela estenose) e justamente intensidade relativa.
  ruido gaussiano leve (p=0.3): robustez a SNR diferente entre equipamentos.
  NAO usados: flip vertical e flip horizontal sagital (invertem a anatomia craniocaudal/anteroposterior e
      os niveis L1/L2..L5/S1), deformacao elastica forte (altera a geometria do canal, que e o alvo),
      blur forte, CutMix/mixup (misturam graus ordinais).
  alt - flip horizontal do corte AXIAL: espelha esquerda/direita, entao o rotulo e trocado
      (left_* <-> right_*). So vale para series axiais (subarticular); em sagital nao se aplica.
      Hipotese a verificar visualmente na grade antes de usar: convencao de orientacao igual em todas as series.
  alt - gama 0.8-1.25: variacao fotometrica mais forte, para testar se regularizar a intensidade ajuda ou apaga sinal.

Uso:
    aug = Augmenter("main", out_size=224, seed=0)
    img, cond = aug(img_uint8, condition="left_subarticular_stenosis", series="Axial T2")
Grade visual (entregavel do repositorio):
    python augment.py --crops crops.npy --meta meta.csv --n 6 --out figures/grade_aumentos.png
    python augment.py --demo --out figures/grade_demo.png      # teste com imagem sintetica
"""
import argparse

import cv2
import numpy as np

POLICIES = ("none", "main", "alt")


def snake(s: str) -> str:
    return s.lower().strip().replace(" ", "_").replace("/", "_")


def swap_lateral(condition: str) -> str:
    condition = snake(condition)
    if condition.startswith("left_"):
        return "right_" + condition[len("left_"):]
    if condition.startswith("right_"):
        return "left_" + condition[len("right_"):]
    return condition


class Augmenter:
    def __init__(self, policy="main", out_size=224, seed=0):
        assert policy in POLICIES, f"politica invalida: {policy}"
        self.policy, self.out = policy, int(out_size)
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    # ---- geometria + resize em UMA interpolacao ----
    def _affine(self, img, angle, scale, tx, ty):
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        m[0, 2] += tx * w
        m[1, 2] += ty * h
        s = np.array([[self.out / w, 0, 0], [0, self.out / h, 0]], dtype=np.float64)
        m3 = np.vstack([m, [0, 0, 1]])
        m_total = s @ m3
        return cv2.warpAffine(img, m_total, (self.out, self.out), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)

    def __call__(self, img, condition=None, series=""):
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3, img.shape
        if self.policy == "none":
            return cv2.resize(img, (self.out, self.out), interpolation=cv2.INTER_LINEAR), (snake(condition) if condition else condition)

        r = self.rng
        condition = snake(condition) if condition else condition
        if self.policy == "alt" and series.lower().startswith("axial") and r.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            condition = swap_lateral(condition) if condition else condition

        out = self._affine(img, r.uniform(-10, 10), r.uniform(0.9, 1.1),
                           r.uniform(-0.05, 0.05), r.uniform(-0.05, 0.05)).astype(np.float32)

        # fotometria: mesmos parametros nos 3 canais
        alpha, beta = r.uniform(0.9, 1.1), r.uniform(-0.05, 0.05) * 255
        out = out * alpha + beta
        if self.policy == "alt":
            gamma = r.uniform(0.8, 1.25)
            out = 255.0 * (np.clip(out, 0, 255) / 255.0) ** gamma
        if r.random() < 0.3:
            out = out + r.normal(0, r.uniform(0, 0.03) * 255, size=out.shape[:2])[..., None]
        return np.clip(out, 0, 255).astype(np.uint8), condition


def make_grid(crops, conds, series, out_path, n=6, out_size=224, seed=0, n_aug=4):
    """Linha = exemplo; colunas = original + n_aug amostras de cada politica (none/main/alt)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pols = ["main", "alt"]
    ncol = 1 + n_aug * len(pols)
    fig, axes = plt.subplots(n, ncol, figsize=(1.6 * ncol, 1.7 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        base = Augmenter("none", out_size)(crops[i], conds[i], series[i])[0]
        axes[i, 0].imshow(base[..., 1], cmap="gray", vmin=0, vmax=255)
        axes[i, 0].set_title("original" if i == 0 else "", fontsize=7)
        j = 1
        for p in pols:
            aug = Augmenter(p, out_size, seed=seed + i)
            for k in range(n_aug):
                im, c = aug(crops[i], conds[i], series[i])
                axes[i, j].imshow(im[..., 1], cmap="gray", vmin=0, vmax=255)
                if i == 0:
                    axes[i, j].set_title(p if k == 0 else "", fontsize=7)
                if c != conds[i]:
                    axes[i, j].set_xlabel("E<->D", fontsize=6)
                j += 1
        for a in axes[i]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops"); ap.add_argument("--meta")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="grade_aumentos.png")
    a = ap.parse_args()
    if a.demo:
        rng = np.random.default_rng(0)
        crops = rng.integers(0, 256, (a.n, 96, 96, 3), dtype=np.uint8)
        for c in crops:  # estrutura assimetrica para ver o flip
            c[20:70, 10:30] = 255
        conds = ["left_subarticular_stenosis"] * a.n
        series = ["Axial T2"] * a.n
    else:
        import pandas as pd
        meta = pd.read_csv(a.meta)
        meta = meta[meta.label >= 0] if "label" in meta else meta
        is_ax = meta.series.str.lower().str.startswith("axial")
        meta = pd.concat([meta[is_ax].sample(a.n // 2, random_state=0),
                          meta[~is_ax].sample(a.n - a.n // 2, random_state=0)])
        arr = np.load(a.crops, mmap_mode="r")
        crops = [np.asarray(arr[i]) for i in meta["crop_idx"]]
        conds, series = [snake(c) for c in meta["condition"]], meta["series"].tolist()
    make_grid(crops, conds, series, a.out, n=a.n)
    print("grade salva em", a.out)
