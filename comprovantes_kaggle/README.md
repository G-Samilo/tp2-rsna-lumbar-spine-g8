# Comprovantes da submissao tardia (Late Submission) no Kaggle

Competicao: RSNA 2024 Lumbar Spine Degenerative Classification. Metrica: log loss ponderada (menor e melhor).
As duas submissoes foram feitas apos o prazo da competicao (Late Submission) pelo notebook da Leticia (CPU, sem internet):
https://www.kaggle.com/code/leticiasxs/tp2-g8-submissao (versao 1 = baseline trivial; versao 2 = DINOv2).
Copias do notebook: `notebooks/submissao_kaggle_v1_baseline_trivial.ipynb` e `notebooks/submissao_kaggle_v2_dinov2.ipynb`.

## Comprovante

![Pagina Submissions da competicao no Kaggle, com as duas submissoes e suas notas Private e Public](submissao_kaggle_comprovante.jpeg)

Arquivo: `submissao_kaggle_comprovante.jpeg` (captura da pagina "Submissions" da competicao, com as duas submissoes, Private Score e Public Score).

## Notas

| Submissao | Public | Private |
|---|---|---|
| Baseline trivial (frequencia de cada gravidade por condicao e nivel no treino completo, sem imagem) | 1,212368 | 1,257732 |
| DINOv2 ajustado (sched/main, semente 1) + localizador simples (posicao mediana de cada nivel no treino) | 0,970798 | 1,113487 |

A nota Private vem do teste oficial da competicao (rotulos nao publicos).

## Avaliacao do localizador no teste interno

No teste interno (395 exames, log loss da metrica do `train.py`, IC 95% por bootstrap de exames), o mesmo modelo tem:
- 0,447 [0,417-0,475] com a coordenada do anotador;
- 1,147 [1,075-1,220] com o localizador mediano;
- o baseline trivial tem 0,956.

O erro mediano do localizador e de 1 a 2 fatias e de 13 a 28 px. A localizacao e o gargalo: com o localizador simples, o modelo fica pior que o trivial no teste interno, entao nao afirmamos superioridade no teste oficial. As tabelas da avaliacao estao na saida do notebook da Leticia (`avaliacao_localizador/`).

## Verificacao do notebook de submissao

Segundo a Leticia, o notebook refaz os recortes do Samuel (60 de 60 conferidos identicos ao `crops.npy`) e as mesmas previsoes do `preds.csv` (diferenca maxima de 0,0006).
