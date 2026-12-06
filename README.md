# TP2 - RSNA 2024 Lumbar Spine Degenerative Classification (G8)

Transferencia de aprendizado, aumento de dados e explicabilidade para graduar estenoses lombares em RM
(5 condicoes x 5 niveis, 3 graus: Normal/Leve, Moderado, Grave). Continuacao do baseline classico do TP1:
https://github.com/luisfeelippe/tp1-rsna-lumbar-spine-g8

Autores: Gabriel Samilo Pinto de Oliveira, Samuel Brito da Silva, Luis Felipe Xavier Falcao, Maria Leticia Pimentel Carlos (UniCatolica Quixada).

## Estrutura
```
src/            augment.py (politicas none/main/alt) e train.py (treino comum a todos os modelos)
notebooks/      g8_runs.ipynb (execucoes A-F no Kaggle) + <<INCLUIR os notebooks do grupo: recortes, split, DINOv2, RadImageNet, explicabilidade, estatistica/tabelas, submissao>>
data/           split_g8.csv (particao por exame, com SHA-256) - ver data/README.md
results/        resumo_cnn_execucoes.csv, resumo_cnn_por_configuracao.csv (validacao, 3 sementes)
figures/        grade visual de aumentos e figuras do artigo
comprovantes_kaggle/   comprovantes da submissao tardia (baseline trivial e DINOv2 + localizador); notebook: https://www.kaggle.com/code/leticiasxs/tp2-g8-submissao
scripts/        versoes_para_requirements.py
```

## Dados (nao incluidos)
- Competicao: https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification (aceitar as regras na pagina).
- Recortes 2.5D (3 cortes adjacentes, 128x128, centrados na coordenada anotada; 48.692 recortes de 1.974 exames): gerados
  pelo notebook https://www.kaggle.com/code/samuelbritodasilva/tp2-g8-gerar-recortes e publicados como Dataset do Kaggle `tp2-g8-crops` https://www.kaggle.com/datasets/samuelbritodasilva/tp2-g8-crops.
- Particao por exame: `data/split_g8.csv` (1.382 / 198 / 395 exames; SHA-256 em data/README.md).
- Os rotulos do teste oficial nao sao publicos: a avaliacao interna usa os 395 exames de teste da particao acima;
  a nota oficial (privada) vem da submissao tardia (ver `comprovantes_kaggle/`).

## Pesos treinados
`best.pt`, `config.json`, `log.csv` e `preds.csv` por execucao: https://www.kaggle.com/datasets/gsamilo/g8-tp2-pesos (ResNet50 ImageNet, RadImageNet e DINOv2 - ablacoes),
https://www.kaggle.com/datasets/samuelbritodasilva/tp2-g8-pesos-samuel, https://www.kaggle.com/datasets/leticiasxs/g8-tp2-pesos-probe-leticia (linear probe dos ViTs congelados: DINOv2 e ViT supervisionado, 6 execucoes; codigo em notebooks/extratores_congelados_probe.ipynb). Nomes: `<modelo>_<modo>_<ft>_<aug>_s<semente>`, ex. `vit_small_patch14_dinov2_ft_sched_main_s1`.

## Como reproduzir (Kaggle, GPU T4, internet ligada)
1. Aceite as regras da competicao e adicione como Input: `tp2-g8-crops`, o Dataset do split e um Dataset com `src/train.py` e `src/augment.py`.
2. Importe `notebooks/g8_runs.ipynb`, defina `ARM` e `DEBUG = False` na primeira celula e rode (Save & Run All).
   A (probe CNN) | B (ajuste fino CNN, cosseno, aumento main) | C (aumento no RadImageNet) | D (aumento na CNN ImageNet) |
   E (ajuste fino na CNN: const e diff) | F (aumento no DINOv2). Sementes 0, 1 e 2; 10 epocas; lote 64.
   O notebook confere o hash do split e para se for diferente. ~9 min (probe) a ~30 min (ajuste fino) por semente na T4.
3. Tabelas, intervalos de confianca e testes pareados: <<NOTEBOOK_TABELAS>>. Figuras de explicabilidade: https://www.kaggle.com/code/samuelbritodasilva/tp2-g8-explicabilidade.
4. Dependencias com versoes: `requirements.txt` (gerado de `versoes_bibliotecas.csv`, gravado ao fim de cada execucao do g8_runs.ipynb).

As execuções A–F foram rodadas em versões sucessivas do g8_runs.ipynb; as diferenças entre elas não afetam o treino (posição da variável DEBUG, ARMs adicionadas e registro das versões das bibliotecas, incluído depois). O notebook do repositório é a versão final.

Os caminhos `/kaggle/...` sao os do ambiente padrao do Kaggle. Sementes fixas no codigo (`--seed`).

## Uso de IA generativa
O Claude (Anthropic) foi usado como apoio na estruturacao e depuracao de `augment.py`, `train.py` e dos notebooks de execucao,
nos calculos de resumo das execucoes e na revisao de texto. O grupo executou, testou e revisou todo o codigo e os resultados.
