# TP2 - RSNA 2024 Lumbar Spine Degenerative Classification (G8)

Transferencia de aprendizado, aumento de dados e explicabilidade para graduar estenoses lombares em RM
(5 condicoes x 5 niveis, 3 graus: Normal/Leve, Moderado, Grave). Continuacao do baseline classico do TP1:
https://github.com/luisfeelippe/tp1-rsna-lumbar-spine-g8

Autores: Gabriel Samilo Pinto de Oliveira, Samuel Brito da Silva, Luis Felipe Xavier Falcao, Maria Leticia Pimentel Carlos (UniCatolica Quixada).

## Estrutura
```
src/                   augment.py (politicas none/main/alt) e train.py (treino comum a todos os modelos)
notebooks/             g8_runs.ipynb (execucoes A-F no Kaggle; Gabriel)
                       tp2-g8-gerar-recortes, tp2-g8-treino-radimagenet, tp2-g8-dinov2-ft, tp2-g8-dinov2-ablacao-ft, tp2-g8-explicabilidade (Samuel)
                       extratores_congelados_probe, submissao_kaggle_v1_baseline_trivial, submissao_kaggle_v2_dinov2 (Leticia)
                       01_auditoria_dicom_e_split.ipynb, 02_regenerar_tabelas.ipynb, README_analise_estatistica.md, tp2_baselines_tp1.py, tp2_estratificada.py, tp2_tabela_principal.py (Luis)
data/                  split_g8.csv (particao por exame, com SHA-256) e arquivos de auditoria - ver data/README.md
results/               resumo_cnn_execucoes.csv, resumo_cnn_por_configuracao.csv (validacao, 3 sementes)
figures/               grade visual de aumentos e figuras do artigo
comprovantes_kaggle/   comprovantes da submissao tardia (baseline trivial e DINOv2 + localizador)
scripts/               versoes_para_requirements.py
requirements.txt       dependencias com versoes
```

## Dados (nao incluidos)
- Competicao: https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification (aceitar as regras na pagina).
- Recortes 2.5D (3 cortes adjacentes, 128x128, centrados na coordenada anotada; 48.692 recortes de 1.974 exames): gerados
  pelo notebook `notebooks/tp2-g8-gerar-recortes.ipynb` (https://www.kaggle.com/code/samuelbritodasilva/tp2-g8-gerar-recortes) e publicados como Dataset do Kaggle `tp2-g8-crops` (https://www.kaggle.com/datasets/samuelbritodasilva/tp2-g8-crops).
  O Dataset e privado (dados derivados da competicao). Sem acesso a ele, execute o notebook de recortes sobre os dados da competicao: ele gera `crops.npy` e `meta.csv`.
- Particao por exame: `data/split_g8.csv` (1.382 / 198 / 395 exames; SHA-256 em data/README.md).
- Os rotulos do teste oficial nao sao publicos: a avaliacao interna usa os 395 exames de teste da particao acima;
  a nota oficial (privada) vem da submissao tardia (ver `comprovantes_kaggle/`).

## Pesos treinados
Todos publicos no Kaggle. Cada pasta de execucao tem `best.pt`, `config.json`, `log.csv` e `preds.csv`.
- Gabriel (30 execucoes: ResNet50 ImageNet, ablacoes de aumento no RadImageNet, na ResNet50 e no DINOv2, ablacao de ajuste fino da ResNet50): https://www.kaggle.com/datasets/gsamilo/g8-tp2-pesos
- Samuel (12 execucoes: RadImageNet main, DINOv2 main e ablacao de ajuste fino do DINOv2 const/diff; licenca CC BY-NC-SA 4.0): https://www.kaggle.com/datasets/samuelbritodasilva/tp2-g8-pesos-samuel
- Leticia (6 execucoes: linear probe dos ViTs congelados, DINOv2 e ViT supervisionado; codigo em notebooks/extratores_congelados_probe.ipynb): https://www.kaggle.com/datasets/leticiasxs/g8-tp2-pesos-probe-leticia

Nomes das execucoes: `modelo_modo_ft_aug_sSEMENTE`, ex. `vit_small_patch14_dinov2_ft_sched_main_s1`.
Os Datasets de pesos foram copiados das saidas dos notebooks de cada autor, sem alteracao.

## Como reproduzir (Kaggle, GPU T4, internet ligada)
1. Aceite as regras da competicao e adicione como Input: `tp2-g8-crops` (ou os recortes gerados pelo notebook acima) e o Dataset de codigo `g8-code` (https://www.kaggle.com/datasets/gsamilo/g8-code), que contem `train.py`, `augment.py` e `split_g8.csv`.
2. Importe `notebooks/g8_runs.ipynb`, defina `ARM` e `DEBUG = False` na primeira celula e rode (Save & Run All).
   A (probe CNN) | B (ajuste fino CNN, cosseno, aumento main) | C (aumento no RadImageNet) | D (aumento na CNN ImageNet) |
   E (ajuste fino na CNN: const e diff) | F (aumento no DINOv2, `--lr 2e-5`). Sementes 0, 1 e 2; 10 epocas; lote 64.
   A ARM C precisa dos pesos originais do RadImageNet (`ResNet50.pt`, do repositorio oficial https://github.com/BMEII-AI/RadImageNet) como Dataset de Input.
   O notebook confere o hash do split e para se for diferente. ~9 min (probe) a ~30 min (ajuste fino) por semente na T4.
3. Tabelas, intervalos de confianca e testes pareados: `notebooks/02_regenerar_tabelas.ipynb`. Figuras de explicabilidade: `notebooks/tp2-g8-explicabilidade.ipynb` (https://www.kaggle.com/code/samuelbritodasilva/tp2-g8-explicabilidade).
4. Dependencias com versoes: `requirements.txt` (gerado de `versoes_bibliotecas.csv`, gravado ao fim de cada execucao do g8_runs.ipynb).

As execucoes A-F foram rodadas em versoes sucessivas do g8_runs.ipynb; as diferencas entre elas nao afetam o treino (posicao da variavel DEBUG, ARMs adicionadas e registro das versoes das bibliotecas, incluido depois). O notebook do repositorio e a versao final.

Os caminhos `/kaggle/...` sao os do ambiente padrao do Kaggle. Sementes fixas no codigo (`--seed`).

## Uso de IA generativa
O Claude (Anthropic) foi usado como apoio na estruturacao e depuracao de `augment.py`, `train.py` e dos notebooks de execucao,
nos calculos de resumo das execucoes e na revisao de texto. O grupo executou, testou e revisou todo o codigo e os resultados.
