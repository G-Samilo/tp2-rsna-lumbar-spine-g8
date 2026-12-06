# data/

Particao por exame (study_id) congelada pelo grupo e arquivos de auditoria dos dados. Os DICOMs e o `crops.npy` **nao** ficam no repositorio (ver o README principal).

Origem: Dataset do Kaggle `g8-split-fixo` (https://www.kaggle.com/datasets/luisfeelippe/g8-split-fixo), gerado pelo notebook `notebooks/01_auditoria_dicom_e_split.ipynb` deste repositório (o link do notebook no Kaggle é privado; o arquivo no repositório é a versão de referência).

## Arquivos

| Arquivo | O que contem |
|---|---|
| `split_g8.csv` | Particao fixa por exame, usada em todos os experimentos. Colunas: `study_id`, `grupo`, `split` (train/val/test), `cv_fold`, `fabricante`, `n_series`, `n_imagens`, `n_coords`, `n_rotulos`. |
| `split_resumo.csv` | Contagens por particao: exames, series, imagens, rotulos e coordenadas (treino, val, teste e total). |
| `split_prevalencia.csv` | Prevalencia (%) de Normal/Mild, Moderate e Severe por condicao e por particao (os 25 alvos agregados em 5 condicoes). |
| `dicom_erros.csv` | Auditoria dos DICOMs: lista de arquivos que falharam na leitura. Esta vazio (so o cabecalho): 0 arquivos corrompidos. |

## Particao

- 1.975 exames: **1.382 treino, 198 validacao, 395 teste** (70/10/20).
- Totais: 6.294 series, 147.218 imagens, 48.803 rotulos e 48.692 coordenadas anotadas (146 alvos tem rotulo sem coordenada).
- A estratificacao foi feita pelos 25 alvos (condicao x nivel), considerando os graus Moderado e Grave. A prevalencia das classes por condicao difere entre as particoes em ate 1,2 ponto percentual (maior diferenca: Normal/Mild em `right_subarticular_stenosis`, 70,92% no teste e 72,11% na validacao); ver `split_prevalencia.csv`.
- A particao e por exame. O `PatientID` do DICOM e igual ao `study_id` (anonimizado), por isso `grupo` coincide com `study_id` e nenhum paciente aparece em mais de uma particao.
- `cv_fold` (0 a 4) divide treino e validacao em 5 dobras, para o pipeline classico do TP1. Nos exames de teste vale -1.
- Regra de uso: a validacao escolhe epoca, hiperparametros e limiar; o teste so entra na avaliacao final.

## Conferencia (SHA-256)

SHA-256 esperado do `split_g8.csv`: `ca236a5ad509b7cc3b8143e623c852c7a52b499f9c6fc5dec91284e1e04711c7`

```
sha256sum data/split_g8.csv                  # Linux/Mac
certutil -hashfile data\split_g8.csv SHA256  # Windows
```

O `notebooks/g8_runs.ipynb` faz essa conferencia automaticamente e interrompe a execucao se o hash for diferente.

## Uso

```python
import pandas as pd
split = pd.read_csv("data/split_g8.csv")
treino = split[split.split == "train"].study_id
val    = split[split.split == "val"].study_id
teste  = split[split.split == "test"].study_id
```

Os recortes (`crops.npy` e `meta.csv`) sao ligados ao split pela coluna `study_id`.
