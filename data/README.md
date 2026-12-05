# data/

Particao por exame (study_id) congelada pelo grupo e arquivos de auditoria dos dados. Os DICOMs e o `crops.npy` **nao** ficam no repositorio (ver o README principal).

Origem: Dataset do Kaggle `g8-split-fixo` (https://www.kaggle.com/datasets/luisfeelippe/g8-split-fixo), gerado pelo Luis no notebook https://www.kaggle.com/code/luisfeelippe/notebook9d45d137fc.

## Arquivos

| Arquivo | O que contem |
|---|---|
| `split_g8.csv` | Particao fixa por exame, usada em todos os experimentos. Colunas: `study_id`, `grupo`, `split` (train/val/test), `cv_fold`, `fabricante`, `n_series`, `n_imagens`, `n_coords`, `n_rotulos`. |
| `split_resumo.csv` | Resumo das contagens por particao. |
| `split_prevalencia.csv` | Prevalencia das classes (Normal/Leve, Moderado, Grave) por particao. |
| `dicom_erros.csv` | Resultado da auditoria dos DICOMs (arquivos que falharam na leitura). A auditoria nao encontrou arquivos corrompidos. |

## Particao

- 1.975 exames: **1.382 treino, 198 validacao, 395 teste** (70/10/20).
- Estratificada pelos 25 alvos (condicao x nivel), considerando os graus Moderado e Grave. A prevalencia das classes difere em menos de 1 ponto percentual entre as particoes, em todas as condicoes.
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
