# Análise estatística (TP2 G8)

| Arquivo | O que faz |
|---|---|
| `01_auditoria_dicom_e_split.ipynb` | Audita o PatientID nos cabeçalhos DICOM e gera a partição fixa (`split_g8.csv`, SHA-256 no `split_g8_meta.json`). |
| `tp2_baselines_tp1.py` | Retreina o baseline trivial e o pipeline SVM do TP1 (357 descritores + nível) no treino completo e grava `preds.csv` no mesmo formato dos demais modelos. |
| `tp2_tabela_principal.py` | Junta os `preds.csv`; média e desvio de 3 sementes, IC 95% por bootstrap de exames (2.000 sorteios compartilhados) e diferenças pareadas. |
| `tp2_estratificada.py` | Análise por condição, nível, série e tamanho de imagem; matriz de confusão e casos difíceis. |
| `02_regenerar_tabelas.ipynb` | Regenera as Tabelas 1 a 3 do artigo a partir dos `preds.csv`, sem retreinar. |

Notas: o teste tem 395 exames; alvos com rótulo mas sem coordenada (146) ficam fora para todos os modelos. Valores-p têm piso de 1/(B+1)=0,001; Holm sobre 23 comparações. O IC reflete só a amostragem de exames. Metadado de fabricante ausente em todos os exames (estrato descartado).
