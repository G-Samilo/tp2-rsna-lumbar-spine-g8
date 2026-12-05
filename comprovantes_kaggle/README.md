# Comprovantes da submissao tardia (Late Submission) no Kaggle

Competicao: RSNA 2024 Lumbar Spine Degenerative Classification. Metrica: log loss ponderada (menor e melhor).
Notebook de submissao (Leticia, CPU, sem internet): <<LINK_NOTEBOOK_SUBMISSAO>>  (versao 1 = baseline trivial; versao 2 = DINOv2)
Copia do notebook: `notebooks/submissao_kaggle.ipynb` <<COPIAR_O_IPYNB_AQUI>>

| Submissao | Public | Private | Comprovante |
|---|---|---|---|
| Baseline trivial (frequencia de cada gravidade por condicao e nivel no treino completo, sem imagem) | 1,2124 | 1,2577 | `submissao_baseline_trivial.png` |
| DINOv2 ajustado (sched/main, semente 1) + localizador simples (posicao mediana de cada nivel no treino) | 0,9708 | 1,1135 | `submissao_dinov2_localizador.png` |

Os prints (pagina "My Submissions" do Kaggle, com Public e Private visiveis) ficam nesta pasta com esses nomes.
No teste interno (395 exames), o mesmo modelo tem log loss 0,447 com a coordenada do anotador e 1,147 com o localizador mediano;
o baseline trivial tem 0,956. A localizacao e o gargalo.
