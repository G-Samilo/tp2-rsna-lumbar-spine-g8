# data/

Coloque aqui o `split_g8.csv` (colunas `study_id`, `split`, `cv_fold`), a particao por exame congelada pelo grupo
(1.382 treino / 198 validacao / 395 teste).

SHA-256 esperado: `ca236a5ad509b7cc3b8143e623c852c7a52b499f9c6fc5dec91284e1e04711c7`

Conferir: `sha256sum data/split_g8.csv` (Linux/Mac) ou `certutil -hashfile data\split_g8.csv SHA256` (Windows).
Os DICOMs e o `crops.npy` NAO ficam no repositorio (ver README principal).
