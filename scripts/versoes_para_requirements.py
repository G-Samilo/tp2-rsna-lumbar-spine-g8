"""Gera o requirements.txt a partir do versoes_bibliotecas.csv gravado pelo g8_runs.ipynb (sessao de GPU do Kaggle).
Uso: python scripts/versoes_para_requirements.py caminho/versoes_bibliotecas.csv > requirements.txt
"""
import csv, sys
for row in csv.DictReader(open(sys.argv[1])):
    if row["pacote"] != "python":
        print(f'{row["pacote"]}=={row["versao"]}')
