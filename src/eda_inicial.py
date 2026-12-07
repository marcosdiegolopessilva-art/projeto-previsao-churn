"""Faz uma inspeção inicial da base bruta de churn."""

from pathlib import Path

import pandas as pd


raiz = Path(__file__).resolve().parents[1]
arquivo = raiz / "data" / "raw" / "clientes_churn.csv"
df = pd.read_csv(arquivo)

print(f"Dimensão: {df.shape[0]} linhas x {df.shape[1]} colunas")
print("\nTipos de dados:")
print(df.dtypes.to_string())
print("\nValores ausentes por coluna:")
print(df.isna().sum().to_string())
print(f"\nLinhas duplicadas completas: {df.duplicated().sum()}")
print("\nDistribuição de churn (contagem):")
print(df["churn"].value_counts().sort_index().to_string())
print("\nDistribuição de churn (proporção):")
print(df["churn"].value_counts(normalize=True).sort_index().map(lambda x: f"{x:.1%}").to_string())
print("\nResumo numérico:")
print(df.describe().round(2).to_string())
print("\nCategorias observadas em plano:")
print(sorted(df["plano"].dropna().unique().tolist()))
