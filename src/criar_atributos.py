"""Cria atributos derivados para a próxima etapa de preparação do modelo."""

from pathlib import Path

import pandas as pd
from features import criar_atributos


raiz = Path(__file__).resolve().parents[1]
origem = raiz / "data" / "processed" / "clientes_churn_limpo.csv"
destino = raiz / "data" / "processed" / "clientes_churn_atributos.csv"
df = pd.read_csv(origem)
df = criar_atributos(df)

df.to_csv(destino, index=False, encoding="utf-8")
print(f"Arquivo salvo: {destino}")
print(f"Dimensão: {df.shape[0]} linhas x {df.shape[1]} colunas")
print("Novos atributos: faixa_tempo_contrato, gasto_estimado_ate_agora, chamados_por_mes, flag_inadimplencia")
print("Nulos nos novos atributos:")
print(df[["faixa_tempo_contrato", "gasto_estimado_ate_agora", "chamados_por_mes", "flag_inadimplencia"]].isna().sum().to_string())
print("\nExemplo de cinco registros:")
print(df[["tempo_de_contrato_meses", "faixa_tempo_contrato", "gasto_estimado_ate_agora", "chamados_por_mes", "flag_inadimplencia"]].head().to_string(index=False))
