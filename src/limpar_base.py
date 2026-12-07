"""Limpa a base bruta e salva uma cópia pronta para análise."""

from pathlib import Path

import pandas as pd


raiz = Path(__file__).resolve().parents[1]
origem = raiz / "data" / "raw" / "clientes_churn.csv"
destino = raiz / "data" / "processed" / "clientes_churn_limpo.csv"
df = pd.read_csv(origem)

# Duplicatas completas representam linhas repetidas, então mantemos uma cópia.
duplicatas_removidas = int(df.duplicated().sum())
df = df.drop_duplicates().copy()

# Uniformiza espaços e capitalização do plano e aplica nomes padronizados.
df["plano"] = df["plano"].str.strip().str.lower()
df["plano"] = df["plano"].replace({"básico": "Básico", "premium": "Premium", "família": "Família"})

# A idade e as categorias ausentes recebem valores representativos da base.
df["idade"] = df["idade"].fillna(df["idade"].median())
df["cidade"] = df["cidade"].fillna(df["cidade"].mode()[0])

# Preços ausentes são preenchidos pela mediana do plano; valores acima de R$ 300
# são considerados erro de cadastro neste cenário e também recebem essa mediana.
mediana_por_plano = df.groupby("plano")["valor_mensal"].transform("median")
preco_extremo = df["valor_mensal"] > 300
extremos_preco_tratados = int(preco_extremo.sum())
df.loc[preco_extremo, "valor_mensal"] = pd.NA
df["valor_mensal"] = df["valor_mensal"].fillna(mediana_por_plano)

# Limita uso muito alto ao limite superior de 1,5 vezes o intervalo interquartil.
q1 = df["uso_mensal_horas"].quantile(0.25)
q3 = df["uso_mensal_horas"].quantile(0.75)
limite_uso = q3 + 1.5 * (q3 - q1)
usos_limitados = int((df["uso_mensal_horas"] > limite_uso).sum())
df["uso_mensal_horas"] = df["uso_mensal_horas"].clip(upper=limite_uso)

# Idade pode ser fracionária após imputação; mantemos como numérica contínua.
df["valor_mensal"] = df["valor_mensal"].round(2)
destino.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(destino, index=False, encoding="utf-8")

print(f"Arquivo salvo: {destino}")
print(f"Dimensão após limpeza: {df.shape[0]} linhas x {df.shape[1]} colunas")
print(f"Duplicatas removidas: {duplicatas_removidas}")
print(f"Valores de preço extremo tratados: {extremos_preco_tratados}")
print(f"Usos mensais limitados pelo IQR: {usos_limitados} (limite: {limite_uso:.1f} h)")
print(f"Valores ausentes restantes: {int(df.isna().sum().sum())}")
print(f"Planos padronizados: {', '.join(sorted(df['plano'].unique()))}")
