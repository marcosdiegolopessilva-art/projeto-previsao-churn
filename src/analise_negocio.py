"""Gera gráficos simples e tabelas de churn para a análise de negócio."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


raiz = Path(__file__).resolve().parents[1]
dados = pd.read_csv(raiz / "data" / "processed" / "clientes_churn_limpo.csv")
pasta = raiz / "reports"
pasta.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

# Taxa de cancelamento é a média do indicador binário churn (0 ou 1).
por_plano = dados.groupby("plano", observed=True)["churn"].mean().sort_values(ascending=False)
print("Taxa de churn por plano:")
print((por_plano * 100).round(1).astype(str).add("%"))

plt.figure(figsize=(7, 4))
sns.barplot(data=dados, x="plano", y="churn", order=por_plano.index, errorbar=None, color="#4C78A8")
plt.ylabel("Taxa de churn")
plt.xlabel("Plano")
plt.title("Taxa de churn por plano")
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda valor, _: f"{valor:.0%}"))
plt.tight_layout()
plt.savefig(pasta / "churn_por_plano.png", dpi=150)
plt.close()

dados["faixa_contrato"] = pd.cut(
    dados["tempo_de_contrato_meses"], bins=[0, 12, 24, 48, 72],
    labels=["1–12", "13–24", "25–48", "49–72"], include_lowest=True,
)
por_tempo = dados.groupby("faixa_contrato", observed=False)["churn"].agg(["mean", "count"])
print("\nTaxa de churn por tempo de contrato:")
print(por_tempo.assign(taxa=por_tempo["mean"].map(lambda x: f"{x:.1%}"))[["count", "taxa"]].to_string())

plt.figure(figsize=(7, 4))
sns.barplot(data=dados, x="faixa_contrato", y="churn", errorbar=None, color="#F58518")
plt.ylabel("Taxa de churn")
plt.xlabel("Tempo de contrato (meses)")
plt.title("Taxa de churn por tempo de contrato")
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda valor, _: f"{valor:.0%}"))
plt.tight_layout()
plt.savefig(pasta / "churn_por_tempo_contrato.png", dpi=150)
plt.close()

dados["faixa_chamados"] = pd.cut(
    dados["qtd_chamados_suporte"], bins=[-1, 0, 1, 2, 10],
    labels=["0", "1", "2", "3 ou mais"],
)
por_chamados = dados.groupby("faixa_chamados", observed=False)["churn"].agg(["mean", "count"])
print("\nTaxa de churn por quantidade de chamados:")
print(por_chamados.assign(taxa=por_chamados["mean"].map(lambda x: f"{x:.1%}"))[["count", "taxa"]].to_string())

por_atrasos = dados.assign(
    faixa_atrasos=dados["atraso_pagamentos"].gt(0).map({False: "Sem atrasos", True: "Um ou mais atrasos"})
).groupby("faixa_atrasos")["churn"].agg(["mean", "count"])
print("\nTaxa de churn por histórico de atrasos:")
print(por_atrasos.assign(taxa=por_atrasos["mean"].map(lambda x: f"{x:.1%}"))[["count", "taxa"]].to_string())

plt.figure(figsize=(7, 4))
sns.barplot(data=dados, x="faixa_chamados", y="churn", errorbar=None, color="#54A24B")
plt.ylabel("Taxa de churn")
plt.xlabel("Chamados de suporte")
plt.title("Taxa de churn por quantidade de chamados")
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda valor, _: f"{valor:.0%}"))
plt.tight_layout()
plt.savefig(pasta / "churn_por_chamados.png", dpi=150)
plt.close()

numericas = dados.select_dtypes(include="number").drop(columns="id_cliente")
correlacao = numericas.corr(numeric_only=True)
print("\nCorrelação de churn com variáveis numéricas:")
print(correlacao["churn"].drop("churn").sort_values(ascending=False).round(2).to_string())

plt.figure(figsize=(8, 6))
sns.heatmap(correlacao, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlação entre variáveis numéricas")
plt.tight_layout()
plt.savefig(pasta / "matriz_correlacao.png", dpi=150)
plt.close()

print("\nGráficos salvos na pasta reports/.")
