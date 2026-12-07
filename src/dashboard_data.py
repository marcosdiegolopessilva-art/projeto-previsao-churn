"""Acesso compartilhado ao modelo e à carteira fictícia pontuada."""

from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st


RAIZ_PROJETO = Path(__file__).resolve().parents[1]
PASTA_SRC = RAIZ_PROJETO / "src"
if str(PASTA_SRC) not in sys.path:
    sys.path.insert(0, str(PASTA_SRC))
import features  # noqa: F401  # necessário para desserializar o pipeline salvo


COLUNAS_MODELO = [
    "idade",
    "tempo_de_contrato_meses",
    "plano",
    "valor_mensal",
    "forma_pagamento",
    "qtd_chamados_suporte",
    "atraso_pagamentos",
    "uso_mensal_horas",
    "cidade",
]


@st.cache_resource(max_entries=1)
def carregar_modelo():
    """Retorna o Pipeline e o limiar que já foram salvos no projeto."""
    pacote = joblib.load(RAIZ_PROJETO / "models" / "modelo_churn.joblib")
    return pacote["modelo"], float(pacote["limiar"])


@st.cache_data
def carregar_carteira_pontuada() -> pd.DataFrame:
    """Aplica o pipeline existente à base limpa e classifica os riscos exibidos."""
    base = pd.read_csv(RAIZ_PROJETO / "data" / "processed" / "clientes_churn_limpo.csv")
    modelo, limiar = carregar_modelo()
    probabilidades = modelo.predict_proba(base[COLUNAS_MODELO])[:, 1]
    carteira = base.copy()
    carteira["probabilidade_churn"] = probabilidades
    carteira["previsto_churn"] = probabilidades >= limiar
    # Mantém a fronteira de 30% consistente com previsto_churn: exatamente
    # no limiar, o cliente já está sinalizado e deve aparecer como risco médio.
    faixas = pd.Series("Alto", index=carteira.index, dtype="string")
    faixas.loc[probabilidades <= 0.60] = "Médio"
    faixas.loc[probabilidades < limiar] = "Baixo"
    carteira["faixa_risco"] = faixas
    return carteira


def resumir_fatores_historicos(carteira: pd.DataFrame) -> pd.DataFrame:
    """Resume taxas observadas na base fictícia por faixas de comportamento."""
    df = carteira.copy()
    df["faixa_contrato"] = pd.cut(
        df["tempo_de_contrato_meses"],
        bins=[0, 12, 24, 48, 72],
        labels=["1–12 meses", "13–24 meses", "25–48 meses", "49–72 meses"],
        include_lowest=True,
    )
    df["faixa_chamados"] = pd.cut(
        df["qtd_chamados_suporte"],
        bins=[-1, 0, 2, float("inf")],
        labels=["Sem chamados", "1–2 chamados", "3+ chamados"],
    )
    df["situacao_atraso"] = df["atraso_pagamentos"].gt(0).map(
        {True: "Com atraso", False: "Sem atraso"}
    )
    linhas = []
    for coluna, grupos in (
        ("faixa_contrato", ["1–12 meses", "13–24 meses", "25–48 meses", "49–72 meses"]),
        ("faixa_chamados", ["Sem chamados", "1–2 chamados", "3+ chamados"]),
        ("situacao_atraso", ["Sem atraso", "Com atraso"]),
    ):
        taxas = df.groupby(coluna, observed=False)["churn"].mean()
        linhas.extend(
            {"indicador": grupo, "taxa_churn_observada": float(taxas.get(grupo, 0))}
            for grupo in grupos
        )
    return pd.DataFrame(linhas)
