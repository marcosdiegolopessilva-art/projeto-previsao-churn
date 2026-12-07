"""Funções reutilizáveis para criar atributos a partir dos dados do cliente."""

import pandas as pd


def criar_atributos(dados: pd.DataFrame) -> pd.DataFrame:
    """Recebe os campos originais e devolve também quatro atributos derivados."""
    colunas_necessarias = {
        "tempo_de_contrato_meses",
        "valor_mensal",
        "qtd_chamados_suporte",
        "atraso_pagamentos",
    }
    ausentes = colunas_necessarias - set(dados.columns)
    if ausentes:
        raise ValueError(f"Faltam colunas para engenharia de atributos: {sorted(ausentes)}")

    df = dados.copy()
    df["faixa_tempo_contrato"] = pd.cut(
        df["tempo_de_contrato_meses"],
        bins=[0, 12, 24, 48, 72],
        labels=["1-12 meses", "13-24 meses", "25-48 meses", "49-72 meses"],
        include_lowest=True,
    )
    df["gasto_estimado_ate_agora"] = (
        df["valor_mensal"] * df["tempo_de_contrato_meses"]
    ).round(2)
    df["chamados_por_mes"] = (
        df["qtd_chamados_suporte"] / df["tempo_de_contrato_meses"]
    ).round(3)
    df["flag_inadimplencia"] = (df["atraso_pagamentos"] > 0).astype(int)
    return df
