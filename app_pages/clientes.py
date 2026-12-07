"""Tabela filtrável para apoiar a priorização de contatos de retenção."""

import pandas as pd
import streamlit as st

from src.dashboard_data import carregar_carteira_pontuada


st.title("Carteira de clientes", icon=":material/groups:")
st.caption("Explore os casos sinalizados e filtre a carteira para organizar o acompanhamento.")
st.info("Identificadores e dados desta carteira são fictícios. Não use dados reais nesta demonstração.", icon=":material/info:")

carteira = carregar_carteira_pontuada()
col1, col2, col3 = st.columns(3)
with col1:
    faixas = st.multiselect(
        "Faixa de risco", ["Baixo", "Médio", "Alto"], default=["Médio", "Alto"], key="filtro_faixa"
    )
with col2:
    planos = sorted(carteira["plano"].dropna().unique().tolist())
    planos_selecionados = st.multiselect("Plano", planos, default=planos, key="filtro_plano")
with col3:
    cidades = sorted(carteira["cidade"].dropna().unique().tolist())
    cidades_selecionadas = st.multiselect("Cidade", cidades, default=cidades, key="filtro_cidade")

filtrada = carteira[
    carteira["faixa_risco"].isin(faixas)
    & carteira["plano"].isin(planos_selecionados)
    & carteira["cidade"].isin(cidades_selecionadas)
].copy()

st.metric("Clientes conforme os filtros", f"{len(filtrada):,}".replace(",", "."))
colunas_tela = filtrada.rename(
    columns={
        "id_cliente": "ID fictício",
        "idade": "Idade",
        "tempo_de_contrato_meses": "Contrato (meses)",
        "plano": "Plano",
        "cidade": "Cidade",
        "qtd_chamados_suporte": "Chamados",
        "atraso_pagamentos": "Atrasos",
        "probabilidade_churn": "Probabilidade de churn",
        "faixa_risco": "Faixa de risco",
    }
)[[
    "ID fictício", "Faixa de risco", "Probabilidade de churn", "Plano", "Cidade",
    "Idade", "Contrato (meses)", "Chamados", "Atrasos",
]].sort_values("Probabilidade de churn", ascending=False)

st.dataframe(
    colunas_tela,
    hide_index=True,
    height=520,
    column_config={
        "Probabilidade de churn": st.column_config.ProgressColumn(
            "Probabilidade de churn", format="percent", min_value=0, max_value=1
        ),
        "ID fictício": st.column_config.NumberColumn("ID fictício", format="%d"),
    },
    alt="Clientes fictícios filtrados por risco, com probabilidade estimada e características principais.",
)
st.caption("A probabilidade organiza a fila de análise; não é certeza de cancelamento nem decisão automática.")
