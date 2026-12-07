"""Entrada e navegação do Customer Analytics de churn."""

import streamlit as st


st.set_page_config(page_icon=":material/insights:", layout="wide")

with st.sidebar:
    st.title("NEXO", icon=":material/insights:")
    st.caption("CUSTOMER ANALYTICS · CHURN")
    st.info("Ambiente demonstrativo com dados totalmente fictícios.", icon=":material/info:")

pagina = st.navigation(
    {
        "Inteligência de clientes": [
            st.Page(
                "app_pages/dashboard.py",
                title="Visão geral",
                icon=":material/dashboard:",
                help="Indicadores da carteira simulada, distribuição de risco e sinais históricos associados ao churn.",
                default=True,
            ),
            st.Page(
                "app_pages/clientes.py",
                title="Carteira de clientes",
                icon=":material/groups:",
                help="Filtre clientes por faixa de risco e explore a lista de casos para priorizar o acompanhamento.",
            ),
            st.Page(
                "app_pages/simulador.py",
                title="Simulador individual",
                icon=":material/person_search:",
                help="Informe os dados de um cliente fictício e consulte a probabilidade estimada pelo modelo.",
            ),
        ]
    },
    position="sidebar",
)
pagina.run()
