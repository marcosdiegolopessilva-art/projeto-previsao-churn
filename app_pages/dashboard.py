"""Painel executivo com indicadores e tendências da carteira simulada."""

import pandas as pd
import streamlit as st

from src.dashboard_data import carregar_carteira_pontuada, resumir_fatores_historicos


st.title("Visão geral", icon=":material/dashboard:")
st.caption("Leitura executiva do risco estimado na carteira fictícia de clientes.")
st.warning(
    "Demonstração com dados sintéticos. As previsões e relações abaixo não representam clientes reais nem comprovam causalidade.",
    icon=":material/science:",
)

carteira = carregar_carteira_pontuada()
total = len(carteira)
em_risco = int(carteira["previsto_churn"].sum())
baixo_risco = int(carteira["faixa_risco"].eq("Baixo").sum())
percentual_previsto = em_risco / total if total else 0.0
probabilidade_media = carteira["probabilidade_churn"].mean() if total else 0.0

with st.container(horizontal=True):
    st.metric("Clientes analisados", f"{total:,}".replace(",", "."), border=True)
    st.metric("Com risco de churn", f"{em_risco:,}".replace(",", "."), border=True)
    st.metric("Churn previsto", f"{percentual_previsto:.1%}", border=True)
    st.metric("Baixo risco", f"{baixo_risco:,}".replace(",", "."), border=True)
    st.metric("Probabilidade média", f"{probabilidade_media:.1%}", border=True)

st.caption("Clientes em risco = probabilidade estimada ≥ 30%, limiar salvo com o modelo.")

faixas = (
    carteira["faixa_risco"]
    .value_counts()
    .reindex(["Baixo", "Médio", "Alto"], fill_value=0)
    .rename_axis("faixa")
    .rename("clientes")
    .reset_index()
)
previstos = pd.DataFrame(
    {
        "resultado": ["Previstos estáveis", "Sinalizados para retenção"],
        "clientes": [total - em_risco, em_risco],
    }
)

coluna_risco, coluna_comparacao = st.columns(2)
with coluna_risco:
    with st.container(border=True):
        st.subheader("Distribuição por faixa de risco")
        st.echarts_chart(
            {
                "dataset": {"source": faixas},
                "tooltip": {"trigger": "item", "formatter": "{b}: {c} clientes ({d}%)"},
                "legend": {"bottom": 0, "textStyle": {"color": "#E9E5F5"}},
                "series": [{
                    "type": "pie",
                    "radius": ["48%", "72%"],
                    "center": ["50%", "44%"],
                    "label": {"show": True, "formatter": "{b}  {d}%"},
                    "encode": {"itemName": "faixa", "value": "clientes"},
                }],
            },
            height=340,
            alt="A carteira simulada está dividida em clientes de baixo, médio e alto risco de cancelamento.",
        )

with coluna_comparacao:
    with st.container(border=True):
        st.subheader("Previsão na carteira")
        st.echarts_chart(
            {
                "dataset": {"source": previstos},
                "tooltip": {"trigger": "item", "formatter": "{b}: {c} clientes ({d}%)"},
                "color": ["#22C55E", "#EF4444"],
                "legend": {"bottom": 0, "textStyle": {"color": "#E9E5F5"}},
                "series": [{
                    "type": "pie",
                    "radius": ["48%", "72%"],
                    "center": ["50%", "44%"],
                    "label": {"show": True, "formatter": "{b}  {d}%"},
                    "encode": {"itemName": "resultado", "value": "clientes"},
                }],
            },
            height=340,
            alt="Comparação entre clientes previstos como estáveis e clientes sinalizados para retenção.",
        )

st.subheader("Distribuição das probabilidades")
limites = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]
contagens = pd.cut(
    carteira["probabilidade_churn"], bins=limites, include_lowest=True, right=True
).value_counts().sort_index()
histograma = pd.DataFrame(
    {"faixa": [f"{intervalo.left:.0%}–{intervalo.right:.0%}" for intervalo in contagens.index],
     "clientes": contagens.to_numpy()}
)
st.echarts_chart(
    {
        "dataset": {"source": histograma},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 48, "right": 20, "top": 22, "bottom": 44},
        "xAxis": {"type": "category", "name": "Probabilidade estimada", "axisLabel": {"color": "#C9C2D9"}},
        "yAxis": {"type": "value", "name": "Clientes", "axisLabel": {"color": "#C9C2D9"}},
        "series": [{"type": "bar", "encode": {"x": "faixa", "y": "clientes"}, "barMaxWidth": 34}],
    },
    height=330,
    alt="Quantidade de clientes em cada intervalo de probabilidade estimada de churn.",
)

st.subheader("Sinais históricos relacionados ao churn")
st.caption("Taxas calculadas a partir do rótulo histórico da base simulada; são descritivas, não causais.")
fatores = resumir_fatores_historicos(carteira)
st.echarts_chart(
    {
        "dataset": {"source": fatores},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"left": 120, "right": 30, "top": 20, "bottom": 30},
        "xAxis": {"type": "value", "max": 0.5, "axisLabel": {"formatter": "percent", "color": "#C9C2D9"}},
        "yAxis": {"type": "category", "axisLabel": {"color": "#C9C2D9"}},
        "series": [{
            "type": "bar",
            "encode": {"x": "taxa_churn_observada", "y": "indicador"},
            "label": {"show": True, "position": "right", "formatter": "percent"},
            "barMaxWidth": 22,
        }],
    },
    height=390,
    alt="Taxa histórica de churn por duração de contrato, quantidade de chamados e presença de atraso; chamado frequente e atraso aparecem entre os grupos de maior taxa.",
)

st.subheader("Ações de retenção sugeridas")
with st.grid(3, min_column_width=230, gap="medium"):
    with st.container(border=True, height="stretch"):
        st.markdown("#### Alto risco · acima de 60%")
        st.write("Priorize contato humano, investigue problemas recentes e registre o motivo e o resultado da abordagem.")
    with st.container(border=True, height="stretch"):
        st.markdown("#### Risco médio · 30% a 60%")
        st.write("Faça acompanhamento preventivo, com atenção a chamados repetidos e dificuldades de pagamento.")
    with st.container(border=True, height="stretch"):
        st.markdown("#### Baixo risco · abaixo de 30%")
        st.write("Mantenha onboarding e comunicação de valor; evite contatos excessivos sem sinal de necessidade.")

st.subheader("Desempenho do modelo no teste")
with st.container(horizontal=True):
    st.metric("Recall", "34,8%", border=True)
    st.metric("Precisão", "40,6%", border=True)
    st.metric("ROC-AUC", "0,685", border=True)
st.warning(
    "O recall indica que muitos cancelamentos do teste não foram sinalizados. Use o risco para priorizar análise, sem deixar de atender clientes fora da lista.",
    icon=":material/priority_high:",
)
