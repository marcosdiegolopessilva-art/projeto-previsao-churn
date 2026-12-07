"""Simulador individual que mantém a funcionalidade de previsão existente."""

import pandas as pd
import streamlit as st

from src.dashboard_data import carregar_modelo


st.title("Simulador individual", icon=":material/person_search:")
st.caption("Informe um perfil fictício. O pipeline faz o pré-processamento e calcula a estimativa.")
st.warning("Use apenas dados sintéticos nesta demonstração.", icon=":material/science:")

with st.form("formulario_cliente"):
    esquerda, direita = st.columns(2)
    with esquerda:
        idade = st.number_input("Idade", min_value=18, max_value=75, value=35, step=1)
        contrato = st.number_input("Tempo de contrato (meses)", min_value=1, max_value=72, value=8, step=1)
        plano = st.selectbox("Plano", ["Básico", "Família", "Premium"])
        valor_mensal = st.number_input(
            "Valor mensal (R$)", min_value=30.46, max_value=145.05,
            value=49.90, step=0.01, format="%.2f",
        )
        pagamento = st.selectbox("Forma de pagamento", ["boleto", "cartão", "pix"])
    with direita:
        chamados = st.number_input("Chamados ao suporte", min_value=0, max_value=7, value=2, step=1)
        atrasos = st.number_input("Atrasos de pagamento", min_value=0, max_value=4, value=1, step=1)
        uso = st.number_input(
            "Uso mensal (horas)", min_value=0.0, max_value=74.8,
            value=20.0, step=0.1, format="%.1f",
        )
        cidade = st.selectbox(
            "Cidade", ["Curitiba", "Recife", "Rio de Janeiro", "Salvador", "São Paulo"], index=4
        )
    calcular = st.form_submit_button("Calcular risco", type="primary", icon=":material/analytics:")

if calcular:
    cliente = pd.DataFrame([{
        "idade": idade,
        "tempo_de_contrato_meses": contrato,
        "plano": plano,
        "valor_mensal": valor_mensal,
        "forma_pagamento": pagamento,
        "qtd_chamados_suporte": chamados,
        "atraso_pagamentos": atrasos,
        "uso_mensal_horas": uso,
        "cidade": cidade,
    }])
    modelo, _limiar_salvo = carregar_modelo()
    probabilidade = float(modelo.predict_proba(cliente)[0, 1])
    percentual = 100 * probabilidade
    st.subheader("Estimativa para o perfil informado")
    st.metric("Probabilidade estimada de churn", f"{percentual:.1f}%", border=True)
    if percentual < 30:
        st.success("Risco baixo: mantenha o acompanhamento e reforce os benefícios do serviço.", icon=":material/check_circle:")
    elif percentual <= 60:
        st.warning("Risco médio: faça um contato preventivo e investigue possíveis dificuldades.", icon=":material/notification_important:")
    else:
        st.error("Risco alto: priorize uma conversa de retenção e investigue a causa da insatisfação.", icon=":material/error:")
    st.caption("Faixas didáticas baseadas na probabilidade; o resultado não deve decidir sozinho uma ação sobre o cliente.")

with st.expander("Como interpretar esta estimativa"):
    st.write(
        "O modelo foi treinado e avaliado com uma base sintética. Na avaliação final, "
        "a precisão foi 40,6%, o recall 34,8% e a ROC-AUC 0,685. "
        "Esses números descrevem aquele teste e podem mudar em uma operação real."
    )
