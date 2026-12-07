"""Smoke test do modelo com perfis fictícios de baixo, médio e alto risco."""

from pathlib import Path
import sys

import joblib
import pandas as pd


RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import features  # noqa: F401  # necessário ao carregar o pipeline serializado

pacote = joblib.load(RAIZ / "models" / "modelo_churn.joblib")
modelo = pacote["modelo"]
clientes = pd.DataFrame([
    {
        "perfil": "Baixo risco",
        "idade": 52,
        "tempo_de_contrato_meses": 60,
        "plano": "Premium",
        "valor_mensal": 110.00,
        "forma_pagamento": "cartão",
        "qtd_chamados_suporte": 0,
        "atraso_pagamentos": 0,
        "uso_mensal_horas": 50.0,
        "cidade": "Curitiba",
    },
    {
        "perfil": "Risco médio",
        "idade": 38,
        "tempo_de_contrato_meses": 12,
        "plano": "Família",
        "valor_mensal": 85.00,
        "forma_pagamento": "pix",
        "qtd_chamados_suporte": 2,
        "atraso_pagamentos": 1,
        "uso_mensal_horas": 35.0,
        "cidade": "Recife",
    },
    {
        "perfil": "Alto risco",
        "idade": 25,
        "tempo_de_contrato_meses": 3,
        "plano": "Básico",
        "valor_mensal": 45.00,
        "forma_pagamento": "boleto",
        "qtd_chamados_suporte": 5,
        "atraso_pagamentos": 3,
        "uso_mensal_horas": 10.0,
        "cidade": "São Paulo",
    },
])
probabilidades = modelo.predict_proba(clientes.drop(columns="perfil"))[:, 1]
for perfil, probabilidade in zip(clientes["perfil"], probabilidades):
    print(f"{perfil}: {probabilidade:.1%}")

assert probabilidades[0] < 0.30, "O perfil baixo deveria ficar abaixo de 30%."
assert 0.30 <= probabilidades[1] <= 0.60, "O perfil médio deveria ficar entre 30% e 60%."
assert probabilidades[2] > 0.60, "O perfil alto deveria ficar acima de 60%."
