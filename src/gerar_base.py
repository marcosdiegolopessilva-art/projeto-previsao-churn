"""Gera uma base fictícia de clientes para praticar previsão de churn."""

from pathlib import Path

import numpy as np
import pandas as pd


def gerar_base(quantidade: int = 5_000, random_state: int = 42) -> pd.DataFrame:
    """Cria clientes e inclui problemas intencionais para as próximas etapas."""
    rng = np.random.default_rng(random_state)

    idade = rng.integers(18, 76, quantidade)
    tempo = rng.integers(1, 73, quantidade)
    plano = rng.choice(["básico", "premium", "família"], quantidade, p=[0.45, 0.35, 0.20])
    valor_por_plano = {"básico": 49.90, "premium": 89.90, "família": 129.90}
    valor = np.array([valor_por_plano[p] for p in plano]) + rng.normal(0, 5, quantidade)
    pagamento = rng.choice(["cartão", "boleto", "pix"], quantidade, p=[0.5, 0.3, 0.2])
    chamados = rng.poisson(1.4, quantidade)
    atrasos = rng.poisson(0.45, quantidade)
    uso = np.maximum(0, rng.normal(38, 14, quantidade))
    cidade = rng.choice(["São Paulo", "Rio de Janeiro", "Curitiba", "Recife", "Salvador"], quantidade)

    # Chamados e atrasos elevam o risco; contratos longos e maior uso reduzem.
    logit = -1.15 + 0.42 * chamados + 0.58 * atrasos - 0.025 * tempo - 0.012 * uso
    probabilidade = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probabilidade)

    df = pd.DataFrame({
        "id_cliente": np.arange(1, quantidade + 1),
        "idade": idade,
        "tempo_de_contrato_meses": tempo,
        "plano": plano,
        "valor_mensal": np.round(valor, 2),
        "forma_pagamento": pagamento,
        "qtd_chamados_suporte": chamados,
        "atraso_pagamentos": atrasos,
        "uso_mensal_horas": np.round(uso, 1),
        "cidade": cidade,
        "churn": churn,
    })

    # Variações de escrita, valores ausentes e outliers para praticar limpeza.
    variacoes_plano = {"premium": ["Premium", "premium ", "PREMIUM"]}
    for indice in rng.choice(quantidade, size=90, replace=False):
        df.loc[indice, "plano"] = rng.choice(variacoes_plano["premium"])
    for coluna, tamanho in [("idade", 50), ("valor_mensal", 45), ("cidade", 35)]:
        indices = rng.choice(quantidade, tamanho, replace=False)
        df.loc[indices, coluna] = np.nan
    df.loc[rng.choice(quantidade, 12, replace=False), "valor_mensal"] = 999.99

    # Acrescenta 20 linhas duplicadas completas, que serão removidas depois.
    duplicadas = df.sample(20, random_state=random_state)
    return pd.concat([df, duplicadas], ignore_index=True)


if __name__ == "__main__":
    raiz = Path(__file__).resolve().parents[1]
    destino = raiz / "data" / "raw" / "clientes_churn.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    base = gerar_base()
    base.to_csv(destino, index=False, encoding="utf-8")
    print(f"Arquivo salvo: {destino}")
    print(f"Linhas e colunas: {base.shape[0]} x {base.shape[1]}")
    print(f"Proporção de churn: {base['churn'].mean():.1%}")
