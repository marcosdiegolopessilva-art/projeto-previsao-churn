"""Separa treino/teste e prepara transformações sem vazamento de dados."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from features import criar_atributos


RANDOM_STATE = 42
raiz = Path(__file__).resolve().parents[1]
arquivo = raiz / "data" / "processed" / "clientes_churn_limpo.csv"
dados = pd.read_csv(arquivo)

# O identificador serve para rastrear linhas, mas não deve ensinar padrões ao modelo.
X = dados.drop(columns=["churn", "id_cliente"])
y = dados["churn"]
X_com_atributos = criar_atributos(X)

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

colunas_numericas = X_com_atributos.select_dtypes(include="number").columns.tolist()
colunas_categoricas = X_com_atributos.select_dtypes(exclude="number").columns.tolist()

preparo_numerico = Pipeline(steps=[
    ("imputar", SimpleImputer(strategy="median")),
    ("escalar", StandardScaler()),
])

preparo_categorico = Pipeline(steps=[
    ("imputar", SimpleImputer(strategy="most_frequent")),
    ("codificar", OneHotEncoder(handle_unknown="ignore")),
])

preprocessador = ColumnTransformer(transformers=[
    ("numericas", preparo_numerico, colunas_numericas),
    ("categoricas", preparo_categorico, colunas_categoricas),
])
pipeline_preparacao = Pipeline(steps=[
    ("engenharia_atributos", FunctionTransformer(criar_atributos, validate=False)),
    ("preprocessador", preprocessador),
])

# Ajustamos as regras usando somente treino. O teste recebe apenas transform.
X_treino_pronto = pipeline_preparacao.fit_transform(X_treino)
X_teste_pronto = pipeline_preparacao.transform(X_teste)

print(f"Tamanho de treino: {len(X_treino)} linhas")
print(f"Tamanho de teste: {len(X_teste)} linhas")
print(f"Proporção de churn no treino: {y_treino.mean():.1%}")
print(f"Proporção de churn no teste: {y_teste.mean():.1%}")
print(f"Colunas numéricas: {len(colunas_numericas)}")
print(f"Colunas categóricas: {len(colunas_categoricas)}")
print(f"Atributos após One-Hot Encoding: {X_treino_pronto.shape[1]}")
print(f"Matriz transformada treino/teste: {X_treino_pronto.shape} / {X_teste_pronto.shape}")
print("ID do cliente excluído das variáveis de entrada: sim")
