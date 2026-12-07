"""Compara modelos de classificação usando validação cruzada no treino."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from features import criar_atributos


RANDOM_STATE = 42
raiz = Path(__file__).resolve().parents[1]
dados = pd.read_csv(raiz / "data" / "processed" / "clientes_churn_limpo.csv")
X = dados.drop(columns=["churn", "id_cliente"])
y = dados["churn"]
X_com_atributos = criar_atributos(X)

# O conjunto de teste fica guardado para a avaliação final, sem participar da comparação.
X_treino, _, y_treino, _ = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

colunas_numericas = X_com_atributos.select_dtypes(include="number").columns.tolist()
colunas_categoricas = X_com_atributos.select_dtypes(exclude="number").columns.tolist()

def criar_pipeline(classificador):
    """Cria novamente o pré-processamento para cada dobra da validação cruzada."""
    numericas = Pipeline(steps=[
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
    ])
    categoricas = Pipeline(steps=[
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("codificar", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessador = ColumnTransformer(transformers=[
        ("numericas", numericas, colunas_numericas),
        ("categoricas", categoricas, colunas_categoricas),
    ])
    return Pipeline(steps=[
        ("engenharia_atributos", FunctionTransformer(criar_atributos, validate=False)),
        ("preprocessador", preprocessador),
        ("classificador", classificador),
    ])


modelos = {
    "Dummy (classe mais frequente)": DummyClassifier(strategy="most_frequent"),
    "Regressão Logística": LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Árvore de Decisão": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
}

metricas = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
resultados = []

for nome, classificador in modelos.items():
    medidas = cross_validate(
        criar_pipeline(classificador), X_treino, y_treino,
        cv=cv, scoring=metricas, n_jobs=1, return_train_score=False,
    )
    linha = {"modelo": nome}
    for metrica in metricas:
        valores = medidas[f"test_{metrica}"]
        linha[metrica] = valores.mean()
        linha[f"{metrica}_desvio"] = valores.std()
    resultados.append(linha)

tabela = pd.DataFrame(resultados).sort_values("roc_auc", ascending=False)
colunas_tabela = ["modelo", "accuracy", "precision", "recall", "f1", "roc_auc"]
destino_csv = raiz / "reports" / "comparacao_modelos.csv"
destino_md = raiz / "reports" / "comparacao_modelos.md"
destino_csv.parent.mkdir(parents=True, exist_ok=True)
tabela.to_csv(destino_csv, index=False, encoding="utf-8")

visual = tabela[colunas_tabela].copy()
for coluna in colunas_tabela[1:]:
    visual[coluna] = visual[coluna].map(lambda valor: f"{valor:.3f}")
cabecalho = "| " + " | ".join(colunas_tabela) + " |"
separador = "| " + " | ".join(["---"] * len(colunas_tabela)) + " |"
linhas = ["| " + " | ".join(str(valor) for valor in linha) + " |" for linha in visual.itertuples(index=False, name=None)]
destino_md.write_text("\n".join([cabecalho, separador, *linhas]) + "\n", encoding="utf-8")
print("Médias de validação cruzada (5 dobras), ordenadas por ROC-AUC:")
print(visual.to_string(index=False))
print(f"\nTabela salva em: {destino_md}")
print("O conjunto de teste de 1.000 clientes permaneceu reservado.")
