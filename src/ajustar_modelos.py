"""Ajusta os modelos candidatos e compara limiares no conjunto de validação."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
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

# Separa primeiro o teste final; depois reserva validação dentro do conjunto de treino.
X_treino_completo, X_teste_final, y_treino_completo, y_teste_final = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
X_ajuste, X_validacao, y_ajuste, y_validacao = train_test_split(
    X_treino_completo, y_treino_completo,
    test_size=0.20, random_state=RANDOM_STATE, stratify=y_treino_completo,
)

colunas_numericas = X_com_atributos.select_dtypes(include="number").columns.tolist()
colunas_categoricas = X_com_atributos.select_dtypes(exclude="number").columns.tolist()


def criar_pipeline(classificador):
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


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
buscas = {
    "Regressão Logística": GridSearchCV(
        criar_pipeline(LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE)),
        param_grid={
            "classificador__C": [0.1, 1, 10],
            "classificador__class_weight": [None, "balanced"],
        },
        scoring="roc_auc", cv=cv, n_jobs=1, refit=True,
    ),
    "Árvore de Decisão": GridSearchCV(
        criar_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
        param_grid={
            "classificador__criterion": ["gini", "entropy"],
            "classificador__max_depth": [3, 5, None],
            "classificador__min_samples_leaf": [5, 20],
            "classificador__class_weight": [None, "balanced"],
        },
        scoring="roc_auc", cv=cv, n_jobs=1, refit=True,
    ),
}

limiares = [0.20, 0.30, 0.40, 0.50]
linhas_resultado = []
linhas_busca = []

for nome, busca in buscas.items():
    busca.fit(X_ajuste, y_ajuste)
    probabilidades = busca.best_estimator_.predict_proba(X_validacao)[:, 1]
    linhas_busca.append({
        "modelo": nome,
        "roc_auc_cv": busca.best_score_,
        "melhores_parametros": str(busca.best_params_),
    })

    for limiar in limiares:
        previsoes = (probabilidades >= limiar).astype(int)
        positivos_previstos = int(previsoes.sum())
        falsos_positivos = int(((previsoes == 1) & (y_validacao.to_numpy() == 0)).sum())
        falsos_negativos = int(((previsoes == 0) & (y_validacao.to_numpy() == 1)).sum())
        linhas_resultado.append({
            "modelo": nome,
            "limiar": limiar,
            "precision": precision_score(y_validacao, previsoes, zero_division=0),
            "recall": recall_score(y_validacao, previsoes, zero_division=0),
            "f1": f1_score(y_validacao, previsoes, zero_division=0),
            "clientes_sinalizados": positivos_previstos,
            "falsos_positivos": falsos_positivos,
            "falsos_negativos": falsos_negativos,
        })

pasta_relatorios = raiz / "reports"
pasta_relatorios.mkdir(parents=True, exist_ok=True)
tabela_busca = pd.DataFrame(linhas_busca)
tabela_limiares = pd.DataFrame(linhas_resultado)
tabela_busca.to_csv(pasta_relatorios / "ajuste_modelos.csv", index=False, encoding="utf-8")
tabela_limiares.to_csv(pasta_relatorios / "limiares_validacao.csv", index=False, encoding="utf-8")

print(f"Registros para ajuste: {len(X_ajuste)}; validação: {len(X_validacao)}; teste final reservado: {len(X_teste_final)}")
print("\nMelhores configurações por ROC-AUC de validação cruzada:")
for linha in linhas_busca:
    print(f"{linha['modelo']}: ROC-AUC={linha['roc_auc_cv']:.3f}; parâmetros={linha['melhores_parametros']}")
print("\nResultados por limiar no conjunto de validação:")
print(tabela_limiares.to_string(index=False, formatters={
    "limiar": "{:.2f}".format,
    "precision": "{:.3f}".format,
    "recall": "{:.3f}".format,
    "f1": "{:.3f}".format,
}))
print("\nTabelas salvas em reports/ajuste_modelos.csv e reports/limiares_validacao.csv")
