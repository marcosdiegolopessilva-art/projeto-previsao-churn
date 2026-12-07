"""Treina o modelo escolhido, avalia no teste e salva artefatos finais."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from features import criar_atributos


RANDOM_STATE = 42
LIMIAR = 0.30
raiz = Path(__file__).resolve().parents[1]
dados = pd.read_csv(raiz / "data" / "processed" / "clientes_churn_limpo.csv")
X = dados.drop(columns=["churn", "id_cliente"])
y = dados["churn"]
X_com_atributos = criar_atributos(X)

# Recria exatamente a separação estratificada usada nas etapas anteriores.
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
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

# Hiperparâmetro escolhido na Etapa 8; refazemos o ajuste em todos os dados de treino.
modelo = Pipeline(steps=[
    ("engenharia_atributos", FunctionTransformer(criar_atributos, validate=False)),
    ("preprocessador", preprocessador),
    ("classificador", LogisticRegression(C=10, max_iter=1_000, random_state=RANDOM_STATE)),
])
modelo.fit(X_treino, y_treino)
probabilidades = modelo.predict_proba(X_teste)[:, 1]
previsoes = (probabilidades >= LIMIAR).astype(int)

matriz = confusion_matrix(y_teste, previsoes, labels=[0, 1])
tn, fp, fn, tp = matriz.ravel()
metricas = {
    "accuracy": accuracy_score(y_teste, previsoes),
    "precision": precision_score(y_teste, previsoes, zero_division=0),
    "recall": recall_score(y_teste, previsoes, zero_division=0),
    "f1": f1_score(y_teste, previsoes, zero_division=0),
    "roc_auc": roc_auc_score(y_teste, probabilidades),
}

pasta_relatorios = raiz / "reports"
pasta_modelos = raiz / "models"
pasta_relatorios.mkdir(parents=True, exist_ok=True)
pasta_modelos.mkdir(parents=True, exist_ok=True)

# Matriz de confusão no limiar operacional escolhido.
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(matriz, display_labels=["Não cancelou", "Cancelou"]).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False
)
ax.set_title(f"Matriz de confusão (limiar {LIMIAR:.2f})")
fig.tight_layout()
fig.savefig(pasta_relatorios / "matriz_confusao_teste.png", dpi=150)
plt.close(fig)

# Curva ROC mostra a capacidade de ordenar risco para vários limiares.
fpr, tpr, _ = roc_curve(y_teste, probabilidades)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, label=f"Regressão Logística (AUC = {metricas['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Referência aleatória")
ax.set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos", title="Curva ROC no teste")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(pasta_relatorios / "curva_roc_teste.png", dpi=150)
plt.close(fig)

# Coeficientes indicam associação estimada com aumento/diminuição do risco pelo modelo.
nomes_atributos = modelo.named_steps["preprocessador"].get_feature_names_out()
coeficientes = modelo.named_steps["classificador"].coef_[0]
importancias = pd.DataFrame({"atributo": nomes_atributos, "coeficiente": coeficientes})
importancias["importancia_absoluta"] = importancias["coeficiente"].abs()
importancias = importancias.sort_values("importancia_absoluta", ascending=False)
importancias.to_csv(pasta_relatorios / "importancia_variaveis.csv", index=False, encoding="utf-8")

top = importancias.head(15).sort_values("coeficiente")
cores = ["#E45756" if valor < 0 else "#54A24B" for valor in top["coeficiente"]]
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top["atributo"], top["coeficiente"], color=cores)
ax.axvline(0, color="black", linewidth=0.8)
ax.set(xlabel="Coeficiente da Regressão Logística", title="Atributos mais associados ao risco estimado")
fig.tight_layout()
fig.savefig(pasta_relatorios / "importancia_variaveis_teste.png", dpi=150)
plt.close(fig)

joblib.dump({
    "modelo": modelo,
    "limiar": LIMIAR,
    "colunas_entrada": X.columns.tolist(),
    "nome_modelo": "Regressão Logística",
}, pasta_modelos / "modelo_churn.joblib")

resumo = (
    "# Etapa 9 — Avaliação final\n\n"
    "Modelo: Regressão Logística com C=10, treinada nos 4.000 registros de treino; "
    f"limiar de decisão: {LIMIAR:.2f}.\n\n"
    "## Métricas no teste reservado (1.000 clientes)\n\n"
    f"- Accuracy: {metricas['accuracy']:.3f}\n"
    f"- Precision: {metricas['precision']:.3f}\n"
    f"- Recall: {metricas['recall']:.3f}\n"
    f"- F1: {metricas['f1']:.3f}\n"
    f"- ROC-AUC: {metricas['roc_auc']:.3f}\n\n"
    "## Matriz de confusão\n\n"
    f"- Verdadeiros negativos: {tn}; falsos positivos: {fp}.\n"
    f"- Falsos negativos: {fn}; verdadeiros positivos: {tp}.\n\n"
    "Com esse limiar, falsos positivos são clientes contatados que não cancelariam; "
    "falsos negativos são cancelamentos que o modelo não sinalizou. A equipe deve comparar "
    "o volume de contatos com sua capacidade de retenção. Coeficientes indicam associações "
    "aprendidas pelo modelo, não causas.\n\n"
    "Gráficos: `matriz_confusao_teste.png`, `curva_roc_teste.png` e "
    "`importancia_variaveis_teste.png`. Coeficientes em `importancia_variaveis.csv`.\n\n"
    "Modelo e limiar salvos em `models/modelo_churn.joblib`."
)
(pasta_relatorios / "avaliacao_final.md").write_text(resumo, encoding="utf-8")

print("Modelo final: Regressão Logística (C=10), limiar 0.30")
print(f"Tamanho do teste: {len(X_teste)} clientes; churn real: {y_teste.mean():.1%}")
for nome, valor in metricas.items():
    print(f"{nome}: {valor:.3f}")
print(f"\nMatriz [[VN, FP], [FN, VP]]: {matriz.tolist()}")
print(f"Clientes sinalizados para retenção: {int(previsoes.sum())} de {len(previsoes)}")
print("\nRelatório: reports/avaliacao_final.md")
print("Modelo salvo: models/modelo_churn.joblib")
