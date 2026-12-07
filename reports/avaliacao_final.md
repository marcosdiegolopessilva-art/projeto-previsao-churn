# Etapa 9 — Avaliação final

Modelo: Regressão Logística com C=10, treinada nos 4.000 registros de treino; limiar de decisão: 0.30.

## Métricas no teste reservado (1.000 clientes)

- Accuracy: 0.783
- Precision: 0.406
- Recall: 0.348
- F1: 0.375
- ROC-AUC: 0.685

## Matriz de confusão

- Verdadeiros negativos: 718; falsos positivos: 95.
- Falsos negativos: 122; verdadeiros positivos: 65.

Com esse limiar, falsos positivos são clientes contatados que não cancelariam; falsos negativos são cancelamentos que o modelo não sinalizou. A equipe deve comparar o volume de contatos com sua capacidade de retenção. Coeficientes indicam associações aprendidas pelo modelo, não causas.

Gráficos: `matriz_confusao_teste.png`, `curva_roc_teste.png` e `importancia_variaveis_teste.png`. Coeficientes em `importancia_variaveis.csv`.

Modelo e limiar salvos em `models/modelo_churn.joblib`.