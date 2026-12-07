# Etapa 8 — Ajuste e limiar de decisão

O ajuste usou 3.200 registros de treino com GridSearchCV e validação cruzada estratificada de 5 dobras. Outros 800 registros de validação foram usados para comparar limiares. O teste final de 1.000 clientes permaneceu intocado.

## Configurações selecionadas

- **Regressão Logística:** ROC-AUC médio de validação cruzada 0,715; `C=10`, `class_weight=None`.
- **Árvore de Decisão:** ROC-AUC médio 0,677; `class_weight="balanced"`, `criterion="entropy"`, `max_depth=3`, `min_samples_leaf=20`.

O peso balanceado foi testado nos dois modelos. A busca escolheu `None` para a Regressão Logística e `balanced` para a Árvore.

## Efeito do limiar na validação

Na Regressão Logística, limiar 0,30 teve F1 de 0,413, recall de 0,380 e precisão de 0,452: sinalizou 126 clientes, com 69 falsos positivos e 93 falsos negativos. No limiar 0,20, o recall subiu para 0,580, mas foram sinalizados 273 clientes e houve 186 falsos positivos.

Na Árvore balanceada, limiar 0,20 alcançou recall de 0,973, mas sinalizou 789 dos 800 clientes e gerou 643 falsos positivos. Isso pode exceder a capacidade de contato da equipe.

Como hipótese inicial, a Regressão Logística com limiar 0,30 oferece um equilíbrio razoável entre F1 e volume de contatos; limiar 0,20 é uma alternativa quando encontrar mais casos de churn vale o custo adicional de contatos. A escolha final depende da capacidade do time e do custo relativo de falsos positivos e falsos negativos.

Os números de validação ajudam a comparar opções. A avaliação final será feita no conjunto de teste reservado na Etapa 9.
