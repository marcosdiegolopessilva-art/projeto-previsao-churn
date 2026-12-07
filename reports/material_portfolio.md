# Materiais para portfólio

## Post curto para LinkedIn

Concluí um projeto de Customer Analytics para estudar previsão de churn com dados totalmente fictícios. Comparei seis algoritmos, montei um Pipeline de pré-processamento e treinei uma Regressão Logística integrada a um painel Streamlit.

No teste sintético final, o modelo sinalizou 160 clientes; 65 deles eram churn (precisão de 40,6%). O exercício também mostrou por que recall e custo de contato precisam entrar na decisão: 122 dos 187 cancelamentos ficaram sem sinalização.

O resultado é educacional, não uma promessa de desempenho em empresas reais. O próximo passo seria validar o modelo e as ações com dados históricos e experimentos controlados.

#DataAnalytics #CienciaDeDados #MachineLearning #CustomerAnalytics #Churn

## Pontos para currículo

- Desenvolvi um pipeline reproduzível de análise de churn em 5.000 registros sintéticos, incluindo limpeza, engenharia de atributos, pré-processamento e avaliação.
- Comparei seis classificadores com validação cruzada estratificada e selecionei Regressão Logística, com ROC-AUC de 0,708 na comparação inicial e 0,685 no teste final sintético.
- Construí um dashboard Streamlit de três páginas para explorar 5.000 clientes fictícios, filtrar riscos e simular previsões; o limiar de 30% sinalizou 822 perfis da carteira demonstrativa.

## Perguntas de entrevista para praticar

### 1. Por que você escolheu Regressão Logística?

Na comparação inicial, ela teve a maior ROC-AUC média (0,708) entre os seis modelos. Depois ajustei o parâmetro C, avaliei limiares na validação e usei 30% para definir a fila de priorização. A escolha também considera clareza e volume de contatos, não apenas acurácia.

### 2. Como você interpreta o recall de 34,8%?

No teste sintético, o modelo sinalizou 65 dos 187 cancelamentos reais e deixou 122 sem sinalização. Isso significa que a lista não captura todos os casos. Em uma operação real, eu avaliaria outros limiares e custos junto à equipe, validaria com dados temporais e mediria se as ações de retenção realmente reduzem churn.

