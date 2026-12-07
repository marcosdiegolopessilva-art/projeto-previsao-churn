# NEXO — Customer Analytics e previsão de churn

> **Aplicativo online:** [Abrir o simulador de churn](https://projeto-previsao-churn-9b9hueops9bvm37kkrsl5g.streamlit.app/simulador)
>
> **Dados:** totalmente fictícios, gerados por código. Projeto de portfólio e estudo.

O NEXO reúne análise exploratória, modelagem preditiva e um painel interativo para estudar o risco de cancelamento de clientes. O objetivo é demonstrar um fluxo de Ciência de Dados de ponta a ponta e transformar estimativas em hipóteses de ação para uma equipe de retenção.

> **Importante:** os resultados foram obtidos em dados sintéticos. Eles não comprovam que o modelo terá o mesmo desempenho em uma empresa real, nem que os fatores observados causam cancelamento.

## O aplicativo

O app Streamlit tem três páginas:

- **Visão geral:** KPIs da carteira simulada, distribuição dos riscos e probabilidades, relações históricas entre grupos e churn.
- **Carteira de clientes:** tabela fictícia filtrável por risco, plano e cidade para explorar os clientes sinalizados.
- **Simulador individual:** formulário com dados de um perfil fictício, probabilidade estimada, faixa de risco e sugestão de acompanhamento.

A carteira demonstrativa contém 5.000 registros tratados. Com o limiar operacional de 30%, o painel sinaliza 822 clientes (16,4%); a probabilidade média estimada é 18,8%. Esses números descrevem apenas a base simulada.

## Problema de negócio

Empresas com receita recorrente podem perder receita quando clientes cancelam. Uma análise de churn pode ajudar a organizar a investigação: quais grupos têm mais cancelamentos observados e quais clientes deveriam ser avaliados primeiro pela equipe?

Neste projeto, a previsão serve para **priorização**. Ela não confirma que alguém vai cancelar e não deve, sozinha, determinar preço, atendimento ou elegibilidade para um serviço. Antes do uso em uma empresa, é necessário validar dados, desempenho, custo dos contatos e benefício real das ações de retenção.

## Base de dados fictícia

O gerador em **src/gerar_base.py** cria 5.000 clientes com semente reproduzível (**random_state=42**). A base bruta tem 5.020 linhas porque inclui 20 duplicatas intencionais. Também contém valores ausentes, grafias inconsistentes de categorias e valores extremos para praticar limpeza.

| Campo de entrada | Tipo | Valores ou intervalo de referência |
| --- | --- | --- |
| idade | Numérico | 18–75 anos |
| tempo_de_contrato_meses | Numérico | 1–72 meses |
| plano | Categórico | Básico, Família, Premium |
| valor_mensal | Numérico | R$ 30,46–R$ 145,05 na base tratada |
| forma_pagamento | Categórico | boleto, cartão, pix |
| qtd_chamados_suporte | Numérico | 0–7 chamados |
| atraso_pagamentos | Numérico | 0–4 atrasos |
| uso_mensal_horas | Numérico | 0–74,8 horas na base tratada |
| cidade | Categórico | Curitiba, Recife, Rio de Janeiro, Salvador, São Paulo |

O alvo é **churn** (1 = cancelou; 0 = não cancelou). **id_cliente** serve apenas para identificação e foi removido das variáveis usadas pelo classificador. O app não pede o alvo ao usuário.

A taxa gerada de churn é aproximadamente 18,7%. No gerador, a probabilidade aumenta com chamados e atrasos e diminui com tempo de contrato e uso. Portanto, os padrões encontrados são em parte consequência das regras artificiais da simulação. A auditoria também identificou combinações de plano e preço que podem ser inconsistentes.

## Como o algoritmo calcula a previsão

O modelo final é uma **Regressão Logística binária**, implementada com scikit-learn. Apesar do nome, ela é um classificador: estima a probabilidade de cada registro pertencer à classe **churn = 1**.

### 1. Engenharia de atributos

A função reutilizável **criar_atributos()**, em **src/features.py**, recebe os nove campos originais e cria quatro atributos:

| Atributo derivado | Cálculo | Representação |
| --- | --- | --- |
| faixa_tempo_contrato | Agrupa o contrato em 1–12, 13–24, 25–48 ou 49–72 meses | Faixa de antiguidade |
| gasto_estimado_ate_agora | valor_mensal × tempo_de_contrato_meses | Aproximação da receita acumulada |
| chamados_por_mes | qtd_chamados_suporte ÷ tempo_de_contrato_meses | Frequência média de chamados |
| flag_inadimplencia | 1 se houve um ou mais atrasos; caso contrário, 0 | Indicador de atraso |

A mesma função é usada no treinamento e dentro do Pipeline salvo. Assim, os atributos são calculados do mesmo modo no treino, no teste e nas entradas do app.

### 2. Pré-processamento dentro do Pipeline

**models/modelo_churn.joblib** guarda o pré-processamento junto com o classificador. Para cada cliente, o Pipeline:

1. cria os quatro atributos derivados;
2. preenche valores numéricos ausentes pela mediana calculada no treino;
3. padroniza as variáveis numéricas com **StandardScaler**;
4. preenche categorias ausentes pela categoria mais frequente;
5. converte categorias em colunas indicadoras com **One-Hot Encoding**.

O codificador usa **handle_unknown="ignore"**: uma categoria não vista no treino não interrompe a execução, embora o formulário limite as opções às categorias esperadas. As transformações são ajustadas no treino e dentro das dobras de validação, para evitar usar estatísticas do teste no aprendizado do pré-processamento.

### 3. Regressão Logística e probabilidade

Depois do pré-processamento, cada cliente é representado por valores transformados xᵢ. O classificador calcula uma soma ponderada:

~~~text
z = β₀ + β₁x₁ + β₂x₂ + ... + βₚxₚ
~~~

Os coeficientes βᵢ são aprendidos durante o treinamento. A soma é convertida em uma probabilidade entre 0 e 1 pela função sigmoide:

~~~text
P(churn = 1 | x) = 1 / (1 + exp(-z))
~~~

Uma saída de 0,70 significa que o modelo atribuiu 70% de probabilidade ao evento de churn para aquele perfil, conforme os padrões aprendidos na base sintética. Não é certeza nem garantia de cancelamento.

Um coeficiente positivo aumenta o logaritmo das chances estimadas de churn quando a variável transformada aumenta, mantendo as demais constantes; um coeficiente negativo diminui essas chances. Como variáveis numéricas foram padronizadas e categorias foram codificadas, a leitura precisa considerar as transformações e as categorias de referência. Coeficientes mostram associações aprendidas, não causas.

### 4. Limiar e faixas de risco

A probabilidade é contínua. Para gerar uma classificação operacional, o projeto usa o limiar de **30%**:

- abaixo de 30%: não sinalizado pelo limiar operacional;
- igual ou acima de 30%: sinalizado para possível ação de retenção.

O limiar foi comparado na validação considerando precisão, recall, F1 e volume de clientes sinalizados. O app também apresenta faixas: **baixo** abaixo de 30%, **médio** de 30% até 60% e **alto** acima de 60%. A faixa comunica o escore; a ação final deve considerar contexto e capacidade da equipe.

O valor **C=10** foi selecionado entre C=0,1, 1 e 10 por ROC-AUC em validação cruzada estratificada de cinco dobras. C controla a força da regularização: valores maiores aplicam menos regularização. O classificador final foi ajustado com **max_iter=1000** e **random_state=42**.

### Fluxo resumido

~~~mermaid
flowchart LR
    A[9 campos do cliente] --> B[4 atributos derivados]
    B --> C[Imputação e escala numérica]
    B --> D[Imputação e One-Hot Encoding]
    C --> E[Regressão Logística]
    D --> E
    E --> F[Probabilidade estimada de churn]
    F --> G[Limiar de 30% e faixa de risco]
    G --> H[Análise humana e possível ação]
~~~

## Comparação dos modelos

Na Etapa 7, os algoritmos foram comparados por validação cruzada estratificada de cinco dobras nos dados de treino. A tabela mostra as médias dessa comparação; não são as métricas finais do teste reservado.

| Modelo | Acurácia | Precisão | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regressão Logística | 0,818 | 0,572 | 0,107 | 0,179 | **0,708** |
| Gradient Boosting | 0,817 | 0,546 | 0,138 | 0,220 | 0,695 |
| Random Forest | 0,814 | 0,505 | 0,103 | 0,170 | 0,670 |
| KNN | 0,797 | 0,404 | 0,168 | 0,237 | 0,615 |
| Árvore de Decisão | 0,714 | 0,268 | **0,303** | **0,284** | 0,556 |
| Dummy — classe mais frequente | 0,813 | 0,000 | 0,000 | 0,000 | 0,500 |

A Regressão Logística foi escolhida por apresentar a melhor ROC-AUC média nessa comparação e depois foi ajustada e avaliada com um limiar operacional. A Árvore teve recall e F1 maiores na comparação inicial, mas sua configuração ajustada sinalizava quase toda a validação no limiar baixo, gerando muitos falsos positivos. A escolha depende do objetivo e do custo operacional; acurácia isolada não basta. O Dummy ilustra isso: alcançou 0,813 de acurácia sem identificar nenhum churn.

## Avaliação final

O teste final reuniu 1.000 clientes que ficaram separados durante o ajuste. Com o limiar de 30%, o resultado foi:

| Métrica | Resultado | Interpretação |
| --- | ---: | --- |
| Acurácia | 78,3% | Proporção total de classificações corretas |
| Precisão | 40,6% | Entre os clientes sinalizados, quantos cancelaram |
| Recall | 34,8% | Entre os cancelamentos reais, quantos foram sinalizados |
| F1 | 37,5% | Equilíbrio entre precisão e recall |
| ROC-AUC | 0,685 | Capacidade de ordenar churn acima de não churn em vários limiares |

| Resultado no teste | Previsto: não cancelou | Previsto: cancelou |
| --- | ---: | ---: |
| Real: não cancelou | 718 | 95 |
| Real: cancelou | 122 | 65 |

Foram sinalizados 160 clientes: 65 cancelaram e 95 não cancelaram. Dos 187 cancelamentos reais, 122 não foram sinalizados. O recall de 34,8% mostra que muitos casos positivos ficaram de fora. A lista não deve ser a única fonte de acompanhamento. Esses resultados descrevem um teste sintético e não comprovam o desempenho em uma operação real.

![Matriz de confusão no teste final](reports/matriz_confusao_teste.png)

![Curva ROC do teste final](reports/curva_roc_teste.png)

## Insights de negócio simulados

As taxas abaixo descrevem a base artificial. Servem para formular hipóteses a testar, não para afirmar causalidade:

- **Início do relacionamento:** churn de 29,2% entre contratos de 1–12 meses, contra 11,5% entre 49–72 meses. Hipótese: testar onboarding e acompanhamento preventivo nos primeiros meses.
- **Chamados de suporte:** churn de 33,8% para quem teve 3 ou mais chamados, contra 12,1% para quem não abriu chamados. Hipótese: acompanhar casos repetidos e verificar se o problema foi resolvido.
- **Atrasos:** churn de 26,3% entre clientes com algum atraso, contra 14,4% entre os sem atraso. Hipótese: oferecer ajuda adequada para dificuldades de pagamento.
- **Plano:** taxas próximas entre categorias, de 18,5% no Básico a 19,1% no Premium. O plano sozinho parece pouco informativo nesta simulação.

### Medidas a validar em uma empresa

1. Validar a definição de churn, os campos e o momento em que cada dado fica disponível; evitar usar informação posterior ao cancelamento.
2. Treinar e testar com histórico real, usando divisão temporal quando apropriado, e comparar com uma regra simples de referência.
3. Escolher o limiar a partir da capacidade semanal da equipe e do custo de falsos positivos e falsos negativos.
4. Testar ações de retenção em grupos comparáveis, medindo retenção incremental, margem preservada e custo por cliente.
5. Monitorar qualidade dos dados, desempenho e mudanças na carteira; reavaliar o modelo quando a operação mudar.

O processo esperado é: previsão → contato → resultado observado → avaliação da efetividade da ação.

## Como executar localmente

No Prompt de Comando do Windows, a partir da pasta do projeto:

~~~bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
~~~

O Streamlit mostrará o endereço local, normalmente http://localhost:8501. O app usa o Pipeline e os dados tratados que já estão no repositório. O requirements.txt fixa scikit-learn em 1.9.1, a versão usada para salvar o Pipeline; manter a mesma versão reduz o risco de incompatibilidade ao carregar o modelo .joblib.

Abrir o app não treina novamente o modelo. O artefato **models/modelo_churn.joblib** já contém as transformações e o classificador treinado.

## Tecnologias

- Python
- Streamlit
- pandas e NumPy
- scikit-learn: Pipeline, ColumnTransformer, imputação, padronização, One-Hot Encoding e Regressão Logística
- joblib para serialização do Pipeline

## Estrutura do projeto

~~~text
.
├── .streamlit/config.toml
├── app.py
├── app_pages/
│   ├── dashboard.py
│   ├── clientes.py
│   └── simulador.py
├── data/
│   ├── raw/clientes_churn.csv
│   └── processed/
│       ├── clientes_churn_limpo.csv
│       └── clientes_churn_atributos.csv
├── models/modelo_churn.joblib
├── reports/
│   ├── avaliacao_final.md
│   ├── comparacao_modelos.md
│   ├── insights_eda.md
│   └── gráficos e figuras da análise
├── src/
│   ├── features.py
│   ├── dashboard_data.py
│   ├── eda_inicial.py
│   ├── gerar_base.py
│   ├── limpar_base.py
│   ├── analise_negocio.py
│   ├── criar_atributos.py
│   ├── preparar_modelagem.py
│   ├── comparar_modelos.py
│   ├── ajustar_modelos.py
│   ├── avaliar_modelo_final.py
│   └── testar_clientes.py
├── requirements.txt
└── PROGRESSO.md
~~~

## Captura do aplicativo

Para incluir uma captura do painel, salve a imagem em **docs/imagens/painel-visao-geral.png** e adicione ao README:

~~~markdown
![Visão geral do NEXO Customer Analytics](docs/imagens/painel-visao-geral.png)
~~~

## Relatórios

- [Insights exploratórios e hipóteses de negócio](reports/insights_eda.md)
- [Comparação dos modelos](reports/comparacao_modelos.md)
- [Ajuste de hiperparâmetros e limiares](reports/ajuste_e_limiar.md)
- [Avaliação final no teste](reports/avaliacao_final.md)
- [Post para LinkedIn, pontos de currículo e perguntas de entrevista](reports/material_portfolio.md)

---

Projeto de portfólio com dados sintéticos. Não inserir dados identificáveis ou confidenciais de clientes nesta demonstração pública.

