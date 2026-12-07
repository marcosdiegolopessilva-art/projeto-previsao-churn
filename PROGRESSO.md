# Progresso do projeto

## Etapa atual: 10 - Deploy e portfolio (Passo 7 concluido; app publicado e README atualizado)

- Criada a estrutura de pastas e o arquivo de dependências.
- Criado um gerador reproduzível de dados fictícios (`random_state=42`), com churn influenciado por chamados, atrasos, tempo de contrato e uso.
- A base inclui nulos, 20 duplicatas, valores extremos e variações na escrita de categorias.
- Execução concluída: 5.020 linhas (5.000 clientes mais 20 duplicatas), 11 colunas e 18,7% de churn.
- O CSV foi gerado com o Python do sistema. As dependências do projeto foram instaladas no ambiente `.venv` durante a Etapa 4.
- Criado e executado `src/eda_inicial.py` para resumir dimensão, tipos, ausências, duplicatas, distribuição do alvo e estatísticas numéricas.
- Achados: 50 idades ausentes, 44 valores mensais ausentes, 35 cidades ausentes e 20 linhas duplicadas completas.
- `plano` tem variações de escrita (`Premium`, `premium ` e `PREMIUM`); `idade`, `valor_mensal` e `uso_mensal_horas` aparecem como números, enquanto plano, pagamento e cidade são textos.
- Há 18,7% de churn (937 clientes) e 81,3% sem churn (4.083), então as classes estão desbalanceadas.
- O máximo de `valor_mensal` é 999,99, muito acima da mediana (84,54), indicando outlier proposital. `uso_mensal_horas` chega a 108,1 horas; deve ser investigado com critério na limpeza.
- Plano para a Etapa 3: remover duplicatas, padronizar categorias textuais, imputar números pela mediana e categorias pela moda, revisar valores extremos e garantir tipos coerentes.

## Resultado da Etapa 3

- Criado e executado `src/limpar_base.py`; a versão tratada foi salva em `data/processed/clientes_churn_limpo.csv`, mantendo o CSV bruto intacto.
- Removidas 20 linhas duplicadas e padronizadas as categorias de plano para Básico, Família e Premium.
- Idades ausentes preenchidas pela mediana; cidades ausentes, pela moda; valores mensais ausentes, pela mediana do respectivo plano.
- Os 12 preços acima de R$ 300 (incluindo os valores inseridos como outliers) foram substituídos pela mediana do plano. Essa regra é uma suposição para esta empresa fictícia.
- Uso mensal acima do limite superior de 1,5 × IQR foi limitado a 74,8 horas; 13 registros foram ajustados para reduzir a influência de valores extremos sem excluir clientes.
- Resultado: 5.000 linhas, 11 colunas e nenhum valor ausente.

## Resultado da Etapa 4

- Criado e executado `src/analise_negocio.py` no ambiente `.venv`.
- Gráficos gerados em `reports/`: churn por plano, faixa de tempo de contrato, quantidade de chamados e matriz de correlação.
- Taxas observadas: churn de 29,2% no primeiro ano contra 11,5% entre 49 e 72 meses; 33,8% com 3 ou mais chamados contra 12,1% sem chamados; 26,3% com atrasos contra 14,4% sem atrasos.
- Por plano as taxas são próximas (18,5% a 19,1%); correlações com churn: chamados 0,19, atrasos 0,18 e tempo de contrato -0,16.
- Cinco achados em linguagem de negócio e os limites de interpretação estão em `reports/insights_eda.md`. Os resultados são descritivos da base simulada, não evidência de causalidade no mundo real.

## Resultado da Etapa 5

- Criado e executado `src/criar_atributos.py`; a saída está em `data/processed/clientes_churn_atributos.csv`.
- Criados quatro atributos: faixa de tempo de contrato, gasto estimado acumulado (mensalidade × meses), chamados por mês e indicador de pelo menos um atraso.
- A saída tem 5.000 linhas e 15 colunas, sem valores ausentes nos quatro atributos novos.
- One-Hot Encoding e escala numérica serão aplicados dentro do Pipeline/ColumnTransformer na Etapa 6, para que sejam ajustados só com os dados de treino e evitar vazamento de dados.

## Resultado da Etapa 6

- Criado e executado `src/preparar_modelagem.py`.
- Separado `churn` como alvo `y`; `id_cliente` foi removido de `X` por ser apenas identificador.
- Divisão estratificada: 4.000 linhas para treino e 1.000 para teste, com 18,7% de churn em ambos.
- Montado `Pipeline` com `ColumnTransformer`: imputação por mediana e padronização de numéricas; imputação pela moda e One-Hot Encoding de categóricas.
- O pipeline foi ajustado somente no treino, que resultou em 24 atributos transformados. O teste recebeu apenas transformação.
- Não houve treinamento de classificador nesta etapa.

## Resultado da Etapa 7

- Criado e executado `src/comparar_modelos.py` com validação cruzada estratificada de 5 dobras somente nos 4.000 registros de treino. O teste de 1.000 registros permaneceu reservado.
- Comparados DummyClassifier, Regressão Logística, KNN, Árvore de Decisão, Random Forest e Gradient Boosting; o pré-processamento foi ajustado dentro de cada dobra.
- Médias: Regressão Logística — accuracy 0,818, precision 0,572, recall 0,107, F1 0,179, ROC-AUC 0,708; Gradient Boosting — 0,817, 0,546, 0,138, 0,220, 0,695; Random Forest — 0,814, 0,505, 0,103, 0,170, 0,670; KNN — 0,797, 0,404, 0,168, 0,237, 0,615; Árvore — 0,714, 0,268, 0,303, 0,284, 0,556; Dummy — 0,813, 0,000, 0,000, 0,000, 0,500.
- Melhor ROC-AUC foi da Regressão Logística; maior recall e F1 foram da Árvore de Decisão. Accuracy isolada é enganosa: o Dummy alcança 0,813 prevendo sempre a classe majoritária, mas não encontra cancelamentos.
- Tabela salva em `reports/comparacao_modelos.md` e `reports/comparacao_modelos.csv`.
- Candidatos para avaliar com pesos de classe e ajuste na Etapa 8: Regressão Logística e Árvore de Decisão, pois representam bons compromissos diferentes entre discriminação e identificação de churn nesta comparação.

## Resultado da Etapa 8

- Criado e executado `src/ajustar_modelos.py`; ambos os candidatos incluíram `class_weight=None` e `class_weight="balanced"` na busca.
- Para manter avaliação independente, foram usados 3.200 registros para GridSearchCV (5 dobras), 800 para comparar limiares e 1.000 como teste final ainda intocado.
- Melhor Regressão Logística: ROC-AUC CV 0,715, C=10, sem peso balanceado. Melhor Árvore: ROC-AUC CV 0,677, `class_weight="balanced"`, entropia, profundidade 3 e mínimo de 20 amostras por folha.
- Na validação, Regressão Logística com limiar 0,30 teve precision 0,452, recall 0,380, F1 0,413, 69 falsos positivos e 93 falsos negativos entre 126 clientes sinalizados. Limiar 0,20 aumentou recall para 0,580, mas sinalizou 273 clientes e gerou 186 falsos positivos.
- Árvore balanceada com limiar 0,20 teve recall 0,973, mas sinalizou 789 de 800 clientes, com 643 falsos positivos; é provável que exceda a capacidade operacional.
- Recomendação provisória: considerar Regressão Logística com limiar 0,30 para equilíbrio; usar 0,20 apenas se a equipe priorizar encontrar mais casos e puder contatar mais clientes. A escolha depende do custo operacional, e deve ser validada no teste na Etapa 9.
- Resultados detalhados: `reports/ajuste_e_limiar.md`, `reports/ajuste_modelos.csv` e `reports/limiares_validacao.csv`.

## Resultado da Etapa 9

- Criado e executado `src/avaliar_modelo_final.py`. Regressão Logística com C=10 foi ajustada nos 4.000 registros de treino; limiar 0,30 escolhido na validação foi usado uma única vez no teste de 1.000 registros.
- No teste: accuracy 0,783; precision 0,406; recall 0,348; F1 0,375; ROC-AUC 0,685.
- Matriz: 718 verdadeiros negativos, 95 falsos positivos, 122 falsos negativos e 65 verdadeiros positivos. Foram sinalizados 160 clientes; 65 deles cancelaram na base (precision 40,6%) e 122 dos 187 cancelamentos não foram sinalizados (recall 34,8%).
- Coeficientes de maior magnitude: tempo de contrato (-0,721), plano Básico (-0,474), chamados (+0,463) e atrasos (+0,430). Coeficientes representam associações condicionais estimadas, não causas; plano/cidade/pagamento devem ser lidos em relação às categorias de referência.
- Salvos gráficos de matriz de confusão, ROC e coeficientes em `reports/`; relatório em `reports/avaliacao_final.md`.
- Pipeline e limiar salvos em `models/modelo_churn.joblib`.

## Etapa 10 — Passo 1: auditoria antes do deploy

- Inspecionado o código e o artefato serializado. O modelo recebe 9 campos originais; o Pipeline salvo inclui `FunctionTransformer` para engenharia de atributos, `ColumnTransformer` para imputação/escala/One-Hot Encoding e Regressão Logística.
- Movida a criação dos quatro atributos para a função reutilizável `src/features.py`. Os scripts das Etapas 6–9 agora usam a mesma função; o Pipeline final a chama internamente.
- O modelo foi retreinado e a avaliação final repetida; métricas e matriz do teste permaneceram iguais às registradas na Etapa 9.
- Exemplo end-to-end carregado do `.joblib` e executado com `predict_proba`: P(churn)=63,5% para cliente de exemplo.
- Entradas esperadas: idade (18–75); tempo de contrato (1–72 meses); plano (Básico/Família/Premium); valor mensal (R$ 30,46–145,05 na base); pagamento (boleto/cartão/pix); chamados (0–7); atrasos (0–4); uso (0–74,8 h); cidade (Curitiba/Recife/Rio de Janeiro/Salvador/São Paulo). Faixas observadas são referências da base fictícia, não regras de negócio validadas.
- Atributos criados internamente: `faixa_tempo_contrato` (1–12, 13–24, 25–48, 49–72 meses), `gasto_estimado_ate_agora` (mensalidade × meses), `chamados_por_mes` e `flag_inadimplencia` (0/1).
- Ponto de auditoria dos dados: o gerador escolhe aleatoriamente linhas para trocar a grafia do plano para Premium, mesmo quando o preço veio de outro plano. Isso cria combinações plano/preço inconsistentes na simulação; o app deve usar faixas globais observadas e informar que os dados são fictícios.
- Segurança: `.joblib` usa serialização pickle e pode executar código ao ser carregado; carregar apenas o artefato confiável deste projeto. Não inserir dados reais de clientes em um app público sem controles de acesso e autorização.
- Artefato tem cerca de 6 KB. Próximo passo: Etapa 10 — Passo 2, criar o app Streamlit.

## Etapa 10 — Passo 2: app Streamlit

- Criado `app.py` com formulário para os nove campos esperados pelo pipeline e categorias compatíveis com a base auditada.
- O app carrega o artefato confiável com `@st.cache_resource`; o pipeline calcula os atributos derivados e a probabilidade de churn.
- Resultado mostra probabilidade, faixa de risco (baixo abaixo de 30%, médio de 30% a 60%, alto acima de 60%) e recomendação correspondente.
- Barra lateral apresenta descrição do projeto, aviso sobre dados fictícios e métricas finais do teste: recall 34,8%, precisão 40,6% e ROC-AUC 0,685.
- Gráfico exibe cinco coeficientes de maior magnitude e explica que associação não representa causalidade. Criado também `src/__init__.py`.
- O app ainda não foi executado nem testado neste passo; isso fica para o Passo 3. Próximo: testar localmente e simular três clientes.

## Etapa 10 — Passo 3: teste local

- Aplicativo iniciado pelo Streamlit e disponível localmente em `http://localhost:8501`.
- Executado com `AppTest`: tela carregou sem exceções e o botão “Calcular risco” retornou a métrica de probabilidade sem erros.
- Criado `src/testar_clientes.py`, com verificações automáticas das três faixas: baixo risco 3,3%, risco médio 44,9% e alto risco 94,9%; as três verificações passaram.
- A estudante pediu um relatório final sobre insights de negócio e medidas para melhorar eficiência. Incluir essa entrega na etapa de portfólio/README final, separando resultados simulados de recomendações que exigem validação com dados reais.
- Após a interface modernizada, o próximo item da sequência foi fechar o `requirements.txt`; resultado registrado no Passo 4 abaixo.

## Modernização da interface Customer Analytics

- Reorganizado o app em três páginas navegáveis: visão geral, carteira filtrável e simulador individual; a funcionalidade de previsão por formulário foi mantida.
- Criado `src/dashboard_data.py` para carregar o mesmo pipeline salvo e pontuar os 5.000 registros tratados. Não foram alterados algoritmo, treinamento, parâmetros, métricas nem `models/modelo_churn.joblib`.
- Adicionado `.streamlit/config.toml` com identidade roxa escura, cartões e cores semânticas, usando o tema nativo do Streamlit (sem dependências novas ou CSS injetado).
- O painel exibe cinco KPIs, quatro gráficos, relações históricas da base sintética, orientações de retenção e métricas do teste. A tabela permite filtrar faixa de risco, plano e cidade.
- Resultado agregado atual: 5.000 clientes pontuados; 822 sinalizados pelo limiar salvo de 30%; 4.178 abaixo desse limiar; probabilidade média 18,8%. São estimativas da base fictícia.
- Verificado via Agent API: todas as páginas carregam sem exceções; gráficos e tabela renderizam; filtro de alto risco retorna 68 registros; formulário individual calcula 47,8% no perfil padrão. O script de três perfis continua passando (3,3%, 44,9%, 94,9%). `py_compile` passou.
- Contraste calculado para texto da interface: 16,96:1 no fundo principal, 13,32:1 nos cartões, 15,47:1 na barra lateral e 5,70:1 para texto branco no roxo principal. Sem navegador automatizado instalado, a aparência final ainda deve ser conferida visualmente no navegador do VS Code.
- Mantida a solicitação de escrever, na etapa de portfólio, um relatório final de insights de negócio e medidas para melhorar eficiência, distinguindo evidências da simulação de hipóteses a validar com dados reais.
- Próxima etapa planejada após a modernização: Passo 4 — dependências mínimas para deploy.

## Etapa 10 — Passo 4: dependências do app

- Reduzido `requirements.txt` às dependências usadas pelo app e pelo pipeline carregado: Streamlit 1.68.0, pandas, NumPy, scikit-learn 1.9.1 e joblib.
- Fixado scikit-learn em 1.9.1, versão do ambiente `.venv` utilizado pelas etapas de modelagem e avaliação; instalar outra versão pode causar incompatibilidade ao desserializar o pipeline `.joblib`.
- Matplotlib e seaborn foram removidos dos requisitos de deploy porque o app não os importa; são usados apenas nos scripts que geraram análises estáticas.
- `models/modelo_churn.joblib` está com 6.523 bytes (aprox. 6,4 KiB), abaixo do limite de 100 MB.
- Próximo passo: preparar o repositório Git/GitHub (Passo 5), preservando o modelo e os dados processados.

## Etapa 10 — Passo 5: repositório local

- Criado `.gitignore` para ambientes virtuais, caches, configurações locais e segredos; `models/` e `data/processed/` permanecem rastreáveis.
- Inicializado o repositório Git na branch `main` e criado o commit inicial do projeto.
- Conferido o stage: incluiu `models/modelo_churn.joblib` e os dois CSVs de `data/processed/`; `.venv/` ficou ignorado.
- Reposit?rio p?blico marcosdiegolopessilva-art/projeto-previsao-churn criado e commit enviado ? branch main; origin configurado e branch local acompanhando origin/main.


## Etapa 10 ? Passo 5: publica??o no GitHub conclu?da

- Reposit?rio p?blico criado em https://github.com/marcosdiegolopessilva-art/projeto-previsao-churn.
- Envio conclu?do: branch local main publicada e configurada para acompanhar origin/main.
- Pr?ximo: Passo 6 ? autorizar o Streamlit Community Cloud e implantar app.py.


## Etapa 10 ? Passo 6: acesso ao Streamlit Community Cloud

- A estudante entrou no painel do Streamlit Community Cloud com a conta GitHub marcosdiegolopessilva-art.
- Pr?ximo: criar um app novo conectado ao reposit?rio projeto-previsao-churn, branch main, arquivo app.py.


## Etapa 10 ? Passo 6: deploy conclu?do

- App publicado no Streamlit Community Cloud a partir do reposit?rio p?blico, branch main e arquivo app.py.
- App publicado e URL final registrada no README.

## Etapa 10 - Passo 7: README de portfolio

- Reescrito o README com descricao do app, base ficticia, arquitetura, etapas, comparacao de algoritmos, metricas finais, insights e recomendacoes de negocio.
- Documentado o Pipeline: quatro atributos derivados, imputacao, escala, One-Hot Encoding, Regressao Logistica, probabilidade sigmoide e limiar de 30%.
- Incluidas limitacoes dos resultados sinteticos, instrucoes para executar localmente, estrutura de pastas e figuras dos relatorios.
- Criado reports/material_portfolio.md com post para LinkedIn, tres pontos para curriculo e duas perguntas de entrevista com respostas.
- URL final adicionada ao topo do README: https://projeto-previsao-churn-9b9hueops9bvm37kkrsl5g.streamlit.app/simulador

## Auditoria final do projeto

- Revisados o app, as paginas, o carregamento do pipeline, scripts de modelagem, dados versionados, dependencias e documentacao.
- Corrigida a classificacao na fronteira de 30%: clientes exatamente no limiar agora aparecem como risco medio, em alinhamento com a previsao de churn e com a faixa definida no app.
- Pipeline carregado com scikit-learn 1.9.1; previsoes reproduzidas nos 5.000 registros e metricas do teste confirmadas: accuracy 0,783; precision 0,406; recall 0,348; F1 0,375; ROC-AUC 0,685.
- Compilacao Python concluida; base processada sem valores ausentes ou IDs duplicados; artefato do modelo com 6.523 bytes; busca por credenciais no repositorio sem ocorrencias.
- Os resultados continuam sendo demonstrativos: o modelo foi treinado em dados sinteticos e nao esta validado para clientes reais.
