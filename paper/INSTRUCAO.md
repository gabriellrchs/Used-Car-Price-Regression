# Dossiê Técnico do Projeto: Previsão de Preços de Revenda de Veículos Usados (Regressão)

## 1. Contexto e Requisitos da Entrega
- **Instituição:** Universidade Federal de Santa Catarina (UFSC) — Centro Tecnológico de Joinville
- **Disciplina / Professor:** Prof. Pablo Andretta Jaskowiak
- **Objetivo:** Aplicar, otimizar e comparar métodos de Aprendizado de Máquina Supervisionado (Regressão) para prever o preço de revenda de veículos usados (`Preco`, cotado em USD), justificando todas as decisões técnicas de pré-processamento, seleção de atributos, validação e avaliação crítica frente a um baseline.
- **Entregáveis Exigidos:**
  1. **Artigo Científico no padrão IEEE** (duas colunas, **máximo estrito de 2 páginas**).
  2. **Apresentação em vídeo de até 5 minutos** com slides próprios (proibida a projeção/leitura direta do artigo).
  3. **Código-fonte organizado e reprodutível** (repositório GitHub com pipeline modular).

---

## 2. Análise Exploratória (EDA) e Diagnóstico das Bases
As bases originais (`train_mod.csv` com 8.685 registros e `test.csv` com 17.370 registros, ambas com 26 colunas) continham problemas intencionais de qualidade de dados que foram diagnosticados e tratados:

### 2.1. Filtragem de Registros e Domínio Comercial
- **Valores Ausentes no Alvo (`Preco`):** 424 registros nulos no treino e 8.280 no teste foram removidos por impossibilitarem treinamento ou avaliação supervisionada.
- **Outliers Extremos e Anúncios Simbólicos:** A base bruta continha registros irreais como veículos a US$ 1,00 ou US$ 30,00 (anúncios de entrada/parcela) e erros de digitação de até US$ 886.993,00 no treino e US$ 26.307.500,00 no teste (ex: uma van *Opel Combo 1999* cadastrada a US$ 26,3 milhões).
- **Critério Aplicado:** Foram mantidos apenas veículos na faixa comercial realista entre **US$ 500,00 e US$ 250.000,00**, preservando **90,67%** dos registros válidos do treino (7.490 amostras) e **90,86%** do teste (8.259 amostras). Esse corte reduziu o desvio padrão do alvo no teste de US$ 276.623,49 para uma escala compatível com o treino, sem eliminar veículos legítimos de superluxo (*Porsche*, *Bentley*, *Mercedes-AMG*).

| Base de Dados | Total Original | `Preco` Nulo | `< US$ 500` | `> US$ 250.000` | Válidos Finais | Aproveitamento (sobre c/ preço) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Treino (`train_mod.csv`)** | 8.685 | 424 | 763 | 8 | **7.490** | 90,67% |
| **Teste (`test.csv`)** | 17.370 | 8.280 | 824 | 7 | **8.259** | 90,86% |

### 2.2. Seleção de Atributos (Remoção de Vazamento, Redundância e Ruído)
Foram removidos **8 atributos** originais com base em evidências estatísticas:
1. **`Faixa_Preco` (Data Leakage / Vazamento de Dados):** Discretização determinística derivada diretamente do alvo (`Econômico`, `Médio`, `Luxo`, `Muito Luxo`), apresentando exatamente os mesmos 424 valores nulos do `Preco`.
2. **`Classificacao_Veiculo` (Redundância Perfeita):** Tabela cruzada comprovou equivalência de 100% com a regra booleana `Ano >= 2018` (`Semi-novo` vs. `Usado`).
3. **`ID` e `Codigo_concessionaria`:** Identificadores numéricos arbitrários sem correlação com o preço ($|r| \le 0,05$).
4. **`Adesivos_personalizados`, `Radio_AM_FM`, `Data_ultima_lavagem` e `Historico_troca_oleo`:** Ruído sintético inserido na base modificada, apresentando distribuições aleatórias e correlação linear nula com o preço (ex: `Historico_troca_oleo` com $r = 0,0016$).

### 2.3. Limpeza Estrutural e Engenharia de Atributos
- **`Km`:** Remoção do sufixo `" km"`, conversão para ponto flutuante e imputação de ~10% de valores ausentes pela **mediana** (ajustada apenas no treino).
- **`Débitos`:** Substituição do caractere `"-"` por `0` e conversão numérica.
- **`Volume_motor`:** Extração da variável binária **`Is_Turbo`** (`1` se contiver `"Turbo"`, `0` caso contrário) e isolamento da cilindrada numérica (ex: `"2.0 Turbo"` $\rightarrow$ `Volume_motor = 2.0`, `Is_Turbo = 1`). A EDA comprovou que veículos turbo possuem mediana de preço significativamente superior em todas as categorias de câmbio.
- **`Combustivel` e `Couro`:** Padronização de rótulos inconsistentes (`GASOLINA`, `Gasol.` $\rightarrow$ `Gasolina`; `DIESEL`, `Dies.` $\rightarrow$ `Diesel`) e conversão binária de `Couro` (`Sim=1`, `Nao=0`).
- **`Idade_Veiculo`:** Criada a partir de `2020 - Ano` (onde 2020 é o ano mais recente da base).
- **Controle de Cardinalidade (`RareCategoryGrouper`):** Categorias de `Fabricante` e `Modelo` com frequência inferior a 15 ocorrências no treino foram agrupadas em `"Outros"` antes do *One-Hot Encoding*, evitando explosão dimensional (>1.000 colunas esparsas).

---

## 3. Pipeline Experimental, Validação e Modelos

### 3.1. Prevenção de Data Leakage e Estratégia de Validação
- Todas as transformações (`RareCategoryGrouper`, `SimpleImputer` pela mediana/moda, `StandardScaler` e `OneHotEncoder`) foram encapsuladas dentro de um `Pipeline` e `ColumnTransformer` do `scikit-learn`.
- **Otimização:** Busca em grade (`GridSearchCV`) utilizando **10-Fold Cross-Validation** (`KFold(n_splits=10, shuffle=True, random_state=42)`) exclusivamente sobre os 7.490 registros de treino, otimizando o RMSE negativo (`neg_root_mean_squared_error`).
- **Avaliação Final:** Os melhores hiperparâmetros de cada família foram retreinados em 100% do treino (`refit=True`) e avaliados uma única vez nos 8.259 registros válidos do conjunto de teste.

### 3.2. Algoritmos Comparados (Abordagens Linear e Não-Lineares)
Foram avaliados **4 algoritmos de famílias distintas** comparados contra **1 Baseline**:
0. **Baseline (`DummyRegressor`):** Estratégia `median` (prevê sempre a mediana dos preços de treino), definindo o piso mínimo esperado.
1. **Ridge (`Ridge` — Família Linear Regularizada):** Regressão linear múltipla com penalização L2 (`alpha`), exigindo padronização numérica (`StandardScaler`).
2. **KNN Regressor (`KNeighborsRegressor` — Família Não-Linear Baseada em Distância):** Estima o preço pela média ponderada dos $K$ vizinhos mais próximos no espaço normalizado.
3. **Decision Tree (`DecisionTreeRegressor` — Família Não-Linear Baseada em Árvore Única):** Particionamento hierárquico que minimiza a variância interna das folhas.
4. **Random Forest (`RandomForestRegressor` — Família Ensemble / Bagging):** Comitê de múltiplas árvores de decisão treinadas em subamostras bootstrap, reduzindo variância e overfitting.

---

## 4. Resultados Experimentais (Conjunto de Teste)

### 4.1. Tabela Comparativa de Desempenho e Hiperparâmetros Ótimos

| Modelo | Família | Melhores Hiperparâmetros (10-Fold CV) | RMSE CV (Treino) | RMSE (Teste) | MAE (Teste) | $R^2$ (Teste) | MAPE % (Teste) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Dummy)** | Constante | `strategy='median'` | - | 18.273,12 | 11.694,97 | -0,0529 | 215,76% |
| **Ridge** | Linear | `alpha=1.0` | 14.173,23 | 13.496,84 | 8.919,93 | 0,4256 | 198,93% |
| **KNN Regressor** | Não-Linear (Distância) | `n_neighbors=11, p=1 (Manhattan), weights='distance'` | 12.230,56 | 11.331,95 | 6.472,92 | 0,5951 | 106,83% |
| **Decision Tree** | Não-Linear (Árvore) | `max_depth=15, min_samples_leaf=5, min_samples_split=25` | 11.929,94 | 11.206,82 | 6.170,92 | 0,6040 | 102,52% |
| **Random Forest** | Não-Linear (Ensemble) | `n_estimators=200, max_depth=None, min_samples_leaf=1` | **9.763,27** | **9.037,63** | **4.845,86** | **0,7424** | **79,06%** |

*(Valores de `results/tables/04_resultados_modelos.csv`, já sem `Historico_troca_oleo`. O campeão é escolhido pelo menor RMSE da validação cruzada, não pelo teste.)*

### 4.2. Pontos-Chave para a Análise Crítica (Artigo e Slides)
1. **Superioridade da Modelagem Não-Linear:** O modelo linear (`Ridge`) atingiu apenas $R^2 = 0,4256$ porque a depreciação automotiva por idade/quilometragem e o impacto de motorização turbo/marcas de luxo seguem relações não-lineares e interações multiplicativas que um hiperplano único não captura.
2. **Ganho do Ensemble (Random Forest vs. Decision Tree):** Ao combinar múltiplas árvores descorrelacionadas, o `Random Forest` elevou o poder de explicação da variância ($R^2$) de **0,6040** (árvore única) para **0,7424**, mitigando o overfitting da árvore individual.
3. **Interpretação dos Resíduos e Limitações de Domínio:**
   - O gráfico de paridade (*Real vs. Predito*) mostra forte aderência à diagonal ideal ($y = x$) na faixa principal do mercado (US$ 3.000 a US$ 60.000).
   - **Subestimação em veículos de superluxo (> US$ 125.000):** Por calcular médias nas folhas e haver baixa densidade amostral acima de US$ 125 mil, o Random Forest tende a subestimar levemente o topo da distribuição.
   - **Comportamento do MAPE:** O MAPE permanece elevado em todos os modelos devido à manutenção intencional dos anúncios entre US$ 500 e US$ 999 (que frequentemente correspondem a valores de entrada/parcela de veículos caros, gerando grandes erros percentuais relativos quando o modelo prevê o valor real de mercado do veículo).

---

## 5. Artefatos Visuais Disponíveis em `results/figures/`
- `eda_painel.png`: Distribuição assimétrica do preço, curva não-linear `Ano vs. Preço Mediano`, impacto de `Tipo_cambio + Is_Turbo` e correlação de Pearson.
- `01a_comparacao_rmse.png`: Comparação de RMSE entre Baseline e modelos.
- `01b_comparacao_mae.png`: Comparação de MAE entre Baseline e modelos.
- `01c_comparacao_r2.png`: Comparação de $R^2$ entre Baseline e modelos.
- `01d_comparacao_mape.png`: Comparação de MAPE (%) entre Baseline e modelos.
- `02_diagnostico_melhor_modelo.png`: Dispersão *Real vs. Predito* e histograma de resíduos do Random Forest.
- `03_feature_importance.png`: Top 15 atributos mais relevantes segundo o Random Forest.