# Previsão de Preços de Veículos Usados — Regressão

Projeto da disciplina **Sistemas Inteligentes** (UFSC — Centro Tecnológico de Joinville, Prof. Pablo Andretta Jaskowiak).
O objetivo é prever o **preço de revenda (`Preco`, em USD)** de veículos usados, comparando quatro métodos de regressão de famílias diferentes contra um *baseline*, com seleção de hiperparâmetros por busca em grade e validação cruzada.

**Resultado principal:** o **Random Forest** obteve **R² = 0,742** e **RMSE = US$ 9.038** no conjunto de teste, metade do erro do baseline.

---

## Sumário
- [Base de dados](#base-de-dados)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Como executar](#como-executar)
- [Pipeline e decisões](#pipeline-e-decisões)
- [Modelos e hiperparâmetros](#modelos-e-hiperparâmetros)
- [Resultados](#resultados)
- [Documentação do código](#documentação-do-código)
- [Referências](#referências)

---

## Base de dados

| Arquivo | Registros | Colunas | Uso |
|---|---:|---:|---|
| `data/raw/train_mod.csv` | 8.685 | 26 | Treino e validação cruzada |
| `data/raw/test.csv` | 17.370 | 26 | Avaliação final (usado uma única vez) |

As bases derivam do [Car Price Prediction Challenge](https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge) (Kaggle), modificado pelo professor com problemas intencionais de qualidade: preço ausente, valores absurdos, rótulos inconsistentes e colunas de ruído.

Depois da limpeza ficam **7.490** registros de treino e **8.259** de teste (cerca de 91% dos que têm preço). As bases limpas são salvas em `data/processed/` para auditoria.

---

## Estrutura do projeto

```text
Used-Car-Price-Regression/
├── main.py                 # Executa o experimento completo (limpeza → CV → teste → gráficos)
├── requeriments.txt        # Dependências do projeto
├── data/
│   ├── raw/                # Bases originais (train_mod.csv, test.csv)
│   └── processed/          # Bases limpas geradas pelo main.py
├── notebook/
│   └── eda.py              # Análise exploratória e tabelas de filtragem
├── src/
│   ├── preprocessing.py    # Limpeza, agrupamento de categorias raras e pré-processador
│   ├── models.py           # Baseline, modelos e grades de hiperparâmetros
│   └── evaluate.py         # Métricas e gráficos
├── results/
│   ├── figures/            # Gráficos (EDA, comparação, diagnóstico, importância)
│   └── tables/             # Tabelas CSV (filtragem, estatísticas, resultados)
└── paper/                  # Relatório IEEE e apresentação
```

### Funções principais

| Arquivo | Função / classe | O que faz |
|---|---|---|
| `src/preprocessing.py` | `clean_raw_dataframe(df)` | Filtra o alvo, remove 8 colunas e cria `Is_Turbo` e `Idade_Veiculo` |
| | `RareCategoryGrouper` | Transformador que agrupa fabricantes/modelos raros em `"Outros"` |
| | `build_preprocessor(scale_numeric)` | Pipeline de imputação, padronização e one-hot |
| `src/models.py` | `get_baseline_model()` | Baseline que prevê sempre a mediana |
| | `get_models_and_grids()` | Os 4 modelos e suas grades para o `GridSearchCV` |
| `src/evaluate.py` | `compute_metrics(y_true, y_pred)` | RMSE, MAE, R² e MAPE |
| | `plot_model_comparison(results_df)` | Gráficos de barras por métrica |
| | `plot_diagnostics_best_model(...)` | Real vs. predito e histograma de resíduos |
| | `plot_feature_importance(pipeline)` | Top 15 atributos do modelo de árvores |
| `main.py` | `main()` | Orquestra todo o experimento |

---

## Como executar

Requisitos: **Python 3.10+** (testado com 3.13). Todos os comandos são executados **na raiz do projeto**, porque os caminhos são relativos.

1. Crie e ative um ambiente virtual (opcional, recomendado):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Instale as dependências:

   ```powershell
   pip install -r requeriments.txt
   ```

3. (Opcional) Gere a análise exploratória e as tabelas de filtragem:

   ```powershell
   python notebook/eda.py
   ```

4. Rode o experimento completo (leva alguns minutos, por causa da busca em grade com validação cruzada de 10 partições):

   ```powershell
   python main.py
   ```

### Saídas geradas

| Caminho | Conteúdo |
|---|---|
| `data/processed/*_clean.csv` | Bases de treino e teste limpas |
| `results/tables/01_resumo_filtragem.csv` | Registros removidos/mantidos por base |
| `results/tables/02_estatisticas_preco.csv` | Estatísticas do preço antes e depois do filtro |
| `results/tables/03_distribuicao_faixas_preco.csv` | Distribuição por faixa de preço |
| `results/tables/04_resultados_modelos.csv` | Métricas e melhores hiperparâmetros de cada modelo |
| `results/figures/eda_painel.png` | Painel da análise exploratória |
| `results/figures/01a…01d_comparacao_*.png` | Comparação dos modelos por métrica |
| `results/figures/02_diagnostico_melhor_modelo.png` | Diagnóstico do modelo campeão |
| `results/figures/03_feature_importance.png` | Importância dos atributos |

Os resultados são reprodutíveis: todas as fontes de aleatoriedade usam `random_state=42`.

---

## Pipeline e decisões

### 1. Filtragem do alvo
- Registros sem preço foram removidos (424 no treino e 8.280 no teste).
- Foram mantidos apenas preços entre **US$ 500 e US$ 250.000**. A base trazia anúncios simbólicos (US$ 1 a 30) e erros de digitação de até US$ 26,3 milhões. A faixa escolhida preserva cerca de 91% dos dados e não elimina os carros de luxo legítimos.

### 2. Seleção de atributos (8 colunas removidas)
| Coluna | Motivo |
|---|---|
| `Faixa_Preco` | **Vazamento**: discretização do próprio preço |
| `Classificacao_Veiculo` | **Redundante**: 100% equivalente a `Ano >= 2018` |
| `ID`, `Codigo_concessionaria` | Identificadores sem relação com o preço (\|r\| ≤ 0,05) |
| `Data_ultima_lavagem`, `Adesivos_personalizados`, `Radio_AM_FM`, `Historico_troca_oleo` | Ruído sintético, com correlação praticamente nula |

A remoção de `Historico_troca_oleo` melhorou ou manteve todos os modelos, com maior ganho no KNN (R² de 0,578 para 0,595).

### 3. Limpeza e engenharia de atributos
- `Km`: texto convertido em número; nulos imputados pela mediana.
- `Débitos`: `"-"` convertido em `0`.
- `Volume_motor`: separado em cilindrada numérica e no novo indicador `Is_Turbo`.
- `Combustivel`: rótulos unificados (`GASOLINA`, `Gasol.` → `Gasolina`).
- `Couro`: `Sim`/`Nao` → `1`/`0`.
- `Idade_Veiculo = 2020 − Ano`, já que o preço varia de forma não linear com o ano.
- Fabricantes e modelos com menos de 15 ocorrências no treino viram `"Outros"`.

### 4. Validação sem vazamento
- Todo o pré-processamento aprendido a partir dos dados (categorias raras, imputação, padronização e one-hot) fica **dentro de um `Pipeline`**, ajustado apenas nas partições de treino.
- `GridSearchCV` com **validação cruzada de 10 partições** (`KFold`, embaralhado, semente 42) **só no treino**, otimizando o **RMSE**: ele está na mesma unidade do preço e pune mais os erros grandes.
- O melhor modelo de cada família é re-treinado em todo o treino e avaliado **uma única vez** no teste.
- O modelo campeão é escolhido pelo **menor RMSE na validação cruzada**, nunca pelo teste.

---

## Modelos e hiperparâmetros

| Modelo | Família | Grade avaliada | Melhor configuração |
|---|---|---|---|
| Baseline | Constante | `DummyRegressor(strategy="median")` | — |
| Ridge | Linear (L2) | `alpha` ∈ {0,1; 1; 10; 100; 500} | `alpha=1` |
| KNN | Distância | `n_neighbors` ∈ {3, 5, 11, 21}; `weights` ∈ {uniform, distance}; `p` ∈ {1, 2} | `k=11`, `distance`, `p=1` |
| Árvore de Decisão | Árvore única | `max_depth` ∈ {5, 10, 15, 20, None}; `min_samples_split` ∈ {2, 10, 25}; `min_samples_leaf` ∈ {1, 5, 15} | `15`, `25`, `5` |
| Random Forest | Ensemble (bagging) | `n_estimators` ∈ {100, 200}; `max_depth` ∈ {15, 25, None}; `min_samples_leaf` ∈ {1, 4} | `200`, `None`, `1` |

Ridge e KNN recebem atributos padronizados, porque dependem da escala. As árvores não precisam de padronização.

---

## Resultados

Conjunto de teste (8.259 registros); valores em US$:

| Modelo | RMSE CV | RMSE | MAE | R² | MAPE |
|---|---:|---:|---:|---:|---:|
| Baseline (mediana) | — | 18.273 | 11.695 | −0,053 | 215,8% |
| Ridge | 14.173 | 13.497 | 8.920 | 0,426 | 198,9% |
| KNN | 12.231 | 11.332 | 6.473 | 0,595 | 106,8% |
| Árvore de Decisão | 11.930 | 11.207 | 6.171 | 0,604 | 102,5% |
| **Random Forest** | **9.763** | **9.038** | **4.846** | **0,742** | **79,1%** |

**Principais conclusões**
- Todos os modelos superam o baseline, cujo R² negativo define o desempenho mínimo esperado.
- Os modelos não lineares ficam bem à frente do Ridge: a depreciação por idade e quilometragem e o efeito de turbo e marca não são lineares.
- O Random Forest reduz o RMSE em 51% e o MAE em 59% em relação ao baseline.
- O RMSE da validação cruzada fica próximo do RMSE de teste, sinal de que a seleção de hiperparâmetros não sobreajustou o treino.
- **Limitações:** o modelo subestima veículos acima de US$ 125 mil, faixa com poucos exemplos. O MAPE alto vem dos anúncios de US$ 500 a 999 mantidos na base, que geram erros percentuais enormes mesmo com erro absoluto moderado.

| Diagnóstico do Random Forest | Importância dos atributos |
|---|---|
| ![Diagnóstico](results/figures/02_diagnostico_melhor_modelo.png) | ![Importância](results/figures/03_feature_importance.png) |

---

## Documentação do código

Todas as funções, a classe `RareCategoryGrouper` e os módulos têm **docstrings no estilo Google** (`Args`, `Returns`, `Raises`, `Example`). Em editores como VS Code (Pylance) e PyCharm, basta **deixar o cursor sobre o nome da função** para ver o que ela faz, os parâmetros e o retorno. Também é possível consultar pelo terminal:

```powershell
python -c "from src.preprocessing import clean_raw_dataframe; help(clean_raw_dataframe)"
```

---

## Referências

1. D. Contractor, *Car Price Prediction Challenge*, Kaggle, 2022.
2. P. A. Jaskowiak, *Projeto: métodos de regressão*, UFSC Joinville, 2026.
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR*, v. 12, 2011.
4. L. Breiman, "Random Forests", *Machine Learning*, v. 45, n. 1, 2001.
5. A. E. Hoerl e R. W. Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems", *Technometrics*, 1970.
6. T. Hastie, R. Tibshirani e J. Friedman, *The Elements of Statistical Learning*, 2. ed., Springer, 2009.
7. R. Kohavi, "A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection", *IJCAI*, 1995.
