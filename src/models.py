"""Definição do baseline, dos quatro modelos de regressão e das grades de hiperparâmetros."""

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def get_baseline_model() -> Pipeline:
    """Cria o baseline: um modelo que sempre prevê a mediana dos preços de treino.

    Serve como referência mínima ("qual desempenho se obtém sem aprender nada?").
    Qualquer modelo útil precisa superá-lo. Usa o mesmo pré-processamento dos
    demais para receber exatamente as mesmas entradas.

    Returns:
        ``Pipeline`` não ajustado com os passos ``"prep"`` (``build_preprocessor``
        sem padronização) e ``"model"`` (``DummyRegressor(strategy="median")``).
    """
    return Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", DummyRegressor(strategy="median")),
        ]
    )


def get_models_and_grids() -> dict:
    """Configura os 4 modelos comparados e suas grades para o ``GridSearchCV``.

    Modelos, um de cada família:

    * ``"Ridge (Linear)"``: regressão linear com penalização L2 (com padronização);
    * ``"KNN Regressor"``: média dos k vizinhos mais próximos (com padronização);
    * ``"Decision Tree"``: árvore de regressão única (sem padronização);
    * ``"Random Forest"``: comitê de árvores por bagging (sem padronização).

    Os nomes dos hiperparâmetros usam o prefixo ``model__`` porque se referem ao
    passo ``"model"`` do pipeline.

    Returns:
        Dicionário ``{nome_do_modelo: {"pipeline": Pipeline, "param_grid": dict}}``.
        ``pipeline`` é o pré-processamento + modelo, ainda não ajustado, e
        ``param_grid`` é a grade passada ao ``GridSearchCV``.

    Example:
        >>> cfg = get_models_and_grids()["Random Forest"]
        >>> GridSearchCV(cfg["pipeline"], cfg["param_grid"], cv=10).fit(X, y)
    """
    models_config = {
        "Ridge (Linear)": {
            "pipeline": Pipeline(
                steps=[
                    ("prep", build_preprocessor(scale_numeric=True)),
                    ("model", Ridge(random_state=42)),
                ]
            ),
            "param_grid": {
                "model__alpha": [0.1, 1.0, 10.0, 100.0, 500.0],
            },
        },
        "KNN Regressor": {
            "pipeline": Pipeline(
                steps=[
                    ("prep", build_preprocessor(scale_numeric=True)),
                    ("model", KNeighborsRegressor()),
                ]
            ),
            "param_grid": {
                "model__n_neighbors": [3, 5, 11, 21],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        },
        "Decision Tree": {
            "pipeline": Pipeline(
                steps=[
                    ("prep", build_preprocessor(scale_numeric=False)),
                    ("model", DecisionTreeRegressor(random_state=42)),
                ]
            ),
            "param_grid": {
                "model__max_depth": [5, 10, 15, 20, None],
                "model__min_samples_split": [2, 10, 25],
                "model__min_samples_leaf": [1, 5, 15],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline(
                steps=[
                    ("prep", build_preprocessor(scale_numeric=False)),
                    ("model", RandomForestRegressor(random_state=42, n_jobs=1)),
                ]
            ),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [15, 25, None],
                "model__min_samples_leaf": [1, 4],
            },
        },
    }
    return models_config