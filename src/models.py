from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def get_baseline_model() -> Pipeline:
    """
    Define o modelo Baseline (linha de base) exigido no enunciado.
    Prevê sempre a mediana dos preços do conjunto de treino.
    """
    return Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", DummyRegressor(strategy="median")),
        ]
    )


def get_models_and_grids() -> dict:
    """
    Configura os 4 modelos de regressão de famílias distintas,
    acoplados ao pré-processamento adequado e às grades de hiperparâmetros
    para busca em grade (GridSearchCV).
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