import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clean_raw_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Realiza a limpeza inicial e engenharia de atributos básica nos dados brutos.
    """
    data = df.copy()

    # Remove linhas onde o alvo (Preco) é nulo (impossível treinar ou avaliar sem gabarito)
    data = data.dropna(subset=["Preco"]).copy()

    # Filtra outliers extremos de preço
    if is_train:
        data = data[(data["Preco"] >= 500) & (data["Preco"] <= 250000)].copy()
    else:
        data = data[(data["Preco"] >= 500) & (data["Preco"] <= 250000)].copy()

    # Remove colunas com vazamento de dados (Faixa_Preco), redundantes (Classificacao_Veiculo)
    # e atributos irrelevantes / ruído sintético
    cols_to_drop = [
        "ID",
        "Codigo_concessionaria",
        "Data_ultima_lavagem",
        "Adesivos_personalizados",
        "Radio_AM_FM",
        "Faixa_Preco",           # Data Leakage (derivada direta de Preco)
        "Classificacao_Veiculo", # Redundante (100% equivalente a Ano >= 2018)
    ]

    data = data.drop(columns=[c for c in cols_to_drop if c in data.columns])

    # Limpeza de 'Km': remover " km" e converter para float
    data["Km"] = (
        data["Km"]
        .astype(str)
        .str.replace(" km", "", regex=False)
        .replace("nan", np.nan)
        .astype(float)
    )

    # Limpeza de 'Débitos': substituir "-" por 0 e converter para float
    data["Débitos"] = (
        data["Débitos"]
        .astype(str)
        .str.strip()
        .replace("-", "0")
        .replace("nan", np.nan)
        .astype(float)
    )

    # Limpeza de 'Volume_motor': extrair indicador 'Is_Turbo' e o valor numérico
    vol_str = data["Volume_motor"].astype(str)
    data["Is_Turbo"] = vol_str.str.contains("Turbo", case=False, na=False).astype(int)
    data["Volume_motor"] = (
        vol_str.str.replace("Turbo", "", case=False, regex=False)
        .str.strip()
        .replace("nan", np.nan)
        .astype(float)
    )

    # Padronização de 'Combustivel' (unificar maiúsculas/minúsculas e abreviações)
    comb_map = {
        "gasolina": "Gasolina",
        "gasol.": "Gasolina",
        "diesel": "Diesel",
        "dies.": "Diesel",
        "hibrido": "Hibrido",
        "gás natural": "Gas_Natural",
    }
    data["Combustivel"] = (
        data["Combustivel"].astype(str).str.strip().str.lower().map(comb_map).fillna("Outros")
    )

    # Padronização de 'Couro' para binário (0 e 1)
    data["Couro"] = data["Couro"].map({"Sim": 1, "Nao": 0}).fillna(0).astype(int)

    # Engenharia de Atributo: Idade do Veículo (baseado no ano máximo da base = 2020)
    data["Idade_Veiculo"] = 2020 - data["Ano"]
    data = data.drop(columns=["Ano"])

    return data


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """
    Agrupa categorias raras (ex: Fabricante ou Modelo com poucas ocorrências) em 'Outros'
    para evitar explosão de dimensionalidade no One-Hot Encoding.
    Aprendido APENAS no treino (fit) e aplicado no teste (transform) sem data leakage.
    """

    def __init__(self, cols=None, min_freq=15):
        self.cols = cols if cols is not None else ["Fabricante", "Modelo"]
        self.min_freq = min_freq
        self.frequent_categories_ = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        for col in self.cols:
            counts = X_df[col].value_counts()
            self.frequent_categories_[col] = set(counts[counts >= self.min_freq].index)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col in self.cols:
            valid_cats = self.frequent_categories_.get(col, set())
            X_df[col] = X_df[col].where(X_df[col].isin(valid_cats), other="Outros")
        return X_df


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """
    Constrói o pipeline completo de pré-processamento do scikit-learn.
    - scale_numeric=True: obrigatório para Ridge e KNN (sensíveis à escala).
    - scale_numeric=False: opcional para Árvores e Random Forest (invariantes à escala).
    """
    numeric_features = [
        "Débitos",
        "Volume_motor",
        "Km",
        "Cilindros",
        "Rodas",
        "Airbags",
        "Numero_proprietarios",
        "Historico_troca_oleo",
        "Couro",
        "Is_Turbo",
        "Idade_Veiculo",
    ]

    categorical_features = [
        "Fabricante",
        "Modelo",
        "Categoria",
        "Combustivel",
        "Tipo_cambio",
        "Tração",
        "Portas",
        "Cor",
    ]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    full_pipeline = Pipeline(
        steps=[
            ("rare_grouper", RareCategoryGrouper(cols=["Fabricante", "Modelo"], min_freq=15)),
            ("preprocessor", column_transformer),
        ]
    )

    return full_pipeline

