"""Limpeza dos dados brutos e pré-processamento usado por todos os modelos.

O módulo tem duas etapas:

1. ``clean_raw_dataframe``: limpeza "fora do pipeline", determinística e sem
   parâmetros aprendidos (filtra o alvo, remove colunas e converte textos em números).
2. ``build_preprocessor``: pipeline do scikit-learn com tudo o que é *aprendido*
   a partir dos dados (categorias raras, mediana/moda, média/desvio e categorias do
   one-hot). Por estar dentro do ``Pipeline``, é ajustado apenas nas partições de
   treino da validação cruzada, o que evita vazamento de dados.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clean_raw_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Limpa uma base bruta e cria os atributos derivados usados pelos modelos.

    Etapas, na ordem:

    * remove registros sem ``Preco`` (sem gabarito não há como treinar nem avaliar);
    * mantém apenas preços na faixa comercial de US$ 500 a US$ 250.000;
    * remove 8 colunas: ``Faixa_Preco`` (vazamento, derivada do alvo),
      ``Classificacao_Veiculo`` (redundante, igual a ``Ano >= 2018``),
      ``ID`` e ``Codigo_concessionaria`` (identificadores) e
      ``Data_ultima_lavagem``, ``Adesivos_personalizados``, ``Radio_AM_FM`` e
      ``Historico_troca_oleo`` (ruído sem relação com o preço);
    * ``Km``: tira o sufixo ``" km"`` e converte para número (os nulos continuam
      nulos e são imputados depois, dentro do pipeline);
    * ``Débitos``: troca ``"-"`` por ``0`` e converte para número;
    * ``Volume_motor``: cria ``Is_Turbo`` (1 se contém "Turbo") e mantém só a
      cilindrada numérica;
    * ``Combustivel``: unifica rótulos (ex.: ``"GASOLINA"`` e ``"Gasol."`` viram
      ``"Gasolina"``); valores desconhecidos viram ``"Outros"``;
    * ``Couro``: ``"Sim"``/``"Nao"`` viram ``1``/``0``;
    * cria ``Idade_Veiculo = 2020 - Ano`` e remove ``Ano``.

    Nada aqui é aprendido a partir dos dados, então a função pode ser aplicada
    separadamente ao treino e ao teste sem vazamento.

    Args:
        df: Base bruta, com as 26 colunas originais de ``train_mod.csv`` ou
            ``test.csv``. Não é modificada (a função trabalha em uma cópia).
        is_train: Indica se a base é de treino. Hoje as duas bases recebem o mesmo
            filtro de preço; o parâmetro existe para permitir regras diferentes.

    Returns:
        Novo ``DataFrame`` limpo, com ``Preco`` (alvo), os atributos originais
        mantidos e as colunas criadas ``Is_Turbo`` e ``Idade_Veiculo``.

    Raises:
        KeyError: Se faltar alguma coluna usada na limpeza (ex.: ``Preco``, ``Km``,
            ``Volume_motor`` ou ``Ano``).

    Example:
        >>> raw = pd.read_csv("data/raw/train_mod.csv")
        >>> train_clean = clean_raw_dataframe(raw)
        >>> train_clean.shape[0]
        7490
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
        "Historico_troca_oleo",  # Ruído (correlação ~0 com Preco)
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
    """Transformador que agrupa categorias raras em ``"Outros"``.

    Fabricantes e modelos com poucas ocorrências gerariam centenas de colunas quase
    vazias no one-hot encoding. Este transformador aprende, **somente no treino**
    (``fit``), quais categorias são frequentes e, no ``transform``, troca todas as
    demais por ``"Outros"``, inclusive categorias que só aparecem no teste.

    Segue a interface do scikit-learn, então pode ser usado dentro de um
    ``Pipeline`` e clonado pelo ``GridSearchCV``.

    Args:
        cols: Colunas categóricas a tratar. Se ``None``, usa
            ``["Fabricante", "Modelo"]``.
        min_freq: Número mínimo de ocorrências no treino para uma categoria ser
            mantida. Categorias com contagem menor viram ``"Outros"``.

    Attributes:
        frequent_categories_ (dict[str, set]): Para cada coluna, o conjunto de
            categorias mantidas. Preenchido por ``fit``.

    Example:
        >>> grouper = RareCategoryGrouper(cols=["Fabricante"], min_freq=15)
        >>> X_train_agrupado = grouper.fit_transform(X_train)
        >>> X_test_agrupado = grouper.transform(X_test)
    """

    def __init__(self, cols=None, min_freq=15):
        """Cria o transformador (ainda não ajustado).

        Args:
            cols: Colunas categóricas a tratar. Se ``None``, usa
                ``["Fabricante", "Modelo"]``.
            min_freq: Contagem mínima no treino para manter uma categoria.
        """
        self.cols = cols if cols is not None else ["Fabricante", "Modelo"]
        self.min_freq = min_freq
        self.frequent_categories_ = {}

    def fit(self, X, y=None):
        """Aprende quais categorias de cada coluna são frequentes no treino.

        Args:
            X: Dados de treino (``DataFrame`` ou objeto conversível), contendo as
                colunas listadas em ``cols``.
            y: Ignorado. Existe apenas para compatibilidade com o scikit-learn.

        Returns:
            O próprio transformador (``self``), já ajustado, o que permite
            encadear ``fit(...).transform(...)``.
        """
        X_df = pd.DataFrame(X)
        for col in self.cols:
            counts = X_df[col].value_counts()
            self.frequent_categories_[col] = set(counts[counts >= self.min_freq].index)
        return self

    def transform(self, X):
        """Troca por ``"Outros"`` as categorias que não foram vistas como frequentes.

        Args:
            X: Dados a transformar (treino ou teste), com as colunas de ``cols``.
                Não é modificado.

        Returns:
            Novo ``DataFrame`` igual a ``X``, mas com as categorias raras ou
            desconhecidas de ``cols`` trocadas por ``"Outros"``.
        """
        X_df = pd.DataFrame(X).copy()
        for col in self.cols:
            valid_cats = self.frequent_categories_.get(col, set())
            X_df[col] = X_df[col].where(X_df[col].isin(valid_cats), other="Outros")
        return X_df


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Monta o pipeline de pré-processamento aplicado antes de cada modelo.

    Etapas:

    1. ``rare_grouper``: ``RareCategoryGrouper`` em ``Fabricante`` e ``Modelo``
       (menos de 15 ocorrências viram ``"Outros"``);
    2. atributos numéricos: imputação pela **mediana** e, se ``scale_numeric``,
       padronização (média 0, desvio 1);
    3. atributos categóricos: imputação pela **moda** e one-hot encoding
       (categorias novas no teste são ignoradas, sem erro).

    O pipeline volta sem ajuste: mediana, moda, médias e categorias são
    aprendidas no ``fit``, dentro de cada partição de treino.

    Args:
        scale_numeric: Se ``True``, padroniza os atributos numéricos. Use ``True``
            para Ridge e KNN, que dependem da escala, e ``False`` para árvores e
            Random Forest, que não dependem.

    Returns:
        ``Pipeline`` não ajustado com os passos ``"rare_grouper"`` e
        ``"preprocessor"`` (um ``ColumnTransformer`` com os ramos ``"num"`` e
        ``"cat"``). Recebe a saída de ``clean_raw_dataframe`` sem a coluna
        ``Preco`` e devolve uma matriz numérica.
    """
    numeric_features = [
        "Débitos",
        "Volume_motor",
        "Km",
        "Cilindros",
        "Rodas",
        "Airbags",
        "Numero_proprietarios",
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

