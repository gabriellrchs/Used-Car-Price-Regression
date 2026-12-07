"""Análise exploratória (EDA) das bases e geração das tabelas de filtragem.

Uso (na raiz do projeto)::

    python notebook/eda.py

Imprime diagnósticos de vazamento, redundância e ruído e salva:

* ``results/figures/eda_painel.png``: painel 2x2 com a distribuição do preço,
  o preço mediano por ano, o preço por câmbio/turbo e a correlação de Pearson;
* ``results/tables/01_resumo_filtragem.csv``: registros removidos e mantidos;
* ``results/tables/02_estatisticas_preco.csv``: estatísticas do preço antes e
  depois do filtro;
* ``results/tables/03_distribuicao_faixas_preco.csv``: contagem por faixa de preço.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuração visual padrão acadêmico
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
Path("results/figures").mkdir(parents=True, exist_ok=True)
Path("results/tables").mkdir(parents=True, exist_ok=True)

# Faixa comercial do alvo: mesmo critério de src/preprocessing.py (clean_raw_dataframe),
# para que as tabelas da EDA descrevam exatamente os dados usados nos modelos.
PRECO_MIN = 500
PRECO_MAX = 250000

# 1. Carregar bases brutas
train = pd.read_csv("data/raw/train_mod.csv")
test = pd.read_csv("data/raw/test.csv")

print("=" * 60)
print("1. VISÃO GERAL DAS BASES")
print("=" * 60)
print(f"Treino: {train.shape[0]} registros | {train.shape[1]} colunas")
print(f"Teste:  {test.shape[0]} registros | {test.shape[1]} colunas")

print("\n--- Valores Ausentes (Nulos) ---")
print("Treino:\n", train.isnull().sum()[train.isnull().sum() > 0])
print("\nTeste:\n", test.isnull().sum()[test.isnull().sum() > 0])

print("\n--- Resumo Estatístico do Alvo (Preco) Bruto ---")
print("Treino (quantis):\n", train["Preco"].dropna().quantile([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]))
print("\nTeste (quantis):\n", test["Preco"].dropna().quantile([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]))

# 2. Investigação de Vazamento e Redundância
print("\n" + "=" * 60)
print("2. DIAGNÓSTICO DE VAZAMENTO E REDUNDÂNCIA")
print("=" * 60)
valid_train = train.dropna(subset=["Preco"]).copy()

print("\nFaixa_Preco vs Preco (Prova de Data Leakage):")
print(valid_train.groupby("Faixa_Preco")["Preco"].agg(["count", "min", "median", "max"]))

print("\nClassificacao_Veiculo vs Ano >= 2018 (Prova de Redundância 100%):")
print(pd.crosstab(valid_train["Classificacao_Veiculo"], valid_train["Ano"] >= 2018))

print("\nAdesivos_personalizados vs Preco (Prova de Ruído Aleatório):")
print(valid_train.groupby("Adesivos_personalizados")["Preco"].agg(["count", "mean", "median"]))

print("\nRadio_AM_FM vs Preco (Prova de Ruído Aleatório):")
print(valid_train.groupby("Radio_AM_FM")["Preco"].agg(["count", "mean", "median"]))

# 3. Limpeza rápida para visualização das relações reais
df_eda = valid_train[(valid_train["Preco"] >= PRECO_MIN) & (valid_train["Preco"] <= PRECO_MAX)].copy()
df_eda["Km_num"] = df_eda["Km"].astype(str).str.replace(" km", "", regex=False).replace("nan", np.nan).astype(float)
df_eda["Debitos_num"] = df_eda["Débitos"].astype(str).str.strip().replace("-", "0").replace("nan", np.nan).astype(float)
df_eda["Is_Turbo"] = df_eda["Volume_motor"].astype(str).str.contains("Turbo", case=False, na=False).astype(int)
df_eda["Vol_num"] = df_eda["Volume_motor"].astype(str).str.replace("Turbo", "", case=False, regex=False).str.strip().replace("nan", np.nan).astype(float)
df_eda["Couro_num"] = df_eda["Couro"].map({"Sim": 1, "Nao": 0})

# 4. Gerar Painel Exploratório 2x2
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# Gráfico A: Distribuição do Preço
sns.histplot(data=df_eda, x="Preco", bins=50, kde=True, ax=axes[0, 0], color="#2b5c8f")
axes[0, 0].set_title("(a) Distribuição do Preço (500 a 250.000)")
axes[0, 0].set_xlabel("Preço")
axes[0, 0].set_ylabel("Frequência")

# Gráfico B: Ano vs Preço Mediano
ano_med = df_eda[df_eda["Ano"] >= 1995].groupby("Ano")["Preco"].median().reset_index()
sns.lineplot(data=ano_med, x="Ano", y="Preco", marker="o", ax=axes[0, 1], color="#d95f02")
axes[0, 1].set_title("(b) Evolução Não-Linear: Ano vs. Preço Mediano")
axes[0, 1].set_xlabel("Ano de Fabricação")
axes[0, 1].set_ylabel("Preço Mediano")

# Gráfico C: Câmbio + Turbo vs Preço
sns.boxplot(data=df_eda, x="Tipo_cambio", y="Preco", hue="Is_Turbo", ax=axes[1, 0], showfliers=False)
axes[1, 0].set_title("(c) Preço por Câmbio e Presença de Turbo")
axes[1, 0].set_xlabel("Tipo de Câmbio")
axes[1, 0].set_ylabel("Preço")
axes[1, 0].legend(title="Turbo (1=Sim)")

# Gráfico D: Correlação Linear
num_cols = [
    "Preco", "Ano", "Km_num", "Vol_num", "Is_Turbo", "Cilindros",
    "Airbags", "Rodas", "Debitos_num", "Couro_num",
    "Numero_proprietarios", "Historico_troca_oleo", "Codigo_concessionaria", "ID"
]
corr = df_eda[num_cols].corr()["Preco"].drop("Preco").sort_values(ascending=False)
colors = ["#c0392b" if x < 0 else "#27ae60" for x in corr.values]
sns.barplot(x=corr.values, y=corr.index, ax=axes[1, 1], palette=colors, hue=corr.index, legend=False)
axes[1, 1].set_title("(d) Correlação Linear (Pearson) com Preço")
axes[1, 1].set_xlabel("Coeficiente de Correlação (r)")
axes[1, 1].set_ylabel("")

plt.tight_layout()
plt.savefig("results/figures/eda_painel.png", dpi=300)
plt.close(fig)  # Libera memória sem exibir a janela do gráfico
print("\nGráfico salvo com sucesso em: results/figures/eda_painel.png")
# plt.show()

# 5. Geração das Tabelas
# Tabela 1: Resumo da Filtragem
def get_filter_summary(df, name):
    """Resume quantos registros de uma base são removidos e mantidos pelo filtro de preço.

    Args:
        df: Base bruta (``DataFrame``) com a coluna ``Preco``.
        name: Nome da base exibido na tabela (ex.: ``"Treino (train_mod.csv)"``).

    Returns:
        Dicionário com ``Base``, ``Total_Original``, ``Preco_Nulo``,
        ``Abaixo_500`` (preço < ``PRECO_MIN``), ``Acima_250k`` (preço >
        ``PRECO_MAX``), ``Validos_Finais`` e ``Aproveitamento_Pct`` (válidos sobre
        os registros com preço, em %).
    """
    total = len(df)
    sem_nulo = df.dropna(subset=["Preco"])
    n_nulo = total - len(sem_nulo)
    abaixo_min = (sem_nulo["Preco"] < PRECO_MIN).sum()
    acima_max = (sem_nulo["Preco"] > PRECO_MAX).sum()
    valido = sem_nulo[(sem_nulo["Preco"] >= PRECO_MIN) & (sem_nulo["Preco"] <= PRECO_MAX)]
    return {
        "Base": name,
        "Total_Original": total,
        "Preco_Nulo": n_nulo,
        "Abaixo_500": abaixo_min,
        "Acima_250k": acima_max,
        "Validos_Finais": len(valido),
        "Aproveitamento_Pct": round(len(valido) / len(sem_nulo) * 100, 2),
    }

tab_filtragem = pd.DataFrame([
    get_filter_summary(train, "Treino (train_mod.csv)"),
    get_filter_summary(test, "Teste (test.csv)"),
])
tab_filtragem.to_csv("results/tables/01_resumo_filtragem.csv", index=False)

# Tabela 2: Estatísticas Antes vs. Depois
def get_stats(series, label):
    """Calcula estatísticas descritivas de uma série de preços.

    Args:
        series: Série numérica de preços (sem nulos).
        label: Nome do conjunto exibido na tabela (ex.: ``"Treino Bruto (sem nulos)"``).

    Returns:
        Dicionário com ``Conjunto``, ``N``, ``Minimo``, ``Mediana_Q50``, ``Media``,
        ``Desvio_Padrao`` e ``Maximo``, arredondados para 2 casas.
    """
    return {
        "Conjunto": label,
        "N": len(series),
        "Minimo": round(series.min(), 2),
        "Mediana_Q50": round(series.median(), 2),
        "Media": round(series.mean(), 2),
        "Desvio_Padrao": round(series.std(), 2),
        "Maximo": round(series.max(), 2),
    }

tr_raw = train["Preco"].dropna()
tr_clean = tr_raw[(tr_raw >= PRECO_MIN) & (tr_raw <= PRECO_MAX)]
te_raw = test["Preco"].dropna()
te_clean = te_raw[(te_raw >= PRECO_MIN) & (te_raw <= PRECO_MAX)]

tab_stats = pd.DataFrame([
    get_stats(tr_raw, "Treino Bruto (sem nulos)"),
    get_stats(tr_clean, "Treino Filtrado [500 - 250k]"),
    get_stats(te_raw, "Teste Bruto (sem nulos)"),
    get_stats(te_clean, "Teste Filtrado [500 - 250k]"),
])
tab_stats.to_csv("results/tables/02_estatisticas_preco.csv", index=False)
print("Tabelas salvas em results/tables/!")

# Tabela 3: Distribuição por Faixas de Preço + Linha de Total
# Intervalos fechados à esquerda [a, b) para casarem com o filtro (Preco >= 500 e <= 250.000):
# um preço de exatamente US$ 500 cai na faixa mantida, não na de "anúncio simbólico".
bins = [0, PRECO_MIN, 1000, 3000, 10000, 30000, 100000, np.nextafter(PRECO_MAX, np.inf), np.inf]
labels = [
    "< 500 (Anúncio simbólico/sucata)",
    "500 a < 1.000 (Zona cinzenta)",
    "1.000 a < 3.000 (Populares antigos)",
    "3.000 a < 10.000 (Entrada/Compactos)",
    "10.000 a < 30.000 (Núcleo do mercado)",
    "30.000 a < 100.000 (Intermediário/Premium)",
    "100.000 a 250.000 (Superluxo real)",
    "> 250.000 (Erros de cadastro)",
]

tr_cut = pd.cut(tr_raw, bins=bins, labels=labels, right=False)
te_cut = pd.cut(te_raw, bins=bins, labels=labels, right=False)

tab_faixas = pd.DataFrame({
    "Faixa_Preco_USD": labels,
    "Treino_Qtd": tr_cut.value_counts().reindex(labels).values,
    "Treino_Pct": (tr_cut.value_counts(normalize=True).reindex(labels).values * 100).round(2),
    "Teste_Qtd": te_cut.value_counts().reindex(labels).values,
    "Teste_Pct": (te_cut.value_counts(normalize=True).reindex(labels).values * 100).round(2),
})

total_row = pd.DataFrame([{
    "Faixa_Preco_USD": "TOTAL (com preço válido)",
    "Treino_Qtd": tab_faixas["Treino_Qtd"].sum(),
    "Treino_Pct": round(tab_faixas["Treino_Qtd"].sum() / len(tr_raw) * 100, 2),
    "Teste_Qtd": tab_faixas["Teste_Qtd"].sum(),
    "Teste_Pct": round(tab_faixas["Teste_Qtd"].sum() / len(te_raw) * 100, 2),
}])

tab_faixas = pd.concat([tab_faixas, total_row], ignore_index=True)
tab_faixas.to_csv("results/tables/03_distribuicao_faixas_preco.csv", index=False)
print("Tabela 3 salva em results/tables/03_distribuicao_faixas_preco.csv!")