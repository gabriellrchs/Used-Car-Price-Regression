"""Métricas de avaliação e gráficos de resultados salvos em ``results/figures``."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
)

# Visual limpo sem linhas de grade (padrão publicação científica)
sns.set_theme(style="white", context="paper", font_scale=1.2)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula as quatro métricas de regressão usadas no projeto.

    * **RMSE**: raiz do erro quadrático médio, em US$; pune mais os erros grandes.
    * **MAE**: erro absoluto médio, em US$; erro "típico" de uma previsão.
    * **R²**: fração da variância do preço explicada (1 = perfeito; 0 = igual a
      prever a média; negativo = pior que a média).
    * **MAPE (%)**: erro percentual médio; fica muito alto quando há preços
      reais pequenos (ex.: anúncios de US$ 500).

    Args:
        y_true: Preços reais.
        y_pred: Preços previstos, na mesma ordem e com o mesmo tamanho de ``y_true``.

    Returns:
        Dicionário ``{"RMSE": float, "MAE": float, "R2": float, "MAPE (%)": float}``.
        RMSE, MAE e MAPE são arredondados para 2 casas e R² para 4.

    Raises:
        ValueError: Se ``y_true`` e ``y_pred`` tiverem tamanhos diferentes.
    """
    return {
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "MAPE (%)": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100), 2),
    }


def _plot_single_metric(
    results_df: pd.DataFrame,
    metric_col: str,
    title: str,
    xlabel: str,
    filename: str,
    ascending: bool,
    bar_color: str,
    fmt: str,
    save_dir: str,
):
    """Desenha e salva um gráfico de barras horizontais para uma única métrica.

    Função interna usada por ``plot_model_comparison``. O baseline aparece em cinza,
    cada barra recebe o valor como rótulo e, se houver valores negativos (como o R²
    do baseline), é desenhada uma linha no zero com margem extra à esquerda.

    Args:
        results_df: Tabela de resultados com a coluna ``"Modelo"`` e a coluna da métrica.
        metric_col: Nome da coluna a plotar (ex.: ``"RMSE"``).
        title: Título do gráfico.
        xlabel: Rótulo do eixo x.
        filename: Nome do arquivo PNG a salvar.
        ascending: Ordem das barras; ``True`` coloca o menor valor no topo
            (melhor para erros) e ``False`` o maior (melhor para R²).
        bar_color: Cor hexadecimal das barras dos modelos (ex.: ``"#2b5c8f"``).
        fmt: Formato dos rótulos das barras (ex.: ``"%.2f"``).
        save_dir: Pasta onde o arquivo é salvo (deve existir).

    Returns:
        None. O gráfico é salvo em ``{save_dir}/{filename}`` com 300 dpi.
    """
    df_sorted = results_df.sort_values(metric_col, ascending=ascending)
    colors = ["#95a5a6" if "Baseline" in m else bar_color for m in df_sorted["Modelo"]]

    plt.figure(figsize=(8.2, 4.3))
    ax = sns.barplot(
        data=df_sorted,
        x=metric_col,
        y="Modelo",
        palette=colors,
        hue="Modelo",
        legend=False,
    )
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.grid(False)

    # Adiciona linha vertical discreta no zero caso existam valores negativos (como no R²)
    min_val = df_sorted[metric_col].min()
    max_val = df_sorted[metric_col].max()
    if min_val < 0:
        ax.axvline(0, color="#333333", linewidth=0.9)

    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, padding=6, fontsize=10)

    # Garante margem suficiente tanto à esquerda (valores negativos) quanto à direita
    span = max_val - min(0, min_val)
    left_margin = (min_val - 0.18 * span) if min_val < 0 else 0
    right_margin = max_val + 0.16 * span
    ax.set_xlim(left_margin, right_margin)

    sns.despine(top=True, right=True)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{filename}", dpi=300)
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame, save_dir: str = "results/figures"):
    """Gera os quatro gráficos de comparação entre modelos, um por métrica.

    Arquivos criados em ``save_dir``: ``01a_comparacao_rmse.png``,
    ``01b_comparacao_mae.png``, ``01c_comparacao_r2.png`` e
    ``01d_comparacao_mape.png``.

    Args:
        results_df: Tabela de resultados com as colunas ``"Modelo"``, ``"RMSE"``,
            ``"MAE"``, ``"R2"`` e ``"MAPE (%)"`` (formato de
            ``results/tables/04_resultados_modelos.csv``).
        save_dir: Pasta de saída. É criada se não existir.

    Returns:
        None. Os gráficos são salvos em disco.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    _plot_single_metric(
        results_df=results_df,
        metric_col="RMSE",
        title="Comparação de Modelos — RMSE",
        xlabel="RMSE (USD)",
        filename="01a_comparacao_rmse.png",
        ascending=True,
        bar_color="#2b5c8f",
        fmt="%.2f",
        save_dir=save_dir,
    )

    _plot_single_metric(
        results_df=results_df,
        metric_col="MAE",
        title="Comparação de Modelos — MAE",
        xlabel="MAE (USD)",
        filename="01b_comparacao_mae.png",
        ascending=True,
        bar_color="#1f77b4",
        fmt="%.2f",
        save_dir=save_dir,
    )

    _plot_single_metric(
        results_df=results_df,
        metric_col="R2",
        title="Comparação de Modelos — R²",
        xlabel="Coeficiente de Determinação (R²)",
        filename="01c_comparacao_r2.png",
        ascending=False,
        bar_color="#27ae60",
        fmt="%.4f",
        save_dir=save_dir,
    )

    _plot_single_metric(
        results_df=results_df,
        metric_col="MAPE (%)",
        title="Comparação de Modelos — MAPE %",
        xlabel="Erro Percentual Absoluto Médio — MAPE (%)",
        filename="01d_comparacao_mape.png",
        ascending=True,
        bar_color="#d95f02",
        fmt="%.2f%%",
        save_dir=save_dir,
    )


def plot_diagnostics_best_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_dir: str = "results/figures",
):
    """Gera o diagnóstico do melhor modelo no conjunto de teste.

    O painel (a) mostra o preço real contra o previsto, com a diagonal ``y = x``
    da previsão perfeita. O painel (b) mostra o histograma dos resíduos
    (real - previsto), limitado a ±US$ 40 mil para facilitar a leitura.

    Args:
        y_true: Preços reais do teste.
        y_pred: Preços previstos pelo modelo, na mesma ordem de ``y_true``.
        model_name: Nome do modelo exibido nos títulos (ex.: ``"Random Forest"``).
        save_dir: Pasta de saída. É criada se não existir.

    Returns:
        None. A figura é salva em ``{save_dir}/02_diagnostico_melhor_modelo.png``.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Subplot 1: Real vs Predito
    axes[0].scatter(y_true, y_pred, alpha=0.25, s=14, color="#2b5c8f", edgecolors="none")
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([0, max_val], [0, max_val], "r--", lw=1.5, label="Previsão Ideal (y = x)")
    axes[0].set_title(f"(a) Real vs. Predito — {model_name}", fontweight="bold")
    axes[0].set_xlabel("Preço Real (USD)")
    axes[0].set_ylabel("Preço Predito (USD)")
    axes[0].grid(False)
    axes[0].legend(frameon=False)

    # Subplot 2: Distribuição dos Resíduos
    sns.histplot(residuals, bins=60, kde=True, ax=axes[1], color="#d95f02")
    axes[1].axvline(0, color="black", linestyle="--", lw=1.2, label="Erro Zero")
    axes[1].set_xlim(-40000, 40000)
    axes[1].set_title(f"(b) Distribuição dos Resíduos — {model_name}", fontweight="bold")
    axes[1].set_xlabel("Resíduo: Preço Real - Preço Predito (USD)")
    axes[1].set_ylabel("Frequência")
    axes[1].grid(False)
    axes[1].legend(frameon=False)

    sns.despine(top=True, right=True)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/02_diagnostico_melhor_modelo.png", dpi=300)
    plt.close()


def plot_feature_importance(best_pipeline, save_dir: str = "results/figures", top_n: int = 15):
    """Plota os atributos mais importantes de um modelo baseado em árvores.

    Usa ``feature_importances_`` (redução média de variância nas divisões). Os
    nomes das colunas vêm do ``ColumnTransformer``, já com as colunas do one-hot
    (ex.: ``Tipo_cambio_Tiptronic``). Atenção: essa medida favorece atributos
    numéricos com muitos valores distintos, mesmo quando são ruído.

    Args:
        best_pipeline: ``Pipeline`` **ajustado** com os passos ``"prep"`` (saída de
            ``build_preprocessor``) e ``"model"``.
        save_dir: Pasta de saída. É criada se não existir.
        top_n: Quantidade de atributos exibidos.

    Returns:
        None. A figura é salva em ``{save_dir}/03_feature_importance.png``. Se o
        modelo não tiver ``feature_importances_`` (ex.: Ridge ou KNN), nada é
        gerado.
    """
    model = best_pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    col_transformer = best_pipeline.named_steps["prep"].named_steps["preprocessor"]
    feature_names = col_transformer.get_feature_names_out()

    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]

    importances = pd.Series(model.feature_importances_, index=clean_names)
    top_features = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(9, 5.2))
    ax = sns.barplot(
        x=top_features.values, y=top_features.index,
        palette="viridis", hue=top_features.index, legend=False
    )
    ax.set_title(f"Top {top_n} Atributos Mais Relevantes para Previsão de Preço", fontweight="bold")
    ax.set_xlabel("Importância Relativa (Redução de Variância)")
    ax.set_ylabel("")
    ax.grid(False)

    sns.despine(top=True, right=True)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/03_feature_importance.png", dpi=300)
    plt.close()