"""Executa o experimento completo de regressão de ponta a ponta.

Uso (na raiz do projeto)::

    python main.py

Lê ``data/raw/``, grava as bases limpas em ``data/processed/``, a tabela de
resultados em ``results/tables/04_resultados_modelos.csv`` e os gráficos em
``results/figures/``.
"""

import os
import time
import warnings
from pathlib import Path

# Silencia o aviso do wmic no Windows e define núcleos para o joblib antes de importar o sklearn
os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
from sklearn.model_selection import KFold, GridSearchCV

from src.preprocessing import clean_raw_dataframe
from src.models import get_baseline_model, get_models_and_grids
from src.evaluate import (
    compute_metrics,
    plot_model_comparison,
    plot_diagnostics_best_model,
    plot_feature_importance,
)


def main():
    """Roda todo o pipeline experimental e salva tabelas e gráficos.

    Etapas:

    1. carrega ``train_mod.csv`` e ``test.csv`` e limpa ambos com
       ``clean_raw_dataframe``, salvando o resultado em ``data/processed/``;
    2. avalia o baseline (mediana) no teste;
    3. para cada modelo de ``get_models_and_grids``, faz ``GridSearchCV`` com
       validação cruzada de 10 partições (``KFold`` embaralhado, semente 42)
       **apenas no treino**, otimizando o RMSE; o melhor modelo é re-treinado em
       todo o treino e avaliado **uma única vez** no teste;
    4. escolhe o campeão pelo menor RMSE da validação cruzada (o teste não é
       usado para escolher);
    5. salva ``04_resultados_modelos.csv`` e os gráficos de comparação, de
       diagnóstico e de importância de atributos do campeão.

    Deve ser executado a partir da raiz do projeto, pois os caminhos são relativos.

    Returns:
        None. Os resultados são impressos no terminal e gravados em disco.
    """
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("1. CARREGANDO E LIMPANDO AS BASES DE TREINO E TESTE")
    print("=" * 65)
    raw_train = pd.read_csv("data/raw/train_mod.csv")
    raw_test = pd.read_csv("data/raw/test.csv")

    train_clean = clean_raw_dataframe(raw_train)
    test_clean = clean_raw_dataframe(raw_test)

    # Salva as bases limpas para auditoria e reprodutibilidade
    train_clean.to_csv("data/processed/train_clean.csv", index=False)
    test_clean.to_csv("data/processed/test_clean.csv", index=False)

    X_train = train_clean.drop(columns=["Preco"])
    y_train = train_clean["Preco"].values

    X_test = test_clean.drop(columns=["Preco"])
    y_test = test_clean["Preco"].values

    # Validação Cruzada de 10 folds exclusivamente sobre o treino
    cv = KFold(n_splits=10, shuffle=True, random_state=42)

    all_results = []
    best_overall_cv_rmse = float("inf")
    best_overall_rmse = None
    best_overall_model = None
    best_overall_name = ""
    best_overall_preds = None

    print("=" * 65)
    print("2. AVALIANDO BASELINE (DUMMY REGRESSOR - MEDIANA)")
    print("=" * 65)
    baseline = get_baseline_model()
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)
    base_metrics = compute_metrics(y_test, y_pred_base)
    all_results.append(
        {
            "Modelo": "Baseline (Dummy Mediana)",
            "RMSE_CV_Treino": "-",
            "Melhores_Hiperparametros": "strategy='median'",
            **base_metrics,
        }
    )
    print(f"Baseline Teste -> {base_metrics}\n")

    print("=" * 65)
    print("3. BUSCA EM GRADE (GRIDSEARCHCV) E AVALIAÇÃO NO TESTE")
    print("=" * 65)
    models_config = get_models_and_grids()

    for name, cfg in models_config.items():
        print(f"-> Treinando e otimizando: {name}...")
        start_t = time.time()

        grid = GridSearchCV(
            estimator=cfg["pipeline"],
            param_grid=cfg["param_grid"],
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            verbose=1,
            refit=True,  # Retreina automaticamente o melhor modelo em 100% do X_train
        )
        grid.fit(X_train, y_train)
        elapsed = time.time() - start_t

        best_cv_rmse = round(-grid.best_score_, 2)
        best_estimator = grid.best_estimator_
        y_pred_test = best_estimator.predict(X_test)
        test_metrics = compute_metrics(y_test, y_pred_test)

        print(f"   Concluído em {elapsed:.1f}s | Melhor RMSE (CV Treino): {best_cv_rmse}")
        print(f"   Melhores Params: {grid.best_params_}")
        print(f"   Métricas no Teste: {test_metrics}\n")

        all_results.append(
            {
                "Modelo": name,
                "RMSE_CV_Treino": best_cv_rmse,
                "Melhores_Hiperparametros": str(grid.best_params_),
                **test_metrics,
            }
        )

        # O campeão é escolhido pelo RMSE da validação cruzada (treino), nunca pelo teste,
        # para que o conjunto de teste sirva apenas à avaliação final.
        if best_cv_rmse < best_overall_cv_rmse:
            best_overall_cv_rmse = best_cv_rmse
            best_overall_rmse = test_metrics["RMSE"]
            best_overall_model = best_estimator
            best_overall_name = name
            best_overall_preds = y_pred_test

    # Consolida e salva a tabela final de resultados
    results_df = pd.DataFrame(all_results)
    results_df.to_csv("results/tables/04_resultados_modelos.csv", index=False)

    print("=" * 65)
    print("4. TABELA COMPARATIVA FINAL (CONJUNTO DE TESTE)")
    print("=" * 65)
    print(results_df.drop(columns=["Melhores_Hiperparametros"]).to_string(index=False))

    # Gera os gráficos finais para o artigo IEEE
    print("\nGerando gráficos finais em results/figures/...")
    plot_model_comparison(results_df)
    plot_diagnostics_best_model(y_test, best_overall_preds, best_overall_name)
    plot_feature_importance(best_overall_model)
    print(
        f"Concluído! Modelo campeão (menor RMSE na CV): {best_overall_name} "
        f"(RMSE CV = {best_overall_cv_rmse} | RMSE teste = {best_overall_rmse})"
    )


if __name__ == "__main__":
    main()