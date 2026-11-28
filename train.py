"""Roda todos os experimentos e gera métricas e gráficos."""
import argparse
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR
from src.data import load_data, split_data
from src.evaluate import evaluate_model
from src.models import build_models
from src.plots import (
    plot_confusion_matrices,
    plot_feature_importance,
    plot_pr_curves,
    plot_threshold,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--temporal", action="store_true", help="separa treino e teste por Time"
    )
    parser.add_argument(
        "--drop-duplicates", action="store_true", help="remove linhas duplicadas"
    )
    parser.add_argument(
        "--output", type=Path, default=REPORTS_DIR, help="pasta dos relatórios"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    df = load_data(drop_duplicates=args.drop_duplicates)
    x_train, x_test, y_train, y_test = split_data(df, temporal=args.temporal)

    results = {}
    for name, model in build_models(y_train).items():
        print(f"Treinando {name}...")
        results[name] = evaluate_model(model, x_train, y_train, x_test, y_test)

    table = pd.DataFrame({name: r["metrics"] for name, r in results.items()}).T
    table = table.sort_values("AP_cv", ascending=False)
    table.index.name = "modelo"
    table.to_csv(args.output / "metricas.csv", float_format="%.4f")
    print("\n" + table.round(4).to_string())

    # o melhor modelo é escolhido pela CV, não pelo teste
    best = table.index[0]
    print(f"\nMelhor modelo pela validação cruzada: {best}")

    plot_pr_curves(results, y_test, figures / "curva_pr.png")
    plot_confusion_matrices(results, y_test, figures / "matrizes_confusao.png")
    plot_threshold(best, results[best], y_train, figures / "threshold.png")
    plot_feature_importance(best, results[best], figures / "importancia.png")
    print(f"Relatórios salvos em {args.output}")


if __name__ == "__main__":
    main()
