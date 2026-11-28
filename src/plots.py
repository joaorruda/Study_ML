"""Gráficos salvos em reports/figures/."""
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
)

# cor = algoritmo, traço = estratégia de balanceamento
COLORS = {"LR": "#0072B2", "RF": "#009E73", "XGB": "#D55E00"}
STYLES = {"": "-", "peso": "--", "SMOTE": ":", "peso 10": "-."}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves(results, y_test, path):
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, result in results.items():
        algorithm, _, strategy = name.partition(" + ")
        precision, recall, _ = precision_recall_curve(y_test, result["test_score"])
        ap = average_precision_score(y_test, result["test_score"])
        ax.plot(
            recall,
            precision,
            color=COLORS[algorithm],
            linestyle=STYLES[strategy],
            label=f"{name} (AP={ap:.3f})",
        )
    ax.axhline(y_test.mean(), color="gray", linewidth=1, label="Taxa de fraude")
    ax.set(xlabel="Recall", ylabel="Precision", title="Curva Precision-Recall (teste)")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, path)


def plot_confusion_matrices(results, y_test, path):
    cols = 4
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, result) in zip(axes.flat, results.items()):
        ax.axis("on")
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            result["y_pred"],
            labels=[0, 1],
            display_labels=["Legítima", "Fraude"],
            values_format="d",
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set(title=name, xlabel="Previsto", ylabel="Real")
    _save(fig, path)


def plot_threshold(name, result, y_train, path):
    """Usa as previsões da CV no treino, as mesmas que definem o threshold."""
    precision, recall, thresholds = precision_recall_curve(y_train, result["oof_score"])
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    chosen = result["metrics"]["threshold"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, precision[:-1], label="Precision")
    ax.plot(thresholds, recall[:-1], label="Recall")
    ax.plot(thresholds, f1[:-1], label="F1")
    ax.axvline(chosen, color="gray", linestyle="--", label=f"Escolhido ({chosen:.3f})")
    ax.set(xlabel="Threshold", ylabel="Valor", title=f"Métricas por threshold: {name}")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


def plot_feature_importance(name, result, path, top=15):
    pipeline = result["model"]
    model = pipeline.named_steps["model"]
    features = pipeline.named_steps["prep"].get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        values, label = model.feature_importances_, "Importância"
    else:
        values, label = abs(model.coef_[0]), "|Coeficiente|"

    importance = pd.Series(values, index=features).sort_values().tail(top)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(importance.index, importance.values)
    ax.set(xlabel=label, title=f"Variáveis mais importantes: {name}")
    _save(fig, path)
