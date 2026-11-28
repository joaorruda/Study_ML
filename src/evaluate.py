"""Validação cruzada, escolha do threshold e métricas."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import CV_FOLDS, RANDOM_STATE


def best_threshold(y_true, y_score):
    """Threshold que maximiza o F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return thresholds[np.argmax(f1[:-1])]


def evaluate_model(model, x_train, y_train, x_test, y_test):
    """Escolhe o threshold na CV do treino e só então avalia no teste."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_score = cross_val_predict(
        model, x_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    threshold = best_threshold(y_train, oof_score)

    model.fit(x_train, y_train)
    test_score = model.predict_proba(x_test)[:, 1]
    y_pred = (test_score >= threshold).astype(int)

    metrics = {
        "AP_cv": average_precision_score(y_train, oof_score),
        "AP_teste": average_precision_score(y_test, test_score),
        "ROC_AUC_teste": roc_auc_score(y_test, test_score),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "threshold": threshold,
    }
    return {
        "metrics": metrics,
        "oof_score": oof_score,
        "test_score": test_score,
        "y_pred": y_pred,
        "model": model,
    }
