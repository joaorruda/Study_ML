"""Pipelines de todos os experimentos."""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

SCALED_COLUMNS = ["Amount_Log", "Time"]


def _pipeline(model, smote=False):
    scaler = ColumnTransformer(
        [("scaler", StandardScaler(), SCALED_COLUMNS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    steps = [("prep", scaler)]
    if smote:
        # o Pipeline do imblearn aplica o SMOTE somente no ajuste (treino)
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return Pipeline(steps)


def _logistic_regression(class_weight=None):
    return LogisticRegression(max_iter=1000, class_weight=class_weight)


def _random_forest(class_weight=None):
    return RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def _xgboost(scale_pos_weight=1):
    return XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def build_models(y_train):
    """Cada algoritmo sem balanceamento, com peso de classe e com SMOTE."""
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    return {
        "LR": _pipeline(_logistic_regression()),
        "LR + peso": _pipeline(_logistic_regression("balanced")),
        "LR + SMOTE": _pipeline(_logistic_regression(), smote=True),
        "RF": _pipeline(_random_forest()),
        "RF + peso": _pipeline(_random_forest("balanced")),
        "RF + SMOTE": _pipeline(_random_forest(), smote=True),
        "XGB": _pipeline(_xgboost()),
        "XGB + peso 10": _pipeline(_xgboost(10)),
        "XGB + peso": _pipeline(_xgboost(ratio)),
        "XGB + SMOTE": _pipeline(_xgboost(), smote=True),
    }
