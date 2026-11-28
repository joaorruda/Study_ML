"""Carga, preparação e separação dos dados."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, RANDOM_STATE, TEST_SIZE


def load_data(drop_duplicates=False):
    path = DATA_DIR / "creditcard.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}. "
            "Defina CREDITCARD_DATA_PATH no .env (veja .env.example)."
        )
    df = pd.read_csv(path)

    print(f"Total de transações : {len(df):,}")
    print(f"Fraudes             : {df['Class'].sum():,}  ({df['Class'].mean():.2%})")
    print(f"Linhas duplicadas   : {df.duplicated().sum():,}")

    if drop_duplicates:
        df = df.drop_duplicates()

    df["Amount_Log"] = np.log1p(df["Amount"])
    return df.drop(columns=["Amount"])


def split_data(df, temporal=False):
    """Retorna x_train, x_test, y_train, y_test.

    temporal=True usa as transações mais recentes como teste.
    """
    if temporal:
        df = df.sort_values("Time", kind="stable")

    x = df.drop(columns=["Class"])
    y = df["Class"]

    if temporal:
        return train_test_split(x, y, test_size=TEST_SIZE, shuffle=False)
    return train_test_split(
        x, y, stratify=y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
