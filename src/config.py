"""Caminhos e constantes do projeto."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Pasta que contém o creditcard.csv (padrão: data/)
DATA_DIR = ROOT / (os.getenv("CREDITCARD_DATA_PATH") or "data")
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.3
CV_FOLDS = 5
