"""
baseline.py — Logistic Regression baseline model (scikit-learn).
"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline     import Pipeline
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import LR_PARAMS


def build_lr_model() -> LogisticRegression:
    """Return a configured Logistic Regression."""
    return LogisticRegression(**LR_PARAMS)


def train_lr(X_train, y_train, X_val=None, y_val=None):
    """Fit LR and return trained model."""
    model = build_lr_model()
    model.fit(X_train, y_train)
    return model
