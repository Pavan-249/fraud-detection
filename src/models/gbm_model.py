"""
gbm_model.py — XGBoost Gradient Boosting classifier for fraud detection.

Uses scale_pos_weight to handle class imbalance + early stopping on val set.
"""
import numpy as np
import xgboost as xgb
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import XGB_PARAMS, RANDOM_STATE


def build_xgb_model(n_fraud: int, n_legit: int) -> xgb.XGBClassifier:
    """
    Build XGBoost classifier.
    scale_pos_weight = n_legit / n_fraud balances the loss for rare fraud class.
    """
    params = XGB_PARAMS.copy()
    params["scale_pos_weight"] = n_legit / max(n_fraud, 1)
    return xgb.XGBClassifier(**params)


def train_xgb(X_train, y_train, X_val, y_val):
    """Fit XGBoost with early stopping on validation AUC-PR."""
    n_fraud = int(y_train.sum())
    n_legit = int(len(y_train) - n_fraud)

    model = build_xgb_model(n_fraud, n_legit)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=30,
        verbose=50,
    )
    print(f"  XGB best iteration: {model.best_iteration}")
    return model
