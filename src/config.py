"""
config.py — Central configuration for all hyperparameters and paths.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
OUTPUT_DIR  = BASE_DIR / "outputs"
DATA_FILE   = DATA_DIR / "transactions.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

# ── Dataset ────────────────────────────────────────────────────────────────
N_SAMPLES       = 100_000
FRAUD_RATE      = 0.02          # ~2 % fraud — realistic imbalance
RANDOM_STATE    = 42

# ── Train / Val / Test split ───────────────────────────────────────────────
TEST_SIZE       = 0.10
VAL_SIZE        = 0.10          # fraction of the training set

# ── Logistic Regression ────────────────────────────────────────────────────
LR_PARAMS = {
    "C": 0.5,
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "solver": "lbfgs",
}

# ── XGBoost ────────────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "aucpr",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "tree_method": "hist",       # fast on CPU
}

# ── PyTorch MLP ────────────────────────────────────────────────────────────
MLP_PARAMS = {
    "hidden_dims": [256, 128, 64],
    "dropout":     0.3,
    "batch_size":  512,
    "epochs":      50,
    "lr":          1e-3,
    "weight_decay":1e-4,
    # Focal Loss params (handles class imbalance in NN)
    "focal_alpha": 0.25,
    "focal_gamma": 2.0,
}
