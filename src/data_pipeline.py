"""
data_pipeline.py — Feature engineering, encoding, scaling, and splitting.

Returns train/val/test splits ready for each model family:
  - Tree features  : label-encoded categoricals, no scaling needed
  - Neural features: standardised numerics, OHE categoricals
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing  import StandardScaler, LabelEncoder
from sklearn.pipeline        import Pipeline
from sklearn.compose         import ColumnTransformer
from sklearn.preprocessing   import OneHotEncoder
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_FILE, TEST_SIZE, VAL_SIZE, RANDOM_STATE


CAT_COLS  = ["merchant_cat", "device_type", "country"]
NUM_COLS  = ["amount", "hour", "day_of_week", "n_transactions_1h",
             "n_transactions_24h", "avg_amount_7d", "is_new_merchant",
             "is_international", "amount_to_avg_ratio", "is_night",
             "velocity_score"]


def load_data(path=DATA_FILE) -> pd.DataFrame:
    """Load transaction CSV."""
    df = pd.read_csv(path)
    print(f"  Loaded {len(df):,} rows | {df['label'].sum():,} fraud cases "
          f"({100*df['label'].mean():.2f}%)")
    return df


def split(df: pd.DataFrame):
    """Stratified train / val / test split."""
    X = df.drop(columns=["label"])
    y = df["label"].values

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        stratify=y_train_full,
        random_state=RANDOM_STATE)

    print(f"  Split → train={len(y_train):,}  val={len(y_val):,}  "
          f"test={len(y_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Transformers ──────────────────────────────────────────────────────────

def make_tree_preprocessor() -> ColumnTransformer:
    """Label-encode cats; pass numerics through. For LR / XGBoost."""
    return ColumnTransformer([
        ("num", "passthrough",                        NUM_COLS),
        ("cat", OrdinalEncoderWrapper(),              CAT_COLS),
    ], remainder="drop")


def make_nn_preprocessor() -> ColumnTransformer:
    """Standardise numerics + OHE categoricals. For PyTorch MLP."""
    return ColumnTransformer([
        ("num", StandardScaler(),                     NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore",
                              sparse_output=False),   CAT_COLS),
    ], remainder="drop")


from sklearn.base import BaseEstimator, TransformerMixin

class OrdinalEncoderWrapper(BaseEstimator, TransformerMixin):
    """Simple label encoder that works inside ColumnTransformer."""
    def fit(self, X, y=None):
        self.encoders_ = {}
        if hasattr(X, 'columns'):
            cols = list(X.columns)
        else:
            cols = list(range(X.shape[1]))
        self.cols_ = cols
        for col in cols:
            le = LabelEncoder()
            vals = X[col].astype(str) if hasattr(X, '__getitem__') else X[:, col].astype(str)
            le.fit(vals)
            self.encoders_[col] = le
        return self

    def transform(self, X):
        out = np.zeros((len(X), len(self.cols_)), dtype=np.int32)
        for i, col in enumerate(self.cols_):
            le = self.encoders_[col]
            vals = (X[col].astype(str) if hasattr(X, '__getitem__')
                    else X[:, col].astype(str))
            # Handle unseen labels
            known = set(le.classes_)
            vals = vals.map(lambda v: v if v in known else le.classes_[0]) \
                   if hasattr(vals, 'map') else \
                   np.array([v if v in known else le.classes_[0] for v in vals])
            out[:, i] = le.transform(vals)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.cols_)


def build_features(X_train, X_val, X_test, mode: str = "tree"):
    """
    Fit preprocessor on train, transform all splits.

    Args:
        mode: 'tree'  → label-encoded (LR, XGBoost)
              'nn'    → scaled + OHE (PyTorch)
    Returns:
        (X_tr, X_v, X_te, preprocessor)
    """
    prep = (make_tree_preprocessor() if mode == "tree"
            else make_nn_preprocessor())

    X_tr = prep.fit_transform(X_train)
    X_v  = prep.transform(X_val)
    X_te = prep.transform(X_test)

    print(f"  [{mode}] feature matrix: {X_tr.shape[1]} cols")
    return X_tr, X_v, X_te, prep
