"""
generate_data.py — Synthetic financial transaction dataset.

Generates realistic, imbalanced transaction records with engineered
fraud signals (high-amount night purchases, unusual device/merchant combos).
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DATA_DIR, DATA_FILE, N_SAMPLES, FRAUD_RATE, RANDOM_STATE


def generate(n: int = N_SAMPLES, fraud_rate: float = FRAUD_RATE,
             seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    n_fraud  = int(n * fraud_rate)
    n_legit  = n - n_fraud

    # ── Legitimate transactions ────────────────────────────────────────────
    legit = pd.DataFrame({
        "amount":           rng.lognormal(mean=3.5, sigma=1.2, size=n_legit).round(2),
        "hour":             rng.integers(6, 22, size=n_legit),          # daytime
        "day_of_week":      rng.integers(0, 7,  size=n_legit),
        "merchant_cat":     rng.choice(["grocery","gas","dining","retail",
                                        "travel","health","online"], size=n_legit,
                                       p=[0.25,0.15,0.20,0.20,0.05,0.10,0.05]),
        "device_type":      rng.choice(["card","mobile","web"], size=n_legit,
                                       p=[0.60, 0.30, 0.10]),
        "country":          rng.choice(["US","US","US","CA","UK"], size=n_legit),
        "n_transactions_1h":rng.integers(0, 4, size=n_legit),
        "n_transactions_24h":rng.integers(1, 15, size=n_legit),
        "avg_amount_7d":    rng.lognormal(3.2, 1.0, size=n_legit).round(2),
        "is_new_merchant":  rng.choice([0, 1], size=n_legit, p=[0.85, 0.15]),
        "is_international": rng.choice([0, 1], size=n_legit, p=[0.92, 0.08]),
        "label":            0,
    })

    # ── Fraudulent transactions (inject anomalous signals) ─────────────────
    fraud = pd.DataFrame({
        "amount":           rng.lognormal(mean=5.5, sigma=1.5, size=n_fraud).round(2),
        "hour":             rng.choice(list(range(0, 6)) + list(range(22, 24)),
                                       size=n_fraud),                   # night
        "day_of_week":      rng.integers(0, 7, size=n_fraud),
        "merchant_cat":     rng.choice(["online","travel","retail"], size=n_fraud,
                                       p=[0.50, 0.30, 0.20]),
        "device_type":      rng.choice(["web","mobile"], size=n_fraud,
                                       p=[0.55, 0.45]),
        "country":          rng.choice(["US","NG","RU","BR","CN"], size=n_fraud,
                                       p=[0.30, 0.20, 0.20, 0.15, 0.15]),
        "n_transactions_1h":rng.integers(3, 15, size=n_fraud),
        "n_transactions_24h":rng.integers(10, 50, size=n_fraud),
        "avg_amount_7d":    rng.lognormal(2.5, 0.8, size=n_fraud).round(2),
        "is_new_merchant":  rng.choice([0, 1], size=n_fraud, p=[0.30, 0.70]),
        "is_international": rng.choice([0, 1], size=n_fraud, p=[0.40, 0.60]),
        "label":            1,
    })

    df = (pd.concat([legit, fraud], ignore_index=True)
            .sample(frac=1, random_state=seed)
            .reset_index(drop=True))

    # ── Derived features ───────────────────────────────────────────────────
    df["amount_to_avg_ratio"] = (df["amount"] / (df["avg_amount_7d"] + 1)).round(4)
    df["is_night"]            = df["hour"].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
    df["velocity_score"]      = df["n_transactions_1h"] * 3 + df["n_transactions_24h"]

    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(DATA_FILE, index=False)
    fraud_count = df["label"].sum()
    print(f"✓ Dataset saved → {DATA_FILE}")
    print(f"  Rows: {len(df):,}  |  Fraud: {fraud_count:,} ({100*fraud_count/len(df):.2f}%)")
    print(df.head(3).to_string())
