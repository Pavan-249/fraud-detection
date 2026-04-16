# 🔍 Financial Fraud Detection

A complete, end-to-end ML project demonstrating **three model families** side-by-side on a realistic, imbalanced fraud detection dataset.

---

## Models

| Model | Library | Imbalance Handling |
|-------|---------|-------------------|
| Logistic Regression | `scikit-learn` | `class_weight='balanced'` |
| Gradient Boosting (XGBoost) | `xgboost` | `scale_pos_weight` + early stopping |
| MLP Neural Network | `PyTorch` | **Focal Loss** (α=0.25, γ=2) |

---

## Project Structure

```
fraud_detection/
├── data/
│   ├── generate_data.py       # Synthetic dataset generator
│   └── transactions.csv       # Generated (auto-created)
├── src/
│   ├── config.py              # All hyperparameters & paths
│   ├── data_pipeline.py       # Feature engineering + splits
│   ├── evaluate.py            # AUROC, F1, PR metrics
│   ├── visualize.py           # matplotlib / seaborn plots
│   ├── train.py               # Unified training script
│   └── models/
│       ├── baseline.py        # Logistic Regression
│       ├── gbm_model.py       # XGBoost
│       └── neural_net.py      # PyTorch MLP w/ Focal Loss
├── outputs/                   # Saved plots + metrics.json
├── run_all.py                 # ← One-click entry point
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic dataset
python data/generate_data.py

# 3. Train all models + generate plots
python run_all.py
```

---

## Dataset

- **100,000** synthetic transactions, **~2% fraud** (realistic imbalance)
- **Features engineered**:
  - `amount`, `hour`, `day_of_week`, `merchant_cat`, `device_type`, `country`
  - `n_transactions_1h`, `n_transactions_24h` — **velocity features**
  - `amount_to_avg_ratio`, `is_night`, `velocity_score` — **derived signals**
- Fraud signals: large night-time transactions, high velocity, unusual countries, new merchants

---

## Outputs (`outputs/`)

| File | Description |
|------|-------------|
| `eda_amount_distribution.png` | Amount histogram: fraud vs. legit |
| `eda_correlation_heatmap.png` | Feature correlation matrix |
| `mlp_training_curve.png` | Focal loss per epoch (train vs. val) |
| `roc_pr_curves.png` | ROC + PR curves for all 3 models |
| `model_comparison.png` | Bar chart: AUROC, F1, Precision, Recall |
| `xgb_feature_importance.png` | Top-15 features by gain |
| `metrics.json` | All numeric results (parseable) |

---

## Key Design Choices

### Class Imbalance (2% fraud)
Each model handles imbalance differently — a core real-world challenge:
- **LR**: `class_weight='balanced'` scales gradient inversely to class frequency
- **XGBoost**: `scale_pos_weight = n_legit / n_fraud` (~49) up-weights positive errors
- **MLP**: Focal Loss reduces contribution of easy negative samples

### Focal Loss (PyTorch)
```
FL(p) = -α · (1 - p)^γ · log(p)
```
γ=2 forces the model to focus training on hard, misclassified fraud cases.

### Evaluation Metrics
Standard accuracy is **misleading** at 2% imbalance (98% by predicting all-negative).
We use:
- **AUROC** — threshold-independent discrimination ability
- **Average Precision** — area under PR curve, imbalance-sensitive
- **F1 @ optimal threshold** — harmonic mean of precision/recall

---

## Extending the Project

- **SMOTE**: add `imbalanced-learn` oversampling in `data_pipeline.py`
- **SHAP**: `import shap; shap.TreeExplainer(xgb_model)` for interpretability
- **Hyperparameter tuning**: drop-in `optuna` with `train_xgb` / `train_mlp`
- **Real data**: swap `generate_data.py` for [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
