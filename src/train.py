"""
train.py — Unified training entrypoint.

Usage:
    python src/train.py

Trains all three models:
  1. Logistic Regression (scikit-learn)
  2. XGBoost (GBM)
  3. PyTorch MLP (Focal Loss)
"""
import sys
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config        import DATA_FILE, OUTPUT_DIR
from data_pipeline import load_data, split, build_features, CAT_COLS, NUM_COLS
from models.baseline   import train_lr
from models.gbm_model  import train_xgb
from models.neural_net import train_mlp, predict_proba_mlp
from evaluate  import evaluate_model, save_metrics
from visualize import (plot_amount_distribution, plot_correlation_heatmap,
                       plot_mlp_history, plot_roc_pr_curves,
                       plot_model_comparison, plot_feature_importance)


def run():
    print("\n" + "="*55)
    print("  Financial Fraud Detection — Training Pipeline")
    print("="*55 + "\n")

    # ── Step 1: Load data ──────────────────────────────────────────────────
    print("► Loading data …")
    df = load_data(DATA_FILE)

    # ── Step 2: EDA plots ──────────────────────────────────────────────────
    print("\n► EDA visualisations …")
    plot_amount_distribution(df)
    plot_correlation_heatmap(df)

    # ── Step 3: Split ──────────────────────────────────────────────────────
    print("\n► Splitting dataset …")
    X_train, X_val, X_test, y_train, y_val, y_test = split(df)

    # ── Step 4: Preprocess — tree features (LR + XGB) ─────────────────────
    print("\n► Building tree features …")
    Xt_train, Xt_val, Xt_test, tree_prep = build_features(
        X_train, X_val, X_test, mode="tree")

    # ── Step 5: Preprocess — NN features (MLP) ────────────────────────────
    print("\n► Building NN features …")
    Xn_train, Xn_val, Xn_test, nn_prep = build_features(
        X_train, X_val, X_test, mode="nn")

    all_results = []
    model_probs  = {}

    # ── Step 6: Logistic Regression ───────────────────────────────────────
    print("\n► Training Logistic Regression …")
    t0 = time.time()
    lr_model = train_lr(Xt_train, y_train)
    lr_prob  = lr_model.predict_proba(Xt_test)[:, 1]
    print(f"  Done in {time.time()-t0:.1f}s")
    res_lr = evaluate_model("Logistic Reg", y_test, lr_prob)
    all_results.append(res_lr)
    model_probs["Logistic Reg"] = lr_prob

    # ── Step 7: XGBoost ───────────────────────────────────────────────────
    print("\n► Training XGBoost …")
    t0 = time.time()
    xgb_model = train_xgb(Xt_train, y_train, Xt_val, y_val)
    xgb_prob  = xgb_model.predict_proba(Xt_test)[:, 1]
    print(f"  Done in {time.time()-t0:.1f}s")
    res_xgb = evaluate_model("XGBoost", y_test, xgb_prob)
    all_results.append(res_xgb)
    model_probs["XGBoost"] = xgb_prob

    # ── Step 8: PyTorch MLP ───────────────────────────────────────────────
    print("\n► Training MLP (PyTorch) …")
    t0 = time.time()
    mlp_model, mlp_history = train_mlp(Xn_train, y_train, Xn_val, y_val)
    mlp_prob = predict_proba_mlp(mlp_model, Xn_test)
    print(f"  Done in {time.time()-t0:.1f}s")
    res_mlp = evaluate_model("MLP (PyTorch)", y_test, mlp_prob)
    all_results.append(res_mlp)
    model_probs["MLP (PyTorch)"] = mlp_prob

    # ── Step 9: Save metrics ──────────────────────────────────────────────
    save_metrics(all_results)

    # ── Step 10: Evaluation plots ─────────────────────────────────────────
    print("\n► Generating evaluation plots …")
    plot_mlp_history(mlp_history)
    plot_roc_pr_curves(model_probs, y_test)
    plot_model_comparison(all_results)

    # XGBoost feature names from tree pipeline
    tree_feature_names = NUM_COLS + CAT_COLS
    plot_feature_importance(xgb_model, tree_feature_names)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  ✓ All outputs saved to:", OUTPUT_DIR)
    print("="*55)

    print("\n  AUROC Summary:")
    for r in all_results:
        bar = "█" * int(r["auroc"] * 40)
        print(f"    {r['model']:<18} {r['auroc']:.4f}  {bar}")

    return all_results


if __name__ == "__main__":
    run()
