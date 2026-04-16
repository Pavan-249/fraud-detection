"""
visualize.py — All matplotlib/seaborn plots for the fraud detection project.

Plots produced:
  1. EDA: Amount distribution (fraud vs. legit)
  2. EDA: Correlation heatmap
  3. Training: MLP loss curves
  4. Eval: ROC curves overlay (all 3 models)
  5. Eval: PR curves overlay (all 3 models)
  6. Eval: Performance comparison bar chart
  7. Eval: XGBoost feature importance
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUTPUT_DIR

# ── Aesthetic theme ────────────────────────────────────────────────────────
PALETTE    = {"Logistic Reg": "#4FC3F7", "XGBoost": "#FF7043", "MLP (PyTorch)": "#A5D6A7"}
FRAUD_CLR  = "#EF5350"
LEGIT_CLR  = "#42A5F5"
BG         = "#0F1117"
FG         = "#E2E8F0"
GRID_CLR   = "#1E2533"

def _style():
    plt.rcParams.update({
        "figure.facecolor":  BG,
        "axes.facecolor":    BG,
        "axes.edgecolor":    GRID_CLR,
        "axes.labelcolor":   FG,
        "xtick.color":       FG,
        "ytick.color":       FG,
        "text.color":        FG,
        "grid.color":        GRID_CLR,
        "grid.linestyle":    "--",
        "grid.alpha":        0.4,
        "font.family":       "DejaVu Sans",
        "legend.facecolor":  "#161B22",
        "legend.edgecolor":  GRID_CLR,
    })

_style()


# ── 1. EDA: Amount distribution ───────────────────────────────────────────

def plot_amount_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Transaction Amount Distribution — Fraud vs. Legitimate",
                 color=FG, fontsize=14, y=1.02)

    for ax, log in zip(axes, [False, True]):
        data_legit = df.loc[df["label"]==0, "amount"]
        data_fraud = df.loc[df["label"]==1, "amount"]
        if log:
            data_legit = np.log1p(data_legit)
            data_fraud = np.log1p(data_fraud)
        ax.hist(data_legit, bins=80, alpha=0.7, color=LEGIT_CLR, label="Legitimate",
                density=True)
        ax.hist(data_fraud, bins=80, alpha=0.7, color=FRAUD_CLR, label="Fraud",
                density=True)
        ax.set_xlabel("log(1+amount)" if log else "Amount ($)", color=FG)
        ax.set_ylabel("Density", color=FG)
        ax.set_title(("Log " if log else "") + "Amount", color=FG)
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    out = OUTPUT_DIR / "eda_amount_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✓ {out.name}")


# ── 2. EDA: Correlation heatmap ───────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame):
    num_cols = ["amount","hour","day_of_week","n_transactions_1h",
                "n_transactions_24h","avg_amount_7d","is_new_merchant",
                "is_international","amount_to_avg_ratio","is_night",
                "velocity_score","label"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                linewidths=0.5, linecolor=GRID_CLR, ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix", color=FG, fontsize=14)
    plt.tight_layout()
    out = OUTPUT_DIR / "eda_correlation_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✓ {out.name}")


# ── 3. MLP training curves ────────────────────────────────────────────────

def plot_mlp_history(history: dict):
    fig, ax = plt.subplots(figsize=(9, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], color="#4FC3F7", lw=2, label="Train Loss")
    ax.plot(epochs, history["val_loss"],   color="#FF7043", lw=2, label="Val Loss",
            linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal Loss")
    ax.set_title("MLP Training Curve (Focal Loss)", color=FG, fontsize=13)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    out = OUTPUT_DIR / "mlp_training_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✓ {out.name}")


# ── 4 & 5. ROC + PR curves ────────────────────────────────────────────────

def plot_roc_pr_curves(model_probs: dict, y_true: np.ndarray):
    """
    Args:
        model_probs: {"Model Name": y_prob_array, ...}
        y_true     : ground-truth labels
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for name, y_prob in model_probs.items():
        clr = PALETTE.get(name, "#FFFFFF")

        # ROC
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auroc = auc(fpr, tpr)
        ax1.plot(fpr, tpr, color=clr, lw=2.5,
                 label=f"{name}  (AUROC={auroc:.3f})")

        # PR
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap = auc(rec, prec)
        ax2.plot(rec, prec, color=clr, lw=2.5,
                 label=f"{name}  (AP={ap:.3f})")

    # Baseline random
    ax1.plot([0,1],[0,1], color="#555", lw=1, linestyle=":")
    base_pr = y_true.mean()
    ax2.axhline(base_pr, color="#555", lw=1, linestyle=":", label=f"Random ({base_pr:.3f})")

    for ax, (xl, yl, ttl) in zip([ax1, ax2], [
        ("False Positive Rate", "True Positive Rate", "ROC Curves"),
        ("Recall",              "Precision",           "Precision–Recall Curves"),
    ]):
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(ttl, color=FG, fontsize=13)
        ax.legend(fontsize=8.5)
        ax.grid(True)
        ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.05])

    plt.suptitle("Model Comparison — ROC & PR Curves", color=FG, fontsize=14, y=1.02)
    plt.tight_layout()
    out = OUTPUT_DIR / "roc_pr_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✓ {out.name}")


# ── 6. Performance bar chart ──────────────────────────────────────────────

def plot_model_comparison(all_results: list):
    metrics  = ["auroc", "avg_precision", "f1", "precision", "recall"]
    labels   = ["AUROC", "Avg Precision", "F1", "Precision", "Recall"]
    n_models = len(all_results)
    x        = np.arange(len(metrics))
    width    = 0.22

    fig, ax = plt.subplots(figsize=(13, 6))
    for i, res in enumerate(all_results):
        vals = [res[m] for m in metrics]
        clr  = list(PALETTE.values())[i % len(PALETTE)]
        bars = ax.bar(x + i * width, vals, width, label=res["model"],
                      color=clr, alpha=0.88, edgecolor=BG, linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=FG)

    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", color=FG, fontsize=14)
    ax.legend()
    ax.grid(True, axis="y")
    plt.tight_layout()
    out = OUTPUT_DIR / "model_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✓ {out.name}")


# ── 7. XGBoost feature importance ────────────────────────────────────────

def plot_feature_importance(xgb_model, feature_names: list):
    import xgboost as xgb
    scores = xgb_model.get_booster().get_score(importance_type="gain")
    # Map feature indices (f0, f1, ...) to names
    mapped = {}
    for k, v in scores.items():
        idx = int(k.replace("f",""))
        if idx < len(feature_names):
            mapped[feature_names[idx]] = v

    sorted_items = sorted(mapped.items(), key=lambda x: x[1], reverse=True)[:15]
    names, vals  = zip(*sorted_items) if sorted_items else ([], [])

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(vals)))
    bars   = ax.barh(names[::-1], vals[::-1], color=colors, edgecolor=BG)
    ax.set_xlabel("Gain")
    ax.set_title("XGBoost Feature Importance (Gain)", color=FG, fontsize=13)
    ax.grid(True, axis="x")
    for bar, v in zip(bars, vals[::-1]):
        ax.text(bar.get_width() + max(vals) * 0.01, bar.get_y() + bar.get_height()/2,
                f"{v:.0f}", va="center", fontsize=8, color=FG)
    plt.tight_layout()
    out = OUTPUT_DIR / "xgb_feature_importance.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✓ {out.name}")
