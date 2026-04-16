"""
neural_net.py — PyTorch MLP for fraud detection.

Key design choices:
  - BatchNorm + Dropout for regularisation
  - Focal Loss to down-weight easy negatives in highly imbalanced data
  - tqdm epoch progress bar
  - Returns best-val-loss checkpoint
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MLP_PARAMS, OUTPUT_DIR, RANDOM_STATE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model Architecture ─────────────────────────────────────────────────────

class FraudMLP(nn.Module):
    """
    Multi-layer Perceptron with BatchNorm, Dropout, and GELU activations.

    Architecture:
        input → [Linear → BatchNorm → GELU → Dropout] × n_layers → Linear(1)
    """
    def __init__(self, in_features: int, hidden_dims: list, dropout: float):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))   # sigmoid applied in loss
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ── Focal Loss ─────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Binary Focal Loss: FL(p) = -alpha * (1-p)^gamma * log(p)

    Penalises easy negatives less, focusing training on hard positives.
    Perfect for highly imbalanced fraud data.

    Args:
        alpha: Weighting factor for the rare positive class.
        gamma: Focusing exponent (0 = BCE, >0 = focal).
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce  = nn.functional.binary_cross_entropy_with_logits(
                    logits, targets, reduction="none")
        probs = torch.sigmoid(logits).detach()
        pt    = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


# ── Training / Inference ───────────────────────────────────────────────────

def _to_loader(X: np.ndarray, y: np.ndarray, batch_size: int,
               shuffle: bool) -> DataLoader:
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    return DataLoader(TensorDataset(Xt, yt),
                      batch_size=batch_size, shuffle=shuffle)


def train_mlp(X_train: np.ndarray, y_train: np.ndarray,
              X_val:   np.ndarray, y_val:   np.ndarray):
    """
    Train FraudMLP with Focal Loss.

    Returns:
        model : Best checkpoint (lowest val loss)
        history: dict of train/val losses per epoch
    """
    torch.manual_seed(RANDOM_STATE)
    p = MLP_PARAMS

    in_features = X_train.shape[1]
    model = FraudMLP(in_features, p["hidden_dims"], p["dropout"]).to(DEVICE)

    criterion = FocalLoss(alpha=p["focal_alpha"], gamma=p["focal_gamma"])
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=p["lr"], weight_decay=p["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=p["epochs"])

    train_loader = _to_loader(X_train, y_train, p["batch_size"], shuffle=True)
    val_loader   = _to_loader(X_val,   y_val,   p["batch_size"], shuffle=False)

    best_val_loss = float("inf")
    best_weights  = None
    history       = {"train_loss": [], "val_loss": []}

    for epoch in tqdm(range(1, p["epochs"] + 1), desc="MLP Training"):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        t_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * len(yb)

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
                v_loss += criterion(model(Xb), yb).item() * len(yb)

        t_loss /= len(y_train)
        v_loss /= len(y_val)
        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_weights  = copy.deepcopy(model.state_dict())

        scheduler.step()

    model.load_state_dict(best_weights)
    print(f"\n  MLP best val loss: {best_val_loss:.6f}")
    return model, history


@torch.no_grad()
def predict_proba_mlp(model: FraudMLP, X: np.ndarray,
                      batch_size: int = 1024) -> np.ndarray:
    """Return fraud probability scores for each sample."""
    model.eval()
    Xt     = torch.tensor(X, dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt), batch_size=batch_size)
    probs  = []
    for (Xb,) in loader:
        probs.append(torch.sigmoid(model(Xb.to(DEVICE))).cpu().numpy())
    return np.concatenate(probs)
