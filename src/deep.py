"""
deep.py — Phase 3: deep-learning challengers (LSTM now, Transformer added later).

The pipeline, in order:
  1. make_forward_vol_target  — build the "answer" for each day: how stormy the NEXT
                                `horizon` days turn out to be (annualized). Forward-looking.
  2. build_windows            — slide a `lookback`-day window to make input/answer pairs
                                (the "flashcards"). This is the supervised framing.
  3. time_split               — split flashcards into train / val / test IN TIME ORDER,
                                with a purge gap so answers can't leak across the boundary.
  4. standardize              — scale features using TRAIN statistics only (no peeking).
  5. LSTMForecaster + train   — the model and its training loop (early stopping on val).

Everything here is written to avoid look-ahead bias: features for day t use only data up
to day t, and the train/val/test boundaries are time-ordered and purged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

TRADING_DAYS_PER_YEAR = 252


def set_seed(seed: int = 42) -> None:
    """Make training reproducible (same result every run)."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Target: forward realized volatility
# ---------------------------------------------------------------------------
def make_forward_vol_target(returns: pd.Series, horizon: int = 21) -> pd.Series:
    """
    For each day t, compute the annualized volatility of the NEXT `horizon` daily returns
    (days t+1 .. t+horizon). This is what we're forecasting: "how stormy will the coming
    ~month be?" It is genuinely unknown at day t, so predicting it is a real forecast.

    Implementation note: a trailing rolling std, then shifted back by `horizon`, turns a
    backward-looking window into a forward-looking one aligned to the prediction day t.
    """
    fwd_std = returns.rolling(horizon).std().shift(-horizon)  # std of t+1..t+horizon at day t
    target = fwd_std * np.sqrt(TRADING_DAYS_PER_YEAR)
    target.name = f"fwd_vol_{horizon}d_ann"
    return target


# ---------------------------------------------------------------------------
# 2. Windowing: turn the time series into supervised (X, y) flashcards
# ---------------------------------------------------------------------------
@dataclass
class WindowedData:
    X: np.ndarray          # shape (n_samples, lookback, n_features)
    y: np.ndarray          # shape (n_samples,)
    dates: pd.DatetimeIndex  # the prediction day t for each sample


def build_windows(
    features: pd.DataFrame,
    target: pd.Series,
    lookback: int = 21,
) -> WindowedData:
    """
    Slide a `lookback`-day window across the data. Each sample is:
        X = the last `lookback` days of features, up to and including day t
        y = the forward-vol target measured at day t
    Only rows where both the full window and the target exist are kept.
    """
    df = features.join(target).dropna()
    feat_cols = list(features.columns)
    feat = df[feat_cols].values
    tgt = df[target.name].values
    dates = df.index

    X, y, d = [], [], []
    for i in range(lookback - 1, len(df)):
        X.append(feat[i - lookback + 1 : i + 1])  # window ending at day i (inclusive)
        y.append(tgt[i])
        d.append(dates[i])
    return WindowedData(np.array(X, dtype=np.float32), np.array(y, dtype=np.float32),
                        pd.DatetimeIndex(d))


# ---------------------------------------------------------------------------
# 3. Time-ordered split with a purge gap (no shuffling, no leakage)
# ---------------------------------------------------------------------------
@dataclass
class SplitData:
    Xtr: np.ndarray; ytr: np.ndarray; dtr: pd.DatetimeIndex
    Xva: np.ndarray; yva: np.ndarray; dva: pd.DatetimeIndex
    Xte: np.ndarray; yte: np.ndarray; dte: pd.DatetimeIndex


def time_split(w: WindowedData, train_frac=0.70, val_frac=0.15, purge=21) -> SplitData:
    """
    Split flashcards in TIME ORDER into train / val / test. `purge` drops a handful of
    samples at each boundary so a forward-looking target from one split can't overlap the
    next split's inputs (belt-and-suspenders against leakage).
    """
    n = len(w.X)
    tr_end = int(n * train_frac)
    va_end = int(n * (train_frac + val_frac))

    tr = slice(0, tr_end - purge)
    va = slice(tr_end, va_end - purge)
    te = slice(va_end, n)
    return SplitData(
        w.X[tr], w.y[tr], w.dates[tr],
        w.X[va], w.y[va], w.dates[va],
        w.X[te], w.y[te], w.dates[te],
    )


# ---------------------------------------------------------------------------
# 4. Standardize features using TRAIN statistics only
# ---------------------------------------------------------------------------
def standardize(s: SplitData) -> tuple[SplitData, dict]:
    """
    Subtract mean and divide by std, per feature, using ONLY the training data's stats.
    Using val/test stats would leak future information into the scaling.
    """
    mean = s.Xtr.reshape(-1, s.Xtr.shape[-1]).mean(axis=0)
    std = s.Xtr.reshape(-1, s.Xtr.shape[-1]).std(axis=0) + 1e-8

    def scale(X):
        return (X - mean) / std

    scaled = SplitData(scale(s.Xtr), s.ytr, s.dtr,
                       scale(s.Xva), s.yva, s.dva,
                       scale(s.Xte), s.yte, s.dte)
    return scaled, {"mean": mean, "std": std}


# ---------------------------------------------------------------------------
# 5. The LSTM model + training loop
# ---------------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    """
    A small LSTM that reads the `lookback`-day feature window and outputs one number:
    the predicted forward volatility. Softplus at the end keeps the prediction positive
    (volatility can never be negative).
    """
    def __init__(self, n_features: int, hidden: int = 32, num_layers: int = 1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=num_layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)         # out: (batch, lookback, hidden)
        last = out[:, -1, :]          # take the final time step's memory
        return nn.functional.softplus(self.head(last)).squeeze(-1)


def train_model(
    model: nn.Module,
    s: SplitData,
    epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 64,
    patience: int = 20,
    seed: int = 42,
) -> dict:
    """
    Train with the Adam optimizer, MSE loss, and EARLY STOPPING on the validation set:
    if validation loss doesn't improve for `patience` epochs, stop and keep the best model.
    This prevents overfitting (memorizing the training data instead of learning the pattern).
    """
    set_seed(seed)
    Xtr = torch.tensor(s.Xtr); ytr = torch.tensor(s.ytr)
    Xva = torch.tensor(s.Xva); yva = torch.tensor(s.yva)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val = float("inf"); best_state = None; wait = 0
    history = {"train": [], "val": []}
    n = len(Xtr)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)  # shuffle order of TRAINING samples only (fine to do)
        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred = model(Xtr[idx])
            loss = loss_fn(pred, ytr[idx])
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(idx)
        history["train"].append(epoch_loss / n)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        history["val"].append(val_loss)

        if val_loss < best_val - 1e-9:
            best_val = val_loss; best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val"] = best_val
    history["stopped_epoch"] = epoch
    return history


class TransformerForecaster(nn.Module):
    """
    A small Transformer encoder that reads the whole `lookback`-day window at once and uses
    self-ATTENTION to weigh which past days matter most for the forecast.

    Pieces:
      - input_proj: lift each day's features up to `d_model` numbers the attention works on.
      - pos_emb: a learned POSITIONAL ENCODING so the model knows the order of the days
                 (attention itself is order-blind).
      - encoder: the attention layers.
      - head: pool across days (mean) -> one positive number (softplus) = predicted vol.
    """
    def __init__(self, n_features: int, seq_len: int, d_model: int = 32,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        # learned position tags, one per day in the window
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.input_proj(x) + self.pos_emb        # (batch, seq_len, d_model)
        h = self.encoder(h)                          # attention across the window
        pooled = h.mean(dim=1)                        # average over the days
        return nn.functional.softplus(self.head(pooled)).squeeze(-1)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.tensor(X)).numpy()
