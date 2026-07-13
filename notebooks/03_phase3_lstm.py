"""
Phase 3 runner (LSTM) — build flashcards, split by time, train, evaluate on the test set.

Run:  ./.venv/bin/python notebooks/03_phase3_lstm.py
Outputs:
    results/03_lstm_training.png     — train vs. validation loss curve
    results/03_lstm_test_preds.png   — LSTM predictions vs. actual on the sealed test set
    results/03_lstm_test_preds.csv   — the test-set predictions (for Phase 4 scoring)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deep import (  # noqa: E402
    LSTMForecaster, build_windows, make_forward_vol_target, predict,
    standardize, time_split, set_seed,
)

LOOKBACK = 21
HORIZON = 21


def main() -> None:
    set_seed(42)
    df = pd.read_csv(PROJECT_ROOT / "data" / "spy_dataset.csv", index_col="date", parse_dates=True)
    returns = df["log_return"]
    realized = df[[c for c in df.columns if c.startswith("realized_vol")][0]]

    # Features available at day t: the day's return and its recent realized vol.
    features = pd.DataFrame({"log_return": returns, "realized_vol": realized})
    target = make_forward_vol_target(returns, horizon=HORIZON)

    w = build_windows(features, target, lookback=LOOKBACK)
    split = time_split(w, train_frac=0.70, val_frac=0.15, purge=HORIZON)
    scaled, _ = standardize(split)
    print(f"Flashcards — train:{len(scaled.Xtr)}  val:{len(scaled.Xva)}  test:{len(scaled.Xte)}")
    print(f"Test period: {scaled.dte.min().date()} -> {scaled.dte.max().date()}")

    model = LSTMForecaster(n_features=w.X.shape[-1], hidden=32, num_layers=1)
    hist = train_model_and_report(model, scaled)

    # Predict on the sealed test set.
    yhat = predict(model, scaled.Xte)
    test = pd.DataFrame({"actual": scaled.yte, "lstm": yhat}, index=scaled.dte)
    test.index.name = "date"
    test.to_csv(PROJECT_ROOT / "results" / "03_lstm_test_preds.csv")

    rmse = float(np.sqrt(np.mean((test["actual"] - test["lstm"]) ** 2)))
    print(f"Best val loss (MSE): {hist['best_val']:.6f}  (stopped epoch {hist['stopped_epoch']})")
    print(f"Test RMSE (annualized vol units): {rmse:.4f}")

    # Plot 1 — training curve.
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(hist["train"], label="train loss")
    ax.plot(hist["val"], label="validation loss")
    ax.set_title("LSTM training — loss over epochs (early-stopped at best val)")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE loss"); ax.legend()
    fig.tight_layout(); fig.savefig(PROJECT_ROOT / "results" / "03_lstm_training.png", dpi=120)
    plt.close(fig)

    # Plot 2 — predictions vs actual on the test set.
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(test.index, test["actual"], color="black", lw=1.3, label="actual forward vol")
    ax.plot(test.index, test["lstm"], color="#8e44ad", lw=1.0, label="LSTM prediction")
    ax.set_title("LSTM forecast vs. actual forward volatility — sealed TEST set (never trained on)")
    ax.set_ylabel("annualized volatility"); ax.set_xlabel("date"); ax.legend()
    fig.tight_layout(); fig.savefig(PROJECT_ROOT / "results" / "03_lstm_test_preds.png", dpi=120)
    plt.close(fig)
    print("Saved: results/03_lstm_training.png, 03_lstm_test_preds.png, 03_lstm_test_preds.csv")


def train_model_and_report(model, scaled):
    from src.deep import train_model
    return train_model(model, scaled, epochs=300, lr=1e-3, batch_size=64, patience=25)


if __name__ == "__main__":
    main()
