"""
Phase 3 runner (Transformer) — same flashcards/splits as the LSTM, different model.

Run:  ./.venv/bin/python notebooks/03b_phase3_transformer.py
Outputs:
    results/03b_transformer_test_preds.png / .csv
Uses the identical data pipeline as the LSTM so the two are directly comparable.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deep import (  # noqa: E402
    TransformerForecaster, build_windows, make_forward_vol_target, predict,
    standardize, time_split, train_model, set_seed,
)

LOOKBACK = 21
HORIZON = 21


def main() -> None:
    set_seed(42)
    df = pd.read_csv(PROJECT_ROOT / "data" / "spy_dataset.csv", index_col="date", parse_dates=True)
    returns = df["log_return"]
    realized = df[[c for c in df.columns if c.startswith("realized_vol")][0]]

    features = pd.DataFrame({"log_return": returns, "realized_vol": realized})
    target = make_forward_vol_target(returns, horizon=HORIZON)

    w = build_windows(features, target, lookback=LOOKBACK)
    split = time_split(w, train_frac=0.70, val_frac=0.15, purge=HORIZON)
    scaled, _ = standardize(split)

    model = TransformerForecaster(n_features=w.X.shape[-1], seq_len=LOOKBACK,
                                  d_model=32, nhead=4, num_layers=2, dropout=0.1)
    hist = train_model(model, scaled, epochs=300, lr=1e-3, batch_size=64, patience=25)

    yhat = predict(model, scaled.Xte)
    test = pd.DataFrame({"actual": scaled.yte, "transformer": yhat}, index=scaled.dte)
    test.index.name = "date"
    test.to_csv(PROJECT_ROOT / "results" / "03b_transformer_test_preds.csv")

    rmse = float(np.sqrt(np.mean((test["actual"] - test["transformer"]) ** 2)))
    print(f"Best val loss (MSE): {hist['best_val']:.6f}  (stopped epoch {hist['stopped_epoch']})")
    print(f"Transformer test RMSE: {rmse:.4f}")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(test.index, test["actual"], color="black", lw=1.3, label="actual forward vol")
    ax.plot(test.index, test["transformer"], color="#e67e22", lw=1.0, label="Transformer prediction")
    ax.set_title("Transformer forecast vs. actual forward volatility — sealed TEST set")
    ax.set_ylabel("annualized volatility"); ax.set_xlabel("date"); ax.legend()
    fig.tight_layout(); fig.savefig(PROJECT_ROOT / "results" / "03b_transformer_test_preds.png", dpi=120)
    plt.close(fig)
    print("Saved: results/03b_transformer_test_preds.png, .csv")


if __name__ == "__main__":
    main()
