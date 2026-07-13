"""
Phase 4 runner — the honest head-to-head.

Puts every model on the SAME forward-looking target (vol over the next 21 days) and the SAME
sealed test dates (the deep models' test period), then scores them with RMSE / MAE / QLIKE /
directional accuracy.

Competitors:
    naive_rw    — tomorrow's vol = today's vol
    naive_mean  — trailing 1-year average vol
    GARCH, GJR, EGARCH  — classical (forecast avg variance over next 21 days, walk-forward)
    LSTM, Transformer   — deep models (predictions saved in Phase 3)

Run:  ./.venv/bin/python notebooks/04_phase4_evaluate.py
Outputs:
    results/04_scoreboard.csv
    results/04_model_comparison.png   — actual vs key models over the test set
    results/04_metrics_bars.png       — RMSE & QLIKE bar charts
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.deep import make_forward_vol_target  # noqa: E402
from src.evaluate import naive_random_walk, naive_rolling_mean, score_all  # noqa: E402
from src.garch import walk_forward_forecast  # noqa: E402

HORIZON = 21


def main() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "spy_dataset.csv", index_col="date", parse_dates=True)
    returns = df["log_return"]
    realized = df[[c for c in df.columns if c.startswith("realized_vol")][0]]

    # The ground-truth target and the sealed test dates come from the deep-model run.
    lstm = pd.read_csv(PROJECT_ROOT / "results" / "03_lstm_test_preds.csv",
                       index_col="date", parse_dates=True)
    trans = pd.read_csv(PROJECT_ROOT / "results" / "03b_transformer_test_preds.csv",
                        index_col="date", parse_dates=True)
    test_dates = lstm.index
    actual = lstm["actual"]  # forward 21-day realized vol, indexed by prediction day t

    # --- naive baselines, aligned to prediction day t ---
    rw = naive_random_walk(realized).reindex(test_dates)
    mean = naive_rolling_mean(realized, window=252).reindex(test_dates)

    # --- GARCH family: forecast avg vol over next 21 days, walk-forward, indexed at day t ---
    garch_start = "2023-01-01"  # warm-up before the test window
    preds = {"naive_rw": rw, "naive_mean": mean}
    for m in ["GARCH", "GJR", "EGARCH"]:
        print(f"Walk-forward {m} (horizon={HORIZON}) ...")
        fc = walk_forward_forecast(returns, test_start=garch_start, model=m, dist="normal",
                                   horizon=HORIZON, index_at_prediction_day=True)
        preds[m] = fc.reindex(test_dates)

    preds["LSTM"] = lstm["lstm"]
    preds["Transformer"] = trans["transformer"]

    # --- score everyone; current_vol (today's realized) is the reference for direction ---
    board = score_all(actual, preds, current_vol=realized.reindex(test_dates))
    board.to_csv(PROJECT_ROOT / "results" / "04_scoreboard.csv")
    print("\n================ SCOREBOARD (sorted by RMSE, best first) ================")
    print(board.round(4).to_string())
    print(f"\nTest period: {test_dates.min().date()} -> {test_dates.max().date()}  (n={len(test_dates)})")

    # --- plot 1: actual vs a readable subset of models ---
    combined = pd.DataFrame({"actual": actual, **{k: v.reindex(test_dates) for k, v in preds.items()}})
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(combined.index, combined["actual"], color="black", lw=1.6, label="actual", zorder=5)
    for col, c in {"naive_rw": "#7f8c8d", "GARCH": "#2980b9",
                   "LSTM": "#8e44ad", "Transformer": "#e67e22"}.items():
        ax.plot(combined.index, combined[col], lw=1.0, alpha=0.85, color=c, label=col)
    ax.set_title("Head-to-head: forward-volatility forecasts vs. actual (sealed test set)")
    ax.set_ylabel("annualized volatility"); ax.set_xlabel("date"); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(PROJECT_ROOT / "results" / "04_model_comparison.png", dpi=120)
    plt.close(fig)

    # --- plot 2: metric bar charts (RMSE and QLIKE) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    board_sorted = board.sort_values("RMSE")
    axes[0].barh(board_sorted.index, board_sorted["RMSE"], color="#34495e")
    axes[0].set_title("RMSE (lower = better)"); axes[0].invert_yaxis()
    board_q = board.sort_values("QLIKE")
    axes[1].barh(board_q.index, board_q["QLIKE"], color="#c0392b")
    axes[1].set_title("QLIKE (lower = better)"); axes[1].invert_yaxis()
    fig.tight_layout(); fig.savefig(PROJECT_ROOT / "results" / "04_metrics_bars.png", dpi=120)
    plt.close(fig)
    print("Saved: results/04_scoreboard.csv, 04_model_comparison.png, 04_metrics_bars.png")


if __name__ == "__main__":
    main()
