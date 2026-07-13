"""
Phase 2 runner — honest out-of-sample GARCH forecasting via walk-forward.

Fits GARCH(1,1), GJR-GARCH, and EGARCH, rolling forward one day at a time over a test
period, and compares each model's 1-day-ahead volatility forecast to realized volatility.

Run:  ./.venv/bin/python notebooks/02_phase2_garch.py
Outputs:
    results/02_garch_walkforward.csv   — forecasts from all three models + realized vol
    results/02_garch_vs_realized.png   — visual comparison over the test period
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.garch import walk_forward_forecast  # noqa: E402

TEST_START = "2018-01-01"   # everything before this is the initial training window
MODELS = ["GARCH", "GJR", "EGARCH"]


def main() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "spy_dataset.csv", index_col="date", parse_dates=True)
    returns = df["log_return"]
    realized = df[[c for c in df.columns if c.startswith("realized_vol")][0]]

    out = pd.DataFrame({"realized_vol": realized})
    for m in MODELS:
        print(f"Walk-forward forecasting with {m} ...")
        fc = walk_forward_forecast(returns, test_start=TEST_START, model=m, dist="normal")
        out[f"garch_{m.lower()}"] = fc

    # keep only the out-of-sample test rows where we have forecasts
    out = out.loc[out.index >= TEST_START].dropna()
    out.to_csv(PROJECT_ROOT / "results" / "02_garch_walkforward.csv")
    print(f"\nTest rows: {len(out)}  |  {out.index.min().date()} -> {out.index.max().date()}")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(out.index, out["realized_vol"], color="black", lw=1.3, label="realized vol (21d, actual)")
    colors = {"garch_garch": "#2980b9", "garch_gjr": "#27ae60", "garch_egarch": "#c0392b"}
    for col, c in colors.items():
        ax.plot(out.index, out[col], lw=0.9, alpha=0.85, color=c, label=col.replace("garch_", "GARCH-").upper())
    ax.set_title("Out-of-sample GARCH volatility forecasts vs. realized volatility (walk-forward)")
    ax.set_ylabel("annualized volatility")
    ax.set_xlabel("date")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "results" / "02_garch_vs_realized.png", dpi=120)
    plt.close(fig)
    print("Saved: results/02_garch_walkforward.csv, results/02_garch_vs_realized.png")


if __name__ == "__main__":
    main()
