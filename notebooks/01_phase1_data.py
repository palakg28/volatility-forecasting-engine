"""
Phase 1 runner — download SPY, compute log returns & realized volatility, and plot.

Run from the project root with the venv active:
    ./.venv/bin/python notebooks/01_phase1_data.py

Outputs:
    data/spy_dataset.csv           — the tidy dataset (price, log_return, realized_vol)
    results/01_log_returns.png     — daily log returns over time (see the clustering)
    results/01_realized_vol.png    — rolling realized volatility over time
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Make the src/ package importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import build_dataset  # noqa: E402

VOL_WINDOW = 21  # ~1 trading month
START = "2005-01-01"  # far enough back to include the 2008 crisis and 2020 COVID crash


def main() -> None:
    # 1) Build the dataset (download + log returns + realized vol, aligned by date).
    df = build_dataset(ticker="SPY", start=START, vol_window=VOL_WINDOW)
    vol_col = [c for c in df.columns if c.startswith("realized_vol")][0]

    # 2) Save it so later phases don't need to re-download.
    data_path = PROJECT_ROOT / "data" / "spy_dataset.csv"
    df.to_csv(data_path)

    # 3) A few sanity-check numbers printed to the console.
    print(f"Rows: {len(df):,}  |  Date range: {df.index.min().date()} -> {df.index.max().date()}")
    print(f"Mean daily log return: {df['log_return'].mean():.5f}  (≈ tiny & near zero — direction is ~unpredictable)")
    print(f"Daily return std:      {df['log_return'].std():.5f}")
    print(f"Avg annualized vol:    {df[vol_col].mean():.1%}")
    print(f"Min / Max annualized vol: {df[vol_col].min():.1%} / {df[vol_col].max():.1%}  (huge range = clustering)")

    # 4) Plot 1 — daily log returns. Watch how the BIG spikes bunch together in time
    #    (2008, 2020) rather than being sprinkled evenly. That visual bunching IS
    #    volatility clustering.
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(df.index, df["log_return"], linewidth=0.6, color="#1f4e79")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("SPY daily log returns — notice big moves cluster in time (2008, 2020)")
    ax.set_ylabel("log return")
    ax.set_xlabel("date")
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "results" / "01_log_returns.png", dpi=120)
    plt.close(fig)

    # 5) Plot 2 — rolling realized volatility. Same story, made explicit: calm plateaus
    #    punctuated by tall, persistent spikes. Persistence = forecastability.
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(df.index, df[vol_col], linewidth=1.0, color="#c0392b")
    ax.set_title(f"SPY realized volatility ({VOL_WINDOW}-day rolling, annualized) — calm and storm cluster")
    ax.set_ylabel("annualized volatility")
    ax.set_xlabel("date")
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "results" / "01_realized_vol.png", dpi=120)
    plt.close(fig)

    print("\nSaved: data/spy_dataset.csv, results/01_log_returns.png, results/01_realized_vol.png")


if __name__ == "__main__":
    main()
