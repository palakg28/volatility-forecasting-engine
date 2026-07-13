"""
evaluate.py — Phase 4: honest, apples-to-apples scoring.

Provides:
  - the naive baselines every real model must beat
  - the volatility-appropriate metrics (RMSE, MAE, QLIKE, directional accuracy)
  - a helper to score many models at once into one table

All metrics take forecasts and actuals of ANNUALIZED VOLATILITY on the same dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Naive baselines — the bar to beat
# ---------------------------------------------------------------------------
def naive_random_walk(realized_vol: pd.Series) -> pd.Series:
    """
    "Tomorrow's storminess = today's storminess." The forecast for the coming period made at
    day t is simply the current trailing realized volatility known at day t. Because vol is
    highly persistent, this is a famously tough baseline.
    """
    out = realized_vol.copy()
    out.name = "naive_rw"
    return out


def naive_rolling_mean(realized_vol: pd.Series, window: int = 252) -> pd.Series:
    """
    "Things revert to their average." Forecast = the average realized vol over the trailing
    `window` days (default ~1 year). Uses only past data at each point (rolling, no peeking).
    """
    out = realized_vol.rolling(window).mean()
    out.name = "naive_mean"
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    """Root mean squared error (squares errors -> punishes big misses harder)."""
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    """Mean absolute error (average miss; more robust to rare huge misses)."""
    return float(np.mean(np.abs(actual - pred)))


def qlike(actual_vol: np.ndarray, pred_vol: np.ndarray) -> float:
    """
    QLIKE loss, computed on VARIANCES (vol^2). Standard robust volatility-forecasting loss:
        mean( a/p - ln(a/p) - 1 ),   a = actual variance, p = predicted variance
    Asymmetric: penalizes UNDER-predicting variance (dangerous in finance) more than over.
    Lower is better; a perfect forecast gives 0.
    """
    a = np.asarray(actual_vol, float) ** 2
    p = np.asarray(pred_vol, float) ** 2
    eps = 1e-12
    ratio = (a + eps) / (p + eps)
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def directional_accuracy(actual_vol: np.ndarray, pred_vol: np.ndarray,
                         current_vol: np.ndarray) -> float:
    """
    Fraction of days the model correctly calls whether the coming period will be MORE or LESS
    volatile than the current level. `current_vol` = today's realized vol (the reference).
    """
    actual_dir = np.sign(np.asarray(actual_vol) - np.asarray(current_vol))
    pred_dir = np.sign(np.asarray(pred_vol) - np.asarray(current_vol))
    return float(np.mean(actual_dir == pred_dir))


def score_all(actual: pd.Series, preds: dict[str, pd.Series],
              current_vol: pd.Series | None = None) -> pd.DataFrame:
    """
    Score a dict of {model_name: forecast_series} against `actual` on their shared dates.
    Returns a DataFrame sorted by RMSE (best first). If `current_vol` is given, adds a
    directional-accuracy column.
    """
    rows = []
    for name, p in preds.items():
        df = pd.concat([actual.rename("a"), p.rename("p")], axis=1).dropna()
        row = {"model": name, "n": len(df),
               "RMSE": rmse(df["a"].values, df["p"].values),
               "MAE": mae(df["a"].values, df["p"].values),
               "QLIKE": qlike(df["a"].values, df["p"].values)}
        if current_vol is not None:
            c = current_vol.reindex(df.index)
            row["DirAcc"] = directional_accuracy(df["a"].values, df["p"].values, c.values)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values("RMSE")
