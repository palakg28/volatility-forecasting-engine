"""
garch.py — Phase 2: the classical GARCH-family baseline.

Two jobs:
  1. fit_garch(...)          — fit one model (GARCH / EGARCH / GJR) to a return series.
  2. walk_forward_forecast() — produce HONEST out-of-sample 1-day-ahead volatility
                               forecasts, re-fitting as we roll forward in time.

A note on units: the `arch` optimizer behaves badly when numbers are tiny (our daily log
returns are ~0.01). The standard fix is to work in PERCENT returns (multiply by 100). We do
that internally, then convert forecasts back to plain and annualize, so callers always get
annualized volatility on the same scale as our realized-vol target from Phase 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model

SCALE = 100.0  # work in percent returns for numerical stability
TRADING_DAYS_PER_YEAR = 252

# Map a friendly name -> the arch_model configuration that builds that model.
#   "GARCH"      : symmetric GARCH(1,1)         — treats up/down shocks the same
#   "GJR"        : GJR-GARCH(1,1,1)             — extra term that fires on NEGATIVE shocks
#   "EGARCH"     : EGARCH(1,1,1)                — models log-variance, allows asymmetry
_MODEL_CONFIG = {
    "GARCH": dict(vol="GARCH", p=1, o=0, q=1),
    "GJR": dict(vol="GARCH", p=1, o=1, q=1),   # o=1 adds the leverage (asymmetry) term
    "EGARCH": dict(vol="EGARCH", p=1, o=1, q=1),
}


def fit_garch(returns: pd.Series, model: str = "GARCH", dist: str = "normal"):
    """
    Fit one GARCH-family model to a series of LOG returns.

    `model`: "GARCH", "GJR", or "EGARCH" (see _MODEL_CONFIG above).
    `dist` : the assumed distribution of the shocks. "normal" is simplest; "t" (Student's
             t) has fatter tails, which matches real markets' occasional extreme days.

    Returns the fitted arch result object (call .summary() to inspect it).
    """
    if model not in _MODEL_CONFIG:
        raise ValueError(f"Unknown model {model!r}; choose from {list(_MODEL_CONFIG)}")
    cfg = _MODEL_CONFIG[model]
    # mean="Constant": we let the model estimate a small constant average return and focus
    # all the modeling effort on the VARIANCE (that's the part we care about).
    am = arch_model(returns * SCALE, mean="Constant", dist=dist, **cfg)
    return am.fit(disp="off")


def describe_fit(res, model: str = "GARCH") -> str:
    """Human-readable one-paragraph interpretation of a fitted GARCH(1,1)-style model."""
    p = res.params
    lines = [f"Model: {model}   (dist={res.model.distribution.name})"]
    lines.append(str(res.params.round(4)))
    # For symmetric GARCH we can report persistence & long-run vol in plain terms.
    if model == "GARCH":
        omega, alpha, beta = p.get("omega"), p.get("alpha[1]"), p.get("beta[1]")
        persistence = alpha + beta
        # long-run (unconditional) variance in percent^2, converted to annualized vol
        lr_var_pct = omega / (1 - persistence)
        lr_vol_ann = np.sqrt(lr_var_pct) / SCALE * np.sqrt(TRADING_DAYS_PER_YEAR)
        lines += [
            f"alpha (reaction to yesterday's shock) = {alpha:.4f}",
            f"beta  (persistence of yesterday's vol) = {beta:.4f}",
            f"persistence (alpha+beta)               = {persistence:.4f}  "
            f"(closer to 1 = shocks fade more slowly)",
            f"implied long-run annualized volatility = {lr_vol_ann:.1%}",
        ]
    return "\n".join(lines)


def walk_forward_forecast(
    returns: pd.Series,
    test_start: str,
    model: str = "GARCH",
    dist: str = "normal",
    refit_every: int = 21,
    horizon: int = 1,
    index_at_prediction_day: bool = False,
) -> pd.Series:
    """
    Honest out-of-sample forecasting via an EXPANDING walk-forward scheme.

    The idea (and how we avoid look-ahead bias):
      - We step through each day t in the test period.
      - Using ONLY returns up to and including day t, we forecast volatility over the next
        `horizon` day(s). We never let the model peek at t+1 or beyond.

    `horizon`:
      - horizon=1 → next-day conditional volatility (used for the Phase 2 picture).
      - horizon=h → we forecast the variance path for the next h days and AVERAGE it, giving
        the expected volatility over the coming h days. This matches the "forward realized
        volatility over the next h days" target the deep models are scored on (Phase 4).

    `index_at_prediction_day`:
      - False → label the forecast at day t+1 (the first day being forecast).
      - True  → label the forecast at day t (the day the forecast is MADE). Use this to align
        with a forward-looking target that is indexed by the prediction day.

    Practical compromise: re-fit every `refit_every` trading days; on in-between days keep the
    last parameters but feed in each new day's return (via .fix) so the variance recursion
    updates daily. Still past-data only — no leakage.

    Returns a Series of ANNUALIZED volatility forecasts.
    """
    cfg = _MODEL_CONFIG[model]
    scaled = returns * SCALE
    idx = returns.index
    start_pos = idx.get_indexer([returns.index[returns.index >= test_start][0]])[0]

    forecasts = {}
    last_params = None
    for i, pos in enumerate(range(start_pos, len(returns))):
        history = scaled.iloc[: pos + 1]  # info available at close of day t (index pos)
        am = arch_model(history, mean="Constant", dist=dist, **cfg)

        if i % refit_every == 0:
            res = am.fit(disp="off")        # re-estimate parameters on the expanding window
            last_params = res.params
        else:
            res = am.fix(last_params)       # reuse params, but filter variance on new data

        # EGARCH is nonlinear, so multi-step forecasts have no closed form -> use simulation.
        # GARCH/GJR have analytic multi-step forecasts (fast).
        if horizon > 1 and cfg["vol"] == "EGARCH":
            fc = res.forecast(horizon=horizon, method="simulation", simulations=200, reindex=False)
        else:
            fc = res.forecast(horizon=horizon, reindex=False)
        # average the per-day variance path over the horizon (percent^2), then annualize
        avg_var_pct = float(np.mean(fc.variance.iloc[-1].values))
        vol_ann = np.sqrt(avg_var_pct) / SCALE * np.sqrt(TRADING_DAYS_PER_YEAR)

        if index_at_prediction_day:
            forecasts[idx[pos]] = vol_ann            # label at the day the forecast is made
        elif pos + 1 < len(returns):
            forecasts[idx[pos + 1]] = vol_ann        # label at the first forecast day

    out = pd.Series(forecasts, name=f"garch_{model.lower()}_vol_ann")
    out.index.name = "date"
    return out
