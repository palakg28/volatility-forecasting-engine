"""
data.py — Phase 1 data layer.

Everything about *getting* the data and turning raw prices into the quantities we
actually model: log returns and realized volatility.

Design goal: each function does ONE clear thing and is documented so you can read this
file top-to-bottom and understand exactly what a price becomes on its way to being a
"volatility target."
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

# Number of trading days in a typical year. Markets are closed on weekends and
# holidays, so a calendar year of ~365 days is only ~252 *trading* days. We use this
# to "annualize" volatility (see realized_volatility below).
TRADING_DAYS_PER_YEAR = 252


def download_prices(
    ticker: str = "SPY",
    start: str = "2005-01-01",
    end: str | None = None,
) -> pd.Series:
    """
    Download daily ADJUSTED close prices for one ticker from Yahoo Finance.

    Why adjusted close? `auto_adjust=True` folds dividends and stock splits back into
    the price. Without it, a dividend payout looks like a sudden price drop and would
    pollute our returns with fake "moves." Adjusted close gives a clean, continuous
    series that reflects the true economic return of holding the asset.

    Returns a single pandas Series of prices, indexed by date.
    """
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for {ticker!r} — check ticker/date range/network.")

    # yfinance can return a MultiIndex column layout like ("Close", "SPY").
    # We flatten to just the Close price as a clean 1-D Series named by the ticker.
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # happens with the MultiIndex layout
        close = close.iloc[:, 0]
    close.name = ticker
    return close


def log_returns(prices: pd.Series) -> pd.Series:
    """
    Convert a price series into daily LOG returns:  r_t = ln(P_t / P_{t-1}).

    Log returns are ~= percent changes (a +1% day ~ +0.01) but they (a) add up cleanly
    over time and (b) are more symmetric / better-behaved for statistical modeling.

    The very first day has no "previous day," so it becomes NaN and we drop it.
    """
    r = np.log(prices / prices.shift(1))
    r = r.dropna()
    r.name = "log_return"
    return r


def realized_volatility(
    returns: pd.Series,
    window: int = 21,
    annualize: bool = True,
) -> pd.Series:
    """
    Realized volatility = the rolling standard deviation of returns.

    Volatility (the "size of the swings") is not directly observable on any single day,
    so we ESTIMATE it from a trailing window of returns. `window=21` ~ one trading month.

    A "rolling window" means: for each day, look back at the last `window` returns and
    take their standard deviation. As we step forward one day, the window slides forward
    too. This yields one volatility estimate per day (after the first `window` days).

    If annualize=True we scale daily volatility up to an annual figure by multiplying by
    sqrt(252). Volatility grows with the square root of time, so a daily std becomes an
    annual std via sqrt(number of trading days). Annualized numbers (e.g. "16% vol") are
    the convention practitioners quote, which makes our output easier to sanity-check.

    NOTE: this is a *trailing* estimate — it uses only past-and-present returns, never the
    future. That property is what keeps it free of look-ahead bias when we use it later.
    """
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(TRADING_DAYS_PER_YEAR)
    vol = vol.dropna()
    vol.name = f"realized_vol_{window}d" + ("_ann" if annualize else "")
    return vol


def build_dataset(
    ticker: str = "SPY",
    start: str = "2005-01-01",
    end: str | None = None,
    vol_window: int = 21,
) -> pd.DataFrame:
    """
    One-call convenience: download prices and assemble a tidy DataFrame with
    price, log return, and realized volatility aligned on the same dates.

    Returns a DataFrame indexed by date with columns:
        price, log_return, realized_vol_<w>d_ann
    Rows before we have a full volatility window are dropped so every row is complete.
    """
    prices = download_prices(ticker, start=start, end=end)
    rets = log_returns(prices)
    vol = realized_volatility(rets, window=vol_window, annualize=True)

    df = pd.DataFrame({"price": prices, "log_return": rets, vol.name: vol})
    df = df.dropna()  # keep only rows where all three quantities exist
    df.index.name = "date"
    return df
