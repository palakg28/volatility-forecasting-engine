# Volatility Forecasting Engine — GARCH vs. Deep Learning

**Core question:** *Can an LSTM/Transformer beat GARCH at forecasting the volatility of a
financial asset out-of-sample, after honest evaluation?*

**Short answer: No — classical GARCH (specifically the asymmetric EGARCH/GJR variants) won.**
The deep models were competitive but did not beat it. That's a legitimate, valuable finding:
GARCH is a genuinely tough baseline, and "deep learning wins" is not a safe assumption.

---

## Problem

We forecast the **volatility** (the size of price swings) of SPY, the S&P 500 ETF — *not* its
direction. The direction of returns is nearly unpredictable, but volatility **clusters**
(turbulent and calm periods persist), which makes it forecastable. We predict the volatility
of the **next 21 trading days** and compare five models plus two naive baselines.

## Approach

| Ingredient | Choice |
|------------|--------|
| Data | SPY daily prices, 2005→present, via `yfinance` |
| Target | Forward 21-day realized volatility (annualized) |
| Classical models | GARCH(1,1), GJR-GARCH, EGARCH (via `arch`) |
| Deep models | LSTM and a small Transformer (via PyTorch) |
| Baselines | Random walk ("tomorrow = today"), 1-year rolling mean |
| Validation | **Walk-forward / expanding window**; time-ordered train/val/test; no leakage |
| Metrics | RMSE, MAE, QLIKE, directional accuracy |

## Results

Out-of-sample, 803 test days (2023–2026). Lower is better except DirAcc:

| Rank | Model | Type | RMSE | MAE | QLIKE | DirAcc |
|------|-------|------|------|-----|-------|--------|
| 1 | **EGARCH** | classical | **0.0638** | 0.0443 | 0.2613 | 64.5% |
| 2 | **GJR** | classical | 0.0650 | 0.0408 | **0.2487** | 70.4% |
| 3 | LSTM | deep | 0.0707 | 0.0407 | 0.2576 | **71.6%** |
| 4 | Transformer | deep | 0.0726 | **0.0400** | 0.3216 | 71.5% |
| 5 | GARCH | classical | 0.0732 | 0.0463 | 0.2873 | 62.3% |
| 6 | naive_mean | baseline | 0.0823 | 0.0550 | 0.5840 | 64.1% |
| 7 | naive_rw | baseline | 0.0836 | 0.0507 | 0.4710 | 0.0%* |

![Model comparison](results/04_model_comparison.png)

## What I learned

- **GARCH is a tough baseline** — a few-parameter, decades-old model beat modern deep nets
  out-of-sample on this task.
- **The leverage effect is real** — asymmetric models (EGARCH, GJR), which treat bad news as
  scarier than good news, beat symmetric GARCH.
- **The AIs were competitive, not dominant** — the LSTM beat plain GARCH on RMSE and both
  neural nets had the best *directional* accuracy (~71.5%).
- **All models beat the naive baselines** on RMSE/MAE/QLIKE, so they add genuine value over
  trivial rules (the QLIKE gap is large — naive rules badly mis-state risk).
- **Honest evaluation is the whole game** — walk-forward validation and naive-baseline
  comparison are what separate a real result from a leaky backtest.

## Limitations & next steps

- **Daily data only** — realized volatility from daily returns is noisy; intraday (5-min)
  data would give a cleaner target.
- **Small dataset for deep learning** — ~3,700 training windows is tiny for a Transformer;
  more assets/longer history (or transfer learning) might change the picture.
- **Single asset** — results are for SPY; other assets (single stocks, FX, crypto) may favor
  different models.
- **Modest feature set** — only past returns and realized vol. Adding the VIX, volume, or
  macro signals could help the deep models most.
- **Point forecasts only** — no prediction *intervals*; a probabilistic evaluation would add
  rigor.

*\*naive_rw's 0.0% DirAcc is a metric quirk (it predicts "no change"), not a meaningful score.*

## Repository layout

```
volatility-forecasting-engine/
├── data/                 # SPY dataset (git-ignored; re-downloadable)
├── notebooks/            # phase-by-phase runnable scripts (01 → 04)
├── src/                  # reusable modules: data, garch, deep, evaluate
├── results/              # scoreboard, plots, WRITEUP.md
├── run_all.py            # reproduce everything end-to-end
├── REFERENCE.md          # plain-English "what everything means" companion
├── GLOSSARY.md           # running term dictionary
└── requirements.txt
```

## Reproduce everything

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # runs Phases 1→4, writes data/ and results/
```

## Learning docs

- **[REFERENCE.md](REFERENCE.md)** — the full plain-English explainer (start here to learn).
- **[GLOSSARY.md](GLOSSARY.md)** — quick one-line definitions of every term.
- **[results/WRITEUP.md](results/WRITEUP.md)** — short results write-up (LinkedIn-ready).

## Tech stack

Python, pandas, numpy, matplotlib, yfinance, arch, scikit-learn, PyTorch, statsmodels.
