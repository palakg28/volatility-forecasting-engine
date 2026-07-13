# REFERENCE — What Everything Means

Your single companion doc for this project. Unlike `GLOSSARY.md` (quick one-liners), this
walks you through the *ideas* in order, with intuition, so you can actually re-learn the
whole thing from scratch. Read it top to bottom, or jump to a section.

**Contents**
1. [The big picture](#1-the-big-picture)
2. [Finance concepts](#2-finance-concepts)
3. [How we measure the thing we predict](#3-how-we-measure-the-thing-we-predict)
4. [The classical models: GARCH & friends](#4-the-classical-models-garch--friends)
5. [The deep-learning challengers: LSTM & Transformer](#5-the-deep-learning-challengers)
6. [The rules that keep us honest](#6-the-rules-that-keep-us-honest)
7. [The metrics: how we score forecasts](#7-the-metrics)
8. [The result, and how to read it](#8-the-result)
9. [Tools we used](#9-tools-we-used)

---

## 1. The big picture

**Goal:** predict *how volatile* the U.S. stock market (via SPY, an ETF tracking the S&P 500)
will be — not which direction it moves. We compared a classical statistics approach (the
GARCH family) against modern AI (LSTM and Transformer neural networks), evaluated honestly
out-of-sample, to answer one question: **can deep learning beat GARCH at forecasting
volatility?**

**The two-part insight the whole project rests on:**
- The *direction* of returns (up or down tomorrow) is nearly **unpredictable** — if it were
  easy money, traders would erase the opportunity. So we don't try.
- The *size* of returns (volatility) is **predictable**, because volatility **clusters** —
  turbulent periods and calm periods each persist for a while. That persistence is the
  signal our models exploit.

---

## 2. Finance concepts

- **S&P 500** — an index tracking the 500 largest U.S. public companies; the standard
  "how's the U.S. stock market doing" number.
- **SPY** — a tradeable fund that mirrors the S&P 500. We use it because it has clean, free,
  daily price data.
- **Price vs. return** — we model *returns* (relative change), not raw prices, because a $10
  move means different things for a $50 vs. a $500 asset. Returns normalize everything.
- **Log return** — `r_t = ln(P_t / P_{t-1})`. Roughly the percent change, but computed with
  logarithms so that (a) returns add up cleanly over time and (b) up/down moves are
  symmetric. This is our fundamental daily unit.
- **Volatility** — the *size of the swings* in returns, regardless of direction; formally the
  standard deviation of returns. High volatility = wild days; low = calm. **This is what we
  forecast.**
- **Volatility clustering** — big moves follow big moves; calm follows calm. Storms and quiet
  each linger. This is *why* volatility is forecastable at all.
- **Heteroskedasticity** — the technical term for "variance that changes over time." It's
  literally the "H" in GARCH. Its opposite (constant variance) is homoskedasticity.
- **Leverage effect** — bad news (a price drop) raises future volatility *more* than
  equally-sized good news. Markets get more scared than excited. Motivates the asymmetric
  models (EGARCH, GJR).

---

## 3. How we measure the thing we predict

Volatility is invisible on any single day — one day gives one return, not a "spread." So we
estimate it:

- **Realized volatility** — the standard deviation of returns over a window of days. We used
  a 21-day (~1 month) window. It's a measurable stand-in for "how stormy was this period."
- **Rolling window** — for each day, look back at the last N days and compute a statistic,
  sliding the window forward one day at a time. This turns point returns into a daily
  volatility series — using only past/present data, so no cheating.
- **Annualizing** — scaling a daily volatility to a yearly figure by multiplying by
  `sqrt(252)` (≈ 252 trading days/year; volatility grows with the square root of time). Gives
  the familiar "16% vol" numbers, easy to sanity-check.
- **Forward realized volatility (our prediction target)** — the volatility of the *next* 21
  days. This is genuinely unknown today, so predicting it is a real forecast. Every model in
  the project is scored against this exact quantity, so comparisons are fair.

---

## 4. The classical models: GARCH & friends

**GARCH** = **G**eneralized **A**uto**R**egressive **C**onditional **H**eteroskedasticity.
Decoded: it forecasts *time-varying* variance (H), *conditional* on the past (C), where today
leans on *its own past values* (AR), in a *generalized* form that also uses past variance (G).

The GARCH(1,1) recipe for today's variance:

```
σ²_t = ω + α · (yesterday's shock)² + β · (yesterday's variance)
```

- **ω (omega)** — a constant floor; the long-run "resting" variance the series drifts toward.
- **α (alpha)** — how strongly a recent surprise bumps up today's volatility ("reaction to
  news"). SPY ≈ 0.14.
- **β (beta)** — how much of yesterday's volatility carries into today ("memory"/inertia).
  SPY ≈ 0.84 — big, meaning volatility is sticky.
- **Persistence = α + β** — how slowly shocks fade; near 1.0 = very long memory. SPY ≈ 0.97,
  which is exactly why crisis spikes decay slowly over weeks/months.
- **Long-run variance = ω / (1 − α − β)** — the level GARCH mean-reverts to; SPY ≈ 17%
  annualized vol, which matches reality (a good sanity check).

**The asymmetric upgrades** (they capture the leverage effect):
- **GJR-GARCH** — adds a term that switches on *only for negative shocks*, letting downturns
  raise volatility more.
- **EGARCH** — models the *log* of variance (guarantees positivity) and naturally allows the
  up/down asymmetry.

In our results, EGARCH and GJR **beat** plain GARCH — so the leverage effect is real and
worth modeling.

---

## 5. The deep-learning challengers

**Framing volatility forecasting as supervised learning** — we make "flashcards": input =
the last 21 days of market behavior (returns + recent realized vol); answer = the forward
volatility. Sliding this window across history (**windowing**) yields thousands of examples.

- **LSTM (Long Short-Term Memory)** — a neural net that reads the sequence one day at a time
  while carrying an updatable memory of what it's seen. Its memory suits volatility's
  persistence.
- **Transformer** — reads the whole window at once and uses **attention** to decide which
  past days matter most (the architecture behind modern language models). Needs
  **positional encoding** to know the order of days, since attention is otherwise
  order-blind.
- **Why two models?** So the conclusion isn't a fluke of one design. Both being competitive-
  but-not-dominant is a stronger finding than testing one.
- **Data-hungry** — Transformers shine on huge datasets; on our ~3,700 examples ours played
  it conservative (hugging the average), which is a common real-world outcome.

**Training vocabulary:** an **epoch** is one pass through the training data; **loss (MSE)**
measures how wrong the predictions are; the **Adam optimizer** nudges the model to reduce
loss; **overfitting** is memorizing training data instead of learning the pattern; and
**early stopping** halts training when validation performance stops improving (our
anti-overfitting safeguard).

---

## 6. The rules that keep us honest

These are the difference between a trustworthy result and a lie:

- **Look-ahead bias** — accidentally using information not available yet at prediction time
  (e.g., training on data that includes the period you're "forecasting"). The #1 way
  backtests fool you.
- **Walk-forward / expanding-window validation** — march through time; at each day, fit on
  the past only, forecast the next step, then step forward. Mirrors real live use.
- **In-sample vs. out-of-sample** — in-sample = scored on data the model trained on (can
  cheat); out-of-sample = scored on unseen data. Only out-of-sample counts. We used
  in-sample *only* to interpret GARCH parameters, never to judge forecasts.
- **Time-ordered train/validation/test split** — split by time, never randomly. Earliest data
  trains, middle validates (tune / early-stop), latest is the sealed test seen once. Random
  shuffling would leak the future into the past (**temporal leakage**).
- **Purge/gap** — dropping a few samples at split boundaries so a forward-looking answer can't
  bleed across the boundary.
- **Always beat the naive baseline** — if a fancy model can't beat "tomorrow = today," it's
  not worth using.

---

## 7. The metrics

Each metric rewards something different — a real winner does well on several.

- **RMSE (Root Mean Squared Error)** — average miss, with errors squared first so big misses
  hurt more. In volatility units. Rewards getting the **level** right.
- **MAE (Mean Absolute Error)** — average absolute miss; more forgiving of rare huge misses.
  "Typical-day" error.
- **QLIKE** — a volatility-specific loss (computed on variances) that is **asymmetric**: it
  punishes *under*-predicting risk more than over-predicting, which is exactly right for
  finance. Robust to the noise in volatility estimates. Rewards getting **risk** right.
- **Directional accuracy** — how often the model correctly calls whether the coming period
  is more/less volatile than now. Rewards getting the **change** right. (Caveat: the
  random-walk baseline predicts "no change," so it never commits to a direction and scores 0
  — a quirk of the metric, not proof it's terrible.)

---

## 8. The result

Final out-of-sample scoreboard (803 test days, forward-21-day-vol target). Lower is better
except DirAcc:

| Rank | Model | Type | RMSE | MAE | QLIKE | DirAcc |
|------|-------|------|------|-----|-------|--------|
| 1 | EGARCH | classical | **0.0638** | 0.0443 | 0.2613 | 64.5% |
| 2 | GJR | classical | 0.0650 | 0.0408 | **0.2487** | 70.4% |
| 3 | LSTM | deep | 0.0707 | 0.0407 | 0.2576 | **71.6%** |
| 4 | Transformer | deep | 0.0726 | **0.0400** | 0.3216 | 71.5% |
| 5 | GARCH | classical | 0.0732 | 0.0463 | 0.2873 | 62.3% |
| 6 | naive_mean | baseline | 0.0823 | 0.0550 | 0.5840 | 64.1% |
| 7 | naive_rw | baseline | 0.0836 | 0.0507 | 0.4710 | 0.0%* |

**How to read it:**
- **Classical GARCH won.** EGARCH and GJR (the asymmetric variants) took the top accuracy
  spots. A decades-old, few-parameter model beat the neural networks out-of-sample.
- **The AIs were competitive, not embarrassed** — the LSTM beat plain GARCH on RMSE, tied on
  MAE, and both neural nets had the **best directional accuracy** (~71.5%).
- **Everything beat the naive baselines** on RMSE/MAE/QLIKE, so every model adds real value
  over trivial rules — especially on QLIKE, where the naive rules are far worse (they badly
  mis-state risk).
- **The leverage effect matters** — the asymmetric models beat symmetric GARCH.

**Answer to the core question:** *No — deep learning did not beat GARCH here.* And that's a
legitimate, valuable finding. GARCH is a genuinely tough baseline; "the fancy model wins" is
not a safe assumption.

*\*naive_rw's 0.0% DirAcc is a metric quirk (it predicts no change), not a meaningful score.*

---

## 9. Tools we used

- **Python + pandas + numpy** — data wrangling and numerics.
- **yfinance** — free download of SPY price history from Yahoo Finance.
- **matplotlib** — all the plots.
- **arch** — the standard library for the GARCH family (fed percent returns for numerical
  stability).
- **PyTorch (torch)** — building and training the LSTM and Transformer.
- **Virtual environment (`.venv`) + `requirements.txt`** — an isolated, reproducible toolbox
  so the whole project reruns identically anywhere.
