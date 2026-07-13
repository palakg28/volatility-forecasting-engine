# Glossary

A running, plain-English dictionary of every term, tool, and skill we introduce.
Format: **Term** — what it is → why it mattered here.

---

## Phase 0 — Repo scaffold

### Tools & concepts

- **Repository ("repo") scaffold** — the empty folder structure and starter files of a
  project, created before real code. → Setting up structure first prevents a mess later.

- **Virtual environment (venv)** — an isolated, project-specific Python installation, so
  this project's library versions can't collide with other projects' on your machine.
  → Keeps our GARCH/PyTorch stack self-contained and reproducible.

- **`requirements.txt`** — a plain-text list of the exact libraries the project needs, so
  anyone can recreate the environment with `pip install -r requirements.txt`.
  → Makes the project reproducible (a core rigor requirement).

- **`.gitignore`** — a list of files/folders Git should not track (data, venv, caches).
  → Keeps the repo small; we ignore `data/` because it's big and re-downloadable.

- **Reproducibility** — the property that someone else (or future-you) can rerun the project
  and get the same results. → The whole engine is worthless if results can't be reproduced.

- **notebooks vs. `src/` separation** — notebooks are for exploring and *seeing*; `src/`
  holds reusable, promoted logic. → Prototype in a notebook, move keepers into `src/`.

---

## Phase 1 — Data & the volatility concept

### Financial concepts

- **Price vs. return** — we model *returns* (relative change), not raw prices, because a
  $10 move means different things for a $50 vs. $500 stock. → Normalizes everything.

- **Log return** — `r_t = ln(P_t / P_{t-1})`, roughly the % change but computed with logs.
  → Adds up cleanly over time and is symmetric/better-behaved for stats. Our core daily unit.

- **Adjusted close** — a price adjusted for dividends and stock splits (`auto_adjust=True`
  in yfinance). → Prevents dividends/splits from faking a price move in our returns.

- **Volatility** — the *size of the swings* in returns (their standard deviation),
  regardless of direction. High = wild days; low = calm. → The quantity we forecast.

- **Direction is ~unpredictable, size is predictable** — the central insight. Whether the
  market rises or falls tomorrow is ~a coin flip; how *big* the move is has structure.
  → Justifies forecasting volatility, not direction.

- **Volatility clustering** — big moves tend to follow big moves, calm follows calm;
  turbulence and quiet each persist for a while. → This persistence is what makes
  volatility forecastable at all.

- **Heteroskedasticity** — "different scatter"; variance that changes over time (opposite:
  homoskedasticity = constant variance). → The formal name for what clustering causes; the
  "H" in GARCH.

- **Realized volatility** — an *estimate* of volatility from data: the rolling standard
  deviation of returns over a trailing window (we use 21 days ≈ 1 month). → Volatility is
  invisible on any single day, so we need this measurable proxy as our prediction target.

- **Rolling window** — for each day, look back at the last N observations and compute a
  statistic; the window slides forward one day at a time. → How we turn point returns into
  a per-day volatility series (uses only past/present data → no look-ahead).

- **Annualizing volatility** — scaling a daily volatility up to a yearly figure by
  multiplying by `sqrt(252)` (≈252 trading days/year; vol grows with √time). → Gives the
  conventional "16% vol" numbers practitioners quote, easy to sanity-check.

### Tools

- **yfinance** — a Python library that downloads historical market data from Yahoo Finance.
  → Our (free, re-downloadable) data source for SPY prices.

- **matplotlib** — Python's standard plotting library. → Used to visualize returns and
  realized volatility so clustering is visible.

---

## Phase 2 — Classical baseline (GARCH family)

### The models

- **GARCH** — Generalized AutoRegressive Conditional Heteroskedasticity. Forecasts today's
  variance as `ω + α·(yesterday's shock²) + β·(yesterday's variance)`. → Purpose-built to
  capture volatility clustering; our tough classical baseline.

- **ω (omega)** — the constant baseline/floor variance the series reverts toward. → Sets the
  long-run "resting" volatility level.

- **α (alpha)** — how strongly a recent shock (surprise return) bumps up today's volatility.
  → The "reaction to news" term.

- **β (beta)** — how much of yesterday's volatility carries into today. → The "memory"/
  inertia term; for SPY it's large (~0.84), meaning vol is sticky.

- **Persistence (α + β)** — how slowly shocks fade; near 1.0 means very long memory. SPY
  ≈ 0.97. → Explains why crisis vol spikes decay slowly over weeks/months.

- **Long-run variance = ω / (1 − α − β)** — the level GARCH mean-reverts to (SPY ≈ 17% vol
  annualized). → Sanity-checkable against SPY's real long-run vol.

- **Leverage effect** — negative returns raise future volatility more than equally-sized
  positive returns (bad news scares markets more). → Motivates asymmetric models.

- **GJR-GARCH** — GARCH plus a term that activates only on negative shocks. → Captures the
  leverage effect explicitly.

- **EGARCH** — "Exponential" GARCH; models the log of variance (auto-guarantees positivity)
  and allows asymmetry. → Another way to capture the leverage effect.

### Rigor concepts & skills

- **In-sample vs. out-of-sample** — in-sample = evaluated on data the model trained on (can
  "cheat"); out-of-sample = evaluated on unseen data. → Only out-of-sample results are
  trustworthy; we used in-sample ONLY to interpret parameters.

- **Look-ahead bias** — accidentally using information not available at prediction time
  (e.g., training on data that includes the period you're "forecasting"). → The #1 way
  backtests lie; we design everything to avoid it.

- **Walk-forward / expanding-window validation** — march through time day by day; at each
  day fit on the past only and forecast the next day, then step forward. → How we produce
  honest out-of-sample forecasts that mirror live use.

- **Conditional volatility forecast** — a volatility estimate for the next period *given*
  everything known so far; it updates every day. → What GARCH actually outputs.

- **arch (library)** — the standard Python package for the GARCH family. → Used to fit and
  forecast all three models. Note: fed PERCENT returns (×100) for numerical stability.

- **Horizon / smoothing mismatch** — a 1-day-ahead forecast reacts instantly while a 21-day
  realized-vol proxy is smoothed/lagging, so they can't be compared naively. → We match the
  target properly before scoring in Phase 4.

---

## Phase 3 — Deep learning challengers (LSTM)

### Framing & data skills

- **Supervised learning** — teaching a model from labeled examples ("input → correct
  answer"), like flashcards. → How the neural net learns to map market history to vol.

- **Features / target** — features = the inputs (question); target = the answer we want.
  Here features = last 21 days of returns & realized vol; target = forward vol. → Defines
  exactly what the model predicts.

- **Forward realized volatility (target)** — the annualized volatility of the NEXT
  `horizon` days (we use 21). Genuinely unknown today. → A real, honest forecasting target
  that every model (incl. GARCH) will be scored against in Phase 4.

- **Windowing** — sliding a fixed-length window across a time series to create many
  (input, answer) samples. → Turns one price history into thousands of training flashcards.

- **Lookback** — how many past days each input window contains (we use 21). → The model's
  field of view.

- **Temporal leakage** — letting information from the future sneak into training (e.g., via
  random shuffling of time-series data). → The cardinal sin we avoid; causes fake-good results.

- **Time-ordered train/validation/test split** — split by time, not randomly: earliest data
  trains, middle validates, latest is the sealed test. → Prevents temporal leakage; mirrors
  real deployment.

- **Validation set** — a held-out slice used to tune/decide when to stop training (not the
  final exam). → Lets us detect overfitting without touching the test set.

- **Test set** — the final, sealed slice looked at only once at the end. → The honest
  out-of-sample score.

- **Purge / gap** — dropping a few samples at split boundaries so a forward-looking target
  can't overlap the next split's inputs. → Extra insurance against leakage.

- **Standardize / scaling** — rescale features to a similar size (subtract mean, divide by
  std) using TRAIN stats only. → Helps the net learn; train-only stats avoid peeking ahead.

### The model & training

- **Neural network** — a flexible function made of layers of simple units that learns
  patterns from data. → Our "AI" challenger to GARCH.

- **LSTM (Long Short-Term Memory)** — a neural net that reads a sequence step by step while
  carrying an updatable memory of what it has seen. → Its memory suits volatility's
  persistence; our main deep challenger.

- **PyTorch (torch)** — the deep-learning library we use to build and train the models.

- **Epoch** — one full pass through the training data. → Training runs for many epochs.

- **Loss (MSE)** — a number measuring how wrong predictions are (mean squared error). Lower
  = better. → What training minimizes.

- **Adam / optimizer** — the algorithm that nudges the model's weights to reduce the loss.

- **Overfitting** — when a model memorizes the training data and fails on new data (train
  loss keeps dropping while validation loss rises). → The thing we guard against.

- **Early stopping** — halt training when validation loss stops improving and keep the best
  version. → Our anti-overfitting safeguard.

- **Forecasting ceiling** — no model can predict a shock before any sign of it exists, so
  the forward-vol target has an inherent hard limit. → Frames what "winning" even means.

### The Transformer challenger

- **Transformer** — a neural net that reads the whole input window at once and uses
  attention to weigh which parts matter, rather than stepping through sequentially. → Same
  family as modern language models; our second, architecturally-different challenger.

- **Attention (self-attention)** — the mechanism where, for each position, the model learns
  how much to "attend to" every other position. → Lets it jump straight to the past days
  that matter most, instead of relying on a memory chain.

- **Positional encoding** — order tags added to the inputs so an order-blind attention
  model knows which day is which. → Restores time order the Transformer would otherwise lose.

- **Data-hungry** — Transformers need large datasets to outperform; on small data they tend
  to be conservative and regress toward the mean. → Explains why ours plays it safe on
  ~3,700 samples.

---

## Phase 4 — Honest evaluation

### Baselines

- **Naive baseline** — a trivially simple rule used as the bar every real model must beat.
  → If a complex model can't beat these, it isn't worth using.

- **Random walk ("tomorrow = today")** — forecast the coming period's vol as the current
  vol. → A famously tough baseline because volatility is so persistent.

- **Rolling-mean baseline** — forecast vol as the trailing ~1-year average. → A "reverts to
  normal" rule.

### Metrics

- **RMSE (Root Mean Squared Error)** — average miss with errors squared first (big misses
  punished hard); in volatility units. → Rewards getting the LEVEL right; our headline metric.

- **MAE (Mean Absolute Error)** — average absolute miss; robust to rare huge misses.
  → "Typical day" error.

- **QLIKE** — a robust, ASYMMETRIC volatility-loss computed on variances; punishes
  UNDER-predicting risk more than over-predicting. Lower = better. → The finance-appropriate
  metric; rewards getting RISK right.

- **Directional accuracy** — fraction of days the model correctly calls whether the coming
  period is more/less volatile than now. → Rewards getting the CHANGE right. (Caveat: the
  random-walk baseline predicts "no change" so it never commits to a direction → scores 0.)

### The finding

- **GARCH is a tough baseline** — asymmetric classical models (EGARCH, GJR) won RMSE & QLIKE
  out-of-sample; the deep models were competitive (and best on direction) but did not beat
  them. → The honest answer to the project's core question: no clear deep-learning win here.

---

## Phase 5 — Package & present

- **End-to-end reproduction script (`run_all.py`)** — one command that reruns every phase in
  order and regenerates all data and results. → Proves the project is fully reproducible;
  verified to reproduce the identical scoreboard.
- **REFERENCE.md** — the full plain-English explainer of every concept, in learning order.
  → Your standalone "what everything means" study doc.
- **Results write-up (`results/WRITEUP.md`)** — a short, shareable summary of the findings.
  → LinkedIn-ready narrative of the project and its honest result.
