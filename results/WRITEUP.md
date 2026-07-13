# Can Deep Learning Beat a 40-Year-Old Formula at Forecasting Market Volatility?

*A short write-up of the Volatility Forecasting Engine project — draft-ready for LinkedIn.*

---

I built a volatility forecasting engine to answer one question honestly: **can an
LSTM or a Transformer beat classical GARCH models at predicting how volatile the S&P 500
will be — evaluated out-of-sample, with no look-ahead bias?**

The fashionable assumption is "deep learning wins." I wanted to test that, not assume it.

**The setup**
- 20+ years of daily SPY data → log returns → realized volatility.
- Target: the volatility of the *next* 21 trading days (a genuine forecast, unknown at
  prediction time).
- Five models: GARCH(1,1), GJR-GARCH, EGARCH, an LSTM, and a small Transformer.
- Two naive baselines to keep everyone honest ("tomorrow = today" and a rolling average).
- Strict walk-forward, time-ordered train/validation/test splits — zero temporal leakage.
- Scored with RMSE, MAE, QLIKE (a volatility-specific loss), and directional accuracy.

**The result — GARCH won.**

| Model | RMSE | QLIKE | Directional acc. |
|-------|------|-------|------------------|
| **EGARCH** | **0.0638** | 0.2613 | 64.5% |
| **GJR-GARCH** | 0.0650 | **0.2487** | 70.4% |
| LSTM | 0.0707 | 0.2576 | **71.6%** |
| Transformer | 0.0726 | 0.3216 | 71.5% |
| GARCH(1,1) | 0.0732 | 0.2873 | 62.3% |
| naive baselines | 0.082–0.084 | 0.47–0.58 | — |

The asymmetric classical models (EGARCH, GJR) took the top accuracy spots. The neural
networks were **competitive but did not win** — though, interestingly, they had the best
*directional* accuracy (calling whether the coming month gets calmer or stormier).

**What I learned**
1. **GARCH is a brutally tough baseline.** A handful of parameters, decades old, still beats
   modern deep nets out-of-sample on this task.
2. **The leverage effect is real** — models that treat bad news as scarier than good news
   (EGARCH, GJR) beat the symmetric version.
3. **Transformers are data-hungry** — on a few thousand samples, ours played it safe and
   regressed toward the mean.
4. **Honest evaluation is the whole game.** Walk-forward validation and beating naive
   baselines are what separate a real result from a leaky backtest that lies to you.

Sometimes the most valuable finding is that the simple thing wins. "We tested it and the
classical model held up" is a result worth having.

*Built with Python, arch, and PyTorch. Full code, reproducible end-to-end.*
