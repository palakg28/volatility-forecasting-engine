"""
Volatility Forecasting Engine — reusable source modules.

This package holds the promoted, reusable logic for the project. We prototype in
notebooks/, then move anything worth keeping into clean, importable functions here.

Planned modules (added phase by phase):
    data.py        # Phase 1: download SPY, compute log returns & realized volatility
    garch.py       # Phase 2: fit GARCH-family models, walk-forward forecasting
    deep.py        # Phase 3: LSTM / Transformer models and windowing utilities
    evaluate.py    # Phase 4: metrics (RMSE, MAE, QLIKE), naive baselines, comparison
"""
