"""NIFTY 50 trading signals: technical features, XGBoost and NSGA-II tuning,
tested without look-ahead and with realistic costs.

Pipeline: data -> features -> labels -> walk-forward model -> backtest, with
NSGA-II tuning XGBoost on a validation period. Run everything with
``python -m nifty_strategy``; run the tests with ``python -m pytest``.
"""

__version__ = "1.0.0"
