"""Momentum on NSE's 200 most traded stocks, from NSE's own daily files.

* archive.py: downloads and caches the daily equity bhavcopies, the weekly
  book-closure lists and the list of renamed symbols.
* panel.py: one row per stock and day, renamed stocks joined into one history.
* actions.py: bonus, split, rights, dividend and demerger factors, and the
  adjusted prices.
* strategy.py: the point-in-time universe of the 200 most traded stocks, the
  momentum book, the backtest (the lab's engine) and the luck test (the
  lab's random twins).
* report.py: the files the daily run publishes.

Run ``python -m nifty_strategy.wide --out live`` (about half an hour the
first time, to download 16 years of files; a minute or two after that).
"""

from .strategy import (
    GO_LIVE,
    PERIODS,
    Wide,
    backtest,
    buffered_top,
    equal_weight,
    liquid_universe,
    load,
    luck_test,
    momentum_scores,
    period_stats,
    strategies,
)

__all__ = [
    "GO_LIVE",
    "PERIODS",
    "Wide",
    "backtest",
    "buffered_top",
    "equal_weight",
    "liquid_universe",
    "load",
    "luck_test",
    "momentum_scores",
    "period_stats",
    "strategies",
]
