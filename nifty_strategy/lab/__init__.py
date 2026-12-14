"""The daily NIFTY 50 ranking and the strategy lab.

* scores.py: every member scored every day (the weekly ranking model, the
  daily model and four simple factors), point in time, from 2015 to today.
* engine.py: one backtest engine for any strategy that sets target weights.
* strategies.py: the strategies in the lab, and how to add one.
* report.py: the leaderboard, its charts and the daily ranking files.

Command line: ``python -m nifty_strategy.lab --help``.
"""

from .engine import latest_book, simulate_weights
from .scores import Lab, build_lab, live_config, make_lab
from .strategies import STRATEGIES, Strategy, buffered_top, equal_weight, slots, strategy, top_n

__all__ = ["STRATEGIES", "Lab", "Strategy", "buffered_top", "build_lab", "equal_weight",
           "latest_book", "live_config", "make_lab", "simulate_weights", "slots", "strategy",
           "top_n"]
