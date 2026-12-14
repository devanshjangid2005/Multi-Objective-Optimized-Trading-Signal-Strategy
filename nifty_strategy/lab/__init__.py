"""The daily NIFTY 50 ranking and the strategy lab.

* scores.py: every member scored every day (the weekly ranking model, the
  daily model and simple price factors), point in time, from 2015 to today.
* engine.py: one backtest engine for any strategy that sets target weights.
* strategies.py: the strategies in the lab, and how to add one.
* report.py: the leaderboard, its charts and the daily ranking files.
* luck.py: the luck test, the same trading with randomly chosen stocks.

Command line: ``python -m nifty_strategy.lab --help``.
"""

from .engine import growth_at_opens, latest_book, simulate_weights
from .luck import luck_test, random_twin
from .scores import Lab, build_lab, live_config, make_lab
from .strategies import STRATEGIES, Strategy, buffered_top, equal_weight, slots, strategy, top_n

__all__ = ["STRATEGIES", "Lab", "Strategy", "buffered_top", "build_lab", "equal_weight",
           "growth_at_opens", "latest_book", "live_config", "luck_test", "make_lab", "random_twin",
           "simulate_weights", "slots", "strategy", "top_n"]
