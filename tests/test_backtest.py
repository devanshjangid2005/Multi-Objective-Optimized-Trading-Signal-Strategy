"""Backtest arithmetic: costs, stops, no clipping, benchmark."""

import numpy as np
import pandas as pd
import pytest

from nifty_strategy.backtest import backtest, performance
from nifty_strategy.model import make_signals

C = 0.0015
DATES = pd.bdate_range("2024-01-01", periods=4)


def book(signals: dict, returns: dict, low: float = 0.0, high: float = 0.0) -> pd.DataFrame:
    rows = []
    for t in signals:
        for d, s, r in zip(DATES, signals[t], returns[t], strict=False):
            rows.append({"date": d, "ticker": t, "signal": s, "fwd_ret": r,
                         "entry_low": min(low, r), "entry_high": max(high, r)})
    return pd.DataFrame(rows)


def test_always_long_matches_the_benchmark_after_the_first_buy():
    p = book({"A": [1, 1, 1, 1], "B": [1, 1, 1, 1]},
             {"A": [0.01, -0.02, 0.03, 0.0], "B": [0.02, 0.01, -0.01, 0.005]})
    d = backtest(p, C)
    assert d["net"].iloc[0] == pytest.approx(d["benchmark"].iloc[0] - C)
    np.testing.assert_allclose(d["net"].iloc[1:], d["benchmark"].iloc[1:])


def test_a_flat_book_earns_and_pays_nothing():
    p = book({"A": [0, 0, 0, 0]}, {"A": [0.05, -0.05, 0.02, 0.01]})
    d = backtest(p, C)
    assert (d["net"] == 0).all()
    assert (d["cost"] == 0).all()


def test_every_buy_and_sell_pays_one_side_of_costs():
    p = book({"A": [1, 0, 1, 1], "B": [0, 0, 0, 0]}, {"A": [0.0] * 4, "B": [0.0] * 4})
    d = backtest(p, C)
    np.testing.assert_allclose(d["cost"], [C / 2, C / 2, C / 2, 0.0])  # 1 trade over 2 slots


def test_losses_are_not_clipped():
    p = book({"A": [1, 1]}, {"A": [-0.30, 0.25]})
    p = p.dropna()
    d = backtest(p, 0.0)
    np.testing.assert_allclose(d["gross"].iloc[:2], [-0.30, 0.25])


def test_stop_loss_sells_at_the_stop_and_pays_to_get_back_in():
    p = book({"A": [1, 1, 1, 1]}, {"A": [0.01, 0.01, 0.01, 0.01]})
    p.loc[1, "entry_low"] = -0.05            # day 2 trades 5% below its open
    d = backtest(p, C, stop_loss=0.02)
    assert d["gross"].iloc[1] == pytest.approx(-0.02)
    np.testing.assert_allclose(d["cost"], [C, C, C, 0.0])  # buy; stop sale; buy back; hold


def test_target_takes_profit_and_the_stop_wins_a_tie():
    p = book({"A": [1, 1, 1, 1]}, {"A": [0.01, 0.01, 0.01, 0.01]})
    p.loc[0, "entry_high"] = 0.06            # target touched
    p.loc[2, ["entry_low", "entry_high"]] = [-0.03, 0.05]  # both touched
    d = backtest(p, 0.0, stop_loss=0.02, take_profit=0.04)
    np.testing.assert_allclose(d["gross"], [0.04, 0.01, -0.02, 0.01])


def test_performance_measures_drawdown_from_the_starting_capital():
    r = pd.Series([0.1, -0.5, 0.2], index=pd.to_datetime(["2020-01-01", "2020-07-01", "2021-01-01"]))
    perf = performance(r)
    assert perf["final_multiple"] == pytest.approx(1.1 * 0.5 * 1.2)
    assert perf["max_drawdown"] == pytest.approx(-0.5)
    assert performance(pd.Series([-0.1, 0.05], index=DATES[:2]))["max_drawdown"] == pytest.approx(-0.1)


def test_entry_and_exit_levels_hold_positions_through_noise():
    p = pd.DataFrame({"date": list(DATES) * 2, "ticker": ["A"] * 4 + ["B"] * 4,
                      "prob_up": [0.60, 0.50, 0.44, 0.70, 0.40, 0.56, 0.52, 0.30]})
    shuffled = p.sample(frac=1, random_state=0)
    sig = make_signals(shuffled, entry=0.55, exit_=0.45).reindex(p.index)
    assert sig.tolist() == [1, 1, 0, 1, 0, 1, 1, 0]
    plain = make_signals(p, entry=0.55, exit_=0.55)
    assert plain.tolist() == [1, 0, 0, 1, 0, 1, 0, 0]


def test_a_stock_missing_a_day_is_sold_and_bought_back():
    p = book({"A": [1, 1, 1, 1], "B": [0, 0, 0, 0]},
             {"A": [0.01, 0.02, 0.03, 0.04], "B": [0.0] * 4})
    p = p[~((p["ticker"] == "A") & (p["date"] == DATES[2]))]  # A has no row on day 3
    d = backtest(p, C)
    # Buy on day 1; sale at the end of day 2 (A is gone on day 3); buy back on day 4.
    np.testing.assert_allclose(d["cost"], [C / 2, C / 2, 0.0, C / 2])
    np.testing.assert_allclose(d["gross"], [0.005, 0.01, 0.0, 0.02])


def test_a_stock_that_leaves_for_good_is_sold_but_the_last_day_is_not():
    p = book({"A": [1, 1], "B": [1, 1, 1, 1]}, {"A": [0.0, 0.0], "B": [0.0] * 4})
    d = backtest(p, C)
    # Day 1: two buys; day 2: A is sold (no row after it); B stays open at the end.
    np.testing.assert_allclose(d["trades"], [2, 1, 0, 0])


def test_signals_restart_after_a_missing_day():
    p = pd.DataFrame({"date": list(DATES) * 2, "ticker": ["A"] * 4 + ["B"] * 4,
                      "prob_up": [0.60, 0.50, 0.50, 0.50, 0.40, 0.40, 0.40, 0.40]})
    assert make_signals(p, entry=0.55, exit_=0.45).tolist()[:4] == [1, 1, 1, 1]
    gap = p.drop(index=2).reset_index(drop=True)  # A missing on day 3
    # Day 4 starts flat again, and 0.50 is below the entry level.
    assert make_signals(gap, entry=0.55, exit_=0.45).tolist()[:3] == [1, 1, 0]


def test_levels_can_change_from_row_to_row_and_positions_carry_over():
    p = pd.DataFrame({"date": DATES, "ticker": "A", "prob_up": [0.60, 0.50, 0.52, 0.40],
                      "entry": [0.55, 0.55, 0.60, 0.60], "exit": [0.45, 0.45, 0.50, 0.50]})
    # Day 3 uses the new levels: 0.52 keeps the position (above the 0.50 exit)
    # although it would not open one (below the 0.60 entry).
    assert make_signals(p).tolist() == [1, 1, 1, 0]
