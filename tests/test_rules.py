"""Yardstick rules: trend rules, index return timing and the survivorship check."""

import numpy as np
import pandas as pd
import pytest

from nifty_strategy.backtest import backtest
from nifty_strategy.labels import make_labels
from nifty_strategy.rules import (
    compare, index_returns, market_sma_rule, sma_rule, survivorship_check,
)
from nifty_strategy.synthetic import synthetic_prices

C = 0.0015


def index_frame(dates, closes, opens=None) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    opens = closes * 0.999 if opens is None else np.asarray(opens, dtype=float)
    return pd.DataFrame({"date": dates, "symbol": "^NSEI", "open": opens,
                         "high": np.maximum(opens, closes) * 1.01,
                         "low": np.minimum(opens, closes) * 0.99, "close": closes})


def test_stock_trend_rule_compares_each_close_with_its_own_average(prices, dataset):
    rule = sma_rule(prices, dataset, days=50)
    for ticker in ("SYN0.NS", "SYN2.NS"):
        close = prices[prices["ticker"] == ticker].set_index("date")["close"]
        expected = (close > close.rolling(50).mean()).astype("int64")
        got = rule[rule["ticker"] == ticker].set_index("date")["signal"]
        pd.testing.assert_series_equal(got, expected.reindex(got.index), check_names=False)
    assert 0 < rule["signal"].mean() < 1


def test_trend_rules_only_look_back(prices, dataset):
    cut = dataset["date"].iloc[len(dataset) // 2]
    shocked = prices.copy()
    shocked.loc[shocked["date"] > cut, ["open", "high", "low", "close"]] *= 3.0
    before = dataset["date"] <= cut
    a, b = sma_rule(prices, dataset, 50), sma_rule(shocked, dataset, 50)
    assert (a.loc[before, "signal"] == b.loc[before, "signal"]).all()
    dates = pd.DatetimeIndex(prices["date"].drop_duplicates().sort_values())
    closes = 100 + np.cumsum(np.random.default_rng(0).normal(0, 1, len(dates)))
    late = np.where(dates > cut, 3.0, 1.0)
    a = market_sma_rule(index_frame(dates, closes), dataset, 50)
    b = market_sma_rule(index_frame(dates, closes * late), dataset, 50)
    assert (a.loc[before, "signal"] == b.loc[before, "signal"]).all()


def test_market_rule_holds_every_stock_while_the_index_is_above_its_average(dataset):
    dates = pd.DatetimeIndex(dataset["date"].drop_duplicates().sort_values())
    half = len(dates) // 2
    closes = np.r_[np.linspace(100, 200, half), np.linspace(200, 50, len(dates) - half)]
    rule = market_sma_rule(index_frame(dates, closes), dataset, days=20)
    index = pd.Series(closes, index=dates)
    on = (index > index.rolling(20).mean()).astype("int64")
    assert (rule["signal"].to_numpy() == dataset["date"].map(on).to_numpy()).all()
    assert rule.groupby("date")["signal"].nunique().max() == 1  # all or nothing

    missing = dates[half + 30]  # no index bar that day: the last known close decides
    gap = index_frame(dates, closes)
    rule = market_sma_rule(gap[gap["date"] != missing], dataset, days=20)
    on_day = rule.loc[rule["date"] == missing, "signal"].iloc[0]
    assert on_day == rule.loc[rule["date"] == dates[half + 29], "signal"].iloc[0]


def test_index_returns_use_next_open_timing_and_multiply_up_to_buy_and_hold():
    cal = pd.bdate_range("2024-01-01", periods=8)
    opens = np.array([100.0, 101.0, 103.0, 102.0, 104.0, 107.0, 106.0, 110.0])
    market = index_frame(cal, opens, opens)
    market = market[market["date"] != cal[4]]  # the index has no bar on day 5
    r = index_returns(market, cal)
    assert r.iloc[0] == pytest.approx(103 / 101 - 1)        # open of day 2 -> open of day 3
    assert r.iloc[2] == pytest.approx(0.0)                   # day 5's open is day 4's
    assert np.prod(1 + r.dropna()) == pytest.approx(110 / 101)
    assert r.iloc[-2:].isna().all()


def test_compare_runs_the_rules_through_the_same_backtest(prices, dataset):
    dates = pd.DatetimeIndex(prices["date"].drop_duplicates().sort_values())
    closes = np.linspace(100, 300, len(dates))  # always above its average after 20 days
    rows = dataset[dataset["date"] > dates[30]]
    res = compare(prices, index_frame(dates, closes), rows, C, days=20)

    market = res["market_trend_rule"]
    assert market["avg_exposure"] == 1.0
    bench = backtest(rows.assign(signal=1), 0.0)["benchmark"]
    assert market["daily_net"].iloc[0] == pytest.approx(bench.iloc[0] - C)  # the first buy
    np.testing.assert_allclose(market["daily_net"].iloc[1:], bench.iloc[1:])

    first, last = dates.get_loc(rows["date"].min()), dates.get_loc(rows["date"].max())
    opens = closes * 0.999
    nifty = res["nifty50_price_index"]["strategy"]
    assert nifty["final_multiple"] == pytest.approx(opens[last + 2] / opens[first + 1])
    stock = res["stock_trend_rule"]
    assert 0 < stock["avg_exposure"] < 1 and stock["turnover_per_year"] > 0


def test_survivorship_check_trades_the_members_of_each_day():
    raw = synthetic_prices(n_tickers=2, n_days=60, start="2023-06-01", seed=4)
    raw["ticker"] = raw["ticker"].map({"SYN0.NS": "HDFC.NS", "SYN1.NS": "LTIM.NS"})
    dates = pd.DatetimeIndex(raw["date"].drop_duplicates().sort_values())
    res = survivorship_check(raw, dates)

    ret = make_labels(raw).dropna(subset=["fwd_ret"]).pivot(index="date", columns="ticker",
                                                             values="fwd_ret")
    switch = pd.Timestamp("2023-07-13")  # HDFC left the index, LTIMindtree joined
    real = ret["HDFC.NS"].where(ret.index < switch, ret["LTIM.NS"])
    assert res["june_2024_list"]["final_multiple"] == pytest.approx(np.prod(1 + ret["LTIM.NS"]))
    assert res["point_in_time_members"]["final_multiple"] == pytest.approx(np.prod(1 + real))
    assert res["point_in_time_members"]["avg_stocks_per_day"] == 1.0
