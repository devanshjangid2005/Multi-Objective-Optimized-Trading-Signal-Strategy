"""Weekly cross-sectional ranking: calendar, labels, features, book and tuning."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import FAST, dataset_from
from nifty_strategy import ranking as rk
from nifty_strategy.features import FEATURES
from nifty_strategy.model import XGB_KEYS
from nifty_strategy.synthetic import synthetic_prices
from nifty_strategy.tuning import GENES as SIGNAL_GENES

C = FAST.cost_per_side
PRICE_COLS = ["open", "high", "low", "close"]


def toy_prices(opens: dict, start: str = "2024-01-01", closes: dict | None = None) -> pd.DataFrame:
    """Prices on consecutive business days; None means no row that day.
    The close equals the open unless ``closes`` gives it."""
    n = len(next(iter(opens.values())))
    dates = pd.bdate_range(start, periods=n)
    rows = []
    for ticker, values in opens.items():
        close_values = (closes or {}).get(ticker, values)
        for d, o, c in zip(dates, values, close_values, strict=True):
            if o is not None:
                rows.append({"date": d, "ticker": ticker, "open": float(o), "high": max(o, c),
                             "low": min(o, c), "close": float(c), "volume": 1.0})
    return pd.DataFrame(rows)


def toy_preds(ranking: dict) -> pd.DataFrame:
    """Predictions from a best-first list of tickers per rebalance date."""
    return pd.DataFrame([{"date": pd.Timestamp(d), "ticker": t, "prob": 0.9 - 0.01 * i}
                         for d, tickers in ranking.items() for i, t in enumerate(tickers)])


def pipeline(prices: pd.DataFrame, cfg=FAST):
    market = rk.build_market(prices)
    table = rk.build_ranking_table(dataset_from(prices), market)
    return market, table, rk.prepare_rank_windows(table, cfg, min_train=100)


def shock_after(prices: pd.DataFrame, cutoff, seed: int = 0) -> pd.DataFrame:
    """Scramble every price and volume after ``cutoff``."""
    out = prices.copy()
    later = out["date"] > cutoff
    factor = np.exp(np.random.default_rng(seed).normal(0, 0.2, later.sum()))
    for col in PRICE_COLS:
        out.loc[later, col] = out.loc[later, col] * factor
    out.loc[later, "volume"] = out.loc[later, "volume"] * 3
    return out


def relative_edge_prices(n_tickers: int = 10, n_days: int = 900, seed: int = 0,
                         planted: float = 0.0) -> pd.DataFrame:
    """synthetic_prices-style random walks with a cross-sectional edge: each
    day's open-to-close move drifts by ``planted`` against the stock's 5-day
    return relative to the median stock at the previous close (a short-term
    reversal), so ranking on recent returns can pick next week's winners."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    o, c = np.empty((n_days, n_tickers)), np.empty((n_days, n_tickers))
    prev_close = 100.0 * np.arange(1, n_tickers + 1)
    for t in range(n_days):
        o[t] = prev_close * np.exp(rng.normal(0, 0.004, n_tickers))
        drift = 0.0
        if t > 5:
            r5 = c[t - 1] / c[t - 6] - 1
            drift = -planted * np.sign(r5 - np.median(r5))
        c[t] = o[t] * np.exp(drift + rng.normal(0, 0.012, n_tickers))
        prev_close = c[t]
    high = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.004, o.shape)))
    low = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.004, o.shape)))
    volume = np.round(np.exp(rng.normal(13, 0.3, o.shape)))
    return pd.concat([pd.DataFrame({"date": dates, "ticker": f"SYN{k}.NS", "open": o[:, k],
                                    "high": high[:, k], "low": low[:, k], "close": c[:, k],
                                    "volume": volume[:, k]}) for k in range(n_tickers)],
                     ignore_index=True)


@pytest.fixture(scope="module")
def changing_universe() -> pd.DataFrame:
    """Six stocks: SYN5 joins late, SYN4 leaves early, SYN3 has a data gap."""
    prices = synthetic_prices(n_tickers=6, n_days=800, seed=2)
    days = prices["date"].drop_duplicates().sort_values().reset_index(drop=True)
    drop = (((prices["ticker"] == "SYN5.NS") & (prices["date"] < days[250]))
            | ((prices["ticker"] == "SYN4.NS") & (prices["date"] > days[520]))
            | ((prices["ticker"] == "SYN3.NS") & prices["date"].between(days[400], days[403])))
    return prices[~drop].reset_index(drop=True)


# --------------------------------------------------------------------------
# Calendar, labels, features
# --------------------------------------------------------------------------

def test_rebalance_dates_are_each_weeks_last_trading_day():
    days = pd.bdate_range("2024-01-01", "2024-01-26")
    days = days[days != pd.Timestamp("2024-01-12")]                    # Friday holiday
    days = days.append(pd.DatetimeIndex(["2024-01-20"])).sort_values()  # Saturday session
    got = rk.rebalance_dates(days)
    # Jan 26 is the last day of the data: nothing to trade at, so no rebalance.
    assert list(got) == list(pd.to_datetime(["2024-01-05", "2024-01-11", "2024-01-20"]))


def test_weekly_label_is_the_excess_open_to_open_return_over_five_days():
    prices = toy_prices({"A": [10, 11, 12, 13, 14, 15, 16, 17, 18],
                         "B": [20] * 9,
                         "C": [30, 30, 30, 30, 30, 30, None, 33, 30]})  # no row on day 6
    market = rk.build_market(prices)
    d = market.dates
    rows = prices[["date", "ticker"]]
    rows = rows[~((rows["date"] == d[1]) & (rows["ticker"] == "C"))]  # C not in the universe on day 1
    rows = rows.sort_values(["date", "ticker"]).reset_index(drop=True)
    lab = pd.concat([rows, rk.weekly_labels(rows, market)], axis=1).set_index(["date", "ticker"])

    a0 = 16 / 11 - 1  # day 0: buy at the open of day 1, sell at the open of day 6
    assert lab.loc[(d[0], "A"), "fwd_ret_5"] == pytest.approx(a0)
    assert lab.loc[(d[0], "A"), "excess_ret_5"] == pytest.approx(a0 / 2)   # C has no exit price
    assert lab.loc[(d[0], "B"), "excess_ret_5"] == pytest.approx(-a0 / 2)
    assert np.isnan(lab.loc[(d[0], "C"), "label"])
    assert lab.loc[(d[0], "A"), "label"] == 1.0 and lab.loc[(d[0], "B"), "label"] == 0.0
    assert lab.loc[(d[0], "A"), "label_end"] == d[6]

    a1 = 17 / 12 - 1  # day 1: only A and B are present
    assert lab.loc[(d[1], "A"), "excess_ret_5"] == pytest.approx(a1 / 2)

    a2 = 18 / 13 - 1  # day 2: three stocks, C flat from day 3 to day 8
    assert lab.loc[(d[2], "C"), "fwd_ret_5"] == pytest.approx(0.0)
    assert lab.loc[(d[2], "A"), "excess_ret_5"] == pytest.approx(a2 * 2 / 3)
    assert lab.loc[(d[2], "C"), "excess_ret_5"] == pytest.approx(-a2 / 3)
    assert lab.loc[(d[2], "A"), "label_end"] == d[8]

    late = lab.loc[d[3]:]  # no full horizon left
    assert late["label"].isna().all() and late["label_end"].isna().all()


def test_features_become_percentile_ranks_among_the_stocks_present():
    rows = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 2
                                                + ["2024-01-03"]),
                         "ticker": ["A", "B", "C", "A", "C", "B"]})
    for i, f in enumerate(FEATURES):
        rows[f] = [0.1, -0.2, 0.3, 5.0, 1.0, 7.0] if i % 2 else [1.0, 1.0, 2.0, 0.0, 0.0, 3.0]
    ranked = rk.rank_features(rows)
    np.testing.assert_allclose(ranked[FEATURES[0]], [0.25, 0.25, 1.0, 0.5, 0.5, 0.5])  # ties
    np.testing.assert_allclose(ranked[FEATURES[1]], [0.5, 0.0, 1.0, 1.0, 0.0, 0.5])


# --------------------------------------------------------------------------
# No look-ahead
# --------------------------------------------------------------------------

def test_later_prices_change_neither_features_nor_earlier_predictions():
    prices = synthetic_prices(n_tickers=5, n_days=800, seed=4)
    _, table, windows = pipeline(prices)
    assert len(windows) >= 4
    assert all(w.last_train_label_end < w.start for w in windows)
    cutoff = windows[1].start + pd.DateOffset(months=FAST.retrain_months)
    _, shocked, s_windows = pipeline(shock_after(prices, cutoff))

    upto = table["date"] <= cutoff
    cols = ["date", "ticker", *FEATURES]
    pd.testing.assert_frame_equal(table.loc[upto, cols], shocked.loc[upto, cols])
    known = table["label_end"] <= cutoff
    cols = ["fwd_ret_5", "excess_ret_5", "label", "label_end"]
    pd.testing.assert_frame_equal(table.loc[known, cols], shocked.loc[known, cols])

    params = rk.DEFAULT_RANKING_PARAMS
    before = rk.predict_ranks(table, windows[:2], FAST, params)
    after = rk.predict_ranks(shocked, s_windows[:2], FAST, params)
    np.testing.assert_array_equal(before["prob"].to_numpy(), after["prob"].to_numpy())
    later = rk.predict_ranks(table, windows[2:], FAST, params)
    later_shocked = rk.predict_ranks(shocked, s_windows[2:], FAST, params)
    assert not np.array_equal(later["prob"].to_numpy(), later_shocked["prob"].to_numpy())


# --------------------------------------------------------------------------
# Book: costs, buffer, benchmark, missing prices
# --------------------------------------------------------------------------

def test_costs_cover_the_first_purchase_drift_rebalancing_and_full_switches():
    a = [100] * 6 + [102, 104, 106, 108, 110] + [110] * 6   # A gains 10% in week 2
    prices = toy_prices({"A": a, "B": [100] * 17, "C": [50] * 17, "D": [50] * 17})
    market = rk.build_market(prices)
    preds = toy_preds({"2024-01-05": "ABCD", "2024-01-12": "ABCD", "2024-01-19": "CDAB"})
    daily, holdings = rk.simulate(preds, market, top_k=2, buffer=0, cost_per_side=C)

    trades = daily[daily["rebalance"]]
    assert list(trades.index) == list(pd.to_datetime(["2024-01-08", "2024-01-15", "2024-01-22"]))
    drift = abs(0.5 - 110 / 210) + abs(0.5 - 100 / 210)  # same names, weights reset to equal
    np.testing.assert_allclose(trades["turnover"], [1.0, drift, 2.0])
    np.testing.assert_allclose(trades["cost"], [C, C * drift, 2 * C])
    assert (daily.loc[~daily["rebalance"], "cost"] == 0).all()
    assert daily.loc["2024-01-08", "gross"] == pytest.approx(0.5 * 0.02)
    assert daily.loc["2024-01-08", "net"] == pytest.approx((1 - C) * 1.01 - 1)
    assert set(holdings.loc[holdings["date"] == pd.Timestamp("2024-01-19"), "ticker"]) == {"C", "D"}


def test_buffer_keeps_held_stocks_until_they_fall_below_top_k_plus_buffer():
    ranked = np.arange(10)
    held = np.zeros(10, dtype=bool)
    held[[3, 8]] = True
    assert rk.select_holdings(ranked, held, top_k=3, buffer=0) == [0, 1, 2]
    assert rk.select_holdings(ranked, held, top_k=3, buffer=2) == [3, 0, 1]
    assert rk.select_holdings(ranked, held, top_k=3, buffer=6) == [3, 8, 0]
    assert rk.select_holdings(ranked[:2], held, top_k=3, buffer=0) == [0, 1]  # fewer stocks than slots


def test_benchmark_is_the_equal_weight_average_of_the_stocks_present():
    rng = np.random.default_rng(0)
    opens = {t: list(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 12)))) for t in "ABC"}
    prices = toy_prices(opens)
    market = rk.build_market(prices)
    preds = toy_preds({"2024-01-05": "ABC", "2024-01-12": "BA"})  # C not present on Jan 12
    daily, _ = rk.simulate(preds, market, top_k=1, buffer=0, cost_per_side=C)

    o = prices.pivot(index="date", columns="ticker", values="open")
    week1 = daily.loc["2024-01-08":"2024-01-12", "benchmark"]
    expected1 = (o.loc["2024-01-15"] / o.loc["2024-01-08"] - 1).mean()
    assert (1 + week1).prod() - 1 == pytest.approx(expected1)
    first_day = (o.loc["2024-01-09"] / o.loc["2024-01-08"] - 1).mean()
    assert week1.iloc[0] == pytest.approx(first_day)
    expected2 = (o.loc["2024-01-16", ["A", "B"]] / o.loc["2024-01-15", ["A", "B"]] - 1).mean()
    assert daily.loc["2024-01-15", "benchmark"] == pytest.approx(expected2)
    assert daily.loc["2024-01-15", "turnover"] == pytest.approx(2.0)  # A sold, B bought


def test_held_stock_without_prices_earns_nothing_and_is_sold_at_the_next_rebalance():
    x_open = [10] * 5 + [10, 10.5] + [None] * 5       # X's rows stop on Tuesday Jan 9
    x_close = [10] * 5 + [10, 11.0] + [None] * 5
    prices = toy_prices({"X": x_open, "Y": [20] * 12}, closes={"X": x_close})
    market = rk.build_market(prices)
    preds = toy_preds({"2024-01-05": "XY", "2024-01-12": "Y"})
    daily, holdings = rk.simulate(preds, market, top_k=1, buffer=0, cost_per_side=C)

    np.testing.assert_allclose(daily.loc["2024-01-08":"2024-01-12", "gross"],
                               [0.05, 11 / 10.5 - 1, 0, 0, 0])  # valued at its last close
    assert daily.loc["2024-01-15", "turnover"] == pytest.approx(2.0)
    assert list(holdings["ticker"]) == ["X", "Y"]


def test_stocks_joining_and_leaving_the_universe(changing_universe):
    data = dataset_from(changing_universe)
    market = rk.build_market(changing_universe)
    table = rk.build_ranking_table(data, market)
    windows = rk.prepare_rank_windows(table, FAST, min_train=100)
    preds = rk.predict_ranks(table, windows, FAST, rk.DEFAULT_RANKING_PARAMS)
    daily, holdings = rk.simulate(preds, market, top_k=2, buffer=1, cost_per_side=C)

    present = data.groupby("date")["ticker"].apply(frozenset)
    predicted = preds.groupby("date")["ticker"].apply(frozenset)
    assert (predicted == present.loc[predicted.index]).all()
    assert predicted.apply(len).nunique() > 1                       # the universe really changed
    by_date = table.groupby("date")
    np.testing.assert_allclose(by_date[FEATURES].mean().to_numpy(), 0.5)
    assert by_date["excess_ret_5"].mean().abs().max() < 1e-12
    assert np.isfinite(daily[["gross", "net", "benchmark"]].to_numpy()).all()
    assert daily.index.is_unique and daily.index.is_monotonic_increasing

    first_seen = data.groupby("ticker")["date"].min()
    last_seen = data.groupby("ticker")["date"].max()
    assert (holdings["date"] >= holdings["ticker"].map(first_seen)).all()
    assert (holdings["date"] <= holdings["ticker"].map(last_seen)).all()
    held_on = holdings.groupby("date")["ticker"].apply(frozenset)
    assert all(held_on[d] <= present[d] for d in held_on.index)


# --------------------------------------------------------------------------
# The model finds a planted edge and nothing else
# --------------------------------------------------------------------------

@pytest.mark.parametrize("planted", [0.004, 0.0])
def test_planted_cross_sectional_edge_is_found_and_none_is_invented(planted):
    prices = relative_edge_prices(n_tickers=10, n_days=900, seed=5, planted=planted)
    market, table, windows = pipeline(prices)
    preds = rk.predict_ranks(table, windows, FAST, rk.DEFAULT_RANKING_PARAMS)
    book = rk.evaluate_book(preds, market, {"top_k": 3, "buffer": 0}, FAST).summary
    if planted:
        # About +33% a year against +7% for the benchmark, after costs.
        assert book["strategy"]["cagr"] > book["benchmark"]["cagr"] + 0.10
        assert book["rank_ic"] > 0.1
    else:
        assert abs(book["rank_ic"]) < 0.1


# --------------------------------------------------------------------------
# NSGA-II and the study
# --------------------------------------------------------------------------

def test_genes_extend_the_xgboost_genes_of_tuning():
    signal = {g[0]: g for g in SIGNAL_GENES}
    assert [g[0] for g in rk.GENES] == [*XGB_KEYS, "top_k", "buffer"]
    assert all(g == signal[g[0]] for g in rk.GENES[:len(XGB_KEYS)])
    assert rk.GENES[-2:] == [("top_k", 5, 20, True), ("buffer", 0, 15, True)]


def test_nsga2_is_repeatable_and_respects_its_bounds():
    prices = synthetic_prices(n_tickers=6, n_days=700, seed=5)
    market, table, windows = pipeline(prices)
    runs = [rk.nsga2(rk.GENES, rk.make_evaluator(table, windows[:2], market, FAST), FAST)
            for _ in range(2)]
    for run in runs:
        run.pop("seconds")
    assert json.dumps(runs[0], sort_keys=True) == json.dumps(runs[1], sort_keys=True)
    result = runs[0]
    assert result["evaluations"] >= FAST.population
    for cand in result["all_candidates"]:
        for name, low, high, is_int in rk.GENES:
            assert low <= cand["params"][name] <= high
            if is_int:
                assert isinstance(cand["params"][name], int)
    front = result["pareto_front"]
    for p in front:
        assert not any(c["cagr"] > p["cagr"] and c["max_drawdown"] > p["max_drawdown"] for c in front)
    assert result["chosen"] in front


def test_study_reports_default_and_tuned_settings_and_reuses_a_saved_search(tmp_path, monkeypatch):
    prices = synthetic_prices(n_tickers=6, n_days=900, seed=6)
    data = dataset_from(prices)
    cfg = replace(FAST, validation_start="2019-07-01", test_start="2020-07-01")
    path = tmp_path / "ranking_nsga2.json"

    plain = rk.run_ranking_study(prices, data, cfg)
    assert plain["nsga2"] is None and plain["tuned"] is None
    assert set(plain["default"]) == {"full_period", "validation", "test"}
    test_curve = plain["curves"]["default_test"]
    assert test_curve.index[0] >= pd.Timestamp(cfg.test_start)
    assert plain["default"]["test"]["strategy"]["days"] == len(test_curve)

    tuned = rk.run_ranking_study(prices, data, cfg, tuning=path)  # no file yet: runs and saves
    assert path.exists()
    assert tuned["tuned"]["params"] == tuned["nsga2"]["chosen"]["params"]
    assert all(w < cfg.test_start for w in tuned["nsga2"]["validation_windows"])
    assert tuned["curves"]["tuned_test"].index[0] >= pd.Timestamp(cfg.test_start)

    def no_search(*args, **kwargs):
        raise AssertionError("the saved search should have been loaded")

    monkeypatch.setattr(rk, "nsga2", no_search)
    again = rk.run_ranking_study(prices, data, cfg, tuning=path)
    assert again["tuned"]["test"] == tuned["tuned"]["test"]
