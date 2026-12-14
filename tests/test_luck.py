"""Luck test: random strategies with the strategy's exposure and switching."""

import numpy as np
import pandas as pd
import pytest

from nifty_strategy.backtest import backtest
from nifty_strategy.luck import luck_test, make_panel, markov_paths, net_returns, path_stats

C = 0.0015


def ragged_preds(seed: int = 0, days: int = 300, tickers: int = 6) -> pd.DataFrame:
    """Random returns and signals; some stocks leave, return or join late."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=days)
    p = pd.DataFrame({"date": np.repeat(dates, tickers),
                      "ticker": np.tile([f"S{k}" for k in range(tickers)], days)})
    p["fwd_ret"] = rng.normal(0.0005, 0.015, len(p))
    p["signal"] = (rng.random(len(p)) < 0.6).astype("int64")
    p["entry_low"], p["entry_high"] = -0.05, 0.05
    day = p["date"].map({d: i for i, d in enumerate(dates)})
    drop = (((p["ticker"] == "S0") & day.between(100, 109))    # out for two weeks
            | ((p["ticker"] == "S1") & (day > 200))             # leaves for good
            | ((p["ticker"] == "S2") & (day < 50)))             # joins late
    return p[~drop].reset_index(drop=True)


def test_net_returns_match_the_backtest_including_missing_days():
    preds = ragged_preds()
    panel = make_panel(preds)
    daily = backtest(preds, C)
    np.testing.assert_allclose(net_returns(panel, panel.signal, C), daily["net"].to_numpy())
    many = np.stack([panel.signal, 1 - panel.signal])
    np.testing.assert_allclose(net_returns(panel, many, C)[0], daily["net"].to_numpy())


def test_always_invested_without_costs_is_the_benchmark():
    preds = ragged_preds(seed=1)
    panel = make_panel(preds)
    bench = backtest(preds, 0.0)["benchmark"].to_numpy()
    np.testing.assert_allclose(net_returns(panel, np.ones_like(panel.signal), 0.0), bench)


@pytest.mark.parametrize("chains", [1, 6])
def test_random_paths_have_the_target_exposure_and_switch_rate(chains):
    panel = make_panel(ragged_preds(seed=2))
    days, stocks = panel.valid.shape
    paths = markov_paths(np.random.default_rng(3), (300, days, chains), 0.65, 0.04)
    paths = np.broadcast_to(paths, (300, days, stocks))
    stats = np.array([path_stats(panel, path) for path in paths])
    assert stats[:, 0].mean() == pytest.approx(0.65, abs=0.01)
    assert stats[:, 1].mean() == pytest.approx(0.04, abs=0.002)


def test_luck_test_reports_the_strategy_against_the_random_draws():
    preds = ragged_preds(seed=4)
    panel = make_panel(preds)
    exposure, switch_rate = path_stats(panel, panel.signal)
    res = luck_test(preds, C, draws=200, seed=7, variant="independent")
    assert (res["exposure"], res["switch_rate"]) == (exposure, switch_rate)
    assert res["strategy_final_multiple"] == pytest.approx(
        np.prod(1 + backtest(preds, C)["net"]))
    finals = np.array(res["random_final_multiples"])
    assert len(finals) == 200
    assert res["percentile"] == pytest.approx(
        100 * (finals < res["strategy_final_multiple"]).mean(), abs=0.5)
    again = luck_test(preds, C, draws=200, seed=7, variant="independent")
    assert again["random_final_multiples"] == res["random_final_multiples"]


def test_foresight_beats_every_random_strategy_and_cash_ties_with_them():
    preds = ragged_preds(seed=5)
    foresight = preds.assign(signal=(preds["fwd_ret"] > 0).astype("int64"))
    assert luck_test(foresight, C, draws=100, variant="common")["percentile"] == 100.0
    cash = luck_test(preds.assign(signal=0), C, draws=100, variant="common")
    assert cash["percentile"] == 50.0 and cash["random_final_multiple"]["p50"] == 1.0
    with pytest.raises(ValueError):
        luck_test(preds, C, variant="other")
