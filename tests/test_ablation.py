"""The NSE comparison runs both arms on exactly the same rows."""

from dataclasses import replace

import numpy as np
from conftest import FAST, dataset_from

from nifty_strategy.ablation import nse_comparison
from nifty_strategy.nse import NSE_FEATURES
from nifty_strategy.synthetic import synthetic_prices


def test_both_arms_use_the_same_rows_and_report_both_models():
    prices = synthetic_prices(n_tickers=4, n_days=900, seed=4)
    data = dataset_from(prices)
    rng = np.random.default_rng(0)
    feats = data[["date", "ticker"]].copy()
    for name in NSE_FEATURES:
        feats[name] = rng.normal(size=len(feats))
    feats = feats.iloc[100:]  # some rows have no NSE data and must be left out of both arms
    cfg = replace(FAST, validation_start="2019-07-01", test_start="2020-07-01")

    out = nse_comparison(data, prices, feats, cfg)

    assert out["rows_used"] == len(data) - 100
    assert out["rows_without_nse_data"] == 100
    daily = out["daily_model"]
    assert daily["price_features"]["full_period"]["rows"] == daily["price_and_nse_features"]["full_period"]["rows"]
    for arm in daily.values():
        assert 0 <= arm["full_period"]["auc"] <= 1
        assert arm["test"]["rows"] < arm["full_period"]["rows"]
    ranking = out["weekly_ranking"]
    assert set(ranking) == {"price_features", "price_and_nse_features"}
    assert all(isinstance(r["full_period"]["rank_ic"], float) for r in ranking.values())
