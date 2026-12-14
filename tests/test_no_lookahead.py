"""Nothing may see the future: features, labels and walk-forward predictions."""

import numpy as np
import pandas as pd

from conftest import FAST, dataset_from
from nifty_strategy.config import DEFAULT_PARAMS
from nifty_strategy.features import FEATURES, build_features
from nifty_strategy.model import predict_windows, prepare_windows
from nifty_strategy.synthetic import synthetic_prices

PRICE_COLS = ["open", "high", "low", "close"]


def shock_after(prices: pd.DataFrame, cutoff, seed: int = 0) -> pd.DataFrame:
    """Scramble every price and volume after ``cutoff``."""
    out = prices.copy()
    later = out["date"] > cutoff
    factor = np.exp(np.random.default_rng(seed).normal(0, 0.2, later.sum()))
    for col in PRICE_COLS:
        out.loc[later, col] = out.loc[later, col] * factor
    out.loc[later, "volume"] = out.loc[later, "volume"] * 3
    return out


def up_to(frame: pd.DataFrame, cutoff) -> pd.DataFrame:
    return frame[frame["date"] <= cutoff].reset_index(drop=True)


def test_features_are_unchanged_when_later_history_is_removed(prices):
    cutoff = prices["date"].drop_duplicates().iloc[500]
    full, _ = build_features(prices)
    cut, _ = build_features(prices[prices["date"] <= cutoff])
    pd.testing.assert_frame_equal(up_to(full, cutoff), cut.reset_index(drop=True))


def test_features_are_unchanged_when_future_prices_change(prices):
    cutoff = prices["date"].drop_duplicates().iloc[500]
    a, _ = build_features(prices)
    b, _ = build_features(shock_after(prices, cutoff))
    pd.testing.assert_frame_equal(up_to(a, cutoff), up_to(b, cutoff))


def test_one_stock_never_affects_another_stocks_features(prices):
    other = prices.copy()
    mask = other["ticker"] == "SYN1.NS"
    other.loc[mask, PRICE_COLS] = other.loc[mask, PRICE_COLS] * 3.7
    other.loc[mask, "volume"] = other.loc[mask, "volume"] / 5
    a, _ = build_features(prices)
    b, _ = build_features(other)
    only_0 = lambda f: f[f["ticker"] == "SYN0.NS"].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(only_0(a), only_0(b))


def test_features_contain_no_missing_or_infinite_values(dataset):
    assert np.isfinite(dataset[FEATURES].to_numpy()).all()


def test_training_labels_are_known_before_each_test_quarter(dataset):
    windows = prepare_windows(dataset, FAST, min_train=100, min_test=20)
    assert len(windows) >= 4
    for w in windows:
        assert w.last_train_label_end < w.start


def test_future_prices_do_not_change_earlier_predictions(prices, dataset):
    windows = prepare_windows(dataset, FAST, min_train=100, min_test=20)
    end_of_second = windows[1].start + pd.DateOffset(months=FAST.retrain_months)
    shocked = dataset_from(shock_after(prices, end_of_second))
    windows_shocked = prepare_windows(shocked, FAST, min_train=100, min_test=20)

    before = predict_windows(dataset, windows[:2], FAST, DEFAULT_PARAMS)
    after = predict_windows(shocked, windows_shocked[:2], FAST, DEFAULT_PARAMS)
    np.testing.assert_array_equal(before["prob_up"].to_numpy(), after["prob_up"].to_numpy())
    # ...while the later quarters really did change.
    later = predict_windows(dataset, windows[2:], FAST, DEFAULT_PARAMS)
    later_shocked = predict_windows(shocked, windows_shocked[2:], FAST, DEFAULT_PARAMS)
    assert not np.array_equal(later["prob_up"].to_numpy(), later_shocked["prob_up"].to_numpy())


def test_runs_are_repeatable(dataset):
    windows = prepare_windows(dataset, FAST, min_train=100, min_test=20)
    a = predict_windows(dataset, windows, FAST, DEFAULT_PARAMS)
    b = predict_windows(dataset, windows, FAST, DEFAULT_PARAMS)
    pd.testing.assert_frame_equal(a, b)


def test_pipeline_finds_a_real_edge_when_one_exists():
    """With a known, tradeable pattern planted in the prices, the same
    pipeline must find it. Guards against a pipeline that shows no edge
    only because it is broken."""
    planted = dataset_from(synthetic_prices(n_tickers=4, n_days=900, seed=3, planted=0.006))
    windows = prepare_windows(planted, FAST, min_train=100, min_test=20)
    preds = predict_windows(planted, windows, FAST, DEFAULT_PARAMS)
    accuracy = (preds["signal"] == preds["label"]).mean()
    assert accuracy > 0.55  # about 0.57 here; a broken pipeline scores about 0.50
