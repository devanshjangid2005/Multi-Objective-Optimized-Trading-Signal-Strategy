"""Labels must describe a trade that could really be placed."""

import numpy as np
import pandas as pd

from nifty_strategy.labels import make_labels


def two_stocks() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=5)
    a = pd.DataFrame({"date": dates, "ticker": "AAA.NS",
                      "open": [10.0, 11.0, 12.0, 13.0, 14.0],
                      "high": [10.5, 11.5, 12.5, 13.5, 14.5],
                      "low": [9.5, 10.0, 11.5, 12.5, 13.5],
                      "close": [10.2, 11.2, 12.2, 13.2, 14.2], "volume": 1000.0})
    b = a.assign(ticker="BBB.NS", open=a["open"] * 100, high=a["high"] * 100,
                 low=a["low"] * 100, close=a["close"] * 100)
    return pd.concat([b, a], ignore_index=True)  # deliberately not sorted


def test_return_runs_from_next_open_to_the_open_after():
    lab = make_labels(two_stocks())
    a = lab[lab["ticker"] == "AAA.NS"].reset_index(drop=True)
    assert np.isclose(a.loc[0, "fwd_ret"], 12.0 / 11.0 - 1)
    assert np.isclose(a.loc[2, "fwd_ret"], 14.0 / 13.0 - 1)
    assert a.loc[0, "label"] == 1.0
    assert a.loc[0, "label_end"] == pd.Timestamp("2024-01-03")


def test_stop_and_target_use_the_entry_days_range():
    a = make_labels(two_stocks())
    a = a[a["ticker"] == "AAA.NS"].reset_index(drop=True)
    assert np.isclose(a.loc[0, "entry_low"], 10.0 / 11.0 - 1)   # low of day 1 vs its open
    assert np.isclose(a.loc[0, "entry_high"], 11.5 / 11.0 - 1)


def test_last_two_days_have_no_label_and_never_borrow_another_stock():
    lab = make_labels(two_stocks())
    for _, g in lab.groupby("ticker"):
        assert g["label"].iloc[:3].notna().all()
        assert g["label"].iloc[3:].isna().all()
        assert g["fwd_ret"].iloc[3:].isna().all()


def test_label_does_not_use_the_close():
    prices = two_stocks()
    moved = prices.assign(close=prices["close"] * 1.5)
    pd.testing.assert_frame_equal(make_labels(prices), make_labels(moved))
