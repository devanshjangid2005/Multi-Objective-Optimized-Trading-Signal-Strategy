"""Point-in-time NIFTY 50 membership and the price snapshot's ticker list."""

import pandas as pd
import pytest

from nifty_strategy import universe
from nifty_strategy.config import Config
from nifty_strategy.data import load_prices, snapshot_paths, write_snapshot
from nifty_strategy.synthetic import synthetic_prices
from nifty_strategy.universe import (
    NIFTY50_JUNE_2024, NIFTY50_LATEST, all_symbols, compositions, coverage, member_days,
    member_mask, members_on, membership_intervals, nse_symbol, symbols_between, to_ticker,
)

# The index on 1 January 2015 as published by NSE Indices (Sesa Sterlite under
# its later symbol VEDL).
JANUARY_2015 = {
    "ACC", "AMBUJACEM", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO", "BANKBARODA", "BHARTIARTL",
    "BHEL", "BPCL", "CAIRN", "CIPLA", "COALINDIA", "DLF", "DRREDDY", "GAIL", "GRASIM",
    "HCLTECH", "HDFC", "HDFCBANK", "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK",
    "IDFC", "INDUSINDBK", "INFY", "ITC", "JINDALSTEL", "KOTAKBANK", "LT", "LUPIN", "M&M",
    "MARUTI", "NMDC", "NTPC", "ONGC", "PNB", "POWERGRID", "RELIANCE", "SBIN", "SUNPHARMA",
    "TATAMOTORS", "TATAPOWER", "TATASTEEL", "TCS", "TECHM", "ULTRACEMCO", "VEDL", "WIPRO",
    "ZEEL",
}


# NSE Indices' constituent file (ind_nifty50list.csv) of 14 December 2026.
DECEMBER_2026 = {
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO",
    "BAJAJFINSV", "BAJFINANCE", "BEL", "BHARTIARTL", "BSE", "CIPLA", "COALINDIA", "DRREDDY",
    "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE",
    "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM", "TATASTEEL", "TCS", "TECHM",
    "TITAN", "TMPV", "TRENT", "ULTRACEMCO",
}


def test_the_list_walked_back_to_2015_is_the_published_one():
    assert set(compositions()[0][1]) == JANUARY_2015
    assert {nse_symbol(s) for s in compositions()[-1][1]} == DECEMBER_2026
    assert set(compositions()[-1][1]) == set(NIFTY50_LATEST)
    assert members_on("2024-06-26") == set(NIFTY50_JUNE_2024)
    assert members_on("2024-09-27") == set(NIFTY50_JUNE_2024)


def test_every_period_has_50_members_except_while_the_tata_motors_dvr_was_in():
    for start, members in compositions():
        dvr = pd.Timestamp("2016-04-01") <= start <= pd.Timestamp("2017-09-28")
        assert len(members) == (51 if dvr else 50), start
        assert ("TATAMTRDVR" in members) == dvr


def test_a_change_counts_from_its_effective_date():
    cases = [("VEDL.NS", "2016-03-31", True), ("VEDL.NS", "2016-04-01", False),
             ("VEDL.NS", "2017-05-26", True), ("HDFC.NS", "2023-07-12", True),
             ("HDFC.NS", "2023-07-13", False), ("LTIM.NS", "2023-07-12", False),
             ("LTIM.NS", "2023-07-13", True), ("SHRIRAMFIN.NS", "2024-06-26", True),
             ("TATAMTRDVR.NS", "2017-09-28", True), ("TATAMTRDVR.NS", "2017-09-29", False),
             ("LTIM.NS", "2024-09-27", True), ("LTIM.NS", "2024-09-30", False),
             ("TRENT.NS", "2024-09-30", True), ("ETERNAL.NS", "2025-03-27", False),
             ("ETERNAL.NS", "2025-03-28", True), ("INDUSINDBK.NS", "2025-09-29", True),
             ("INDUSINDBK.NS", "2025-09-30", False), ("WIPRO.NS", "2026-09-29", True),
             ("WIPRO.NS", "2026-09-30", False), ("BSE.NS", "2026-09-30", True)]
    tickers, dates, expected = zip(*cases, strict=True)
    mask = member_mask(pd.Series(pd.to_datetime(dates)), pd.Series(tickers))
    assert mask.tolist() == list(expected)
    assert "SHREECEM" in members_on("2020-03-19") and "YESBANK" not in members_on("2020-03-19")


@pytest.mark.parametrize("last_change, message", [
    (("2024-03-28", ("UPL",), ("SHRIRAMFIN", "ZOMATO")), "ZOMATO"),   # not a member after
    (("2024-03-28", ("UPL", "TCS"), ("SHRIRAMFIN",)), "TCS"),         # still a member after
    (("2024-03-28", ("UPL",), ("SHRIRAMFIN", "TCS")), "49 members"),  # TCS joined long before
])
def test_inconsistent_changes_fail_loudly(monkeypatch, last_change, message):
    at = [c[0] for c in universe.CHANGES].index(last_change[0])
    changes = (*universe.CHANGES[:at], last_change, *universe.CHANGES[at + 1:])
    monkeypatch.setattr(universe, "CHANGES", changes)
    compositions.cache_clear()
    try:
        with pytest.raises(ValueError, match=message):
            compositions()
    finally:
        monkeypatch.undo()
        compositions.cache_clear()
    assert len(compositions()) == len(universe.CHANGES) + 1


def test_config_trades_every_stock_that_was_a_member_in_the_research_period():
    study = symbols_between("2015-01-01", "2024-06-27")
    assert len(study) == 77
    assert Config().tickers == tuple(to_ticker(s) for s in study)
    assert len(all_symbols()) == 84
    assert set(all_symbols()) - set(study) == {"BEL", "BSE", "ETERNAL", "INDIGO", "JIOFIN",
                                               "MAXHEALTH", "TRENT"}
    assert symbols_between("2026-10-01") == sorted(NIFTY50_LATEST)
    assert "WIPRO" in symbols_between("2026-09-29", "2026-09-30")
    assert "BSE" not in symbols_between("2026-09-29", "2026-09-30")
    stays = membership_intervals()
    assert len(stays) == 86  # GRASIM and VEDL left and came back
    assert set(stays.loc[stays["end"].isna(), "symbol"]) == set(NIFTY50_LATEST)


def test_coverage_counts_member_days_without_a_row():
    calendar = pd.bdate_range("2023-07-11", "2023-07-14")
    pairs = member_days(calendar)
    assert len(pairs) == 50 * len(calendar)
    rows = pairs[~((pairs["ticker"] == "HDFC.NS") | ((pairs["ticker"] == "TCS.NS")
                                                     & (pairs["date"] == calendar[0])))]
    cov = coverage(calendar, rows)
    assert cov["member_days"] == 200
    assert cov["missing_by_ticker"] == {"HDFC.NS": 2, "TCS.NS": 1}
    assert cov["member_days_with_rows"] == 197


def test_a_snapshot_for_another_ticker_list_is_refused(tmp_path):
    raw = synthetic_prices(n_tickers=2, n_days=30, seed=3)
    cfg = Config(tickers=("SYN0.NS", "SYN1.NS"))
    csv_path, meta_path = snapshot_paths(cfg, tmp_path)
    write_snapshot(raw, {"requested": ["SYN0.NS"]}, csv_path, meta_path)
    with pytest.raises(ValueError, match="different ticker list"):
        load_prices(cfg, tmp_path, offline=True)
    write_snapshot(raw, {"requested": list(cfg.tickers)}, csv_path, meta_path)
    prices, _ = load_prices(cfg, tmp_path, offline=True)
    assert set(prices["ticker"]) == set(cfg.tickers)
