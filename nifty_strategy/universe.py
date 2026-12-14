"""Point-in-time NIFTY 50 membership, from January 2015 to today.

Testing today's index list on past years keeps only the companies that did well
enough to still be in the index, which flatters every result (survivorship
bias). This module rebuilds the list in force on every date from the latest
composition and the dated changes announced by NSE Indices, so that on each day
only the stocks that were really in the index can be traded.

A change takes effect on its effective date: a stock added on that date is a
member from that day on, and a stock removed on that date is a member up to the
day before. Changes are announced weeks ahead (ad hoc ones after corporate
events a few days ahead), so the list in force on a date was public on that
date.

Sources: NSE Indices (IISL) press releases on index changes, cross-checked with
news reports and the NIFTY 50 Wikipedia article, and NSE Indices' list of
current constituents (ind_nifty50list.csv). The checks in ``compositions()``
fail loudly if the list of changes is inconsistent. When NSE Indices announces
a change, add it to ``CHANGES`` and update ``NIFTY50_LATEST``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

FIRST_DATE = "2015-01-01"

# The composition after the last change below (in force from 30 September
# 2026), as the symbols used in this project. It is NSE Indices' constituent
# list of 14 December 2026, with Tata Motors' passenger-vehicle company under
# its older symbol TATAMOTORS (see NSE_SYMBOL_NOW).
NIFTY50_LATEST: tuple[str, ...] = (
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJAJFINSV", "BAJFINANCE", "BEL", "BHARTIARTL",
    "BSE", "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT",
    "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY",
    "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC",
    "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN",
    "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM", "TATAMOTORS", "TATASTEEL",
    "TCS", "TECHM", "TITAN", "TRENT", "ULTRACEMCO",
)

# The composition in force from 28 March 2024 to 29 September 2024, which
# covers the end of the research period (June 2024).
NIFTY50_JUNE_2024: tuple[str, ...] = (
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BPCL", "BHARTIARTL",
    "BRITANNIA", "CIPLA", "COALINDIA", "DIVISLAB", "DRREDDY",
    "EICHERMOT", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK", "ITC",
    "INDUSINDBK", "INFY", "JSWSTEEL", "KOTAKBANK", "LTIM",
    "LT", "M&M", "MARUTI", "NTPC", "NESTLEIND",
    "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SHRIRAMFIN",
    "SBIN", "SUNPHARMA", "TCS", "TATACONSUM", "TATAMOTORS",
    "TATASTEEL", "TECHM", "TITAN", "ULTRACEMCO", "WIPRO",
)

# Project symbol -> the NSE symbol it trades under today, where they differ.
# Tata Motors demerged its commercial-vehicle business in October 2025; the
# listed company that stayed in the index (passenger vehicles) trades as TMPV.
NSE_SYMBOL_NOW: dict[str, str] = {"TATAMOTORS": "TMPV"}

# (effective date, removed, added). From 1 April 2016 to 28 September 2017 the
# index held 51 securities, because Tata Motors' DVR shares were included next
# to its ordinary shares. Companies spun off from a member join the index for a
# few days around their listing (Jio Financial Services in 2023, TML Commercial
# Vehicles in 2025); those temporary entries have no price before they list and
# are left out. Zomato joined in March 2025 and was renamed Eternal soon after;
# it is listed under its current symbol.
CHANGES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("2015-03-27", ("DLF", "JINDALSTEL"), ("IDEA", "YESBANK")),
    ("2015-05-29", ("IDFC",), ("BOSCHLTD",)),
    ("2015-09-28", ("NMDC",), ("ADANIPORTS",)),
    ("2016-04-01", ("CAIRN", "PNB", "VEDL"), ("AUROPHARMA", "INFRATEL", "EICHERMOT", "TATAMTRDVR")),
    ("2017-03-31", ("BHEL", "IDEA"), ("IBULHSGFIN", "IOC")),
    ("2017-05-26", ("GRASIM",), ("VEDL",)),
    ("2017-09-29", ("ACC", "BANKBARODA", "TATAPOWER", "TATAMTRDVR"), ("BAJFINANCE", "HINDPETRO", "UPL")),
    ("2018-04-02", ("AMBUJACEM", "AUROPHARMA", "BOSCHLTD"), ("BAJAJFINSV", "GRASIM", "TITAN")),
    ("2018-09-28", ("LUPIN",), ("JSWSTEEL",)),
    ("2019-03-29", ("HINDPETRO",), ("BRITANNIA",)),
    ("2019-09-27", ("IBULHSGFIN",), ("NESTLEIND",)),
    ("2020-03-19", ("YESBANK",), ("SHREECEM",)),
    ("2020-07-31", ("VEDL",), ("HDFCLIFE",)),
    ("2020-09-25", ("ZEEL", "INFRATEL"), ("SBILIFE", "DIVISLAB")),
    ("2021-03-31", ("GAIL",), ("TATACONSUM",)),
    ("2022-03-31", ("IOC",), ("APOLLOHOSP",)),
    ("2022-09-30", ("SHREECEM",), ("ADANIENT",)),
    ("2023-07-13", ("HDFC",), ("LTIM",)),
    ("2024-03-28", ("UPL",), ("SHRIRAMFIN",)),
    ("2024-09-30", ("DIVISLAB", "LTIM"), ("BEL", "TRENT")),
    ("2025-03-28", ("BPCL", "BRITANNIA"), ("ETERNAL", "JIOFIN")),
    ("2025-09-30", ("HEROMOTOCO", "INDUSINDBK"), ("INDIGO", "MAXHEALTH")),
    ("2026-09-30", ("WIPRO",), ("BSE",)),
)


def to_ticker(symbol: str) -> str:
    """NSE symbol -> the ticker used in this project (Yahoo style)."""
    return f"{symbol}.NS"


def to_symbol(ticker: str) -> str:
    return ticker[:-3] if ticker.endswith(".NS") else ticker


@lru_cache(maxsize=1)
def compositions() -> tuple[tuple[pd.Timestamp, frozenset[str]], ...]:
    """(first day in force, members) for every period, oldest first.

    Built by undoing the changes one by one, newest first, starting from the
    latest list. Each step checks that the stocks added on that date are in
    the list after it and the stocks removed are not, and every list must hold
    50 stocks (51 with the Tata Motors DVR), so a wrong or missing entry in
    ``CHANGES`` raises instead of producing a wrong list.
    """
    dates = [pd.Timestamp(d) for d, _, _ in CHANGES]
    if dates != sorted(dates) or len(set(dates)) != len(dates):
        raise ValueError("CHANGES must be in date order with one entry per date")
    current = set(NIFTY50_LATEST)
    if len(current) != 50:
        raise ValueError("the latest list must hold 50 distinct symbols")
    periods = []
    for (date, removed, added) in reversed(CHANGES):
        if not set(added) <= current:
            raise ValueError(f"{date}: added {sorted(set(added) - current)} not in the later list")
        if set(removed) & current:
            raise ValueError(f"{date}: removed {sorted(set(removed) & current)} still in the later list")
        periods.append((pd.Timestamp(date), frozenset(current)))
        current = (current - set(added)) | set(removed)
    periods.append((pd.Timestamp(FIRST_DATE), frozenset(current)))
    for start, members in periods:
        # 50 companies; Tata Motors DVR shares were a 51st security next to the
        # ordinary shares.
        if len(members) != 50 + ("TATAMTRDVR" in members):
            raise ValueError(f"the list in force from {start.date()} has {len(members)} members")
    return tuple(reversed(periods))


def members_on(date) -> frozenset[str]:
    """NSE symbols in the index on ``date`` (the composition in force that day)."""
    ts = pd.Timestamp(date)
    current = compositions()[0][1]
    for start, members in compositions():
        if start > ts:
            break
        current = members
    return current


def symbols_between(start, end=None) -> list[str]:
    """Every symbol that was a member on at least one day in [start, end)
    (``end`` None: up to today), sorted."""
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end) if end is not None else None
    comps = compositions()
    out: set[str] = set()
    for i, (first, members) in enumerate(comps):
        until = comps[i + 1][0] if i + 1 < len(comps) else None
        if (until is None or until > lo) and (hi is None or first < hi):
            out |= members
    return sorted(out)


def all_symbols() -> list[str]:
    """Every symbol that was a member at any time since ``FIRST_DATE``."""
    return symbols_between(FIRST_DATE)


def nse_symbol(symbol: str) -> str:
    """The NSE symbol a stock trades under today (project symbol otherwise)."""
    return NSE_SYMBOL_NOW.get(symbol, symbol)


def membership_intervals() -> pd.DataFrame:
    """One row per stay in the index: symbol, start, end (exclusive; NaT if the
    stock was still a member at the end of the list)."""
    rows = []
    comps = compositions()
    for symbol in all_symbols():
        start = None
        for i, (date, members) in enumerate(comps):
            if symbol in members and start is None:
                start = date
            elif symbol not in members and start is not None:
                rows.append((symbol, start, date))
                start = None
            if i == len(comps) - 1 and start is not None:
                rows.append((symbol, start, pd.NaT))
    return pd.DataFrame(rows, columns=["symbol", "start", "end"])


def member_mask(dates: pd.Series, tickers: pd.Series) -> np.ndarray:
    """True where ``tickers[i]`` (``SYMBOL.NS``) was in the index on ``dates[i]``."""
    comps = compositions()
    starts = np.array([s.to_datetime64() for s, _ in comps], dtype="datetime64[ns]")
    member_sets = [frozenset(to_ticker(s) for s in m) for _, m in comps]
    period = np.searchsorted(starts, pd.to_datetime(dates).to_numpy(dtype="datetime64[ns]"),
                             side="right") - 1
    period = np.clip(period, 0, len(comps) - 1)
    return np.fromiter((t in member_sets[p] for p, t in zip(period, tickers, strict=True)),
                       dtype=bool, count=len(period))


def members_by_date(calendar: pd.DatetimeIndex) -> pd.Series:
    """Number of index members in force on each date of ``calendar``."""
    return pd.Series([len(members_on(d)) for d in calendar], index=calendar)


def member_days(calendar) -> pd.DataFrame:
    """Every (date, ticker) pair of index membership over the trading days in
    ``calendar``."""
    cal = pd.DatetimeIndex(calendar).sort_values()
    comps = compositions()
    frames = []
    for i, (start, members) in enumerate(comps):
        end = comps[i + 1][0] if i + 1 < len(comps) else None
        days = cal[(cal >= start) & ((cal < end) if end is not None else True)]
        if len(days):
            tickers = sorted(to_ticker(s) for s in members)
            frames.append(pd.DataFrame({"date": np.repeat(days.to_numpy(), len(tickers)),
                                        "ticker": np.tile(tickers, len(days))}))
    return pd.concat(frames, ignore_index=True)


def coverage(calendar, rows: pd.DataFrame) -> dict:
    """Share of member-days over ``calendar`` that have a row in ``rows`` (a
    frame with date and ticker), and the missing days per ticker."""
    pairs = member_days(calendar)
    present = rows[["date", "ticker"]].drop_duplicates().assign(present=True)
    merged = pairs.merge(present, on=["date", "ticker"], how="left")
    missing = merged[merged["present"].isna()]
    return {
        "first_day": str(pairs["date"].min().date()),
        "last_day": str(pairs["date"].max().date()),
        "member_days": int(len(merged)),
        "member_days_with_rows": int(merged["present"].notna().sum()),
        "share_with_rows": float(merged["present"].notna().mean()),
        "missing_by_ticker": {t: int(n) for t, n in
                              missing.groupby("ticker").size().sort_values(ascending=False).items()},
    }
