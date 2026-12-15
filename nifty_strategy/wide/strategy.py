"""The 200 most traded NSE stocks and the momentum strategy on them.

Universe (``liquid_universe``), fixed at each month end from data up to that
close: the ``n`` stocks with the highest median daily traded value over the
last 126 trading days, among equities (an INE ISIN, so no ETFs or rights
entitlements) that traded on at least 90% of those days, have 250 trading
days of prices and last closed at or above 10 rupees. Delisted stocks are in
it for as long as they traded, so there is no survivorship bias.

Momentum (``momentum_scores``): the return from 252 to 21 trading days before
the decision (twelve months, skipping the last one). Each month end the book
holds the ``top`` best scored members at equal weight; a stock already held
stays while it ranks within ``keep`` (``buffered_top``). Trades happen at the
next open through the lab's engine (lab/engine.py), with ``cost`` per side.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..lab.engine import simulate_weights
from ..lab.luck import random_twin
from ..ranking import Market
from .actions import adjust, events_from_lists, read_bc_lists
from .archive import update_archive, wide_dir
from .panel import build_panel, current_names, read_symbol_changes

log = logging.getLogger(__name__)

START = "2010-01-01"  # first bhavcopy used
FIRST_DECISION = "2011-06-30"  # first month end with a full year of history
GO_LIVE = "2026-12-15"  # the rule was written down on 14 December 2026
COST = 0.003  # per side: brokerage, STT, stamp duty, impact
TOP, KEEP, SIZE = 30, 60, 200
PERIODS: tuple[tuple[str, str, str], ...] = (
    ("since_2021", "2021-01-01", "2021 to today"),
    ("after_study", "2024-07-01", "July 2024 to today"),
    ("full", "2011-07-01", "July 2011 to today"),
    ("live", GO_LIVE, "live, from 15 December 2026"),
)
_NOT_STOCKS = r"BEES$|ETF|-RE\d*$|^GOLD|^LIQUID|^NIFTY|^BANKNIFTY|^SETF|^JUNIOR|^N100|^M100|^CPSE"


@dataclass
class Wide:
    """Adjusted prices in wide form, one column per stock."""

    dates: pd.DatetimeIndex
    tickers: pd.Index
    close: pd.DataFrame  # adjusted close, NaN on days without a row
    value: pd.DataFrame  # traded value in rupees, 0 on days without a row
    raw_close: pd.DataFrame  # unadjusted close, for the price floor
    equity: pd.Series  # True for ordinary shares
    market: Market  # open-to-open returns for the engine
    report: dict = field(default_factory=dict)
    # corporate actions: date, symbol, factor (F) and shares (the part of F
    # that changes the number of shares), one row per ex-date (actions.adjust)
    events: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["date", "symbol", "factor", "shares"])
    )


def from_panel(adj: pd.DataFrame, report: dict | None = None) -> Wide:
    """Wide frames from an adjusted panel (actions.adjust)."""
    df = adj[np.isfinite(adj["adj_close"]) & (adj["adj_close"] > 0)]
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))

    def wide(col):
        return df.pivot(index="date", columns="symbol", values=col).reindex(dates)

    close, opens = wide("adj_close"), wide("adj_open")
    opens = opens.where(opens > 0)
    ref = opens.fillna(close.ffill().shift(1)).to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.nan_to_num(ref[1:] / ref[:-1] - 1, nan=0.0)
    tickers = pd.Index(close.columns)
    isin = df.dropna(subset=["isin"]).groupby("symbol")["isin"].last().reindex(tickers)
    names = pd.Series(tickers, index=tickers)
    equity = isin.str.startswith("INE").fillna(isin.isna()).astype(bool) & ~names.str.contains(
        _NOT_STOCKS, regex=True
    )
    market = Market(
        dates=dates,
        tickers=tickers,
        opens=opens.to_numpy("float64"),
        returns=returns,
        rebalance_dates=month_ends(dates),
    )
    w = Wide(
        dates,
        tickers,
        close,
        wide("value").fillna(0.0),
        wide("close"),
        equity,
        market,
        report or {},
    )
    if "F" in df.columns:
        shares = df["F_shares"] if "F_shares" in df.columns else df["F"]
        hit = (df["F"] != 1) | (shares != 1)
        w.events = pd.DataFrame(
            {
                "date": df.loc[hit, "date"],
                "symbol": df.loc[hit, "symbol"],
                "factor": df.loc[hit, "F"],
                "shares": shares[hit],
            }
        ).reset_index(drop=True)
    return w


def load(
    root: Path,
    end,
    start: str = START,
    offline: bool = False,
    workers: int = 4,
    max_minutes: float | None = None,
) -> Wide:
    """Update the NSE archive (unless ``offline``), then build and adjust.
    ``max_minutes`` caps the download (see archive.update_archive)."""
    base = wide_dir(root)
    fetched = None if offline else update_archive(base, start, end, max_minutes=max_minutes)
    if fetched and fetched["errors"]:
        log.warning(
            "%d NSE files could not be downloaded; the next run retries them: %s",
            len(fetched["errors"]),
            ", ".join(fetched["errors"][:10]),
        )
    panel = build_panel(base, start, end, workers)
    events = events_from_lists(read_bc_lists(base))
    sc = read_symbol_changes(base / "symbolchange.csv")
    events["symbol"] = current_names(
        events["symbol"], events["ex_date"], sc, panel.attrs.get("isin_links", {})
    )
    adjusted, report = adjust(panel, events)
    report["rows"], report["stocks"] = len(panel), int(panel["symbol"].nunique())
    report["first_day"], report["last_day"] = (
        str(panel["date"].min().date()),
        str(panel["date"].max().date()),
    )
    if fetched is not None:
        report["download"] = {
            "fetched": fetched["fetched"],
            "not_downloaded": fetched["errors"],
        }
    return from_panel(adjusted, report)


def month_ends(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last trading day of each month in ``dates``. The data's last month
    counts only if its last day is the month's last weekday, so a month in
    progress has no decision yet (a holiday on that weekday delays the
    decision until the next month's first file arrives)."""
    s = pd.Series(dates, index=dates)
    ends = pd.DatetimeIndex(s.groupby(dates.to_period("M")).max().to_numpy())
    if len(ends):
        last = ends[-1]
        rest = pd.date_range(last + pd.Timedelta(days=1), last + pd.offsets.MonthEnd(0), freq="D")
        if (rest.day_of_week < 5).any():
            ends = ends[:-1]
    return ends


def liquid_universe(
    w: Wide,
    n: int = SIZE,
    window: int = 126,
    presence: float = 0.9,
    history: int = 250,
    min_price: float = 10.0,
    start: str = FIRST_DECISION,
    dates=None,
    skip: int = 0,
) -> pd.DataFrame:
    """Membership on each decision date (month ends by default). ``skip``
    leaves out the most traded stocks first: skip=200, n=300 gives ranks
    201-500, a set of stocks the 200-stock tests never touched."""
    cols = w.tickers[w.equity.to_numpy()]
    traded = w.close[cols].notna()
    median = w.value[cols].rolling(window, min_periods=window).median()
    share = traded.rolling(window, min_periods=window).mean()
    days = traded.cumsum()
    price = w.raw_close[cols].ffill()
    when = month_ends(w.dates) if dates is None else pd.DatetimeIndex(dates)
    when = when[when >= pd.Timestamp(start)]
    rows = []
    for d in when:
        ok = (
            (share.loc[d] >= presence)
            & (days.loc[d] >= history)
            & (price.loc[d] >= min_price)
            & traded.loc[d]
        )
        top = median.loc[d].where(ok).dropna().sort_values(ascending=False, kind="mergesort")
        rows.append(pd.Series(True, index=top.index[skip : skip + n], name=d))
    u = pd.DataFrame(rows).reindex(columns=w.tickers)
    u = u.astype("boolean").fillna(False).astype(bool)
    u.index.name = "date"
    return u


def momentum_scores(w: Wide, dates, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Return from ``lookback`` to ``skip`` trading days before each date
    (gaps of up to 10 days bridged with the last close)."""
    close = w.close.ffill(limit=10)
    return (close.shift(skip) / close.shift(lookback) - 1).reindex(pd.DatetimeIndex(dates))


def below_high(w: Wide, dates, window: int = 252) -> pd.DataFrame:
    """How far each close is below the highest close of the past ``window``
    trading days: 0 at a new high, 0.4 for a stock 40% below it."""
    high = w.close.rolling(window, min_periods=200).max()
    return (1 - w.close / high).reindex(pd.DatetimeIndex(dates))


def buffered_top(
    scores: pd.DataFrame, universe: pd.DataFrame, top: int = TOP, keep: int = KEEP
) -> pd.DataFrame:
    """Equal weights on ``top`` members: holdings stay while they rank
    within ``keep``, free places go to the best ranked others."""
    held: list[str] = []
    out = []
    for d in universe.index:
        s = scores.loc[d].where(universe.loc[d]).dropna()
        rank = s.rank(ascending=False, method="first")
        stay = [t for t in held if t in rank.index and rank[t] <= keep]
        stay.sort(key=lambda t: rank[t])
        new = [t for t in rank.sort_values(kind="mergesort").index if t not in stay][
            : top - len(stay)
        ]
        held = stay + new
        out.append(pd.Series(1.0 / len(held) if held else 0.0, index=held, name=d, dtype=float))
    t = pd.DataFrame(out).reindex(columns=universe.columns).fillna(0.0)
    t.index.name = "date"
    return t


def equal_weight(universe: pd.DataFrame) -> pd.DataFrame:
    return universe.astype(float).div(universe.sum(axis=1), axis=0).fillna(0.0)


def strategies(w: Wide, universe: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Target weights of the momentum book, of the idea tested beside it
    (the ``TOP`` members furthest below their 52-week high, monthly) and of
    the yardstick."""
    return {
        "momentum": buffered_top(momentum_scores(w, universe.index), universe),
        "below_52w_high": buffered_top(below_high(w, universe.index), universe, TOP, TOP),
        "equal_weight": equal_weight(universe),
    }


def backtest(
    w: Wide, targets: pd.DataFrame, universe: pd.DataFrame, cost: float = COST
) -> pd.DataFrame:
    return simulate_weights(targets, w.market, cost, members=universe)


def period_stats(daily: pd.DataFrame, first: str, last: str | None = None) -> dict:
    """CAGR, volatility and worst fall of the net returns from ``first``."""
    x = daily.loc[daily.index >= pd.Timestamp(first), "net"]
    if last is not None:
        x = x[x.index <= pd.Timestamp(last)]
    if len(x) == 0:
        return {
            "days": 0,
            "cagr": np.nan,
            "growth": np.nan,
            "volatility": np.nan,
            "max_drawdown": np.nan,
        }
    curve = (1 + x).cumprod()
    years = len(x) / 248.0
    return {
        "days": int(len(x)),
        "growth": float(curve.iloc[-1]),
        "cagr": float(curve.iloc[-1] ** (1 / years) - 1) if len(x) >= 20 else np.nan,
        "volatility": float(x.std() * np.sqrt(248)) if len(x) > 1 else np.nan,
        "max_drawdown": float((curve / curve.cummax() - 1).min()),
    }


def luck_test(
    w: Wide,
    targets: pd.DataFrame,
    universe: pd.DataFrame,
    cost: float = COST,
    draws: int = 1000,
    seed: int = 0,
) -> dict:
    """The lab's random-twin test (lab/luck.py) on this universe: per period,
    the strategy's CAGR, the twins' CAGRs and the share of twins it beat."""
    cols = universe.columns[universe.any()]
    idx = w.tickers.get_indexer(cols)
    small = Market(
        dates=w.dates,
        tickers=pd.Index(cols),
        opens=w.market.opens[:, idx],
        returns=w.market.returns[:, idx],
        rebalance_dates=w.market.rebalance_dates,
    )
    u, t = universe[cols], targets[cols]

    def cagrs(tt):
        d = simulate_weights(tt, small, cost, members=u)
        return {k: period_stats(d, first)["cagr"] for k, first, _ in PERIODS[:3]}

    real = cagrs(t)
    rng = np.random.default_rng(seed)
    twins = [cagrs(random_twin(t, u, rng)) for _ in range(draws)]
    out = {}
    for k, _, _ in PERIODS[:3]:
        arr = np.array([x[k] for x in twins])
        out[k] = {
            "cagr": real[k],
            "twins": arr,
            "beaten": float(((arr < real[k]).sum() + 0.5 * (arr == real[k]).sum()) / len(arr)),
        }
    return out
