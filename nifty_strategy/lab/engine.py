"""One backtest engine for every strategy in the lab: target weights in,
daily returns after costs out.

A strategy decides after the close of a decision date what share of capital
each stock should hold; the trades happen at the next open. Between decisions
the holdings drift with prices.

    close of d      targets known, from data up to this close
    open of d+1     trade from the drifted weights to the targets, pay costs
    later opens     hold, until the trades of the next decision

* Returns run open to open (ranking.build_market): row k of the daily frame
  is the move from the open of day k to the open of day k+1. A stock without
  a price row is valued at its last close.
* Costs: ``cost_per_side`` on the traded value (buys plus sells, as a share
  of the book), paid at the open where the trades execute:
  net = (1 - cost) * (1 + gross) - 1, as in ranking.simulate.
* Cash earns nothing and there is no leverage: targets must be non-negative
  and add up to at most 1.
* ``drift=False``: every decision trades each stock to its target (periodic
  rebalancing). ``drift=True``: a stock held before and still wanted keeps
  its drifted weight, so only new names are bought (at their target, scaled
  down if cash is short) and dropped names sold. That suits signals checked
  every day, which would otherwise pay to rebalance every day.
* Point in time: given ``members``, a positive target for a stock that is not
  in the index on the decision date is an error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ranking import Market

DAILY_COLS = ["gross", "cost", "net", "turnover", "exposure", "holdings", "rebalance"]


def _validated(targets: pd.DataFrame, market: Market, members: pd.DataFrame | None) -> pd.DataFrame:
    if targets.empty:
        raise ValueError("no target weights")
    t = targets.sort_index()
    if not t.index.is_unique:
        raise ValueError("one row of targets per decision date")
    unknown = t.columns.difference(market.tickers)
    if len(unknown):
        raise ValueError(f"targets for tickers without prices: {list(unknown[:5])}")
    pos = market.dates.get_indexer(t.index)
    if (pos < 0).any():
        outside = list(t.index[pos < 0][:3])
        raise ValueError(f"decision dates outside the trading calendar: {outside}")
    t = t.reindex(columns=market.tickers).fillna(0.0)
    values = t.to_numpy(dtype="float64")
    if (values < -1e-12).any():
        raise ValueError("negative target weights (the lab is long only)")
    over = values.sum(axis=1) > 1 + 1e-9
    if over.any():
        raise ValueError(f"targets add up to more than 1 on {t.index[over][0].date()}")
    if members is not None:
        m = members.reindex(index=t.index, columns=market.tickers).fillna(False).to_numpy(bool)
        bad = (values > 0) & ~m
        if bad.any():
            i, j = np.argwhere(bad)[0]
            raise ValueError(f"{market.tickers[j]} is not an index member on {t.index[i].date()}")
    return t


def simulate_weights(targets: pd.DataFrame, market: Market, cost_per_side: float,
                     drift: bool = False, members: pd.DataFrame | None = None) -> pd.DataFrame:
    """Daily book returns for ``targets`` (decision dates x tickers, the share
    of capital in each stock after the next open; missing cells are 0).

    Returns a frame indexed by date (the open where each day's holding period
    starts) with gross and net returns, the cost, turnover (traded value as a
    share of the book: a full switch counts 2), exposure (share invested),
    holdings (number of stocks) and whether trades were made at that open.
    It starts at the first trade and ends at the last open in the data.
    """
    t = _validated(targets, market, members)
    n_days, m = len(market.dates), len(market.tickers)
    decide = market.dates.get_indexer(t.index)
    trade_day = dict(zip((decide + 1).tolist(), range(len(t)), strict=True))
    values = t.to_numpy(dtype="float64")
    first = int(decide.min()) + 1
    if first >= n_days - 1:
        raise ValueError("the first decision leaves no holding period before the end of the data")

    days = n_days - 1 - first
    gross = np.zeros(days)
    cost = np.zeros(days)
    turnover = np.zeros(days)
    exposure = np.zeros(days)
    holdings = np.zeros(days, dtype="int64")
    traded_today = np.zeros(days, dtype=bool)
    w = np.zeros(m)
    for i, k in enumerate(range(first, n_days - 1)):
        row = trade_day.get(k)
        if row is not None:
            target = values[row]
            if drift:
                keep = (w > 0) & (target > 0)
                new = (target > 0) & ~keep
                goal = np.where(keep, w, 0.0)
                want = target[new].sum()
                room = max(1.0 - goal.sum(), 0.0)
                goal[new] = target[new] * (min(1.0, room / want) if want > 0 else 1.0)
                target = goal
            turnover[i] = np.abs(target - w).sum()
            cost[i] = cost_per_side * turnover[i]
            traded_today[i] = True
            w = target.copy()
        exposure[i] = w.sum()
        holdings[i] = int((w > 0).sum())
        r = market.returns[k]
        gross[i] = float(w @ r)
        if gross[i] > -1:
            w = w * (1.0 + r) / (1.0 + gross[i])
        else:  # the whole book is lost
            w = np.zeros(m)

    out = pd.DataFrame({"gross": gross, "cost": cost, "turnover": turnover,
                        "exposure": exposure, "holdings": holdings, "rebalance": traded_today},
                       index=market.dates[first:n_days - 1])
    out.index.name = "date"
    out["net"] = (1 - out["cost"]) * (1 + out["gross"]) - 1
    return out[DAILY_COLS]


def latest_book(targets: pd.DataFrame) -> pd.Series:
    """The positive weights of the last decision, largest first."""
    last = targets.sort_index().iloc[-1].fillna(0.0)
    return last[last > 0].sort_values(ascending=False, kind="mergesort")


def growth_at_opens(net: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Growth of 1 rupee from daily net returns, as the value at each day's open.

    Row k of a daily frame is the move from the open of day k to the next open,
    so its compounded value belongs to the next trading day of ``dates``. The
    first row is the start, 1 at the first open. A column without returns yet
    stays at 1 until its first one."""
    net = net.sort_index()
    pos = dates.get_indexer(net.index)
    if len(net) == 0 or (pos < 0).any() or pos[-1] + 1 >= len(dates):
        raise ValueError("returns must sit on the calendar, before its last day")
    growth = (1 + net.fillna(0.0)).cumprod()
    growth.index = dates[pos + 1]
    start = pd.DataFrame(1.0, index=net.index[:1], columns=net.columns)
    return pd.concat([start, growth]).rename_axis("date")
