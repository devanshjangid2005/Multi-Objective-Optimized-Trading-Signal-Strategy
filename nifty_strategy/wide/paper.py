"""A paper account that trades the momentum book in whole shares.

The backtest (strategy.backtest) holds exact equal weights and trades at the
next open. The paper account adds what a real account meets, so its record
shows how closely the rule can be followed with real money:

* It starts with ``capital`` rupees (10 lakh) and buys the book at the open of
  the first live day.
* Orders are made after the close of the day a decision is known, from that
  day's closing prices: each stock of the book gets an equal share of the
  account, less a cash reserve (1%) for costs and opening gaps, in whole shares
  (rounded down, then up by one share for the stocks nearest their next share,
  as far as that money goes). A stock that left the book is sold in full; a
  stock that stays is traded back to its equal share.
* The orders fill at the next open, as orders placed in the evening would:
  sells first, then buys in the order of the momentum ranking, at that open's
  price, with ``cost`` per side. A buy the cash cannot cover is cut to what it
  can pay for.
* Holdings named in ``at_close`` (the gold half of gold.py's book) trade at
  the close of that same day instead, sells first. When a buy at the open
  needs the money of such a sale, the part the cash cannot cover yet waits
  for it and fills at the next open.
* A month-end decision is known at that day's close when it is the month's
  last weekday. When a holiday follows, it is known only once the next month's
  first file is in (as in strategy.month_ends), so its orders fill a day later
  than the backtest's trades.
* Corporate actions apply at the open of their ex-date (actions.adjust): bonus
  shares, splits and consolidations change the number of shares, and so does
  an opening gap only an unlisted action explains (a fraction of a share is
  paid out in cash); dividends, rights and demergers are paid in cash at their
  value then (the part of the price they took away).
* The account is valued at each close: the shares at that day's closing price
  (a stock without a trade that day keeps its last one) plus cash.

The account is replayed from its first day on every run, so it depends only
on NSE's files and these rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .strategy import COST, GO_LIVE, KEEP, Wide, momentum_scores

CAPITAL = 1_000_000.0  # 10 lakh rupees
RESERVE = 0.01  # share of the account kept in cash for costs and opening gaps

ACCOUNT_COLS = ["value", "cash", "invested", "stocks", "growth", "drawdown"]
TRADE_COLS = ["date", "symbol", "side", "shares", "price", "value", "cost", "reason"]
ORDER_COLS = ["decided", "symbol", "side", "shares", "price", "value", "reason"]
ACTION_COLS = ["date", "symbol", "kind", "shares_before", "shares_after", "cash"]
HOLDING_COLS = ["shares", "avg_price", "close", "value", "weight", "gain", "gain_pct", "since"]


@dataclass
class Paper:
    account: pd.DataFrame  # one row per day from the first live day, by date
    trades: pd.DataFrame
    holdings: pd.DataFrame  # by symbol, largest value first
    orders: pd.DataFrame  # made at the last close, to fill at the next open
    actions: pd.DataFrame  # corporate actions on the holdings
    summary: dict


def known_on(decision, dates: pd.DatetimeIndex) -> pd.Timestamp | None:
    """The day a month-end decision is known: the decision day when it is the
    month's last weekday, else the next trading day (None until it is in
    ``dates``)."""
    d = pd.Timestamp(decision)
    rest = pd.date_range(d + pd.Timedelta(days=1), d + pd.offsets.MonthEnd(0), freq="D")
    if not (rest.day_of_week < 5).any():
        return d
    k = int(dates.searchsorted(d, side="right"))
    return dates[k] if k < len(dates) else None


def momentum_ranks(w: Wide, universe: pd.DataFrame) -> pd.DataFrame:
    """Each member's momentum rank on each decision date (NaN outside the
    universe), ranked as strategy.buffered_top ranks them."""
    scores = momentum_scores(w, universe.index).where(universe)
    return scores.rank(axis=1, ascending=False, method="first")


def _reason(kind: str, rank: float, when: pd.Timestamp, universe: str) -> str:
    r = f"rank {int(rank)}" if np.isfinite(rank) else ""
    if kind == "start":
        return f"starting book ({r} on {when:%d %b %Y})" if r else "starting book"
    if kind == "join":
        return f"joins the book ({r})" if r else "joins the book"
    if kind == "leave":
        if r:
            return f"left the book: {r}, below the top {KEEP}"
        return f"left the book: no longer among {universe}"
    return "back to an equal share"


def _share_reason(kind: str, weight: float) -> str:
    """The reason for an order of a holding with a fixed share (gold)."""
    if kind == "leave":
        return "sold in full, at the close"
    if kind == "resize":
        return f"back to {weight:.0%} of the account, at the close"
    return f"{'starting share' if kind == 'start' else 'joins'}: {weight:.0%} of the account, at the close"


def run_paper(
    w: Wide,
    targets: pd.DataFrame,
    start: str = GO_LIVE,
    capital: float = CAPITAL,
    cost: float = COST,
    reserve: float = RESERVE,
    whole: bool = True,
    ranks: pd.DataFrame | None = None,
    universe: str = "the 200 most traded stocks",
    at_close: tuple[str, ...] = (),
) -> Paper:
    """Replay the account from ``start`` to the last day of ``w`` (see the
    module notes). ``targets`` are the book's weights on each decision date;
    ``ranks`` (momentum_ranks) name the reason for each order. ``whole=False``
    trades fractions of shares (for a yardstick).

    ``at_close`` names holdings whose orders fill at the close of the day the
    others fill at the open (gold.py: GOLDBEES, whose opening prices are
    unreliable). When a buy at the open needs the money of such a sale, the
    part the cash cannot cover yet fills at the next open."""
    dates = w.dates
    t = targets.sort_index()
    i0 = int(dates.searchsorted(pd.Timestamp(start)))
    if i0 == 0:
        raise ValueError("the paper account needs a trading day before its start")
    k0 = i0 - 1  # the starting orders are made at this close
    base = t.index[t.index <= dates[k0]]
    if not len(base):
        raise ValueError("no book decided before the paper account starts")
    plan = {k0: (base[-1], "start")}
    for d in t.index[t.index > dates[k0]]:
        day = known_on(d, dates)
        if day is not None:
            plan[int(dates.get_loc(day))] = (d, "review")

    rows = t.loc[[d for d, _ in plan.values()]]
    cols = rows.columns[(rows > 0).any()]
    raw_close = w.raw_close[cols]
    close_ff = raw_close.ffill()
    prev_close = close_ff.shift(1)
    idx = w.tickers.get_indexer(cols)
    adj_open = pd.DataFrame(w.market.opens[:, idx], index=dates, columns=cols)
    raw_open = (adj_open * raw_close / w.close[cols]).round(2)
    fill_price = raw_open.where(raw_open > 0).fillna(prev_close)  # the engine's convention
    ev = w.events
    ev = ev[ev["symbol"].isin(cols) & (ev["date"] >= dates[min(i0, len(dates) - 1)])]
    events: dict[pd.Timestamp, list] = {}
    for r in ev.itertuples(index=False):
        events.setdefault(pd.Timestamp(r.date), []).append((r.symbol, r.factor, r.shares))

    cash = float(capital)
    held: dict[str, float] = {}
    basis: dict[str, float] = {}
    since: dict[str, pd.Timestamp] = {}
    pending: list[dict] = []
    trades: list[dict] = []
    actions: list[dict] = []
    account: list[dict] = []
    peak = float(capital)
    for k in range(k0, len(dates)):
        day = dates[k]
        if k >= i0:
            # corporate actions at the open
            for sym, factor, share_f in events.get(day, ()):
                n = held.get(sym, 0)
                if n <= 0:
                    continue
                pc = float(prev_close.at[day, sym])
                after, paid, kinds = n, 0.0, []
                if share_f != 1:
                    exact = n / share_f
                    after = math.floor(exact + 1e-9) if whole else exact
                    paid += (exact - after) * pc * share_f
                    kinds.append("bonus or split")
                    for o in pending:  # orders placed before the ex-date
                        if o["symbol"] == sym and not o["all"]:
                            q = o["shares"] / share_f
                            o["shares"] = math.floor(q + 1e-9) if whole else q
                payout = factor / share_f
                if payout < 1 - 1e-9:
                    paid += n * pc * (1 - payout)
                    kinds.append("dividend or other payout")
                if not kinds:
                    continue
                held[sym] = after
                cash += paid
                actions.append(
                    {
                        "date": day,
                        "symbol": sym,
                        "kind": " and ".join(kinds),
                        "shares_before": n,
                        "shares_after": after,
                        "cash": paid,
                    }
                )
            # the orders made at the last close fill at this open, those for
            # ``at_close`` holdings at this day's close
            opening = [o for o in pending if o["symbol"] not in at_close]
            closing = [o for o in pending if o["symbol"] in at_close]
            funding = sorted({o["symbol"] for o in closing if o["side"] == "sell"})
            carry: list[dict] = []
            for orders, px, when in (
                (opening, fill_price.loc[day], "open"),
                (closing, close_ff.loc[day], "close"),
            ):
                for o in [o for o in orders if o["side"] == "sell"]:
                    sym, n = o["symbol"], held.get(o["symbol"], 0)
                    q = n if o["all"] else min(o["shares"], n)
                    price = float(px[sym])
                    if q <= 0 or not np.isfinite(price):
                        continue
                    value = q * price
                    cash += value * (1 - cost)
                    basis[sym] *= (n - q) / n
                    held[sym] = n - q
                    if held[sym] <= 1e-9:
                        held.pop(sym), basis.pop(sym), since.pop(sym, None)
                    trades.append(
                        {
                            "date": day,
                            "symbol": sym,
                            "side": "sell",
                            "shares": q,
                            "price": price,
                            "value": value,
                            "cost": value * cost,
                            "reason": o["reason"],
                        }
                    )
                for o in sorted((o for o in orders if o["side"] == "buy"), key=lambda o: o["rank"]):
                    sym, price = o["symbol"], float(px[o["symbol"]])
                    if not (np.isfinite(price) and price > 0):
                        continue
                    can = max(cash, 0.0) / (price * (1 + cost))
                    q = min(o["shares"], math.floor(can + 1e-9) if whole else can)
                    reason = o["reason"]
                    if q < o["shares"] - 1e-9:
                        if funding and when == "open":  # the rest waits for that sale's money
                            rest = o["shares"] - q
                            sale = " and ".join(funding)
                            carry.append(
                                {
                                    **o,
                                    "shares": rest,
                                    "value": rest * o["price"],
                                    "reason": f"{o['reason']}; the rest of the order, paid "
                                    f"from the {sale} sale at the last close",
                                }
                            )
                            reason += (
                                f"; {rest:g} more shares at the next open, after the {sale} sale"
                            )
                        else:
                            reason += f"; cut from {o['shares']:g} shares, not enough cash"
                    if q <= 0:
                        continue
                    value = q * price
                    cash -= value * (1 + cost)
                    held[sym] = held.get(sym, 0) + q
                    basis[sym] = basis.get(sym, 0.0) + value * (1 + cost)
                    since.setdefault(sym, day)
                    trades.append(
                        {
                            "date": day,
                            "symbol": sym,
                            "side": "buy",
                            "shares": q,
                            "price": price,
                            "value": value,
                            "cost": value * cost,
                            "reason": reason,
                        }
                    )
            pending = carry
            # the value at the close
            px = close_ff.loc[day]
            invested = float(sum(n * px[s] for s, n in held.items()))
            value = cash + invested
            peak = max(peak, value)
            account.append(
                {
                    "date": day,
                    "value": value,
                    "cash": cash,
                    "invested": invested,
                    "stocks": len(held),
                    "growth": value / capital,
                    "drawdown": value / peak - 1,
                }
            )
        if k in plan:
            pending = _orders(
                plan[k],
                day,
                t,
                held,
                cash,
                close_ff.loc[day],
                reserve,
                whole,
                ranks,
                universe,
                at_close,
            )

    last = dates[-1]
    px = close_ff.loc[last]
    total = cash + sum(n * px[s] for s, n in held.items())
    holdings = pd.DataFrame(
        [
            {
                "symbol": s,
                "shares": n,
                "avg_price": basis[s] / n,
                "close": float(px[s]),
                "value": n * float(px[s]),
                "weight": n * float(px[s]) / total,
                "gain": n * float(px[s]) - basis[s],
                "gain_pct": n * float(px[s]) / basis[s] - 1,
                "since": since[s],
            }
            for s, n in held.items()
        ],
        columns=["symbol", *HOLDING_COLS],
    ).set_index("symbol")
    holdings = holdings.sort_values("value", ascending=False, kind="mergesort")
    acc = pd.DataFrame(account, columns=["date", *ACCOUNT_COLS]).set_index("date")
    tr = pd.DataFrame(trades, columns=TRADE_COLS)
    od = pd.DataFrame(pending, columns=[*ORDER_COLS, "all", "rank"])
    od = od.sort_values(["side", "rank"], ascending=[False, True], kind="mergesort")[ORDER_COLS]
    ac = pd.DataFrame(actions, columns=ACTION_COLS)
    fill = "the first live day's open" if not len(acc) else "the next open"
    late = [s for s in at_close if s in set(od["symbol"])]
    if late:
        fill += f", {' and '.join(late)} at that day's close"
    if whole:
        for frame in (tr, od, ac):
            for c in ("shares", "shares_before", "shares_after"):
                if c in frame:
                    frame[c] = frame[c].astype("int64")
        holdings["shares"] = holdings["shares"].astype("int64")
    summary = {
        "starts_on": str(pd.Timestamp(start).date()),
        "first_day": str(acc.index[0].date()) if len(acc) else None,
        "last_day": str(acc.index[-1].date()) if len(acc) else None,
        "capital": capital,
        "cost_per_side": cost,
        "cash_reserve": reserve,
        "value": float(acc["value"].iloc[-1]) if len(acc) else capital,
        "cash": float(acc["cash"].iloc[-1]) if len(acc) else capital,
        "stocks": int(acc["stocks"].iloc[-1]) if len(acc) else 0,
        "return": float(acc["growth"].iloc[-1] - 1) if len(acc) else 0.0,
        "drawdown": float(acc["drawdown"].iloc[-1]) if len(acc) else 0.0,
        "max_drawdown": float(acc["drawdown"].min()) if len(acc) else 0.0,
        "trades": int(len(tr)),
        "costs_paid": float(tr["cost"].sum()),
        "paid_out_by_corporate_actions": float(ac["cash"].sum()),
        "orders": (
            {
                "decided_on": str(pd.Timestamp(od["decided"].iloc[0]).date()),
                "count": int(len(od)),
                "sells": int((od["side"] == "sell").sum()),
                "buys": int((od["side"] == "buy").sum()),
                "fill": fill,
            }
            if len(od)
            else None
        ),
    }
    return Paper(acc, tr, holdings, od, ac, summary)


def _orders(
    decision: tuple[pd.Timestamp, str],
    day: pd.Timestamp,
    targets: pd.DataFrame,
    held: dict[str, float],
    cash: float,
    price: pd.Series,
    reserve: float,
    whole: bool,
    ranks: pd.DataFrame | None,
    universe: str,
    at_close: tuple[str, ...] = (),
) -> list[dict]:
    """Orders made at the close of ``day`` for the book decided on
    ``decision``, sized from that close."""
    d, why = decision
    book = targets.loc[d]
    book = book[book > 0]
    value = cash + sum(n * float(price[s]) for s, n in held.items())
    budget = value * (1 - reserve)
    exact = {s: budget * float(wt) / float(price[s]) for s, wt in book.items() if price[s] > 0}
    want = {s: (math.floor(x) if whole else x) for s, x in exact.items()}
    if whole:  # then round up the stocks nearest their next share, within the budget
        spare = budget - sum(want[s] * float(price[s]) for s in want)
        for s in sorted(want, key=lambda s: want[s] - exact[s]):
            if exact[s] - want[s] < 0.5:
                break
            if float(price[s]) <= spare:
                want[s] += 1
                spare -= float(price[s])
    rank = ranks.loc[d] if ranks is not None and d in ranks.index else pd.Series(dtype=float)
    orders = []
    for s in sorted(set(held) | set(want)):
        have, goal = held.get(s, 0), want.get(s, 0)
        q = goal - have
        if abs(q) < 1e-9:
            continue
        r = float(rank.get(s, np.nan))
        if goal == 0:
            kind = "leave"
        elif have == 0:
            kind = "start" if why == "start" else "join"
        else:
            kind = "resize"
        orders.append(
            {
                "decided": day,
                "symbol": s,
                "side": "buy" if q > 0 else "sell",
                "shares": abs(q),
                "price": float(price[s]),
                "value": abs(q) * float(price[s]),
                "reason": (
                    _share_reason(kind, float(book.get(s, 0.0)))
                    if s in at_close
                    else _reason(kind, r, d, universe)
                ),
                "all": goal == 0,
                "rank": r if np.isfinite(r) else np.inf,
            }
        )
    return orders


def write_paper(
    out, paper: Paper, yardstick: Paper | None = None, name: str = "equal_weight"
) -> dict:
    """Write the account to ``out`` (account.csv, holdings.csv, trades.csv,
    orders.csv, corporate_actions.csv) and return its summary, with the
    yardstick's value beside it (column and key ``name``) when one is given."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    acc = paper.account.copy()
    summary = dict(paper.summary)
    if yardstick is not None:
        acc[name] = yardstick.account["value"].reindex(acc.index)
        summary[name] = {
            "value": yardstick.summary["value"],
            "return": yardstick.summary["return"],
            "max_drawdown": yardstick.summary["max_drawdown"],
        }
    money = ["value", "cash", "invested", name]
    acc.round({c: 2 for c in money} | {"growth": 6, "drawdown": 6}).to_csv(out / "account.csv")
    paper.holdings.round(
        {"avg_price": 2, "close": 2, "value": 2, "weight": 6, "gain": 2, "gain_pct": 6}
    ).to_csv(out / "holdings.csv", date_format="%Y-%m-%d")
    paper.trades.round({"price": 2, "value": 2, "cost": 2}).to_csv(
        out / "trades.csv", index=False, date_format="%Y-%m-%d"
    )
    paper.orders.round({"price": 2, "value": 2}).to_csv(
        out / "orders.csv", index=False, date_format="%Y-%m-%d"
    )
    paper.actions.round({"cash": 2}).to_csv(
        out / "corporate_actions.csv", index=False, date_format="%Y-%m-%d"
    )
    return summary
