"""Momentum with gold: half the account in the momentum book, half in gold.

The momentum book (strategy.py) beat equal weight in 10 of 15 years, but it
fell 49% at worst since 2011 and lagged in 2016, 2018, 2022 and 2025. Gold
moved independently of it over those years (their daily returns are
uncorrelated), so holding the two side by side softens the falls of either.

The rule: at each month end, half the account goes to the momentum book (its
30 stocks at equal weights, exactly as strategy.py picks them) and half to
GOLDBEES, the most traded gold ETF on NSE. The stocks trade at the next open,
as the momentum book does; gold trades at the close of that same day. Its
opening prices are often stray prints from the pre-open auction: from 2020 to
2025, on about one day in four GOLDBEES opened more than 1% away from the
previous close and then ended the day more than 1% back the other way. Its
close, the average price of the last half hour, is where it really trades.

In the backtest gold's returns therefore run from close to close (the row of
a trading day holds gold from that day's close to the next one), and in the
paper account its orders fill at the close (paper.run_paper's ``at_close``).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..alerts import inr
from ..lab.engine import growth_at_opens, simulate_weights
from ..ranking import Market
from .paper import CAPITAL, Paper, run_paper, write_paper
from .strategy import COST, KEEP, PERIODS, SIZE, TOP, Wide, momentum_scores, period_stats

log = logging.getLogger(__name__)

GOLD = "GOLDBEES"
SHARE = 0.5  # of the account in gold after each month-end review
GO_LIVE = "2026-12-18"  # the rule was written down on 17 December 2026
GOLD_PERIODS: tuple[tuple[str, str, str], ...] = (
    *PERIODS[:3],
    ("live", GO_LIVE, "live, from 18 December 2026"),
)
NAMES = ("momentum_gold", "momentum", "gold", "equal_weight")
TITLES = {
    "momentum_gold": "Momentum + gold: half in the momentum book, half in {gold}",
    "momentum": "Momentum alone: {top} best of {stocks}",
    "gold": "Gold alone ({gold})",
    "equal_weight": "Equal weight of {stocks} (yardstick)",
}


def with_gold(momentum: pd.DataFrame, share: float = SHARE) -> pd.DataFrame:
    """The momentum book's target weights scaled to ``1 - share``, with
    ``share`` in gold on every decision date."""
    t = momentum * (1 - share)
    t[GOLD] = share
    return t


def gold_only(dates) -> pd.DataFrame:
    t = pd.DataFrame(1.0, index=pd.DatetimeIndex(dates), columns=[GOLD])
    t.index.name = "date"
    return t


def gold_market(w: Wide, cols) -> Market:
    """The engine's market for ``cols``, with gold's returns from close to
    close (see the module notes) and every other column as in ``w.market``."""
    cols = pd.Index(cols)
    idx = w.tickers.get_indexer(cols)
    if (idx < 0).any():
        raise ValueError(f"no prices for {list(cols[idx < 0])}")
    returns = w.market.returns[:, idx].copy()
    if GOLD in cols:
        close = w.close[GOLD].ffill().to_numpy(dtype="float64")
        with np.errstate(divide="ignore", invalid="ignore"):
            r = close[1:] / close[:-1] - 1
        returns[:, cols.get_loc(GOLD)] = np.nan_to_num(r, nan=0.0)
    return Market(
        dates=w.dates,
        tickers=cols,
        opens=w.market.opens[:, idx],
        returns=returns,
        rebalance_dates=w.market.rebalance_dates,
    )


def backtests(
    w: Wide, momentum: pd.DataFrame, universe: pd.DataFrame, cost: float = COST
) -> dict[str, pd.DataFrame]:
    """Daily results (lab engine) of the half-gold book and of gold alone, on
    the momentum book's decision dates."""
    if GOLD not in w.tickers:
        raise ValueError(f"{GOLD} is not in the NSE data")
    cols = universe.columns[universe.any()].union(pd.Index([GOLD]))
    market = gold_market(w, cols)
    members = universe.reindex(columns=cols, fill_value=False).astype(bool)
    members[GOLD] = True
    out = {}
    for name, t in (("momentum_gold", with_gold(momentum)), ("gold", gold_only(universe.index))):
        t = t.reindex(columns=cols, fill_value=0.0)
        out[name] = simulate_weights(t, market, cost, members=members)
    return out


def paper_accounts(
    w: Wide,
    momentum: pd.DataFrame,
    ranks: pd.DataFrame | None = None,
    capital: float = CAPITAL,
    cost: float = COST,
    universe: str = "the 200 most traded stocks",
    start: str = GO_LIVE,
) -> tuple[Paper, Paper]:
    """The half-gold book's paper account and, from the same day under the same
    rules, the momentum book's alone (its yardstick)."""
    mix = run_paper(
        w,
        with_gold(momentum),
        start=start,
        capital=capital,
        cost=cost,
        ranks=ranks,
        universe=universe,
        at_close=(GOLD,),
    )
    alone = run_paper(
        w, momentum, start=start, capital=capital, cost=cost, ranks=ranks, universe=universe
    )
    return mix, alone


def stats(daily: pd.DataFrame, first: str) -> dict:
    """period_stats plus the Sharpe ratio (yearly mean over yearly volatility,
    with no risk-free rate)."""
    s = period_stats(daily, first)
    x = daily.loc[daily.index >= pd.Timestamp(first), "net"]
    s["sharpe"] = (
        float(x.mean() * 248 / s["volatility"])
        if len(x) > 1 and s["volatility"] and np.isfinite(s["volatility"])
        else np.nan
    )
    return s


def leaderboard(runs: dict[str, pd.DataFrame], stocks: str) -> pd.DataFrame:
    rows = []
    for name in NAMES:
        daily = runs[name]
        row = {
            "strategy": name,
            "title": TITLES[name].format(gold=GOLD, top=TOP, stocks=stocks),
        }
        for key, first, _ in GOLD_PERIODS:
            s = stats(daily, first)
            for k in ("cagr", "growth", "max_drawdown", "volatility", "sharpe", "days"):
                row[f"{key}_{k}"] = s[k]
        row["turnover_per_year"] = daily["turnover"].sum() / (len(daily) / 248)
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


def write_gold(
    out: Path,
    w: Wide,
    momentum: pd.DataFrame,
    runs: dict[str, pd.DataFrame],
    paper: Paper | None = None,
    alone: Paper | None = None,
    cost: float = COST,
    stocks: str = f"the {SIZE} most traded stocks",
) -> dict:
    """Write OUT/wide/gold: leaderboard.csv, equity.csv, book.csv, status.json,
    README.md and the paper account (paper/, with the momentum book's own
    account from the same day beside it). ``runs`` holds the daily results of
    NAMES."""
    out = Path(out) / "wide" / "gold"
    out.mkdir(parents=True, exist_ok=True)
    board = leaderboard(runs, stocks)
    board.to_csv(out / "leaderboard.csv", float_format="%.6f")
    net = pd.DataFrame({k: runs[k]["net"] for k in NAMES})
    growth_at_opens(net, w.dates).to_csv(out / "equity.csv", float_format="%.5g")

    decided = momentum.index[-1]
    t = with_gold(momentum).iloc[-1]
    t = t[t > 0]
    score = momentum_scores(w, [decided]).iloc[0].reindex(t.index)
    score[GOLD] = np.nan  # gold is held whatever its return
    book = pd.DataFrame({"weight": t, "momentum_12_1": score}).rename_axis("symbol")
    book["_gold"] = book.index == GOLD
    book = book.sort_values(["_gold", "momentum_12_1"], ascending=False, kind="mergesort")
    book.drop(columns="_gold").to_csv(out / "book.csv", float_format="%.6f")

    first = GOLD_PERIODS[2][1]
    together = net.loc[net.index >= pd.Timestamp(first), ["momentum", "gold"]]
    status = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_last_day": str(w.dates[-1].date()),
        "book_decided_on": str(decided.date()),
        "go_live": GO_LIVE,
        "periods": {key: {"from": f, "title": title} for key, f, title in GOLD_PERIODS},
        "cost_per_side": cost,
        "universe": stocks,
        "gold": GOLD,
        "gold_share": SHARE,
        "rule": f"at each month end, {1 - SHARE:.0%} in the momentum book (top {TOP} by 12-1 "
        f"month return among {stocks}, kept while in the top {KEEP}) and {SHARE:.0%} in "
        f"{GOLD}; the stocks trade at the next open, gold at that day's close",
        "book_stocks": int((t.index != GOLD).sum()),
        "correlation": {
            "from": first,
            "momentum_and_gold_daily": round(float(together.corr().iloc[0, 1]), 3),
        },
    }
    if paper is not None:
        status["paper"] = write_paper(out / "paper", paper, alone, name="momentum")
    (out / "status.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
    (out / "README.md").write_text(readme(board, status))
    return status


def _pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def readme(board: pd.DataFrame, status: dict) -> str:
    lines = [
        f"# Momentum + gold: {status['universe']} and {status['gold']}",
        "",
        f"Data up to {status['data_last_day']}. Book decided at the close of "
        f"{status['book_decided_on']}. Rule: {status['rule']}. Costs: "
        f"{100 * status['cost_per_side']:.2f}% a side.",
        "",
        "| Strategy | " + " | ".join(t for _, _, t in GOLD_PERIODS) + " | Worst fall since 2011 |",
        "|---|" + "---:|" * (len(GOLD_PERIODS) + 1),
    ]
    for _, row in board.iterrows():
        cells = [
            _pct(row[f"{k}_cagr"])
            if row[f"{k}_days"] >= 248
            else f"{_pct(row[f'{k}_growth'] - 1)} total"
            if row[f"{k}_days"] > 0
            else "not started"
            for k, _, _ in GOLD_PERIODS
        ]
        lines.append(
            f"| {row['title']} | " + " | ".join(cells) + f" | {_pct(row['full_max_drawdown'])} |"
        )
    c = status["correlation"]
    lines += [
        "",
        "Yearly rates (CAGR) after costs; periods shorter than a year show the total return. "
        f"Daily correlation of the momentum book and gold since {c['from']}: "
        f"{c['momentum_and_gold_daily']:+.2f}.",
        "",
        "The stocks are the momentum book's (`../book.csv`), each at half its weight there; "
        "`book.csv` here lists them with gold.",
    ]
    p = status.get("paper")
    if p:
        lines += ["", "## Paper account", ""]
        lines.append(
            f"{inr(p['capital'])} from {p['starts_on']}: the stocks in whole shares at real "
            f"opening prices, gold at the closing price of the same day, "
            f"{100 * p['cost_per_side']:.2f}% a side, {100 * p['cash_reserve']:.0f}% kept in "
            "cash. Files in `paper/`; `account.csv` has the momentum book's own paper account "
            "from the same day beside it."
        )
        if p["last_day"]:
            alone = p.get("momentum") or {}
            lines += [
                "",
                f"On {p['last_day']}: {inr(p['value'])} ({100 * p['return']:+.1f}%), worst fall "
                f"{100 * p['max_drawdown']:.1f}%."
                + (
                    f" Momentum alone on the same terms: {100 * alone['return']:+.1f}%, worst "
                    f"fall {100 * alone['max_drawdown']:.1f}%."
                    if alone
                    else ""
                ),
            ]
        o = p.get("orders")
        if o:
            lines += [
                "",
                f"Orders made at the close of {o['decided_on']} for {o['fill']}: {o['sells']} "
                f"sells and {o['buys']} buys (`paper/orders.csv`).",
            ]
    return "\n".join(lines) + "\n"
