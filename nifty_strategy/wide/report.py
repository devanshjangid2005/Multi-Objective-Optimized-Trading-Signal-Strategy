"""Files the wide-universe run writes: the book, today's ranking, the
leaderboard, the luck test and a status file."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..alerts import inr
from ..lab.engine import growth_at_opens
from .paper import Paper, write_paper
from .strategy import (
    COST,
    GO_LIVE,
    KEEP,
    PERIODS,
    SIZE,
    TOP,
    Wide,
    liquid_universe,
    momentum_scores,
    period_stats,
)

log = logging.getLogger(__name__)

TITLES = {
    "momentum": "Momentum: {top} best of {stocks} (12-1 months)",
    "below_52w_high": "The {top} furthest below their 52-week high, of {stocks}",
    "equal_weight": "Equal weight of {stocks} (yardstick)",
}


def describe(size: int = SIZE, skip: int = 0) -> str:
    """The universe in words: "the 200 most traded stocks", or "stocks ranked
    201-500 by traded value" with ``skip=200, size=300``."""
    if skip:
        return f"stocks ranked {skip + 1}-{skip + size} by traded value"
    return f"the {size} most traded stocks"


def leaderboard(runs: dict[str, pd.DataFrame], size: int = SIZE, skip: int = 0) -> pd.DataFrame:
    rows = []
    for name, daily in runs.items():
        title = TITLES.get(name, name).format(top=TOP, stocks=describe(size, skip))
        row = {"strategy": name, "title": title}
        for key, first, _ in PERIODS:
            s = period_stats(daily, first)
            row.update(
                {
                    f"{key}_cagr": s["cagr"],
                    f"{key}_growth": s["growth"],
                    f"{key}_max_drawdown": s["max_drawdown"],
                    f"{key}_days": s["days"],
                }
            )
        row["turnover_per_year"] = daily["turnover"].sum() / (len(daily) / 248)
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


def preview(w: Wide, book: pd.Series, day=None, size: int = SIZE, skip: int = 0) -> pd.DataFrame:
    """Today's ranking among today's universe (the 200 most traded by
    default), and what the book would trade if the month ended today."""
    day = pd.Timestamp(day or w.dates[-1])
    u = liquid_universe(w, n=size, dates=[day], start=str(day.date()), skip=skip).iloc[0]
    members = u.index[u.to_numpy()]
    # as at a month end, a stock listed too recently for a 12-1 return is not ranked
    score = momentum_scores(w, [day]).iloc[0].reindex(members).dropna()
    rank = score.rank(ascending=False, method="first")
    held = [t for t in book.index if book[t] > 0]
    stay = [t for t in held if t in rank.index and rank[t] <= KEEP]
    new = [t for t in rank.sort_values(kind="mergesort").index if t not in stay][: TOP - len(stay)]
    traded = w.value.loc[:day].tail(126)[score.index].median()
    table = pd.DataFrame(
        {"rank": rank.astype(int), "momentum_12_1": score, "median_traded_value_cr": traded / 1e7}
    ).sort_values("rank")
    table["in_book"] = table.index.isin(held)
    table["if_month_ended_today"] = np.where(
        table.index.isin(new), "buy", np.where(table.index.isin(stay), "keep", "")
    )
    sells = [t for t in held if t not in stay]
    table.attrs.update({"date": str(day.date()), "sells_if_month_ended_today": sells})
    table.index.name = "symbol"
    return table


def write_outputs(
    out: Path,
    w: Wide,
    universe: pd.DataFrame,
    targets: dict[str, pd.DataFrame],
    runs: dict[str, pd.DataFrame],
    luck: dict | None = None,
    cost: float = COST,
    size: int = SIZE,
    skip: int = 0,
    paper: Paper | None = None,
    yardstick: Paper | None = None,
) -> dict:
    """Write OUT/wide: the leaderboard, equity, book, ranking, status and
    README, the luck test when run, and the paper account (OUT/wide/paper)
    when given, with ``yardstick`` (equal weight, same rules) beside it."""
    out = Path(out) / "wide"
    out.mkdir(parents=True, exist_ok=True)
    board = leaderboard(runs, size, skip)
    board.to_csv(out / "leaderboard.csv", float_format="%.6f")
    net = pd.DataFrame({k: d["net"] for k, d in runs.items()})
    growth_at_opens(net, w.dates).to_csv(out / "equity.csv", float_format="%.5g")
    t = targets["momentum"]
    last = t.iloc[-1]
    book = last[last > 0].sort_values(ascending=False, kind="mergesort")
    score = momentum_scores(w, [t.index[-1]]).iloc[0]
    pd.DataFrame({"weight": book, "momentum_12_1": score.reindex(book.index)}).rename_axis(
        "symbol"
    ).sort_values("momentum_12_1", ascending=False).to_csv(out / "book.csv", float_format="%.6f")
    table = preview(w, book, size=size, skip=skip)
    table.to_csv(out / "ranking.csv", float_format="%.6f")
    status = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_last_day": str(w.dates[-1].date()),
        "book_decided_on": str(t.index[-1].date()),
        "go_live": GO_LIVE,
        "periods": {key: {"from": first, "title": title} for key, first, title in PERIODS},
        "cost_per_side": cost,
        "universe": describe(size, skip),
        "rule": f"top {TOP} by 12-1 month return among {describe(size, skip)}, "
        f"kept while in the top {KEEP}",
        "book_size": TOP,
        "keep_while_in_top": KEEP,
        "sells_if_month_ended_today": table.attrs["sells_if_month_ended_today"],
        "buys_if_month_ended_today": list(table.index[table["if_month_ended_today"] == "buy"]),
        "universe_members": int(universe.iloc[-1].sum()),
        "stocks_in_data": len(w.tickers),
        "adjustments": {
            k: (
                v
                if not isinstance(v, dict)
                else {kk: vv for kk, vv in v.items() if not isinstance(vv, list)}
            )
            for k, v in w.report.items()
            if k not in ("demergers", "download")
        },
    }
    if "download" in w.report:
        status["download"] = w.report["download"]
    if paper is not None:
        status["paper"] = write_paper(out / "paper", paper, yardstick)
    if luck:
        status["luck"] = {
            k: {"cagr": v["cagr"], "beaten": v["beaten"], "draws": len(v["twins"])}
            for k, v in luck.items()
        }
        pd.DataFrame({k: v["twins"] for k, v in luck.items()}).to_csv(
            out / "luck_twins.csv", float_format="%.6f", index=False
        )
    (out / "status.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
    (out / "README.md").write_text(readme(board, book, table, status))
    return status


def _pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def readme(board: pd.DataFrame, book: pd.Series, table: pd.DataFrame, status: dict) -> str:
    lines = [
        f"# NSE momentum: {status['universe']}",
        "",
        f"Data up to {status['data_last_day']}. Book decided at the close of "
        f"{status['book_decided_on']}; it trades at the next open and is reviewed at each "
        f"month end. Rule: {status['rule']}. Costs: {100 * status['cost_per_side']:.2f}% a side.",
        "",
        "| Strategy | " + " | ".join(t for _, _, t in PERIODS) + " | Turnover a year |",
        "|---|" + "---:|" * (len(PERIODS) + 1),
    ]
    for name, row in board.iterrows():
        cells = [
            _pct(row[f"{k}_cagr"])
            if row[f"{k}_days"] >= 248
            else f"{_pct(row[f'{k}_growth'] - 1)} total"
            if row[f"{k}_days"] > 0
            else "not started"
            for k, _, _ in PERIODS
        ]
        lines.append(
            f"| {row['title']} | " + " | ".join(cells) + f" | {row['turnover_per_year']:.1f}x |"
        )
    lines += [
        "",
        "Yearly rates (CAGR) after costs; periods shorter than a year show the total "
        "return. The live column starts on " + GO_LIVE + ", after the rule was written down.",
        "",
        f"## The book ({len(book)} stocks, equal weight)",
        "",
        ", ".join(book.index),
        "",
    ]
    sells = status["sells_if_month_ended_today"]
    buys = status["buys_if_month_ended_today"]
    lines += [
        f"If the month ended on {status['data_last_day']}: sell {', '.join(sells) or 'nothing'}; "
        f"buy {', '.join(buys) or 'nothing'}.",
        "",
        "Full ranking: `ranking.csv`; numbers behind the table: `leaderboard.csv`.",
    ]
    if "paper" in status:
        lines += ["", *paper_lines(status["paper"])]
    return "\n".join(lines) + "\n"


def paper_lines(p: dict) -> list[str]:
    """The paper account section of README.md."""
    lines = [
        "## Paper account",
        "",
        f"{inr(p['capital'])} from the open of {p['starts_on']}, trading this book in whole "
        f"shares at real opening prices, {100 * p['cost_per_side']:.2f}% a side, with "
        f"{100 * p['cash_reserve']:.0f}% kept in cash. Files in `paper/`.",
    ]
    if p["last_day"]:
        ew = p.get("equal_weight")
        lines += [
            "",
            f"On {p['last_day']}: {inr(p['value'])} ({100 * p['return']:+.1f}%), "
            f"{p['stocks']} stocks and {inr(p['cash'])} in cash; worst fall "
            f"{100 * p['max_drawdown']:.1f}%."
            + (f" Equal weight on the same terms: {100 * ew['return']:+.1f}%." if ew else ""),
        ]
    o = p.get("orders")
    if o:
        what = " and ".join(
            f"{k} {word}{'s' if k > 1 else ''}"
            for k, word in ((o["sells"], "sell"), (o["buys"], "buy"))
            if k
        )
        lines += [
            "",
            f"Orders made at the close of {o['decided_on']} for {o['fill']}: {what} "
            "(`paper/orders.csv`).",
        ]
    return lines
