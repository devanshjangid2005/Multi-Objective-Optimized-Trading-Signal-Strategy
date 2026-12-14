"""The lab's outputs: every strategy's backtest, the leaderboard, its charts,
today's ranking and the files the daily run publishes."""

from __future__ import annotations

import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest import performance
from ..universe import members_on, nse_symbol, to_symbol
from .engine import growth_at_opens, latest_book, simulate_weights
from .scores import ROOT, Lab
from .strategies import STRATEGIES

log = logging.getLogger(__name__)

# (key, first day, title, note). Every setting in the lab was fixed before
# July 2024, and the tuned ones were chosen on 2017-2020.
PERIODS: tuple[tuple[str, str | None, str, str], ...] = (
    ("since_2021", "2021-01-01", "2021 to today",
     "after the tuning period (the tuned settings were chosen on 2017-2020)"),
    ("after_study", "2024-07-01", "July 2024 to today",
     "after the research period: nothing in the lab was chosen with these days"),
    ("full", None, "July 2016 to today",
     "the tuned strategies are in sample on 2017-2020"),
)
NIFTY = "nifty50"
NIFTY_TITLE = "NIFTY 50 index (price index, no dividends, no costs)"
OFFICIAL_LIST = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"
PACKAGED_LIST = Path(__file__).resolve().parent / "constituents.csv"


# --------------------------------------------------------------------------
# Backtests and the leaderboard
# --------------------------------------------------------------------------

def run_all(lab: Lab, names: list[str] | None = None) -> dict[str, dict]:
    """Backtest strategies (all by default) from the first scored day:
    {name: {"targets": decisions, "daily": engine output}}."""
    start = lab.first_scored
    runs = {}
    for name in names or list(STRATEGIES):
        s = STRATEGIES[name]
        targets = s.build(lab)
        targets = targets[targets.index >= start]
        daily = simulate_weights(targets, lab.market, lab.cfg.cost_per_side, drift=s.drift,
                                 members=lab.members)
        runs[name] = {"targets": targets, "daily": daily}
    return runs


def period_stats(daily: pd.DataFrame, first: str | None = None) -> dict:
    """performance() of the net returns from ``first`` on, plus turnover and
    costs a year, average exposure and average number of holdings."""
    d = daily if first is None else daily[daily.index >= pd.Timestamp(first)]
    years = (d.index[-1] - d.index[0]).days / 365.25
    stats = performance(d["net"])
    if "turnover" in d:
        stats.update(turnover_per_year=float(d["turnover"].sum() / years),
                     cost_per_year=float(d["cost"].sum() / years),
                     avg_exposure=float(d["exposure"].mean()),
                     avg_holdings=float(d["holdings"].mean()))
    return stats


def leaderboard(lab: Lab, runs: dict[str, dict]) -> pd.DataFrame:
    """One row per period and strategy (and the NIFTY 50 index), sorted by
    CAGR within each period; ``vs_equal_weight`` is the CAGR difference."""
    nifty = lab.nifty_returns()
    nifty = nifty[nifty.index >= lab.first_scored].to_frame("net")
    rows = []
    for key, first, title, _ in PERIODS:
        if first is not None and (nifty.index >= pd.Timestamp(first)).sum() < 20:
            continue  # the data does not reach this period
        for name, run in runs.items():
            s = STRATEGIES[name]
            rows.append({"period": key, "period_title": title, "strategy": name, "title": s.title,
                         "short": s.short, "tuned": s.tuned, **period_stats(run["daily"], first)})
        rows.append({"period": key, "period_title": title, "strategy": NIFTY, "title": NIFTY_TITLE,
                     "short": _short(NIFTY), "tuned": False, **period_stats(nifty, first)})
    board = pd.DataFrame(rows)
    board["through"] = str(lab.dates[-1].date())  # returns run to the open of this day
    ew = board[board["strategy"] == "equal_weight"].set_index("period")["cagr"]
    board["vs_equal_weight"] = board["cagr"] - board["period"].map(ew)
    order = {k: i for i, (k, *_rest) in enumerate(PERIODS)}
    return (board.assign(_p=board["period"].map(order))
            .sort_values(["_p", "cagr"], ascending=[True, False], kind="mergesort")
            .drop(columns="_p").reset_index(drop=True))


def equity_table(lab: Lab, runs: dict[str, dict]) -> pd.DataFrame:
    """Growth of 1 rupee after costs at each day's open, one column per strategy
    and one for the NIFTY 50 index, from the first scored day."""
    nifty = lab.nifty_returns()
    net = pd.DataFrame({**{name: run["daily"]["net"] for name, run in runs.items()},
                        NIFTY: nifty[nifty.index >= lab.first_scored]})
    return growth_at_opens(net, lab.dates)


def _pct(x: float, digits: int = 1, sign: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return ""
    return f"{x * 100:+.{digits}f}%" if sign else f"{x * 100:.{digits}f}%"


def leaderboard_markdown(board: pd.DataFrame, periods=PERIODS) -> str:
    parts = []
    for key, _first, title, note in periods:
        b = board[board["period"] == key]
        if b.empty:
            continue
        first_day = b["first_day"].iloc[0]
        last_day = b["through"].iloc[0] if "through" in b else b["last_day"].iloc[0]
        lines = [f"### {title} ({first_day} to {last_day})", "", f"_{note.capitalize()}._", "",
                 "| # | Strategy | Growth | CAGR | vs equal weight | Sharpe | Max drawdown | "
                 "Turnover / yr | Costs / yr |",
                 "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for i, r in enumerate(b.itertuples(), start=1):
            turnover = f"{r.turnover_per_year:.1f}x" if np.isfinite(r.turnover_per_year) else ""
            lines.append(
                f"| {i} | {r.title} | {r.final_multiple:.2f}x | {_pct(r.cagr)} | "
                f"{_pct(r.vs_equal_weight, sign=True) if r.strategy != 'equal_weight' else ''} | "
                f"{r.sharpe:.2f} | {_pct(r.max_drawdown)} | {turnover} | {_pct(r.cost_per_year)} |")
        parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"


# --------------------------------------------------------------------------
# Today's ranking
# --------------------------------------------------------------------------

def official_list(timeout: float = 30) -> pd.DataFrame | None:
    """NSE Indices' current NIFTY 50 list, or None if it cannot be fetched."""
    try:
        import requests

        from ..nse import USER_AGENT

        resp = requests.get(OFFICIAL_LIST, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        frame = pd.read_csv(io.StringIO(resp.content.decode("utf-8-sig")))
        frame.columns = [c.strip() for c in frame.columns]
        frame["Symbol"] = frame["Symbol"].astype(str).str.strip()
        return frame if len(frame) >= 45 else None
    except Exception as err:  # network, HTTP or parsing: the check is skipped
        log.warning("Could not fetch NSE Indices' current list: %s", err)
        return None


def check_members(lab: Lab, official: pd.DataFrame | None) -> dict:
    """Compare the index members in force on the last day (or the next
    weekday, for a change that takes effect at the next open) with NSE
    Indices' current list."""
    if official is None:
        return {"status": "unavailable"}
    theirs = set(official["Symbol"])
    day = lab.dates[-1]
    ours = {nse_symbol(s) for s in members_on(day)}
    following = {nse_symbol(s) for s in members_on(day + pd.offsets.BDay(1))}
    if theirs in (ours, following):
        return {"status": "ok"}
    return {"status": "mismatch", "in_nse_list_only": sorted(theirs - ours),
            "in_lab_only": sorted(ours - theirs)}


def company_names(official: pd.DataFrame | None) -> pd.DataFrame:
    frame = official if official is not None else pd.read_csv(PACKAGED_LIST, encoding="utf-8-sig")
    frame = frame.rename(columns=lambda c: c.strip())
    return frame.set_index(frame["Symbol"].astype(str).str.strip())[["Company Name", "Industry"]]


def ranking_table(lab: Lab, names: pd.DataFrame | None = None, date=None) -> pd.DataFrame:
    """Every member on ``date`` (default: the last day), best model score
    first, with each score and its rank among the members (1 = best)."""
    day = pd.Timestamp(date) if date is not None else lab.dates[-1]
    s = lab.scores[lab.scores["date"] == day].copy()
    if s.empty:
        raise ValueError(f"no scores on {day.date()}")
    s["symbol"] = s["ticker"].map(lambda t: nse_symbol(to_symbol(t)))
    if names is not None:
        s["company"] = s["symbol"].map(names["Company Name"])
        s["industry"] = s["symbol"].map(names["Industry"])
    ranks = {"model_rank": ("rank_prob", False), "momentum_rank": ("momentum", False),
             "trend_rank": ("trend", False), "low_vol_rank": ("volatility", True),
             "reversal_rank": ("week_return", True), "combined_rank": ("combined", False)}
    for out, (col, ascending) in ranks.items():
        s[out] = s[col].rank(method="min", ascending=ascending).astype("Int64")
    s = s.sort_values(["model_rank", "symbol"], kind="mergesort")
    cols = ["date", "symbol", "company", "industry", "close", "rank_prob", "model_rank",
            "combined", "combined_rank", "momentum", "momentum_rank", "trend", "trend_rank",
            "volatility", "low_vol_rank", "week_return", "reversal_rank", "signal_prob", "signal"]
    return s[[c for c in cols if c in s.columns]].reset_index(drop=True)


def books(lab: Lab, runs: dict[str, dict]) -> list[dict]:
    """What each strategy holds after its last decision."""
    out = []
    for name, run in runs.items():
        book = latest_book(run["targets"])
        decided = run["targets"].index.max()
        symbols = [nse_symbol(to_symbol(t)) for t in book.index]
        out.append({"strategy": name, "title": STRATEGIES[name].title,
                    "decided_on": str(decided.date()), "holdings": len(symbols),
                    "invested": float(book.sum()), "symbols": symbols})
    return out


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def _short(name: str) -> str:
    return STRATEGIES[name].short if name in STRATEGIES else "NIFTY 50 index"


def leaderboard_chart(board: pd.DataFrame, path: Path | None = None):
    """CAGR of every strategy since 2021 and since July 2024, one bar each,
    in the order of the since-2021 ranking."""
    from ..plots import INK, INK_2, MUTED, SLOTS, _plt, _style

    plt = _plt()
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    shown = [p for p in PERIODS if p[0] in set(board["period"])][:2]
    frames = [board[board["period"] == key].set_index("strategy") for key, *_ in shown]
    a = frames[0]
    order = list(a.sort_values("cagr").index)  # best at the top
    kinds = {name: ("built" if name in STRATEGIES and STRATEGIES[name].tuned else
                    "benchmark" if name in ("equal_weight", NIFTY) else "rule") for name in order}
    colors = {"built": SLOTS[1], "rule": SLOTS[0], "benchmark": MUTED}
    labels = {"built": "Tuned models built in this project", "rule": "Simple rules",
              "benchmark": "Benchmarks"}

    fig, axes = plt.subplots(1, len(frames), figsize=(10, 0.4 * len(order) + 1.9), sharey=True,
                             squeeze=False)
    axes = axes[0]
    fig.patch.set_facecolor("white")
    y = np.arange(len(order))
    for ax, frame, (_key, _first, title, _note) in zip(axes, frames, shown, strict=True):
        values = frame.loc[order, "cagr"].to_numpy() * 100
        ax.barh(y, values, height=0.62, color=[colors[kinds[n]] for n in order],
                edgecolor="white", linewidth=2)
        ax.axvline(0, color=INK_2, lw=1)
        span = max(np.abs(values).max(), 1.0)
        for yi, v in zip(y, values, strict=True):
            ax.text(v + (0.03 * span if v >= 0 else -0.03 * span), yi, f"{v:.1f}%", va="center",
                    ha="left" if v >= 0 else "right", color=INK_2, fontsize=8.5)
        ax.set_xlim(min(values.min(), 0) - 0.4 * span * (values.min() < 0),
                    max(values.max(), 0) + 0.3 * span)
        ax.set_title(f"CAGR after costs, {title}", loc="left", color=INK, fontsize=10.5)
        _style(ax)
        ax.grid(False, axis="y")
        ax.grid(True, axis="x", color="#e7e7e7")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [_short(n) for n in order], color=INK, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in ("built", "rule", "benchmark")]
    fig.legend(handles, [labels[k] for k in ("built", "rule", "benchmark")], loc="lower center",
               ncol=3, frameon=False, fontsize=9)
    last = a["last_day"].iloc[0] if "through" not in a else a["through"].iloc[0]
    fig.suptitle(f"Strategy lab leaderboard, to {pd.Timestamp(last):%d %b %Y}", x=0.02, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    if path is not None:
        fig.savefig(path, dpi=110, facecolor="white")
    return fig


def equity_since(lab: Lab, runs: dict[str, dict], first: str, path: Path | None = None):
    """Growth of 1 rupee and drawdown of the two tuned models, equal weight
    and the NIFTY 50 from ``first`` on."""
    from ..plots import INK, INK_2, SLOTS, _plt, _style

    plt = _plt()
    from matplotlib.ticker import FuncFormatter

    nifty = lab.nifty_returns()
    series = {}
    for name in ("model_ranking", "daily_signal", "equal_weight"):
        if name in runs:
            r = runs[name]["daily"]["net"]
            series[_short(name)] = r[r.index >= pd.Timestamp(first)]
    series["NIFTY 50 index (no dividends)"] = nifty[nifty.index >= pd.Timestamp(first)]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                      gridspec_kw={"height_ratios": [2.3, 1]})
    fig.patch.set_facecolor("white")
    for (label, r), color in zip(series.items(), SLOTS, strict=False):
        equity = (1 + r).cumprod()
        top.plot(equity.index, equity.to_numpy(), color=color, lw=2,
                 label=f"{label}: {equity.iloc[-1]:.2f}x")
        path_ = np.concatenate([[1.0], equity.to_numpy()])
        bottom.plot(equity.index, (path_ / np.maximum.accumulate(path_) - 1)[1:] * 100,
                    color=color, lw=2)
    top.axhline(1, color=INK_2, lw=1)
    bottom.axhline(0, color=INK_2, lw=1)
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2g}x"))
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    for ax, label in ((top, "Growth of 1 rupee"), (bottom, "Drawdown")):
        _style(ax)
        ax.set_ylabel(label, color=INK_2)
    legend = fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=9.5)
    for text in legend.get_texts():
        text.set_color(INK)
    start = min(s.index[0] for s in series.values())
    fig.suptitle(f"Since {pd.Timestamp(first):%B %Y}: the tuned models against the market",
                 x=0.06, y=0.975, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.06, 0.925, f"After {lab.cfg.cost_per_side * 1e4:g} bp per side; "
             f"{start:%d %b %Y} to {lab.dates[-1]:%d %b %Y}", color=INK_2, fontsize=9.5, ha="left")
    fig.tight_layout(rect=(0.03, 0.08, 0.97, 0.915))
    if path is not None:
        fig.savefig(path, dpi=110, facecolor="white")
    return fig


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

def _git_commit(root: Path) -> str:
    from ..pipeline import git_commit

    return git_commit(root)


def write_outputs(out: Path, lab: Lab, runs: dict[str, dict], board: pd.DataFrame,
                  table: pd.DataFrame, check: dict, charts: bool = True,
                  root: Path = ROOT) -> dict:
    """Write the ranking, the leaderboard, the charts, status.json and a
    README.md that GitHub shows for the folder."""
    import matplotlib.pyplot as plt

    out = Path(out)
    day = lab.dates[-1]
    (out / "rankings").mkdir(parents=True, exist_ok=True)
    (out / "charts").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "rankings" / f"{day:%Y-%m-%d}.csv", index=False, float_format="%.6g")
    table.to_csv(out / "ranking_latest.csv", index=False, float_format="%.6g")
    board.to_csv(out / "leaderboard.csv", index=False, float_format="%.6g")
    equity_table(lab, runs).to_csv(out / "equity.csv", float_format="%.5g")
    (out / "leaderboard.md").write_text(f"# Strategy lab leaderboard, {day:%d %B %Y}\n\n"
                                        + leaderboard_markdown(board))
    held = books(lab, runs)
    if charts:
        for fig, name in ((leaderboard_chart(board), "leaderboard.png"),
                          (equity_since(lab, runs, "2024-07-01"), "since_july_2024.png")):
            fig.savefig(out / "charts" / name, dpi=110, facecolor="white")
            plt.close(fig)

    q = lab.quality
    status = {
        "ranking_date": str(day.date()),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "code_commit": _git_commit(root),
        "index_list_check": check,
        "prices": {k: q.get(k) for k in ("sha256", "adjust", "downloaded_at_utc",
                                         "yfinance_version", "failed", "price_fixes")},
        "stocks_scored_today": int(len(table)),
        "model_seeds": lab.model_seeds,
        "cost_per_side": lab.cfg.cost_per_side,
        "books": held,
    }
    (out / "status.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
    (out / "README.md").write_text(daily_readme(lab, table, board, held, check))
    return status


def _book_line(b: dict, members_today: int) -> str:
    if not b["symbols"]:
        held = "cash"
    elif b["holdings"] >= members_today - 1:
        held = f"all {b['holdings']} members"
    elif b["holdings"] > 12:
        held = f"{b['holdings']} stocks"
    else:
        held = ", ".join(b["symbols"])
    invested = f" ({b['invested'] * 100:.0f}% invested)" if 0 < b["invested"] < 0.995 else ""
    return f"| {b['title']} | {b['decided_on']} | {held}{invested} |"


def daily_readme(lab: Lab, table: pd.DataFrame, board: pd.DataFrame, held: list[dict],
                 check: dict) -> str:
    day = lab.dates[-1]
    lines = [f"# NIFTY 50 ranking, {day:%A %d %B %Y}", ""]
    if check.get("status") == "mismatch":
        lines += ["> **The index list has changed.** NSE Indices lists "
                  f"{', '.join(check['in_nse_list_only']) or 'nothing new'} that the lab does not, "
                  f"and the lab still has {', '.join(check['in_lab_only']) or 'nothing extra'}. "
                  "Add the change to `CHANGES` in `nifty_strategy/universe.py`.", ""]
    lines += [
        "Every member of the index scored after the close, best model score first. "
        "**Model** is the weekly ranking model's probability that the stock beats the average "
        "member over the next five trading days (settings chosen by NSGA-II on 2017-2020, "
        f"refit every quarter, averaged over {lab.model_seeds} random seeds). The other "
        "columns rank the members on simple scores (1 = best): 12-1 month momentum, distance "
        "above the 200-day average, low 60-day volatility, the past week's fall (reversal), "
        "and the combined score (mean percentile of the model, momentum, trend and low "
        "volatility). **Daily signal** is the tuned daily model's long/flat call for the next "
        "open.", "",
        "This is a research tool. From July 2024 on, the model's picks did no better than "
        "random picks with the same trading (the lab's luck test), so read the ranks as weak "
        "evidence, not as a buy list.", "",
        "| # | Symbol | Company | Model | Combined | Momentum | Trend | Low vol | Reversal | "
        "Daily signal |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|"]
    for r in table.itertuples():
        company = r.company if isinstance(getattr(r, "company", None), str) else ""
        lines.append(
            f"| {r.model_rank} | {r.symbol} | {company} | {r.rank_prob:.3f} | {r.combined_rank} | "
            f"{r.momentum_rank} | {r.trend_rank} | {r.low_vol_rank} | {r.reversal_rank} | "
            f"{'on' if r.signal else 'off'} |")
    members_today = len(table)
    lines += ["", "## What each strategy holds", "",
              "After its last decision; trades happen at the next open. Weekly strategies decide "
              "on Friday's close and monthly ones on the last trading day of the month.", "",
              "| Strategy | Decided on | Holds |", "|---|---|---|"]
    lines += [_book_line(b, members_today) for b in held]
    lines += ["", "## Leaderboard", "",
              "Every strategy trades the stocks in the index on each day at the next open and pays "
              f"{lab.cfg.cost_per_side * 1e4:g} bp per side. Full tables for every period: "
              "[leaderboard.md](leaderboard.md).", "",
              leaderboard_markdown(board, [p for p in PERIODS if p[0] != "full"]).rstrip(), "",
              "![Leaderboard](charts/leaderboard.png)", "",
              "![Since July 2024](charts/since_july_2024.png)", "",
              "Files: [today's ranking as CSV](ranking_latest.csv), [every day's ranking]"
              "(rankings/), [leaderboard as CSV](leaderboard.csv), [run details](status.json).", ""]
    return "\n".join(lines)
