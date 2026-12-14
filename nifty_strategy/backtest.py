"""Long-only backtest with costs, a real stop-loss/target and a benchmark.

Book: each of the N stocks traded on a day owns a 1/N slot of capital. When a
stock's signal is 1 its slot buys at the next open; otherwise the slot sits in
cash. A held position is sold at the following open, unless during the entry
day the low reaches the stop-loss (sold at the stop price) or the high reaches
the target (sold at the target price). When both are touched the stop is
assumed to come first, which is the cautious choice with daily bars.

Returns are never clipped. Capping daily P&L at a fixed loss is not the same
as a stop-loss: a real stop can be gapped through, and clipping would hide
those losses and inflate the Sharpe ratio even of random signals.

Costs: ``cost_per_side`` on every buy and every sale, including sales at the
stop or target and the re-entry after one. The book starts in cash. A stock
that misses a trading day of the panel (it left the index, or has no data that
day) is sold at the end of its last holding period, and counts as a new buy
when it comes back. Positions still open on the last day are not sold.

Benchmark: the equal-weight average of the same stocks over the same days
(open to open), with no costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def trade_returns(preds: pd.DataFrame, stop_loss: float, take_profit: float
                  ) -> tuple[pd.Series, pd.Series]:
    """Return per row: the return a long position earns, and whether it was
    closed early by the stop or the target (0 disables either)."""
    ret = preds["fwd_ret"].copy()
    early = pd.Series(False, index=preds.index)
    if take_profit > 0:
        hit = preds["entry_high"] >= take_profit
        ret = ret.mask(hit, take_profit)
        early |= hit
    if stop_loss > 0:  # applied last so it wins when both are touched
        hit = preds["entry_low"] <= -stop_loss
        ret = ret.mask(hit, -stop_loss)
        early |= hit
    return ret, early


def backtest(preds: pd.DataFrame, cost_per_side: float, stop_loss: float = 0.0,
             take_profit: float = 0.0) -> pd.DataFrame:
    """Daily book returns. ``preds`` needs date, ticker, signal, fwd_ret, and
    entry_low/entry_high when a stop or target is used."""
    p = preds.sort_values(["ticker", "date"], kind="mergesort").copy()
    ret, early = trade_returns(p, stop_loss, take_profit)
    held = p["signal"].astype("int64")
    early = early & (held == 1)
    # Position still open going into the next decision: held and not stopped out.
    carried = (held * (~early).astype("int64"))
    calendar = np.unique(p["date"].to_numpy())
    pos = pd.Series(np.searchsorted(calendar, p["date"].to_numpy()), index=p.index)
    # Rows whose ticker is missing on the next / previous trading day of the panel.
    next_pos = pos.groupby(p["ticker"], sort=False).shift(-1)
    gap_after = (next_pos != pos + 1) & (pos < len(calendar) - 1)
    gap_before = pos.groupby(p["ticker"], sort=False).shift(1) != pos - 1
    forced_exit = (carried == 1) & gap_after
    prev = carried.groupby(p["ticker"], sort=False).shift(1).fillna(0).where(~gap_before, 0)
    p["trades"] = ((held - prev).abs() + early.astype("int64")
                   + forced_exit.astype("int64"))  # buys/sells per slot
    p["earned"] = held * ret
    p["held"] = held
    p["early_exit"] = early.astype("int64")

    daily = p.groupby("date").agg(
        n=("ticker", "size"), held=("held", "sum"), trades=("trades", "sum"),
        early_exits=("early_exit", "sum"), earned=("earned", "sum"),
        benchmark=("fwd_ret", "mean"))
    daily["exposure"] = daily["held"] / daily["n"]
    daily["turnover"] = daily["trades"] / daily["n"]  # one-way, share of the book
    daily["gross"] = daily["earned"] / daily["n"]
    daily["cost"] = cost_per_side * daily["turnover"]
    daily["net"] = daily["gross"] - daily["cost"]
    return daily.drop(columns=["earned"])


def performance(returns: pd.Series) -> dict:
    """CAGR, Sharpe (zero risk-free rate), max drawdown and friends."""
    r = returns.dropna()
    equity = (1 + r).cumprod()
    years = (r.index[-1] - r.index[0]).days / 365.25
    per_year = len(r) / years
    path = np.concatenate([[1.0], equity.to_numpy()])
    drawdown = path / np.maximum.accumulate(path) - 1
    sd = r.std(ddof=1)
    return {
        "final_multiple": float(equity.iloc[-1]),
        "cagr": float(equity.iloc[-1] ** (1 / years) - 1),
        "ann_vol": float(sd * np.sqrt(per_year)),
        "sharpe": float(r.mean() / sd * np.sqrt(per_year)) if sd > 0 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "first_day": str(r.index[0].date()),
        "last_day": str(r.index[-1].date()),
        "days": int(len(r)),
    }


def summarize(daily: pd.DataFrame, preds: pd.DataFrame) -> dict:
    """Strategy and benchmark statistics plus trading and accuracy figures."""
    years = (daily.index[-1] - daily.index[0]).days / 365.25
    per_year = len(daily) / years
    labels = preds["label"].to_numpy()
    return {
        "strategy": performance(daily["net"]),
        "strategy_before_costs": performance(daily["gross"]),
        "benchmark": performance(daily["benchmark"]),
        "avg_exposure": float(daily["exposure"].mean()),
        "turnover_per_year": float(daily["turnover"].mean() * per_year),
        "cost_per_year": float(daily["cost"].mean() * per_year),
        "early_exits_share": float(daily["early_exits"].sum() / max(daily["held"].sum(), 1)),
        "accuracy": float((preds["signal"].to_numpy() == labels).mean()),
        "always_up_accuracy": float(labels.mean()),
    }
