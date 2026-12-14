"""Simple rules used as yardsticks for the model.

* Trend rule, stock by stock: hold a stock while its close is above its
  200-day simple moving average.
* Trend rule on the market: hold every index member while the NIFTY 50 closes
  above its own 200-day average, otherwise stay in cash. A model that mostly
  learns the market's direction acts as an on/off switch for all stocks
  together, and this rule is the simplest such switch.
* NIFTY 50 buy and hold: the index itself. Yahoo's ^NSEI is the price index,
  so it leaves out dividends (roughly 1 to 1.5% a year); the equal-weight
  benchmark of the backtest includes them, because stock prices are
  dividend-adjusted.

The rules decide at the close of day t and trade at the next open through
``backtest()``, on the same member rows and with the same costs as the model,
so every comparison is like for like.
"""

from __future__ import annotations

import pandas as pd

from .backtest import backtest, performance, summarize

TRADE_COLS = ["date", "ticker", "fwd_ret", "entry_low", "entry_high", "label"]


def _rows(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[TRADE_COLS].reset_index(drop=True)


def sma_rule(prices: pd.DataFrame, rows: pd.DataFrame, days: int = 200) -> pd.DataFrame:
    """Long when close(t) > its ``days``-day average, per stock. The average uses
    each stock's own history up to t (also before it joined the index)."""
    p = prices.sort_values(["ticker", "date"], kind="mergesort")
    sma = p.groupby("ticker", sort=False)["close"].transform(
        lambda c: c.rolling(days, min_periods=days).mean())
    above = (p["close"] > sma).astype("int64").rename("signal")
    trend = pd.concat([p[["date", "ticker"]], above], axis=1)
    out = _rows(rows).merge(trend, on=["date", "ticker"], how="left", validate="one_to_one")
    out["signal"] = out["signal"].fillna(0).astype("int64")
    return out


def market_sma_rule(market: pd.DataFrame, rows: pd.DataFrame, days: int = 200,
                    symbol: str = "^NSEI") -> pd.DataFrame:
    """Every row long when the index closed above its ``days``-day average on
    that date (the last known index close is used if the index has no bar)."""
    idx = market[market["symbol"] == symbol].set_index("date")["close"].sort_index()
    on = (idx > idx.rolling(days, min_periods=days).mean()).astype("int64")
    out = _rows(rows)
    dates = pd.DatetimeIndex(out["date"].drop_duplicates().sort_values())
    switch = on.reindex(on.index.union(dates)).ffill().reindex(dates).fillna(0)
    out["signal"] = out["date"].map(switch).astype("int64")
    return out


def index_returns(market: pd.DataFrame, calendar: pd.DatetimeIndex,
                  symbol: str = "^NSEI") -> pd.Series:
    """Index return from the open of t+1 to the open of t+2 for each date t of
    ``calendar``, the same timing as a trade decided at the close of t.

    The index opens are carried forward over the few days with no index bar,
    so the returns still multiply up to the true buy-and-hold growth.
    """
    opens = market[market["symbol"] == symbol].set_index("date")["open"].sort_index()
    cal = pd.DatetimeIndex(calendar).sort_values()
    o = opens.reindex(opens.index.union(cal)).ffill().reindex(cal)
    return (o.shift(-2) / o.shift(-1) - 1).rename(symbol)


def compare(prices: pd.DataFrame, market: pd.DataFrame, rows: pd.DataFrame,
            cost_per_side: float, days: int = 200) -> dict:
    """Performance after costs of the two trend rules and of the NIFTY 50, on the
    dates and member rows of ``rows`` (for example a strategy's predictions)."""
    out = {}
    for name, preds in (("stock_trend_rule", sma_rule(prices, rows, days)),
                        ("market_trend_rule", market_sma_rule(market, rows, days))):
        daily = backtest(preds, cost_per_side)
        s = summarize(daily, preds)
        out[name] = {k: s[k] for k in ("strategy", "strategy_before_costs", "benchmark",
                                       "avg_exposure", "turnover_per_year", "cost_per_year")}
        out[name]["daily_net"] = daily["net"]
    dates = pd.DatetimeIndex(rows["date"].drop_duplicates().sort_values())
    calendar = pd.DatetimeIndex(prices["date"].drop_duplicates().sort_values())
    nifty = index_returns(market, calendar).reindex(dates).dropna()
    out["nifty50_price_index"] = {"strategy": performance(nifty), "daily_net": nifty,
                                  "note": "NIFTY 50 price index (^NSEI), dividends not included"}
    return out


def survivorship_check(prices: pd.DataFrame, dates) -> dict:
    """Equal-weight buy and hold (open to open, no costs) of the June 2024 index
    list applied to every date, against the stocks really in the index on each
    date. The gap is the survivorship bias that today's list would add."""
    from .labels import make_labels
    from .universe import NIFTY50_JUNE_2024, member_mask, to_ticker

    lab = make_labels(prices)[["date", "ticker", "fwd_ret"]].dropna()
    lab = lab[lab["date"].isin(pd.DatetimeIndex(dates))]
    today = lab[lab["ticker"].isin({to_ticker(s) for s in NIFTY50_JUNE_2024})]
    in_index = lab[member_mask(lab["date"], lab["ticker"])]
    out = {}
    for name, rows in (("june_2024_list", today), ("point_in_time_members", in_index)):
        daily = rows.groupby("date")["fwd_ret"].mean()
        out[name] = {**performance(daily),
                     "avg_stocks_per_day": float(rows.groupby("date").size().mean())}
    return out
