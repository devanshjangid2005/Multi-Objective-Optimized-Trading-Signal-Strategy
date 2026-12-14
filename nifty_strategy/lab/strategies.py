"""The strategies in the lab, and the helpers to write new ones.

A strategy is a function that takes the ``Lab`` (scores.py) and returns target
weights: a DataFrame indexed by decision dates, one column per ticker, each
row the share of capital every stock should hold after the next open (the
rest stays in cash). Give rows only for the days you want to trade; in
between, the engine holds and lets weights drift (engine.py). Use only data
up to each decision date's close, and only stocks in ``lab.universe`` on that
date: the engine refuses a stock that is not in the index.

Register one with the decorator, and it joins the leaderboard:

    from nifty_strategy.lab import equal_weight, strategy, top_n

    @strategy("momentum_5", "Top 5 by 12-1 month momentum, monthly")
    def momentum_5(lab):
        picks = top_n(lab.wide("momentum"), lab.universe, 5)
        return equal_weight(picks).loc[lab.month_ends()]

Strategies marked ``tuned`` use settings NSGA-II chose on 2017-2020, so only
their results from 2021 on are out of sample.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..ranking import select_holdings


@dataclass(frozen=True)
class Strategy:
    name: str
    title: str
    build: Callable
    drift: bool = False   # True: only entries and exits trade (see engine.py)
    tuned: bool = False   # settings chosen by NSGA-II on 2017-2020
    about: str = ""
    short: str = ""       # label for charts (default: the title)


STRATEGIES: dict[str, Strategy] = {}


def strategy(name: str, title: str, drift: bool = False, tuned: bool = False,
             short: str | None = None):
    """Decorator that adds a strategy function to ``STRATEGIES``."""
    def register(fn: Callable) -> Callable:
        STRATEGIES[name] = Strategy(name, title, fn, drift, tuned, (fn.__doc__ or "").strip(),
                                    short or title)
        return fn
    return register


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def equal_weight(picks: pd.DataFrame) -> pd.DataFrame:
    """Equal weights across the True cells of each row (a row with none is
    all cash)."""
    w = picks.astype("float64")
    count = w.sum(axis=1)
    return w.div(count.where(count > 0), axis=0).fillna(0.0)


def slots(picks: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Weight 1/N for each True cell, N being the stocks in the universe that
    day: every stock owns one slot of capital and an unused slot is cash."""
    n = universe.sum(axis=1)
    return (picks & universe).astype("float64").div(n.where(n > 0), axis=0).fillna(0.0)


def top_n(score: pd.DataFrame, universe: pd.DataFrame, n: int) -> pd.DataFrame:
    """True for the ``n`` highest scores among the universe on each row (ties
    go to the earlier ticker); rows with fewer scored stocks pick them all."""
    s = score.where(universe)
    rank = s.rank(axis=1, method="first", ascending=False)
    return (rank <= n) & s.notna()


def buffered_top(score: pd.DataFrame, universe: pd.DataFrame, dates: pd.DatetimeIndex,
                 top_k: int, buffer: int) -> pd.DataFrame:
    """Equal weights in the ``top_k`` best-scored stocks on each of ``dates``;
    a stock already held stays while it ranks within ``top_k + buffer``
    (ranking.select_holdings). Ties go to the earlier ticker."""
    cols = score.columns
    held = np.zeros(len(cols), dtype=bool)
    rows = []
    for d in dates:
        s = score.loc[d].where(universe.loc[d]).to_numpy(dtype="float64")
        ok = np.flatnonzero(np.isfinite(s))
        w = np.zeros(len(cols))
        if len(ok):
            ranked = ok[np.lexsort((ok, -s[ok]))]  # best first, then by column order
            chosen = select_holdings(ranked, held, top_k, buffer)
            w[chosen] = 1.0 / len(chosen)
        held = w > 0
        rows.append(w)
    return pd.DataFrame(rows, index=dates, columns=cols)


# --------------------------------------------------------------------------
# The strategies
# --------------------------------------------------------------------------

@strategy("equal_weight", "Equal weight, all members, monthly", short="Equal weight")
def equal_weight_monthly(lab):
    """Every member at the same weight, rebalanced at each month end."""
    return equal_weight(lab.universe).loc[lab.month_ends()]


@strategy("market_trend", "All members while the NIFTY is above its 200-day average",
          drift=True, short="Market trend rule")
def market_trend(lab):
    """Equal weight in every member while the NIFTY 50 closes above its
    200-day average, all cash otherwise; checked every day."""
    return equal_weight(lab.universe).mul(lab.nifty_above_sma(200), axis=0)


@strategy("stock_trend", "Each member while it is above its 200-day average", drift=True,
          short="Stock trend rule")
def stock_trend(lab):
    """A 1/N slot in every member whose close is above its 200-day average;
    checked every day."""
    return slots(lab.wide("trend") > 0, lab.universe)


@strategy("momentum", "Top 10 by 12-1 month momentum, monthly", short="Momentum top 10")
def momentum(lab):
    """The 10 members with the best return from 12 months to 1 month ago,
    equal weight, rebalanced at each month end."""
    return equal_weight(top_n(lab.wide("momentum"), lab.universe, 10)).loc[lab.month_ends()]


@strategy("momentum_market_trend", "Momentum top 10, only while the NIFTY is above its "
          "200-day average", drift=True, short="Momentum with market filter")
def momentum_market_trend(lab):
    """The momentum picks of the last month end, held only while the NIFTY 50
    is above its 200-day average; cash otherwise."""
    picks = equal_weight(top_n(lab.wide("momentum"), lab.universe, 10))
    month_ends = lab.month_ends()
    latest = picks.loc[month_ends].reindex(lab.dates).ffill().fillna(0.0)
    on = lab.nifty_above_sma(200)
    weights = latest.mul(on, axis=0).where(lab.universe, 0.0)
    return weights.loc[weights.index >= month_ends[0]]


@strategy("low_volatility", "10 lowest-volatility members, monthly",
          short="Low volatility top 10")
def low_volatility(lab):
    """The 10 members with the lowest 60-day volatility, equal weight,
    rebalanced at each month end."""
    return equal_weight(top_n(-lab.wide("volatility"), lab.universe, 10)).loc[lab.month_ends()]


@strategy("reversal", "10 biggest losers of the past week, weekly", short="Weekly reversal")
def reversal(lab):
    """The 10 members that fell most over the last five days, equal weight,
    rebalanced at each week end."""
    return equal_weight(top_n(-lab.wide("week_return"), lab.universe, 10)).loc[lab.week_ends()]


@strategy("model_ranking", "Model ranking, tuned: weekly top 6, buffer 12", tuned=True,
          short="Model ranking (tuned)")
def model_ranking(lab):
    """The weekly ranking model of the study with the settings NSGA-II chose
    on 2017-2020 (top_k and buffer included)."""
    p = lab.rank_params
    return buffered_top(lab.wide("rank_prob"), lab.universe, lab.week_ends(),
                        int(p["top_k"]), int(p["buffer"]))


@strategy("daily_signal", "Daily model, tuned: each member while its signal is on",
          drift=True, tuned=True, short="Daily model (tuned)")
def daily_signal(lab):
    """The daily up/down model of the study with the settings NSGA-II chose on
    2017-2020: a 1/N slot in each member while its long/flat signal is on."""
    return slots(lab.wide("signal").fillna(0) > 0, lab.universe)


@strategy("combined", "Combined score (model, momentum, trend, low volatility): weekly top 10, "
          "buffer 10", short="Combined score top 10")
def combined(lab):
    """The mean percentile of the model score, momentum, trend and low
    volatility; the 10 best each week, held while they stay in the top 20."""
    return buffered_top(lab.wide("combined"), lab.universe, lab.week_ends(), 10, 10)


@strategy("model_top15", "Model ranking, tuned: weekly top 15, kept while in the top 25",
          tuned=True, short="Model top 15 (tuned)")
def model_top15(lab):
    """The weekly ranking model's 15 best each week, held while they stay in
    the top 25: the same scores as the model ranking, spread over more stocks."""
    return buffered_top(lab.wide("rank_prob"), lab.universe, lab.week_ends(), 15, 10)


@strategy("model_filter", "Equal weight in the model's best 40, kept while in the top 45, "
          "weekly", tuned=True, short="Equal weight minus model's bottom 10")
def model_filter(lab):
    """Equal weight in every member except the 10 the weekly ranking model
    likes least; a holding is sold only when it falls into the bottom 5."""
    return buffered_top(lab.wide("rank_prob"), lab.universe, lab.week_ends(), 40, 5)


@strategy("risk_adj_momentum", "Top 10 by volatility-adjusted 6- and 12-month momentum, "
          "monthly", short="Risk-adjusted momentum top 10")
def risk_adj_momentum(lab):
    """The 10 members with the best average z-score of 6-month and 12-month
    return over one-year volatility, equal weight, rebalanced at each month end."""
    picks = top_n(lab.wide("risk_adj_momentum"), lab.universe, 10)
    return equal_weight(picks).loc[lab.month_ends()]


@strategy("inverse_volatility", "All members weighted by 1 / one-year volatility, monthly",
          short="Inverse volatility")
def inverse_volatility(lab):
    """Every member, weighted in proportion to 1 / its one-year volatility
    (members with less than a year of prices get the day's median, and equal
    weights when none has a year), rebalanced at each month end."""
    vol = lab.wide("volatility_1y").where(lab.universe)
    fill = vol.median(axis=1).fillna(1.0)
    vol = vol.mask(vol.isna(), fill, axis=0).where(lab.universe)
    inv = 1.0 / vol
    weights = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    return weights.loc[lab.month_ends()]


@strategy("high_52w", "Top 10 by closeness to the 52-week high, monthly",
          short="52-week-high momentum top 10")
def high_52w(lab):
    """The 10 members whose close is nearest their highest close of the past
    252 trading days (ties, such as several stocks at their high, go to the
    better 12-1 month momentum), equal weight, rebalanced at each month end."""
    close = lab.close
    score = close / close.rolling(252, min_periods=200).max()
    score = score + 1e-9 * lab.wide("pct_momentum").fillna(0.0)
    return equal_weight(top_n(score, lab.universe, 10)).loc[lab.month_ends()]


@strategy("residual_momentum", "Top 10 by residual momentum (the return the market does not "
          "explain), monthly", short="Residual momentum top 10")
def residual_momentum(lab):
    """Each member's daily log returns are regressed on the equal-weight
    member index over the past three years (at least two); the score is the
    sum of the residual returns from 12 months to 1 month ago over their
    standard deviation. The 10 best, equal weight, rebalanced at each month end."""
    r = np.log(lab.close / lab.close.shift(1))
    market = r.where(lab.universe).mean(axis=1).to_numpy()
    returns = r.to_numpy()
    dates = lab.month_ends()
    pos = lab.dates.get_indexer(dates)
    scores = np.full((len(dates), returns.shape[1]), np.nan)
    for k, t in enumerate(pos):
        if t < 755:
            continue
        y, x = returns[t - 755:t + 1], market[t - 755:t + 1, None]
        ok = np.isfinite(y) & np.isfinite(x)
        n = ok.sum(axis=0)
        xm = np.where(ok, x, 0.0).sum(axis=0) / np.maximum(n, 1)
        ym = np.where(ok, y, 0.0).sum(axis=0) / np.maximum(n, 1)
        cov = np.where(ok, (x - xm) * (y - ym), 0.0).sum(axis=0)
        var = np.where(ok, (x - xm) ** 2, 0.0).sum(axis=0)
        beta = cov / np.where(var > 0, var, np.nan)
        alpha = ym - beta * xm
        resid = returns[t - 251:t - 20] - alpha - beta * market[t - 251:t - 20, None]
        count = np.isfinite(resid).sum(axis=0)
        total = np.nansum(resid, axis=0)
        spread = np.sqrt(np.nansum((resid - total / np.maximum(count, 1)) ** 2, axis=0)
                         / np.maximum(count - 1, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            score = total / spread
        scores[k] = np.where((n >= 504) & (count >= 150), score, np.nan)
    score = pd.DataFrame(scores, index=dates, columns=lab.close.columns)
    return equal_weight(top_n(score, lab.universe.loc[dates], 10))
