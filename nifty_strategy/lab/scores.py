"""Everything the lab knows about each index member on each day, point in time.

``build_lab`` loads prices up to the configured end date (``live_config``:
the last day whose prices are final) and returns a ``Lab``: the trading calendar and open-to-open returns,
index membership, the NIFTY 50 series and a panel of daily scores for every
stock in the index that day.

Scores, each from data up to that day's close:

* momentum: return from 252 to 21 trading days back (12-1 month momentum)
* trend: close over its 200-day average, minus 1
* volatility: standard deviation of daily log returns over 60 days,
  annualised (the low-volatility score is its negative); volatility_1y is
  the same over 252 days
* week_return: return over the last 5 trading days (the reversal score is
  its negative)
* risk_adj_momentum: the 6-month and the 12-month return, each divided by
  volatility_1y, turned into z-scores among the members that day and averaged
* rank_prob: the weekly ranking model (ranking.py) with the settings NSGA-II
  chose on 2017-2020: the probability that the stock beats the average member
  over the next five trading days
* signal_prob and signal: the daily model (model.py) with the settings NSGA-II
  chose on 2017-2020: the probability of a rise from the next open to the one
  after, and the long/flat signal from its entry and exit levels

Both models are the study's walk-forward: refit every quarter on the previous
12 months, so a score uses only data from before its quarter began. Each fit
is repeated with ``MODEL_SEEDS`` random seeds and the probabilities averaged:
with a single seed, the seed alone moves the weekly model's test-period
result between 1.67x and 2.34x. Each score also gets a percentile among the
members that day (``pct_*``, 1 = best), and ``combined`` is the mean of the
model, momentum, trend and low-volatility percentiles, with equal weights
fixed in advance.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import STUDY_START, Config
from ..data import load_market, load_prices
from ..features import FEATURES, build_features
from ..labels import make_labels
from ..model import make_signals, make_xgb
from ..ranking import (
    Market,
    build_market,
    build_ranking_table,
    prepare_rank_windows,
    rebalance_dates,
)
from ..universe import member_mask, symbols_between, to_ticker

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]

# Percentile columns: name -> (score column, higher is better).
PERCENTILES: dict[str, tuple[str, bool]] = {
    "model": ("rank_prob", True),
    "momentum": ("momentum", True),
    "trend": ("trend", True),
    "low_vol": ("volatility", False),
    "reversal": ("week_return", False),
    "risk_adj_momentum": ("risk_adj_momentum", True),
}
COMBINED_OF = ("model", "momentum", "trend", "low_vol")
# Seeds per model fit (cfg.seed, cfg.seed + 1, ...); the probabilities are averaged.
MODEL_SEEDS = 10


# NSE's session ends at 15:30 IST; by 18:00 the day's files are out and closing prices are final.
PRICES_FINAL_AT = pd.Timedelta(hours=18)


def last_final_day(now=None) -> pd.Timestamp:
    """Today's date in India once the day's prices are final (18:00 IST), else
    yesterday's, so that a run during the session never uses prices of a day
    still in progress. ``now`` is a time in India (default: the clock's)."""
    now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None) if now is None else pd.Timestamp(now)
    day = now.normalize()
    return day if now - day >= PRICES_FINAL_AT else day - pd.Timedelta(days=1)


def live_config(today=None, **overrides) -> Config:
    """The study's settings with prices up to ``today`` (default:
    ``last_final_day()``) for every stock that has been a member since 2015,
    adjusted for dividends locally so that every download gives the same scores."""
    day = pd.Timestamp(today).normalize() if today is not None else last_final_day()
    end = (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # Yahoo's end is exclusive
    tickers = tuple(to_ticker(s) for s in symbols_between(STUDY_START, end))
    return Config(**{"end": end, "tickers": tickers, "adjust": "local", **overrides})


def tuned_params(root: Path = ROOT, results_dir: str = "results") -> tuple[dict, dict]:
    """The settings NSGA-II chose on 2017-2020: (weekly ranking, daily signal)."""
    out = Path(root) / results_dir
    ranking = json.loads((out / "nsga2_ranking.json").read_text())["chosen"]["params"]
    signal = json.loads((out / "nsga2.json").read_text())["chosen"]["params"]
    return ranking, signal


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------

def factor_scores(prices: pd.DataFrame) -> pd.DataFrame:
    """date, ticker, close and the four simple scores, from each stock's own
    rows up to that date (also before it joined the index)."""
    p = prices.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    by = p.groupby("ticker", sort=False)
    close = p["close"]
    log_ret = np.log(close / by["close"].shift(1))
    out = p[["date", "ticker", "close"]].copy()
    out["momentum"] = by["close"].shift(21) / by["close"].shift(252) - 1
    sma_200 = by["close"].transform(lambda c: c.rolling(200, min_periods=200).mean())
    out["trend"] = close / sma_200 - 1
    out["volatility"] = log_ret.groupby(p["ticker"], sort=False).transform(
        lambda r: r.rolling(60, min_periods=60).std()) * np.sqrt(252)
    out["week_return"] = close / by["close"].shift(5) - 1
    out["ret_6m"] = close / by["close"].shift(126) - 1
    out["ret_12m"] = close / by["close"].shift(252) - 1
    out["volatility_1y"] = log_ret.groupby(p["ticker"], sort=False).transform(
        lambda r: r.rolling(252, min_periods=252).std()) * np.sqrt(252)
    return out


def _walk_forward(windows, n_rows: int, cfg: Config, params: dict, seeds: int = 1) -> np.ndarray:
    """Each window's model fit with seeds cfg.seed, cfg.seed + 1, ... and its
    test-row probabilities averaged over the seeds."""
    prob = np.full(n_rows, np.nan)
    for w in windows:
        total = np.zeros(len(w.test_rows))
        for k in range(seeds):
            model = make_xgb(replace(cfg, seed=cfg.seed + k), params).fit(w.X_train, w.y_train)
            total += model.predict_proba(w.X_test)[:, 1]
        prob[w.test_rows] = total / seeds
    return prob


def model_scores(rows: pd.DataFrame, prices: pd.DataFrame, market: Market, cfg: Config,
                 rank_params: dict, signal_params: dict, min_train: int = 500,
                 seeds: int = MODEL_SEEDS) -> pd.DataFrame:
    """Walk-forward predictions of both models for ``rows`` (the member rows
    with the 27 features, sorted by date and ticker), averaged over ``seeds``
    seeds: rank_prob, signal_prob and signal. Rows before the first quarter
    with a full training year get NaN (and signal 0)."""
    rank_table = build_ranking_table(rows, market)
    rank_table["rebalance"] = True  # score every day, not only at week ends
    windows = prepare_rank_windows(rank_table, cfg, min_train=min_train)
    rank_prob = _walk_forward(windows, len(rank_table), cfg, rank_params, seeds)
    log.info("Ranking model: %d quarterly fits x %d seeds, %d scored rows", len(windows), seeds,
             int(np.isfinite(rank_prob).sum()))

    labels = make_labels(prices)[["date", "ticker", "label", "label_end"]]
    daily = rows[["date", "ticker", *FEATURES]].merge(labels, on=["date", "ticker"], how="left",
                                                      validate="one_to_one")
    daily["rebalance"] = True
    windows = prepare_rank_windows(daily, cfg, min_train=min_train)
    signal_prob = _walk_forward(windows, len(daily), cfg, signal_params, seeds)
    log.info("Daily model: %d quarterly fits x %d seeds, %d scored rows", len(windows), seeds,
             int(np.isfinite(signal_prob).sum()))

    out = rows[["date", "ticker"]].copy()
    out["rank_prob"] = rank_prob
    out["signal_prob"] = signal_prob
    scored = out[np.isfinite(signal_prob)].rename(columns={"signal_prob": "prob_up"})
    entry = float(signal_params["threshold"])
    signal = make_signals(scored, entry, entry - float(signal_params.get("exit_gap", 0.0)))
    out["signal"] = 0
    out.loc[scored.index, "signal"] = signal.to_numpy()
    return out


def add_percentiles(scores: pd.DataFrame) -> pd.DataFrame:
    """risk_adj_momentum, ``pct_*`` for every score in PERCENTILES (0 = worst,
    1 = best among the members scored that day) and the combined score with
    its percentile."""
    out = scores.copy()
    zs = []
    for col in ("ret_6m", "ret_12m"):
        ratio = out[col] / out["volatility_1y"]
        grouped = ratio.groupby(out["date"], sort=False)
        zs.append((ratio - grouped.transform("mean")) / grouped.transform("std"))
    out["risk_adj_momentum"] = (zs[0] + zs[1]) / 2
    by_date = out.groupby("date", sort=False)
    for name, (col, higher) in PERCENTILES.items():
        rank = by_date[col].rank(method="average", ascending=higher)
        count = by_date[col].transform("count")
        out[f"pct_{name}"] = ((rank - 1) / (count - 1)).where(count > 1, 0.5)
    out["combined"] = out[[f"pct_{n}" for n in COMBINED_OF]].mean(axis=1, skipna=True)
    rank = out.groupby("date", sort=False)["combined"].rank(method="average")
    count = out.groupby("date", sort=False)["combined"].transform("count")
    out["pct_combined"] = ((rank - 1) / (count - 1)).where(count > 1, 0.5)
    return out


# --------------------------------------------------------------------------
# The lab
# --------------------------------------------------------------------------

@dataclass
class Lab:
    """Prices, membership and scores on one trading calendar.

    ``members``: True while a stock is in the index. ``universe``: members
    with a price row that day, the stocks a strategy may pick on that date.
    ``scores``: one row per member and day (see the module docstring).
    """
    cfg: Config
    market: Market
    close: pd.DataFrame
    members: pd.DataFrame
    universe: pd.DataFrame
    scores: pd.DataFrame
    nifty: pd.DataFrame
    rank_params: dict
    signal_params: dict
    quality: dict = field(default_factory=dict)
    model_seeds: int = 1

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.market.dates

    @property
    def first_scored(self) -> pd.Timestamp:
        """The first day with model scores (the start of every backtest)."""
        return pd.Timestamp(self.scores.loc[self.scores["rank_prob"].notna(), "date"].min())

    def wide(self, column: str) -> pd.DataFrame:
        """One score as a dates x tickers frame (NaN where a stock has no row)."""
        return (self.scores.pivot(index="date", columns="ticker", values=column)
                .reindex(index=self.dates, columns=self.market.tickers))

    def week_ends(self) -> pd.DatetimeIndex:
        """The last trading day of each week. The last day of the data counts
        when it is a Friday, so a run after Friday's close makes that week's
        decision (traded at the next open)."""
        out = rebalance_dates(self.dates)
        last = self.dates[-1]
        return out.append(pd.DatetimeIndex([last])) if last.day_of_week == 4 else out

    def month_ends(self) -> pd.DatetimeIndex:
        """The last trading day of each month. The last day of the data counts
        when it is the month's last weekday."""
        cal = pd.Series(self.dates, index=self.dates)
        out = pd.DatetimeIndex(cal.groupby(self.dates.to_period("M")).max().to_numpy())
        last = self.dates[-1]
        keep = out < last
        if last + pd.offsets.BMonthEnd(0) == last:
            keep |= out == last
        return out[keep]

    def nifty_above_sma(self, days: int = 200) -> pd.Series:
        """1.0 on dates when the NIFTY 50 closed above its ``days``-day
        average (the last index close carried over days without an index
        bar), else 0.0."""
        close = self.nifty["close"]
        on = (close > close.rolling(days, min_periods=days).mean()).astype("float64")
        return on.reindex(on.index.union(self.dates)).ffill().reindex(self.dates).fillna(0.0)

    def nifty_returns(self) -> pd.Series:
        """NIFTY 50 price index, open to next open on the lab's calendar."""
        opens = self.nifty["open"]
        o = opens.reindex(opens.index.union(self.dates)).ffill().reindex(self.dates)
        return (o.shift(-1) / o - 1).iloc[:-1].rename("NIFTY 50")


def make_lab(prices: pd.DataFrame, market_frame: pd.DataFrame, cfg: Config, rank_params: dict,
             signal_params: dict, quality: dict | None = None, min_train: int = 500,
             seeds: int = MODEL_SEEDS) -> Lab:
    """Build the lab from cleaned prices and the index frame of data.load_market,
    with each model fit averaged over ``seeds`` seeds."""
    market = build_market(prices)
    close = (prices.pivot(index="date", columns="ticker", values="close")
             .reindex(index=market.dates, columns=market.tickers))
    if cfg.point_in_time:
        d, t = np.meshgrid(market.dates, market.tickers, indexing="ij")
        flags = member_mask(pd.Series(d.ravel()), pd.Series(t.ravel()))
        members = pd.DataFrame(flags.reshape(d.shape), index=market.dates, columns=market.tickers)
    else:
        members = pd.DataFrame(True, index=market.dates, columns=market.tickers)
    universe = members & close.notna()

    feats, _ = build_features(prices)
    if cfg.point_in_time:
        feats = feats[member_mask(feats["date"], feats["ticker"])]
    rows = feats.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)
    models = model_scores(rows, prices, market, cfg, rank_params, signal_params, min_train, seeds)
    scores = (models.merge(factor_scores(prices), on=["date", "ticker"], how="left",
                           validate="one_to_one"))
    scores = add_percentiles(scores)

    nifty = (market_frame[market_frame["symbol"] == "^NSEI"].set_index("date")[["open", "close"]]
             .sort_index())
    return Lab(cfg=cfg, market=market, close=close, members=members, universe=universe,
               scores=scores, nifty=nifty, rank_params=rank_params, signal_params=signal_params,
               quality=quality or {}, model_seeds=seeds)


def build_lab(cfg: Config | None = None, root: Path = ROOT, refresh: bool = False,
              offline: bool = False, seeds: int = MODEL_SEEDS) -> Lab:
    """Load (or download) prices and the NIFTY 50 up to ``cfg.end`` and build
    the lab with the tuned settings saved in results/."""
    cfg = cfg or live_config()
    prices, quality = load_prices(cfg, root, refresh=refresh, offline=offline)
    market_frame = load_market(cfg, root, refresh=refresh, offline=offline)
    rank_params, signal_params = tuned_params(root, cfg.results_dir)
    lab = make_lab(prices, market_frame, cfg, rank_params, signal_params, quality, seeds=seeds)
    log.info("Lab: %d trading days to %s, %d stocks, scores from %s", len(lab.dates),
             lab.dates[-1].date(), len(lab.market.tickers), lab.first_scored.date())
    return lab
