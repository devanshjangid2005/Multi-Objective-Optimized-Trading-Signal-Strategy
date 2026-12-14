"""Weekly cross-sectional ranking: hold the stocks the model ranks highest.

The daily model asks whether a stock will rise tomorrow, which mostly means
predicting the market. This module asks which stocks will beat the others over
the next week, and holds the best-ranked ones.

Timeline of one rebalance:

    close of R          R is the last trading day of a calendar week; rank the
                        stocks present on R using data up to this close
    open of R+1         trade to the new book
    open after R'+1     held until the trades of the next rebalance R'

* Label: for every daily row, the open-to-open return from t+1 to t+6 (five
  trading days, a normal holding week) minus the mean of that return over the
  stocks with a row on t; 1 when the stock beat that mean. ``label_end`` (the
  date of t+6) purges training rows, as in model.py. Rows without a full
  horizon do not train the model.
* Features: each of the 27 indicators as a percentile rank (0 to 1) among the
  stocks present that day. The model sees where a stock stands against the
  others, and the inputs keep their scale however many stocks there are.
* Model: the purged walk-forward of model.py (quarterly refits on the previous
  ``train_months``, MinMaxScaler -> PCA -> XGBoost). Every daily row with a
  full horizon trains it; only rebalance dates are predicted.
* Book: equal weights in the ``top_k`` best-ranked stocks. A stock already held
  stays while it ranks within ``top_k + buffer`` (the rest are the best-ranked
  new names), which cuts turnover. Weights reset to equal at every rebalance
  and drift with prices in between.
* Costs: ``cost_per_side`` on the traded value (buys plus sells, measured
  against the drifted weights), including the first purchase from cash.
* Benchmark: equal weight in every stock present on each rebalance date, with
  the same weekly mechanics and no costs.

The universe may change from date to date (index joiners and leavers): ranks,
labels, the cross-sectional mean and the benchmark use only the stocks with a
row on that date.

NSGA-II (tuning.nsga2, the same search as for the daily strategy) tunes the
XGBoost genes of tuning.py plus ``top_k`` and ``buffer`` on the validation
period, with the same objectives and selection rule.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from .backtest import performance
from .config import DEFAULT_PARAMS, Config
from .features import FEATURES
from .model import XGB_KEYS, Window, make_xgb, window_starts
from .tuning import GENES as SIGNAL_GENES
from .tuning import nsga2

log = logging.getLogger(__name__)

HORIZON = 5  # trading days from the entry open to the exit open

# name, lower bound, upper bound, integer?
GENES: list[tuple[str, float, float, bool]] = [
    *(g for g in SIGNAL_GENES if g[0] in XGB_KEYS),
    ("top_k", 5, 20, True),     # stocks held
    ("buffer", 0, 15, True),    # extra ranks a held stock may slip before it is sold
]

DEFAULT_RANKING_PARAMS: dict = {**{k: DEFAULT_PARAMS[k] for k in XGB_KEYS},
                                "top_k": 10, "buffer": 0}


# --------------------------------------------------------------------------
# Calendar and prices
# --------------------------------------------------------------------------

def rebalance_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last trading day of each calendar week (Monday to Sunday) that has
    a next trading day to trade at.

    A week's last trading day is known in advance from the exchange's holiday
    list, so deciding at that close uses no future data.
    """
    cal = pd.DatetimeIndex(calendar).unique().sort_values()
    last = pd.Series(cal).groupby(cal.to_period("W-SUN").to_numpy(), sort=True).max()
    out = pd.DatetimeIndex(last.to_numpy())
    return out[out < cal[-1]]


@dataclass(frozen=True)
class Market:
    """Trading calendar and prices in wide form, one column per ticker."""
    dates: pd.DatetimeIndex          # every trading day in the price data
    tickers: pd.Index
    opens: np.ndarray                # (days, tickers), NaN where a stock has no row
    returns: np.ndarray              # (days - 1, tickers), day d to day d+1, see build_market
    rebalance_dates: pd.DatetimeIndex


def build_market(prices: pd.DataFrame) -> Market:
    """Wide prices and daily returns for the book.

    Row d of ``returns`` is the move from the open of d to the open of the next
    trading day. A stock with no row on a day (it left the index, or a data
    gap) is valued at its last close, so a held stock without prices earns
    zero until it trades again, and one that has left the data stays in the
    book at its last close until it is sold at the next rebalance. If a stock
    trades again before then, the move over the gap is booked when it reopens,
    so a gap never drops part of a return. Using the last close, not an older
    open, means a purchase is never priced before the decision that made it.
    """
    calendar = pd.DatetimeIndex(prices["date"].drop_duplicates().sort_values())
    wide = prices.pivot(index="date", columns="ticker", values=["open", "close"])
    opens = wide["open"].reindex(calendar)
    closes = wide["close"].reindex(calendar)
    ref = opens.fillna(closes.ffill().shift(1)).to_numpy(dtype="float64")
    returns = np.nan_to_num(ref[1:] / ref[:-1] - 1, nan=0.0)  # NaN only before a listing
    return Market(dates=calendar, tickers=pd.Index(opens.columns), opens=opens.to_numpy("float64"),
                  returns=returns, rebalance_dates=rebalance_dates(calendar))


# --------------------------------------------------------------------------
# Modelling table: ranked features and weekly excess-return labels
# --------------------------------------------------------------------------

def rank_features(rows: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Percentile rank of every feature among the stocks present on each date:
    0 for the lowest value, 1 for the highest, ties averaged, 0.5 when only
    one stock is present."""
    grouped = rows.groupby("date", sort=False)[features or FEATURES]
    ranks = grouped.rank(method="average")
    count = grouped.transform("count")
    return ((ranks - 1) / (count - 1)).where(count > 1, 0.5)


def weekly_labels(rows: pd.DataFrame, market: Market) -> pd.DataFrame:
    """For each (date, ticker) row: fwd_ret_5 (open of t+1 to open of t+6,
    trading days of the calendar), excess_ret_5 (minus the mean over the rows
    on t that have a full horizon), label (excess > 0) and label_end (t+6)."""
    d = market.dates.get_indexer(rows["date"])
    j = market.tickers.get_indexer(rows["ticker"])
    if (d < 0).any() or (j < 0).any():
        raise ValueError("every modelling row needs a date and a ticker present in the prices")
    n = len(market.dates)
    exit_ = d + HORIZON + 1
    full = exit_ < n
    fwd = np.full(len(rows), np.nan)
    fwd[full] = market.opens[exit_[full], j[full]] / market.opens[d[full] + 1, j[full]] - 1
    fwd = pd.Series(fwd, index=rows.index)
    excess = fwd - fwd.groupby(rows["date"].to_numpy()).transform("mean")
    label_end = pd.Series(market.dates[np.minimum(exit_, n - 1)], index=rows.index).where(full)
    return pd.DataFrame({
        "fwd_ret_5": fwd,
        "excess_ret_5": excess,
        "label": (excess > 0).astype("float64").where(excess.notna()),
        "label_end": label_end,
    })


def build_ranking_table(data: pd.DataFrame, market: Market,
                        features: list[str] | None = None) -> pd.DataFrame:
    """One row per stock and day present in ``data``: ranked features (the
    columns keep their names but hold percentile ranks; FEATURES unless
    ``features`` is given), weekly labels, and whether the date is a
    rebalance date. Sorted by date and ticker."""
    features = list(features or FEATURES)
    rows = (data[["date", "ticker", *features]]
            .sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True))
    rows[features] = rank_features(rows, features)
    table = pd.concat([rows, weekly_labels(rows, market)], axis=1)
    table["rebalance"] = table["date"].isin(market.rebalance_dates)
    log.info("Ranking table: %d rows, %d stocks, %d rebalance dates, %d rows with a full horizon",
             len(table), table["ticker"].nunique(), table.loc[table["rebalance"], "date"].nunique(),
             int(table["label"].notna().sum()))
    return table


# --------------------------------------------------------------------------
# Walk-forward model
# --------------------------------------------------------------------------

def prepare_rank_windows(table: pd.DataFrame, cfg: Config, first: str | None = None,
                         last: str | None = None, min_train: int = 500, min_test: int = 1,
                         features: list[str] | None = None) -> list[Window]:
    """Quarterly walk-forward windows as in model.prepare_windows: fit the
    scaler and PCA on the previous ``train_months`` of rows whose label is
    known before the window starts; transform the window's rebalance rows."""
    X = table[list(features or FEATURES)].to_numpy(dtype="float64")
    y = table["label"].to_numpy(dtype="float64")
    dates, label_end = table["date"], table["label_end"]
    known = ~np.isnan(y)
    is_rebalance = table["rebalance"].to_numpy()
    last_ts = pd.Timestamp(last) if last is not None else None

    windows = []
    for start in window_starts(dates, cfg, first, last):
        end = start + pd.DateOffset(months=cfg.retrain_months)
        if last_ts is not None:
            end = min(end, last_ts)
        train = (((dates >= start - pd.DateOffset(months=cfg.train_months)) & (dates < start)
                  & (label_end < start)).to_numpy() & known)
        test = ((dates >= start) & (dates < end)).to_numpy() & is_rebalance
        if train.sum() < min_train or test.sum() < min_test:
            log.info("Window %s skipped: %d train rows, %d rebalance rows",
                     start.date(), train.sum(), test.sum())
            continue
        prep = make_pipeline(MinMaxScaler(), PCA(n_components=cfg.pca_variance, svd_solver="full"))
        X_train = prep.fit_transform(X[train])
        windows.append(Window(
            start=start, X_train=X_train, y_train=y[train].astype("int64"),
            X_test=prep.transform(X[test]), test_rows=np.flatnonzero(test),
            n_components=int(prep[-1].n_components_),
            last_train_label_end=label_end[train].max()))
    if not windows:
        raise RuntimeError("no walk-forward window had enough data")
    return windows


def predict_ranks(table: pd.DataFrame, windows: list[Window], cfg: Config,
                  params: dict) -> pd.DataFrame:
    """Fit XGBoost in every window; return, for each rebalance row, ``prob``:
    the predicted probability that the stock beats the cross-section over the
    next week."""
    parts = []
    for w in windows:
        model = make_xgb(cfg, params).fit(w.X_train, w.y_train)
        part = table.iloc[w.test_rows][["date", "ticker", "fwd_ret_5", "excess_ret_5", "label"]].copy()
        part["prob"] = model.predict_proba(w.X_test)[:, 1]
        part["window"] = w.start
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------
# Weekly book
# --------------------------------------------------------------------------

def _equal_weight_path(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily returns of a book that starts equally weighted in the columns of
    ``returns`` and drifts with prices, and its weights at the end."""
    growth = np.cumprod(1.0 + returns, axis=0)
    value = growth.mean(axis=1)
    daily = value / np.concatenate([[1.0], value[:-1]]) - 1
    return daily, growth[-1] / growth[-1].sum()


def select_holdings(ranked: np.ndarray, held: np.ndarray, top_k: int, buffer: int) -> list[int]:
    """Buffer rule. ``ranked`` lists column numbers from best to worst and
    ``held`` flags the columns currently held. Held stocks ranked within
    ``top_k + buffer`` stay; the free slots go to the best-ranked other names."""
    keep = [c for c in ranked[:top_k + buffer] if held[c]][:top_k]
    kept = set(keep)
    return keep + [c for c in ranked if c not in kept][:top_k - len(keep)]


def simulate(preds: pd.DataFrame, market: Market, top_k: int, buffer: int,
             cost_per_side: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily returns of the weekly book and of its benchmark.

    ``preds`` holds date, ticker and prob for every stock present on each
    rebalance date to trade. The book starts in cash. Each rebalance trades at
    the next open; that book is held until the trades of the next rebalance in
    ``preds``, and the last one until the open after the next rebalance date
    of the calendar (or the last open in the data). Ties in ``prob`` are
    broken by ticker so runs are repeatable.

    Row d of the daily frame is the return from the open of d to the next open
    (see build_market for stocks without a price row). The costs of a
    rebalance are paid out of capital at the open where its trades execute:
    net = (1 - cost) * (1 + gross) - 1. ``turnover`` is the traded value as a
    share of the book (buys plus sells), so a full switch counts 2.

    Returns the daily frame and the holdings chosen at each rebalance.
    """
    if preds.empty:
        raise ValueError("no predictions to trade")
    if top_k < 1 or buffer < 0:
        raise ValueError("top_k must be at least 1 and buffer at least 0")
    p = preds.sort_values(["date", "prob", "ticker"], ascending=[True, False, True], kind="mergesort")
    cols = market.tickers.get_indexer(p["ticker"])
    if (cols < 0).any():
        raise ValueError("predictions for tickers that have no prices")
    codes, reb = pd.factorize(p["date"])
    groups = np.split(cols, np.flatnonzero(np.diff(codes)) + 1)
    pos = market.dates.get_indexer(reb)
    if (pos < 0).any():
        raise ValueError("predictions on dates outside the trading calendar")

    n_days = len(market.dates)
    later = market.rebalance_dates[market.rebalance_dates > reb[-1]]
    final_end = market.dates.get_loc(later[0]) + 1 if len(later) else n_days - 1
    trade = pos + 1
    ends = np.append(trade[1:], final_end)

    m = len(market.tickers)
    weights = np.zeros(m)  # drifted weights going into each rebalance
    parts, holdings = [], []
    for k, ranked in enumerate(groups):
        start, end = trade[k], min(ends[k], n_days - 1)
        if start >= end:
            log.warning("Rebalance %s skipped: no open left to trade at", reb[k].date())
            continue
        rank_of = {c: i + 1 for i, c in enumerate(ranked)}
        chosen = sorted(select_holdings(ranked, weights > 0, top_k, buffer), key=rank_of.get)
        target = np.zeros(m)
        target[chosen] = 1.0 / len(chosen)
        traded = float(np.abs(target - weights).sum())

        r = market.returns[start:end]
        gross, end_weights = _equal_weight_path(r[:, chosen])
        bench, _ = _equal_weight_path(r[:, ranked])
        weights = np.zeros(m)
        weights[chosen] = end_weights

        length = end - start
        first = np.zeros(length)
        first[0] = 1.0
        parts.append(pd.DataFrame({
            "gross": gross, "turnover": first * traded, "cost": first * cost_per_side * traded,
            "benchmark": bench, "holdings": len(chosen), "universe": len(ranked),
            "rebalance": first.astype(bool)}, index=market.dates[start:end]))
        trade_date = market.dates[start]
        for c in chosen:
            holdings.append({"date": reb[k], "trade_date": trade_date, "ticker": market.tickers[c],
                             "rank": rank_of[c], "weight": 1.0 / len(chosen)})

    daily = pd.concat(parts)
    daily.index.name = "date"
    daily["net"] = (1 - daily["cost"]) * (1 + daily["gross"]) - 1
    cols_out = ["gross", "cost", "net", "turnover", "benchmark", "holdings", "universe", "rebalance"]
    return daily[cols_out], pd.DataFrame(holdings)


def rank_ic(preds: pd.DataFrame) -> float:
    """Mean over rebalance dates of the Spearman correlation between the
    predicted probability and the realised five-day return."""
    p = preds.dropna(subset=["fwd_ret_5"])
    if p.empty:
        return float("nan")
    date = p["date"].to_numpy()
    r = p.groupby(date)[["prob", "fwd_ret_5"]].rank()
    r = r - r.groupby(date).transform("mean")
    sums = (r["prob"] * r["fwd_ret_5"]).groupby(date).sum()
    norm = np.sqrt((r["prob"] ** 2).groupby(date).sum() * (r["fwd_ret_5"] ** 2).groupby(date).sum())
    ic = (sums / norm)[norm > 0]
    return float(ic.mean()) if len(ic) else float("nan")


@dataclass
class Book:
    """One evaluated book: daily curve, holdings at each rebalance, statistics."""
    daily: pd.DataFrame
    holdings: pd.DataFrame
    summary: dict


def summarize_book(daily: pd.DataFrame, preds: pd.DataFrame) -> dict:
    """Strategy and benchmark statistics (backtest.performance on the daily
    curves) plus turnover, costs and the ranking's information coefficient."""
    years = (daily.index[-1] - daily.index[0]).days / 365.25
    at_rebalance = daily[daily["rebalance"]]
    return {
        "strategy": performance(daily["net"]),
        "strategy_before_costs": performance(daily["gross"]),
        "benchmark": performance(daily["benchmark"]),
        "turnover_per_year": float(daily["turnover"].sum() / years),
        "cost_per_year": float(daily["cost"].sum() / years),
        "rebalances": int(len(at_rebalance)),
        "avg_holdings": float(at_rebalance["holdings"].mean()),
        "avg_universe": float(at_rebalance["universe"].mean()),
        "rank_ic": rank_ic(preds),
    }


def evaluate_book(preds: pd.DataFrame, market: Market, params: dict, cfg: Config) -> Book:
    """Trade ``preds`` with the ``top_k`` and ``buffer`` in ``params``."""
    daily, holdings = simulate(preds, market, int(params["top_k"]), int(params["buffer"]),
                               cfg.cost_per_side)
    return Book(daily, holdings, summarize_book(daily, preds))


def between(preds: pd.DataFrame, first: str | None, last: str | None) -> pd.DataFrame:
    """Prediction rows dated in [first, last)."""
    keep = pd.Series(True, index=preds.index)
    if first is not None:
        keep &= preds["date"] >= pd.Timestamp(first)
    if last is not None:
        keep &= preds["date"] < pd.Timestamp(last)
    return preds[keep]


# --------------------------------------------------------------------------
# Scoring and NSGA-II
# --------------------------------------------------------------------------

def objectives(summary: dict) -> dict:
    """The numbers NSGA-II and the reports keep for one candidate."""
    s = summary["strategy"]
    return {"cagr": s["cagr"], "max_drawdown": s["max_drawdown"], "sharpe": s["sharpe"],
            "turnover_per_year": summary["turnover_per_year"],
            "cost_per_year": summary["cost_per_year"],
            "benchmark_cagr": summary["benchmark"]["cagr"], "rank_ic": summary["rank_ic"]}


def make_evaluator(table: pd.DataFrame, windows: list[Window], market: Market,
                   cfg: Config) -> Callable[[dict], dict]:
    """Return ``evaluate_fn(params) -> objectives`` for the given windows.

    Predictions depend only on the XGBoost genes, so they are cached by those;
    candidates that differ only in ``top_k`` or ``buffer`` reuse them.
    """
    probs: dict[tuple, np.ndarray] = {}
    rows: list[pd.DataFrame] = []

    def evaluate_fn(params: dict) -> dict:
        key = tuple(params[k] for k in XGB_KEYS)
        if key not in probs:
            preds = predict_ranks(table, windows, cfg, params)
            if not rows:
                rows.append(preds.drop(columns="prob"))
            probs[key] = preds["prob"].to_numpy()
        preds = rows[0].assign(prob=probs[key])
        return objectives(evaluate_book(preds, market, params, cfg).summary)

    return evaluate_fn


# --------------------------------------------------------------------------
# The study
# --------------------------------------------------------------------------

def _run_search(table: pd.DataFrame, windows: list[Window], market: Market,
                cfg: Config) -> dict:
    """NSGA-II over GENES on ``windows`` (the validation rebalances)."""
    search = nsga2(GENES, make_evaluator(table, windows, market, cfg), cfg,
                   label="Ranking NSGA-II")
    search["genes"] = [list(g) for g in GENES]
    search["validation_windows"] = [w.start.date().isoformat() for w in windows]
    return search


def search_ranking(prices: pd.DataFrame, data: pd.DataFrame, cfg: Config,
                   min_train: int = 500) -> dict:
    """The ranking search on its own: NSGA-II on the rebalances from
    ``validation_start`` up to ``test_start`` only. pipeline.py saves the
    result and passes it back to run_ranking_study as ``tuning``."""
    market = build_market(prices)
    table = build_ranking_table(data, market)
    windows = prepare_rank_windows(table, cfg, min_train=min_train)
    val_start, test_start = pd.Timestamp(cfg.validation_start), pd.Timestamp(cfg.test_start)
    return _run_search(table, [w for w in windows if val_start <= w.start < test_start],
                       market, cfg)


def _search(tuning: dict | str | Path | None, retune: bool, table: pd.DataFrame,
            windows: list[Window], market: Market, cfg: Config) -> dict | None:
    """A saved search (dict or JSON file), a new one, or None (see
    run_ranking_study)."""
    if isinstance(tuning, dict) and not retune:
        return tuning
    path = Path(tuning) if isinstance(tuning, (str, Path)) else None
    if path is not None and path.exists() and not retune:
        log.info("Loaded the saved ranking search from %s (retune=True runs it again)", path)
        return json.loads(path.read_text())
    if path is None and not retune:
        return None
    search = _run_search(table, windows, market, cfg)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(search, indent=1) + "\n")
    return search


def run_ranking_study(prices: pd.DataFrame, data: pd.DataFrame, cfg: Config | None = None,
                      tuning: dict | str | Path | None = None, retune: bool = False,
                      min_train: int = 500, features: list[str] | None = None) -> dict:
    """The weekly ranking study.

    1. Default settings (model.DEFAULT_PARAMS' XGBoost values, top_k 10,
       buffer 0) on every walk-forward window, reported for the full period,
       the validation period and the test period. Each period's book starts
       in cash at its first rebalance.
    2. NSGA-II on the validation rebalances (``validation_start`` up to
       ``test_start``) only. ``tuning`` is a saved search (a dict or the path
       of a JSON file): it is loaded unless ``retune``. A path that does not
       exist yet, or ``retune``, runs the search (saved when a path is given).
       With neither, there is no search and only the default settings are
       reported.
    3. The chosen settings are tested once on the rebalances from
       ``test_start`` to the end.

    ``prices`` is the cleaned price table; ``data`` the modelling table of
    pipeline.load_dataset (its rows define the universe on each date).
    Returns a dict of results; the daily curves (with the benchmark column)
    and the holdings are under "curves" and "holdings" as DataFrames.
    """
    cfg = cfg or Config()
    market = build_market(prices)
    table = build_ranking_table(data, market, features)
    windows = prepare_rank_windows(table, cfg, min_train=min_train, features=features)
    val_start, test_start = pd.Timestamp(cfg.validation_start), pd.Timestamp(cfg.test_start)
    val_windows = [w for w in windows if val_start <= w.start < test_start]
    test_windows = [w for w in windows if w.start >= test_start]

    default = dict(DEFAULT_RANKING_PARAMS)
    preds = predict_ranks(table, windows, cfg, default)
    books = {"full_period": evaluate_book(preds, market, default, cfg)}
    if val_windows:
        books["validation"] = evaluate_book(between(preds, cfg.validation_start, cfg.test_start),
                                            market, default, cfg)
    if test_windows:
        books["test"] = evaluate_book(between(preds, cfg.test_start, None), market, default, cfg)

    search = _search(tuning, retune, table, val_windows, market, cfg) if val_windows else None
    tuned_book = None
    if search is not None and test_windows:
        chosen = search["chosen"]["params"]
        tuned_book = evaluate_book(predict_ranks(table, test_windows, cfg, chosen), market, chosen, cfg)

    universe = table[table["rebalance"]].groupby("date").size()
    results = {
        "config": cfg.to_dict(),
        "default_params": default,
        "universe": {"stocks": int(table["ticker"].nunique()),
                     "rebalance_dates": int(len(universe)),
                     "stocks_per_rebalance": {"min": int(universe.min()), "mean": float(universe.mean()),
                                              "max": int(universe.max())}},
        "windows": [{"start": w.start.date().isoformat(), "train_rows": len(w.y_train),
                     "rebalance_rows": len(w.test_rows), "pca_components": w.n_components}
                    for w in windows],
        "default": {name: book.summary for name, book in books.items()},
        "nsga2": None,
        "tuned": None,
        "curves": {f"default_{name}": book.daily for name, book in books.items()},
        "holdings": {f"default_{name}": book.holdings for name, book in books.items()},
    }
    if search is not None:
        results["nsga2"] = {k: search.get(k) for k in (
            "chosen", "selection_rule", "pareto_front", "evaluations", "population",
            "generations", "seconds", "validation_windows")}
    if tuned_book is not None:
        results["tuned"] = {"params": search["chosen"]["params"], "validation": search["chosen"],
                            "test": tuned_book.summary}
        results["curves"]["tuned_test"] = tuned_book.daily
        results["holdings"]["tuned_test"] = tuned_book.holdings

    for name, book in books.items():
        s = book.summary
        log.info("Ranking, default settings, %s: %.2fx (CAGR %.1f%%, Sharpe %.2f, max DD %.1f%%), "
                 "turnover %.1fx/yr, costs %.1f%%/yr, rank IC %.3f; benchmark %.2fx (CAGR %.1f%%, "
                 "Sharpe %.2f, max DD %.1f%%)", name, s["strategy"]["final_multiple"],
                 s["strategy"]["cagr"] * 100, s["strategy"]["sharpe"],
                 s["strategy"]["max_drawdown"] * 100, s["turnover_per_year"],
                 s["cost_per_year"] * 100, s["rank_ic"], s["benchmark"]["final_multiple"],
                 s["benchmark"]["cagr"] * 100, s["benchmark"]["sharpe"],
                 s["benchmark"]["max_drawdown"] * 100)
    if tuned_book is not None:
        s = tuned_book.summary
        log.info("Ranking, tuned settings, test: %.2fx (CAGR %.1f%%, Sharpe %.2f, max DD %.1f%%), "
                 "turnover %.1fx/yr; benchmark %.2fx", s["strategy"]["final_multiple"],
                 s["strategy"]["cagr"] * 100, s["strategy"]["sharpe"],
                 s["strategy"]["max_drawdown"] * 100, s["turnover_per_year"],
                 s["benchmark"]["final_multiple"])
    return results
