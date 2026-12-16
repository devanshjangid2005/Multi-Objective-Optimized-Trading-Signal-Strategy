"""Machine-learned ranking of the 200 most traded stocks: a paper trial.

At each month end every stock among the 200 is described by 14 technical
measures, each ranked from 0 to 1 within the 200 that day: its returns over
the past 1, 3, 6 and 12-1 months, how far it is below its 52-week high, its
volatility over 20 and 252 days, its 14-day RSI, its close over its 50- and
200-day averages, its traded value over the past month against the past year,
its illiquidity (Amihud), its largest daily return of the past month and the
skewness of its daily returns over three months.

A gradient-boosted tree model (XGBoost, average of five seeds) learns from
them each stock's rank by return over the following month, from one month
end's next open to the next one's. It is trained every January, at that
month's end, on every earlier month end whose outcome was known by then, from
June 2011; the first model is trained in January 2014. The model's settings
were fixed before it was first tested and never tuned.

The book holds the 30 stocks with the best predictions at equal weight,
keeping a holding while it ranks in the top 60, and trades at the next open,
as the momentum book does (strategy.buffered_top).

The paper account is replayed from its first day on every run, like the
momentum book's. A model's predictions could move slightly with the machine
or the XGBoost version that computes them, so the books and predictions of
the paper account's decisions are kept once published (decisions.csv) and
reused by every later run: a published decision never changes.

It came closest of the ideas tested on 17 December 2026 but did not pass the
bar set for it beforehand, so it runs as a paper trial: its record from the
live date on is the test. Its results moved with the models' random seeds, so
the trial averages 25 of them (the test averaged five).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..alerts import inr
from ..lab.engine import growth_at_opens
from .paper import CAPITAL, run_paper, write_paper
from .strategy import (
    COST,
    KEEP,
    PERIODS,
    SIZE,
    TOP,
    Wide,
    backtest,
    buffered_top,
    equal_weight,
    liquid_universe,
    period_stats,
)

log = logging.getLogger(__name__)

GO_LIVE = "2026-12-18"  # the paper trial was set up on 17 December 2026
FIRST_YEAR = 2014  # the first model, trained at the end of January 2014
SEEDS = 25
MODEL = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 50,
}
FEATURES: dict[str, str] = {
    "r1": "Return over 1 month",
    "r3": "Return over 3 months",
    "r6": "Return over 6 months",
    "r12_1": "Return from 12 to 1 month ago",
    "below_high": "Distance below the 52-week high",
    "vol20": "Volatility, 20 days",
    "vol252": "Volatility, 252 days",
    "rsi14": "RSI, 14 days",
    "c_sma50": "Close over its 50-day average",
    "c_sma200": "Close over its 200-day average",
    "value_ratio": "Traded value, past month over past year",
    "amihud": "Illiquidity (Amihud), 3 months",
    "max21": "Largest daily return, past month",
    "skew63": "Skewness of daily returns, 3 months",
}
ML_PERIODS: tuple[tuple[str, str, str], ...] = (
    *PERIODS[:2],
    ("full", "2014-02-01", "February 2014 to today"),
    ("live", GO_LIVE, "live, from 18 December 2026"),
)
NAMES = ("ml_ranking", "momentum", "equal_weight")
TITLES = {
    "ml_ranking": "Machine-learned ranking: {top} best predictions of {stocks}",
    "momentum": "Momentum: {top} best of {stocks} (12-1 months)",
    "equal_weight": "Equal weight of {stocks} (yardstick)",
}
# the bar written down before the test, and how the ranking did (to 16 Dec 2026)
TEST = {
    "tested_on": "2026-12-17",
    "passed": False,
    "bar": "beat equal weight after costs from its first year, from 2021 and from July 2024, "
    "with a higher Sharpe ratio; beat 99.72% of 2,000 random twins from 2021; hold up on the "
    "next 300 stocks",
    "missed": "in the test (an average of five seeds) it made 18.1% a year from 2021 against "
    "equal weight's 18.2%, and beat 87.9% of its random twins",
}


def _rsi(close: pd.DataFrame, n: int) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / down)


def daily_features(w: Wide, cols) -> dict[str, pd.DataFrame]:
    """Each measure of FEATURES for ``cols`` on every day, from prices up to
    that day's close (gaps of up to 10 days bridged with the last close)."""
    raw = w.close[cols]
    close = raw.ffill(limit=10)
    traded = raw.notna()
    ret = close.pct_change(fill_method=None).where(traded)
    log_ret = np.log(close).diff().where(traded)
    value = w.value[cols]
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    return {
        "r1": close / close.shift(21) - 1,
        "r3": close / close.shift(63) - 1,
        "r6": close / close.shift(126) - 1,
        "r12_1": close.shift(21) / close.shift(252) - 1,
        "below_high": 1 - close / close.rolling(252, min_periods=200).max(),
        "vol20": log_ret.rolling(20, min_periods=15).std(),
        "vol252": log_ret.rolling(252, min_periods=200).std(),
        "rsi14": _rsi(close, 14),
        "c_sma50": close / sma50,
        "c_sma200": close / sma200,
        "value_ratio": value.rolling(21, min_periods=21).median()
        / value.rolling(252, min_periods=200).median(),
        "amihud": (ret.abs() / value.where(value > 0)).rolling(63, min_periods=40).mean(),
        "max21": ret.rolling(21, min_periods=15).max(),
        "skew63": ret.rolling(63, min_periods=40).skew(),
    }


def cross_section(feats: dict[str, pd.DataFrame], day, members) -> np.ndarray:
    """The members' measures on ``day``, each ranked from 0 to 1 among them
    (a missing measure counts as the middle, 0.5)."""
    x = pd.DataFrame({k: feats[k].loc[day].reindex(members) for k in FEATURES})
    return x.rank(pct=True).fillna(0.5).to_numpy(dtype="float64")


def labels(w: Wide, universe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Each member's rank (0 to 1) by its return from the open after a
    decision date to the open after the next one, and the date each of those
    outcomes is known (the later open). The last decision has none yet."""
    cols = universe.columns
    idx = w.tickers.get_indexer(cols)
    opens = pd.DataFrame(w.market.opens[:, idx], index=w.dates, columns=cols)
    ref = opens.where(opens > 0).fillna(w.close[cols].ffill(limit=10).shift(1))
    k = w.dates.get_indexer(universe.index)
    out = pd.DataFrame(np.nan, index=universe.index, columns=cols)
    known = pd.Series(pd.NaT, index=universe.index, dtype="datetime64[ns]")
    for i in range(len(k) - 1):
        a, b = k[i] + 1, k[i + 1] + 1
        if b >= len(w.dates):
            break
        r = ref.iloc[b] / ref.iloc[a] - 1
        out.iloc[i] = r.where(universe.iloc[i]).rank(pct=True)
        known.iloc[i] = w.dates[b]
    return out, known


def _fit(x: np.ndarray, y: np.ndarray, seeds: int, model: dict) -> list:
    import xgboost as xgb

    return [xgb.XGBRegressor(**model, n_jobs=4, random_state=s).fit(x, y) for s in range(seeds)]


def _predict(models: list, x: np.ndarray) -> np.ndarray:
    return np.mean([m.predict(x) for m in models], axis=0)


def importance(models: list) -> dict[str, float]:
    """Share of the models' total gain from splits on each measure."""
    gain = pd.Series(0.0, index=list(FEATURES))
    for m in models:
        g = m.get_booster().get_score(importance_type="gain")
        for k, v in g.items():
            gain.iloc[int(k[1:])] += v
    gain = gain / gain.sum() if gain.sum() > 0 else gain
    return {k: round(float(v), 4) for k, v in gain.sort_values(ascending=False).items()}


def predictions(
    w: Wide,
    universe: pd.DataFrame,
    first_year: int = FIRST_YEAR,
    seeds: int = SEEDS,
    model: dict | None = None,
    preview_day=None,
) -> tuple[pd.DataFrame, dict]:
    """The model's prediction for each member on each decision date from the
    first January model on (NaN elsewhere), and a dict with the latest model's
    training day, rows and importance, and, for ``preview_day``, its
    predictions for that day's 200 (``preview``)."""
    model = model or MODEL
    cols = universe.columns[universe.any()]
    u = universe[cols]
    feats = daily_features(w, cols)
    y, known = labels(w, u)
    xs = {d: cross_section(feats, d, cols[u.loc[d].to_numpy()]) for d in u.index}
    pred = pd.DataFrame(np.nan, index=u.index, columns=cols)
    info: dict = {}
    models: list = []
    for year in range(first_year, u.index[-1].year + 1):
        january = [d for d in u.index if d.year == year and d.month == 1]
        if not january:
            continue
        day = january[0]
        rows = [d for d in u.index if pd.notna(known[d]) and known[d] < day]
        if not rows:
            continue
        x = np.vstack([xs[d] for d in rows])
        t = np.concatenate([y.loc[d, cols[u.loc[d].to_numpy()]].to_numpy() for d in rows])
        ok = np.isfinite(t)
        models = _fit(x[ok], t[ok], seeds, model)
        info = {"trained_on": str(day.date()), "rows": int(ok.sum())}
        for d in u.index[(u.index >= day) & (u.index.year == year)]:
            members = cols[u.loc[d].to_numpy()]
            pred.loc[d, members] = _predict(models, xs[d])
        log.info("ml model %s: %d rows", year, ok.sum())
    pred = pred.loc[pred.notna().any(axis=1)]
    if models:
        info["importance"] = importance(models)
        if preview_day is not None:
            day = pd.Timestamp(preview_day)
            today = liquid_universe(w, dates=[day], start=str(day.date())).iloc[0]
            members = today.index[today.to_numpy()]
            f = daily_features(w, members)
            x = cross_section(f, day, members)
            info["preview"] = pd.Series(_predict(models, x), index=members)
    return pred.reindex(columns=universe.columns), info


def ml_book(
    pred: pd.DataFrame,
    universe: pd.DataFrame,
    top: int = TOP,
    keep: int = KEEP,
    published: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The book on each prediction date, as strategy.buffered_top picks it,
    except that the books of ``published`` decisions (dates x symbols, the
    weights) are kept as they were, and the later ones follow from them."""
    u = universe.loc[pred.index]
    if published is None or not len(published.index.intersection(pred.index)):
        return buffered_top(pred, u, top, keep)
    held: list[str] = []
    out = []
    for d in u.index:
        if d in published.index:
            row = published.loc[d]
            row = row[row > 0]
            held = list(row.index)
            out.append(pd.Series(row.to_numpy(float), index=row.index, name=d))
            continue
        sc = pred.loc[d].where(u.loc[d]).dropna()
        rank = sc.rank(ascending=False, method="first")
        stay = [t for t in held if t in rank.index and rank[t] <= keep]
        stay.sort(key=lambda t: rank[t])
        new = [t for t in rank.sort_values(kind="mergesort").index if t not in stay][
            : top - len(stay)
        ]
        held = stay + new
        out.append(pd.Series(1.0 / len(held) if held else 0.0, index=held, name=d, dtype=float))
    t = pd.DataFrame(out).reindex(columns=u.columns).fillna(0.0)
    t.index.name = "date"
    return t


def ml_ranks(pred: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Each member's rank by prediction, as buffered_top ranks them."""
    return pred.where(universe.loc[pred.index]).rank(axis=1, ascending=False, method="first")


def stats(daily: pd.DataFrame, first: str) -> dict:
    s = period_stats(daily, first)
    x = daily.loc[daily.index >= pd.Timestamp(first), "net"]
    vol = s["volatility"]
    s["sharpe"] = float(x.mean() * 248 / vol) if len(x) > 1 and vol and np.isfinite(vol) else np.nan
    return s


def leaderboard(runs: dict[str, pd.DataFrame], stocks: str) -> pd.DataFrame:
    rows = []
    for name in NAMES:
        daily = runs[name]
        row = {"strategy": name, "title": TITLES[name].format(top=TOP, stocks=stocks)}
        for key, first, _ in ML_PERIODS:
            s = stats(daily, first)
            for k in ("cagr", "growth", "max_drawdown", "volatility", "sharpe", "days"):
                row[f"{key}_{k}"] = s[k]
        x = daily[daily.index >= pd.Timestamp(ML_PERIODS[2][1])]
        row["turnover_per_year"] = x["turnover"].sum() / (len(x) / 248) if len(x) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


def read_decisions(path: Path) -> dict | None:
    """Published decisions (decisions.csv: decided, symbol, score, weight)
    as {"scores", "book"}, each decision dates x symbols, or None when there
    are none yet."""
    path = Path(path)
    if not path.exists():
        return None
    long = pd.read_csv(path, parse_dates=["decided"], float_precision="round_trip")
    if long.empty:
        return None
    wide = {k: long.pivot(index="decided", columns="symbol", values=k) for k in ("score", "weight")}
    return {"scores": wide["score"], "book": wide["weight"].fillna(0.0)}


def paper_decisions(pred: pd.DataFrame, dates: pd.DatetimeIndex, start: str) -> pd.DatetimeIndex:
    """The decision dates the paper account trades on: the last one before
    it starts (its starting book) and every later one."""
    i0 = int(dates.searchsorted(pd.Timestamp(start)))
    before = pred.index[pred.index <= dates[max(i0 - 1, 0)]]
    first = before[-1] if len(before) else pred.index[0]
    return pred.index[pred.index >= first]


def freeze(pred: pd.DataFrame, published: dict | None) -> pd.DataFrame:
    """``pred`` with the rows of already published decisions replaced by the
    published predictions."""
    if published is None:
        return pred
    out = pred.copy()
    scores = published["scores"]
    for d in scores.index.intersection(out.index):
        row = scores.loc[d].dropna()
        out.loc[d] = np.nan
        out.loc[d, row.index.intersection(out.columns)] = row
    return out


def run(
    w: Wide,
    universe: pd.DataFrame,
    runs: dict[str, pd.DataFrame],
    capital: float = CAPITAL,
    cost: float = COST,
    stocks: str = f"the {SIZE} most traded stocks",
    start: str = GO_LIVE,
    published: dict | None = None,
    **model,
) -> dict:
    """Predictions, book, backtest and paper account (with equal weight on the
    same terms from the same day). ``runs`` holds the momentum and equal
    weight backtests; ``published`` the predictions already published for the
    paper account's decisions (read_decisions), which are kept; ``model`` goes
    to predictions (first_year, seeds, model)."""
    pred, info = predictions(w, universe, preview_day=w.dates[-1], **model)
    pred = freeze(pred, published)
    info["decisions"] = paper_decisions(pred, w.dates, start)
    book = ml_book(pred, universe, published=published["book"] if published else None)
    daily = backtest(w, book, universe, cost)
    paper = run_paper(
        w,
        book,
        start=start,
        capital=capital,
        cost=cost,
        ranks=ml_ranks(pred, universe),
        universe=stocks,
    )
    yardstick = run_paper(
        w,
        equal_weight(universe),
        start=start,
        capital=capital,
        cost=cost,
        whole=False,
        reserve=0.0,
    )
    return {
        "pred": pred,
        "info": info,
        "book": book,
        "runs": {
            "ml_ranking": daily,
            "momentum": runs["momentum"],
            "equal_weight": runs["equal_weight"],
        },
        "paper": paper,
        "yardstick": yardstick,
    }


def ranking_today(book: pd.Series, preview: pd.Series, day) -> pd.DataFrame:
    """Today's 200 by prediction, and what the book would trade if the month
    ended today."""
    rank = preview.rank(ascending=False, method="first")
    held = [t for t in book.index if book[t] > 0]
    stay = [t for t in held if t in rank.index and rank[t] <= KEEP]
    new = [t for t in rank.sort_values(kind="mergesort").index if t not in stay][: TOP - len(stay)]
    table = pd.DataFrame({"rank": rank.astype(int), "score": preview}).sort_values("rank")
    table["in_book"] = table.index.isin(held)
    table["if_month_ended_today"] = np.where(
        table.index.isin(new), "buy", np.where(table.index.isin(stay), "keep", "")
    )
    table.attrs.update(
        {
            "date": str(pd.Timestamp(day).date()),
            "sells_if_month_ended_today": [t for t in held if t not in stay],
        }
    )
    table.index.name = "symbol"
    return table


def write_ml(
    out: Path,
    w: Wide,
    res: dict,
    cost: float = COST,
    stocks: str = f"the {SIZE} most traded stocks",
) -> dict:
    """Write OUT/wide/ml: leaderboard.csv, equity.csv (from the first model's
    first trade), book.csv, ranking.csv, status.json, README.md and the paper
    account (paper/, equal weight beside it)."""
    out = Path(out) / "wide" / "ml"
    out.mkdir(parents=True, exist_ok=True)
    runs, pred, book_t, info = res["runs"], res["pred"], res["book"], res["info"]
    board = leaderboard(runs, stocks)
    board.to_csv(out / "leaderboard.csv", float_format="%.6f")
    first = runs["ml_ranking"].index[0]
    net = pd.DataFrame({k: runs[k]["net"] for k in NAMES})
    net = net[net.index >= first]
    growth_at_opens(net, w.dates).to_csv(out / "equity.csv", float_format="%.5g")

    decided = book_t.index[-1]
    last = book_t.iloc[-1]
    held = last[last > 0]
    rank = ml_ranks(pred, pred.notna()).loc[decided]
    book = (
        pd.DataFrame(
            {
                "weight": held,
                "rank": rank.reindex(held.index),
                "score": pred.loc[decided, held.index],
            }
        )
        .rename_axis("symbol")
        .sort_values("rank", kind="mergesort")
    )
    book.to_csv(out / "book.csv", float_format="%.6f")

    table = None
    if "preview" in info:
        table = ranking_today(last, info["preview"], w.dates[-1])
        table.to_csv(out / "ranking.csv", float_format="%.6f")
    status = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_last_day": str(w.dates[-1].date()),
        "book_decided_on": str(decided.date()),
        "go_live": GO_LIVE,
        "periods": {key: {"from": f, "title": title} for key, f, title in ML_PERIODS},
        "cost_per_side": cost,
        "universe": stocks,
        "rule": f"at each month end, rank {stocks} by a gradient-boosted tree model's prediction "
        f"of next month's return rank, from {len(FEATURES)} technical measures; hold the "
        f"best {TOP} at equal weight, keeping a holding while it ranks in the top {KEEP}; "
        "trade at the next open",
        "book_stocks": int(len(held)),
        "model": {
            "kind": "XGBoost regressor",
            "settings": MODEL,
            "seeds": SEEDS,
            "retrained": "every January, at that month's end",
            "trained_on": info.get("trained_on"),
            "rows": info.get("rows"),
            "features": FEATURES,
            "importance": info.get("importance", {}),
        },
        "test": TEST,
    }
    if table is not None:
        status["ranking"] = {
            "date": table.attrs["date"],
            "stocks": int(len(table)),
            "sells_if_month_ended_today": table.attrs["sells_if_month_ended_today"],
        }
    when = info["decisions"]
    keep = pred.loc[when].stack().dropna().rename("score").reset_index()
    keep.columns = ["decided", "symbol", "score"]
    weights = book_t.loc[when].stack()
    keep["weight"] = weights.reindex(
        pd.MultiIndex.from_frame(keep[["decided", "symbol"]])
    ).to_numpy()
    keep["weight"] = keep["weight"].fillna(0.0)
    keep.to_csv(out / "decisions.csv", index=False, date_format="%Y-%m-%d")  # full precision
    status["paper"] = write_paper(out / "paper", res["paper"], res["yardstick"])
    (out / "status.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
    (out / "README.md").write_text(readme(board, status))
    return status


def _pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def readme(board: pd.DataFrame, status: dict) -> str:
    lines = [
        f"# Machine-learned ranking of {status['universe']} (paper trial)",
        "",
        f"Data up to {status['data_last_day']}. Book decided at the close of "
        f"{status['book_decided_on']}. Rule: {status['rule']}. Costs: "
        f"{100 * status['cost_per_side']:.2f}% a side.",
        "",
        "| Strategy | " + " | ".join(t for _, _, t in ML_PERIODS) + " | Worst fall since 2014 |",
        "|---|" + "---:|" * (len(ML_PERIODS) + 1),
    ]
    for _, row in board.iterrows():
        cells = [
            _pct(row[f"{k}_cagr"])
            if row[f"{k}_days"] >= 248
            else f"{_pct(row[f'{k}_growth'] - 1)} total"
            if row[f"{k}_days"] > 0
            else "not started"
            for k, _, _ in ML_PERIODS
        ]
        lines.append(
            f"| {row['title']} | " + " | ".join(cells) + f" | {_pct(row['full_max_drawdown'])} |"
        )
    m = status["model"]
    lines += [
        "",
        "Yearly rates (CAGR) after costs; periods shorter than a year show the total return.",
        "",
        f"It did not pass the bar set before its test on {status['test']['tested_on']} "
        f"({status['test']['bar']}): {status['test']['missed']}. It runs as a paper trial.",
        "",
        f"Latest model: trained on {m['trained_on']} from {m['rows']:,} stock-months. What it "
        "draws on (share of the gain from its splits):",
        "",
    ]
    for k, v in m["importance"].items():
        lines.append(f"* {FEATURES[k]}: {100 * v:.0f}%")
    p = status.get("paper")
    if p:
        lines += ["", "## Paper account", ""]
        lines.append(
            f"{inr(p['capital'])} from {p['starts_on']}, in whole shares at real opening prices, "
            f"{100 * p['cost_per_side']:.2f}% a side, {100 * p['cash_reserve']:.0f}% kept in "
            "cash. Files in `paper/`; `account.csv` has equal weight on the same terms beside it."
        )
        if p["last_day"]:
            ew = p.get("equal_weight") or {}
            lines += [
                "",
                f"On {p['last_day']}: {inr(p['value'])} ({100 * p['return']:+.1f}%), worst fall "
                f"{100 * p['max_drawdown']:.1f}%."
                + (f" Equal weight: {100 * ew['return']:+.1f}%." if ew else ""),
            ]
        o = p.get("orders")
        if o:
            lines += [
                "",
                f"Orders made at the close of {o['decided_on']} for {o['fill']}: {o['sells']} "
                f"sells and {o['buys']} buys (`paper/orders.csv`).",
            ]
    return "\n".join(lines) + "\n"
