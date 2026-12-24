"""Files behind the dashboard's stock pages, in OUT/wide/stocks, for every
stock the dashboard shows: today's two rankings, the two books and the two
paper accounts' holdings, trades and orders, as written in OUT/wide.

* ``prices.csv``: each stock's adjusted close (splits, bonuses and dividends
  taken out, so the last close is the real one) on the last 253 trading
  days, the year the 12-1 month return looks back over, one column per
  stock and blank on days it did not trade;
* ``ranks.csv``: each stock's rank at the last 12 month ends under each
  strategy (blank when it was not among that month's stocks) and whether
  that strategy's book held it from then on;
* ``names.csv``: the company's name and industry from NSE's lists
  (archive.NAME_LISTS), blank when neither list has the stock.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .strategy import Wide

DAYS = 253  # today and the 252 trading days before it that the 12-1 return looks back over
MONTHS = 12
SHOWN = (
    "ranking.csv",
    "book.csv",
    "paper/holdings.csv",
    "paper/trades.csv",
    "paper/orders.csv",
    "ml/ranking.csv",
    "ml/book.csv",
    "ml/paper/holdings.csv",
    "ml/paper/trades.csv",
    "ml/paper/orders.csv",
)


def shown(wide: Path) -> list[str]:
    """The stocks in the dashboard's files under ``wide`` (OUT/wide)."""
    found: set[str] = set()
    for name in SHOWN:
        path = Path(wide) / name
        if not path.exists():
            continue
        try:
            found.update(pd.read_csv(path, usecols=["symbol"], dtype=str)["symbol"].dropna())
        except (ValueError, pd.errors.EmptyDataError):  # no symbol column, or an empty file
            continue
    return sorted(found)


def prices(w: Wide, symbols, days: int = DAYS) -> pd.DataFrame:
    """Adjusted closes of ``symbols`` on the last ``days`` trading days,
    leaving out stocks with no close in that time."""
    cols = [s for s in symbols if s in w.close.columns]
    return w.close[cols].iloc[-days:].dropna(axis=1, how="all").rename_axis("date")


def rank_history(
    histories: dict[str, tuple[pd.DataFrame, pd.DataFrame]], symbols, months: int = MONTHS
) -> pd.DataFrame:
    """One row per stock and month end for the last ``months`` month ends:
    for each strategy in ``histories`` ({name: (ranks, book)}, both by
    decision date and symbol), the stock's rank, blank outside that month's
    stocks, and 1 when the book decided that day holds it. Rows where no
    strategy ranks or holds the stock are left out."""
    symbols = list(symbols)
    when = pd.DatetimeIndex(sorted(set().union(*(r.index for r, _ in histories.values()))))
    when = when[-months:]
    out = pd.DataFrame(index=pd.MultiIndex.from_product([symbols, when], names=["symbol", "date"]))
    seen = np.zeros(len(out), dtype=bool)
    for name, (ranks, book) in histories.items():
        r = ranks.reindex(index=when, columns=symbols).to_numpy(dtype=float).T.ravel()
        held = book.reindex(index=when, columns=symbols).fillna(0.0).to_numpy().T.ravel() > 0
        out[f"{name}_rank"] = pd.Series(np.round(r), index=out.index).astype("Int64")
        out[f"{name}_held"] = held.astype(int)
        seen |= np.isfinite(r) | held
    out = out[seen].reset_index()
    return out[["date", "symbol", *out.columns[2:]]]


def _read_list(path: Path) -> pd.DataFrame | None:
    try:
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except (OSError, ValueError, UnicodeDecodeError, pd.errors.ParserError):
        return None
    frame.columns = [c.strip().lower() for c in frame.columns]
    return frame.apply(lambda c: c.str.strip())


def names(lists: Path | None, symbols) -> pd.DataFrame:
    """Each stock's name and industry: from NSE Indices' NIFTY Total Market
    list when the stock is in it, else the name in NSE's list of equities."""
    table = pd.DataFrame({"name": "", "industry": ""}, index=pd.Index(list(symbols), name="symbol"))
    if lists is None:
        return table.reset_index()
    equities = _read_list(Path(lists) / "EQUITY_L.csv")
    if equities is not None and {"symbol", "name of company"} <= set(equities.columns):
        named = equities.drop_duplicates("symbol").set_index("symbol")["name of company"]
        table["name"] = named.reindex(table.index).fillna("")
    market = _read_list(Path(lists) / "ind_niftytotalmarket_list.csv")
    if market is not None and {"symbol", "company name", "industry"} <= set(market.columns):
        market = market.drop_duplicates("symbol").set_index("symbol").reindex(table.index)
        table["name"] = market["company name"].fillna(table["name"])
        table["industry"] = market["industry"].fillna("")
    return table.reset_index()


def write_stocks(
    out: Path,
    w: Wide,
    histories: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    lists: Path | None = None,
) -> dict:
    """Write OUT/wide/stocks (prices.csv, ranks.csv, names.csv) for the
    stocks in the files already written to OUT/wide. ``histories`` as for
    rank_history; ``lists`` is the folder with NSE's lists (archive.wide_dir)."""
    folder = Path(out) / "wide" / "stocks"
    folder.mkdir(parents=True, exist_ok=True)
    symbols = shown(Path(out) / "wide")
    closes = prices(w, symbols)
    closes.to_csv(folder / "prices.csv", float_format="%.6g", date_format="%Y-%m-%d")
    ranks = rank_history(histories, closes.columns)
    ranks.to_csv(folder / "ranks.csv", index=False, date_format="%Y-%m-%d")
    names(lists, closes.columns).to_csv(folder / "names.csv", index=False)
    return {
        "stocks": int(closes.shape[1]),
        "first_day": str(closes.index[0].date()) if len(closes) else None,
        "month_ends": sorted({str(d.date()) for d in ranks["date"]}),
    }
