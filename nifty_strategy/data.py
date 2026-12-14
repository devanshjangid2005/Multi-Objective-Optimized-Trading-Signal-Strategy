"""Price download, cleaning and the cached snapshot.

The raw Yahoo download is saved once to ``data/`` (git-ignored: Yahoo data
should not be redistributed) and every run reads prices back from that file,
so two runs on the same snapshot see byte-identical inputs. The SHA-256 of the
snapshot goes into the report.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

log = logging.getLogger(__name__)

PRICE_COLS = ["open", "high", "low", "close"]
COLS = ["date", "ticker", *PRICE_COLS, "volume"]
LARGE_MOVE = 0.20  # open-to-open moves bigger than this are listed for review

# Corrections to Yahoo's history, checked against NSE's daily bhavcopy. Prices
# before ``date`` are multiplied by ``factor``:
# * spin-off: Yahoo leaves the parent's drop on the ex-date in the history, so
#   a holder would seem to lose the value of the shares handed out. The factor
#   is the special pre-open price on the ex-date over the last close before it.
# * split: an adjustment Yahoo applied to only part of the history; volumes
#   are divided by the factor as well.
# A fix is applied only while the data still shows the jump (the open on
# ``date`` is nearer ``factor`` times the previous close than the previous
# close itself), so a later correction on Yahoo's side is not applied twice.
PRICE_FIXES: tuple[tuple[str, str, float, str], ...] = (
    ("TATAMOTORS.NS", "2025-10-14", 400.00 / 660.75, "spin-off"),   # TML Commercial Vehicles
    ("HINDUNILVR.NS", "2025-12-05", 2422.00 / 2462.20, "spin-off"),  # Kwality Wall's (India)
    ("TRENT.NS", "2026-01-01", 2 / 3, "split"),  # June 2026 issue, adjusted back to January only
)

# Read prices back bit for bit: pandas 3 parses floats exactly by default,
# pandas 2 needs the round-trip parser.
EXACT_FLOATS = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------

def _frame_for(raw: pd.DataFrame, symbol: str) -> pd.DataFrame | None:
    """Pull one symbol out of a yfinance download as a long frame."""
    if isinstance(raw.columns, pd.MultiIndex):
        if symbol not in raw.columns.get_level_values(0):
            return None
        df = raw[symbol].copy()
    else:  # single-symbol download without a column MultiIndex
        df = raw.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if not set(PRICE_COLS + ["volume"]).issubset(df.columns):
        return None
    df = df[PRICE_COLS + ["volume"]]
    df = df.dropna(how="all")  # dates on which this symbol has no data at all
    if df.empty:
        return None
    df.index.name = "date"
    return df.reset_index()


def download_raw(cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Download daily OHLCV for ``cfg.tickers`` from Yahoo Finance.

    Prices are split- and dividend-adjusted (``auto_adjust=True``, set
    explicitly). Symbols that return nothing are retried once on their own and
    then reported as failed; they are never silently dropped.
    """
    import yfinance as yf

    symbols = {t: cfg.yahoo_symbol(t) for t in cfg.tickers}
    kwargs = dict(start=cfg.start, end=cfg.end, auto_adjust=True, actions=False,
                  group_by="ticker", progress=False, threads=True)
    raw = yf.download(list(symbols.values()), **kwargs)

    frames, failed = [], []
    for ticker, symbol in symbols.items():
        df = _frame_for(raw, symbol)
        if df is None:
            log.warning("%s (%s): no data in batch download, retrying alone", ticker, symbol)
            df = _frame_for(yf.download([symbol], **kwargs), symbol)
        if df is None:
            log.error("%s (%s): download failed, ticker excluded", ticker, symbol)
            failed.append(ticker)
            continue
        df["ticker"] = ticker
        frames.append(df[COLS])

    if not frames:
        raise RuntimeError("Yahoo Finance returned no data for any ticker")
    long = pd.concat(frames, ignore_index=True)
    meta = {
        "source": "Yahoo Finance via yfinance",
        "yfinance_version": getattr(yf, "__version__", "unknown"),
        "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "start": cfg.start,
        "end_exclusive": cfg.end,
        "auto_adjust": True,
        "requested": list(cfg.tickers),
        "aliases": {t: s for t, s in symbols.items() if t != s},
        "failed": failed,
    }
    return long, meta


# --------------------------------------------------------------------------
# Snapshot file
# --------------------------------------------------------------------------

def tickers_tag(tickers) -> str:
    """Short fingerprint of a ticker list, so each universe gets its own file."""
    return hashlib.sha256(",".join(tickers).encode()).hexdigest()[:8]


def snapshot_paths(cfg: Config, root: Path) -> tuple[Path, Path]:
    name = f"prices_{cfg.start}_{cfg.end}_{len(cfg.tickers)}t_{tickers_tag(cfg.tickers)}"
    base = Path(root) / cfg.data_dir / name
    return base.with_suffix(".csv.gz"), base.with_suffix(".meta.json")


def write_snapshot(raw: pd.DataFrame, meta: dict, csv_path: Path, meta_path: Path) -> str:
    raw = raw.sort_values(["ticker", "date"], kind="mergesort")
    text = raw[COLS].to_csv(index=False, date_format="%Y-%m-%d").encode()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "wb") as fh:  # mtime=0 keeps the .gz bytes reproducible
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(text)
    sha = hashlib.sha256(text).hexdigest()
    meta_path.write_text(json.dumps({**meta, "sha256": sha}, indent=2) + "\n")
    return sha


def read_snapshot(csv_path: Path, meta_path: Path) -> tuple[pd.DataFrame, dict]:
    with gzip.open(csv_path, "rb") as gz:
        text = gz.read()
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    sha = hashlib.sha256(text).hexdigest()
    if meta.get("sha256") and meta["sha256"] != sha:
        raise RuntimeError(f"{csv_path} does not match the hash in {meta_path}")
    meta["sha256"] = sha
    raw = pd.read_csv(io.BytesIO(text), parse_dates=["date"], **EXACT_FLOATS)
    return raw, meta


def load_prices(cfg: Config, root: Path = Path("."), refresh: bool = False,
                offline: bool = False) -> tuple[pd.DataFrame, dict]:
    """Return cleaned prices and a data-quality report.

    Downloads only when the snapshot is missing (or ``refresh``), and always
    reads the data back from the snapshot so every run uses identical bytes.
    """
    csv_path, meta_path = snapshot_paths(cfg, root)
    if refresh or not csv_path.exists():
        if offline:
            raise FileNotFoundError(f"{csv_path} not found and offline mode is on")
        log.info("Downloading %d tickers from Yahoo Finance", len(cfg.tickers))
        raw, meta = download_raw(cfg)
        write_snapshot(raw, meta, csv_path, meta_path)
    raw, meta = read_snapshot(csv_path, meta_path)
    if meta.get("requested") is not None and list(meta["requested"]) != list(cfg.tickers):
        raise ValueError(f"{csv_path.name} was downloaded for a different ticker list; "
                         "delete it or run with --refresh")
    log.info("Price snapshot %s (sha256 %s)", csv_path.name, meta["sha256"][:12])
    raw, fixes = fix_prices(raw)
    prices, quality = clean_prices(raw)
    quality["price_fixes"] = fixes
    quality.update({k: meta.get(k) for k in ("sha256", "downloaded_at_utc", "yfinance_version",
                                              "failed", "aliases", "requested")})
    quality["snapshot"] = str(csv_path)
    return prices, quality


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------

def fix_prices(raw: pd.DataFrame, fixes=PRICE_FIXES) -> tuple[pd.DataFrame, list[dict]]:
    """Apply ``PRICE_FIXES`` to a raw download; return the fixed frame and the
    fixes applied."""
    out, applied = raw, []
    dates = _naive_dates(raw["date"])
    for ticker, date, factor, kind in fixes:
        rows = (raw["ticker"] == ticker).to_numpy()
        on = rows & (dates == pd.Timestamp(date)).to_numpy()
        before = rows & (dates < pd.Timestamp(date)).to_numpy()
        if not on.any() or not before.any():
            continue
        last = np.flatnonzero(before)[np.argmax(dates.to_numpy()[before])]
        jump = float(raw["open"].to_numpy()[on][0] / raw["close"].to_numpy()[last])
        if not np.isfinite(jump) or abs(jump - factor) >= abs(1 - factor) / 2:
            log.info("%s: no %s jump on %s in the data (%.4f), left as it is", ticker, kind,
                     date, jump)
            continue
        if out is raw:
            out = raw.copy()
        out.loc[before, PRICE_COLS] = out.loc[before, PRICE_COLS] * factor
        if kind == "split":
            out.loc[before, "volume"] = out.loc[before, "volume"] / factor
        applied.append({"ticker": ticker, "date": date, "kind": kind, "factor": round(factor, 6),
                        "rows": int(before.sum())})
        log.info("%s: prices before %s multiplied by %.4f (%s)", ticker, date, factor, kind)
    return out, applied


def _naive_dates(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_localize(None)
    return s.dt.normalize()


def clean_prices(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop unusable rows per ticker and count everything that was dropped.

    Removed: rows with any missing OHLCV value, duplicate dates (last kept),
    non-positive prices and zero-volume days (Yahoo fills some NSE holidays
    with stale zero-volume bars). OHLC inconsistencies and very large moves
    are counted and listed but kept, so a human can look at them.
    """
    raw = raw.copy()
    raw["date"] = _naive_dates(raw["date"])
    raw["ticker"] = raw["ticker"].astype(str)

    per_ticker, frames = {}, []
    for ticker, g in raw.groupby("ticker", sort=True):
        g = g.sort_values("date", kind="mergesort")
        stats = {"raw_rows": int(len(g))}
        bad = g[PRICE_COLS + ["volume"]].isna().any(axis=1)
        stats["dropped_missing"] = int(bad.sum())
        g = g[~bad]
        dup = g.duplicated("date", keep="last")
        stats["dropped_duplicate_dates"] = int(dup.sum())
        g = g[~dup]
        nonpos = (g[PRICE_COLS] <= 0).any(axis=1)
        stats["dropped_nonpositive_price"] = int(nonpos.sum())
        g = g[~nonpos]
        zero_vol = g["volume"] <= 0
        stats["dropped_zero_volume"] = int(zero_vol.sum())
        g = g[~zero_vol]
        stats["rows"] = int(len(g))
        per_ticker[ticker] = stats
        if not g.empty:
            frames.append(g[COLS])

    if not frames:
        raise ValueError("no usable price rows after cleaning")
    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    prices[PRICE_COLS + ["volume"]] = prices[PRICE_COLS + ["volume"]].astype("float64")

    # Second pass on clean rows: calendar gaps, OHLC sanity and large moves.
    calendar = pd.DatetimeIndex(prices["date"].drop_duplicates().sort_values())
    large_moves = []
    for ticker, g in prices.groupby("ticker", sort=True):
        stats = per_ticker[ticker]
        first, last = g["date"].iloc[0], g["date"].iloc[-1]
        span = calendar[(calendar >= first) & (calendar <= last)]
        oc = g[["open", "close"]]
        inconsistent = ((g["high"] < oc.max(axis=1)) | (g["low"] > oc.min(axis=1))
                        | (g["high"] < g["low"]))
        stats.update(first=str(first.date()), last=str(last.date()),
                     missing_market_days=int(len(span) - len(g)),
                     ohlc_inconsistent_kept=int(inconsistent.sum()))
        oo = (g["open"].shift(-1) / g["open"] - 1).to_numpy()  # what a position earns
        for i in np.flatnonzero(np.abs(np.nan_to_num(oo)) > LARGE_MOVE):
            large_moves.append({"ticker": ticker, "from": str(g["date"].iloc[i].date()),
                                "to": str(g["date"].iloc[i + 1].date()),
                                "open_to_open": round(float(oo[i]), 4)})

    late = {t: s["first"] for t, s in per_ticker.items()
            if s["rows"] and pd.Timestamp(s["first"]) > calendar[0] + pd.Timedelta(days=30)}
    quality = {
        "tickers_with_data": sorted(t for t, s in per_ticker.items() if s["rows"]),
        "rows": int(len(prices)),
        "first_date": str(calendar[0].date()),
        "last_date": str(calendar[-1].date()),
        "late_listings": late,
        "large_moves": large_moves,
        "per_ticker": per_ticker,
    }
    return prices, quality


# --------------------------------------------------------------------------
# Index series (NIFTY 50, India VIX)
# --------------------------------------------------------------------------

MARKET_COLS = ["date", "symbol", *PRICE_COLS]


def market_paths(cfg: Config, root: Path) -> tuple[Path, Path]:
    base = Path(root) / cfg.data_dir / f"market_{cfg.start}_{cfg.end}"
    return base.with_suffix(".csv.gz"), base.with_suffix(".meta.json")


def load_market(cfg: Config, root: Path = Path("."), refresh: bool = False,
                offline: bool = False) -> pd.DataFrame:
    """Daily open, high, low and close of ``cfg.market_symbols`` (long format:
    date, symbol, open, high, low, close), from a cached snapshot like prices.

    Index series are not filtered on volume: Yahoo reports no volume for India
    VIX and none for the NIFTY 50 on some days. Rows without a close, or with a
    non-positive price, are dropped. ``df.attrs["sha256"]`` holds the snapshot
    hash.
    """
    csv_path, meta_path = market_paths(cfg, root)
    if refresh or not csv_path.exists():
        if offline:
            raise FileNotFoundError(f"{csv_path} not found and offline mode is on")
        import yfinance as yf

        log.info("Downloading %s from Yahoo Finance", ", ".join(cfg.market_symbols))
        raw = yf.download(list(cfg.market_symbols), start=cfg.start, end=cfg.end,
                          auto_adjust=True, actions=False, group_by="ticker",
                          progress=False, threads=True)
        frames, failed = [], []
        for symbol in cfg.market_symbols:
            df = _frame_for(raw, symbol)
            if df is None:
                failed.append(symbol)
                continue
            df["ticker"] = symbol
            frames.append(df[COLS])
        if not frames:
            raise RuntimeError("Yahoo Finance returned no index data")
        meta = {"source": "Yahoo Finance via yfinance",
                "yfinance_version": getattr(yf, "__version__", "unknown"),
                "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "start": cfg.start, "end_exclusive": cfg.end,
                "requested": list(cfg.market_symbols), "failed": failed}
        write_snapshot(pd.concat(frames, ignore_index=True), meta, csv_path, meta_path)
    raw, meta = read_snapshot(csv_path, meta_path)
    if meta.get("requested") is not None and list(meta["requested"]) != list(cfg.market_symbols):
        raise ValueError(f"{csv_path.name} was downloaded for other index symbols; "
                         "delete it or run with --refresh")
    raw["date"] = _naive_dates(raw["date"])
    raw = raw.rename(columns={"ticker": "symbol"})
    keep = raw["close"].notna() & (raw[PRICE_COLS].fillna(1.0) > 0).all(axis=1)
    out = (raw.loc[keep, MARKET_COLS]
           .drop_duplicates(["symbol", "date"], keep="last")
           .sort_values(["symbol", "date"], kind="mergesort")
           .reset_index(drop=True))
    out.attrs["sha256"] = meta["sha256"]
    log.info("Index snapshot %s (sha256 %s)", csv_path.name, meta["sha256"][:12])
    return out
