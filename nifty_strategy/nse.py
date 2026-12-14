"""NSE delivery, F&O open interest and participant positions as extra features.

Three end-of-day files from the NSE archives, one per trading day:

* ``delivery`` (``MTO_ddmmyyyy.DAT``): traded and deliverable quantity per
  security; only the EQ series is kept.
* ``fo`` (``foDDMONYYYYbhav.csv.zip``): the F&O bhavcopy, reduced to per-stock
  totals: stock-futures open interest summed over expiries, and stock-option
  call and put open interest. The zips are parsed in memory and never stored.
* ``participants`` (``fao_participant_oi_ddmmyyyy.csv``): open contracts held
  by Client, DII, FII and Pro, by instrument.

Timing: NSE publishes all three in the evening of day t, after the close, so
a value dated t is known before the open of t+1. It can therefore be used for
the decision taken after the close of t (see labels.py) and is joined on date
t with no extra lag.

Storage, under ``<root>/data/nse`` (git-ignored, like the prices):

* ``days/<kind>/YYYY-MM-DD.csv``: one day's parsed rows. A day NSE does not
  have (HTTP 404, or a file that is dated another day) gets a
  ``YYYY-MM-DD.missing`` file with the reason instead, so a rerun skips it.
  Transient failures leave nothing behind and are retried on the next run.
* ``<kind>_<start>_<end>.csv.gz`` with ``.meta.json``: all days combined, with
  the SHA-256 of the CSV and the found and missing days, written the same way
  as the price snapshot (data.py) so every run reads identical bytes.

Symbols: only NIFTY 50 members from 2015 to mid-2024 are kept (NSE_SYMBOLS).
Renamed symbols are mapped onto one name per company (SYMBOL_ALIASES), and
tickers are written in Yahoo form, ``SYMBOL.NS``.

Features (NSE_FEATURES) follow the rules of features.py: causal, computed per
ticker on its own history, scale-free, and clipped to fixed bounds. Gaps are
bridged by carrying the last value forward for at most MAX_FFILL trading days
and are NaN after that (see ``nse_features``). ``add_nse_features`` joins them
onto the modelling table on (date, ticker).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import logging
import os
import random
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

log = logging.getLogger(__name__)

KINDS: tuple[str, ...] = ("delivery", "fo", "participants")

# Every NIFTY 50 member from 2015 to June 2024, by its NSE symbol.
NSE_SYMBOLS: tuple[str, ...] = (
    "ACC", "ADANIENT", "ADANIPORTS", "AMBUJACEM", "APOLLOHOSP", "ASIANPAINT", "AUROPHARMA",
    "AXISBANK", "BAJAJ-AUTO", "BAJAJFINSV", "BAJFINANCE", "BANKBARODA", "BHARTIARTL", "BHEL",
    "BOSCHLTD", "BPCL", "BRITANNIA", "CAIRN", "CIPLA", "COALINDIA", "DIVISLAB", "DLF",
    "DRREDDY", "EICHERMOT", "GAIL", "GRASIM", "HCLTECH", "HDFC", "HDFCBANK", "HDFCLIFE",
    "HEROMOTOCO", "HINDALCO", "HINDPETRO", "HINDUNILVR", "IBULHSGFIN", "ICICIBANK", "IDEA",
    "IDFC", "INDUSINDBK", "INFRATEL", "INFY", "IOC", "ITC", "JINDALSTEL", "JSWSTEEL",
    "KOTAKBANK", "LT", "LTIM", "LUPIN", "M&M", "MARUTI", "NESTLEIND", "NMDC", "NTPC", "ONGC",
    "PNB", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHREECEM", "SHRIRAMFIN", "SUNPHARMA",
    "TATACONSUM", "TATAMOTORS", "TATAMTRDVR", "TATAPOWER", "TATASTEEL", "TCS", "TECHM",
    "TITAN", "ULTRACEMCO", "UPL", "VEDL", "WIPRO", "ZEEL",
)
_SYMBOL_SET = frozenset(NSE_SYMBOLS)

# Older or newer NSE symbols of the same companies.
SYMBOL_ALIASES: dict[str, str] = {
    "SSLT": "VEDL",              # Sesa Sterlite, renamed Vedanta in 2015
    "TATAGLOBAL": "TATACONSUM",  # Tata Global Beverages, renamed in 2020
    "INDUSTOWER": "INFRATEL",    # Bharti Infratel, Indus Towers after the 2020 merger
    "SRTRANSFIN": "SHRIRAMFIN",  # Shriram Transport Finance, renamed in 2022
    "LTI": "LTIM",               # Larsen & Toubro Infotech, LTIMindtree from 2022
    "SAMMAANCAP": "IBULHSGFIN",  # Indiabulls Housing Finance, renamed Sammaan Capital
}

# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------

ARCHIVE = "https://nsearchives.nseindia.com"
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0.0.0 Safari/537.36")
MAX_WORKERS = 4              # NSE throttles aggressive clients; never more than this
# Read cached numbers back bit for bit: pandas 3 parses floats exactly by
# default, pandas 2 needs the round-trip parser.
EXACT_FLOATS = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}
RETRY_STATUS = frozenset({403, 408, 429, 500, 502, 503, 504})
SOURCES: dict[str, str] = {
    "delivery": ARCHIVE + "/archives/equities/mto/MTO_{dmy}.DAT",
    "fo": ARCHIVE + "/content/historical/DERIVATIVES/{year}/{mon}/fo{dd}{mon}{year}bhav.csv.zip",
    "participants": ARCHIVE + "/content/nsccl/fao_participant_oi_{dmy}.csv",
}
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def url_for(kind: str, day: pd.Timestamp) -> str:
    """Archive URL of one day's file."""
    day = pd.Timestamp(day)
    return SOURCES[kind].format(dmy=day.strftime("%d%m%Y"), dd=day.strftime("%d"),
                                mon=_MONTHS[day.month - 1], year=day.year)


def map_symbol(symbol: str) -> str | None:
    """NSE symbol -> the name used here, or None if it is not a tracked stock."""
    s = str(symbol).strip().upper()
    s = SYMBOL_ALIASES.get(s, s)
    return s if s in _SYMBOL_SET else None


def to_ticker(symbol: str) -> str:
    return f"{symbol}.NS"


def _prefer_current_symbol(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per ticker when an old and a new symbol of the same
    company appear on the same day (the current name wins)."""
    frame = frame.sort_values(["ticker", "is_alias"], kind="mergesort")
    dup = frame.duplicated("ticker", keep="first")
    if dup.any():
        log.warning("Both old and new symbols listed for %s; kept the current one",
                    sorted(frame.loc[dup, "ticker"]))
    return frame[~dup].drop(columns="is_alias").reset_index(drop=True)


# --------------------------------------------------------------------------
# Parsers (the files are untrusted: read as data, validated, never executed)
# --------------------------------------------------------------------------

DELIVERY_COLS = ["ticker", "traded_qty", "deliverable_qty"]
FO_COLS = ["ticker", "fut_oi", "fut_contracts", "call_oi", "put_oi",
           "call_contracts", "put_contracts"]
PARTICIPANT_COLS = [
    "client_type", "fut_idx_long", "fut_idx_short", "fut_stk_long", "fut_stk_short",
    "opt_idx_call_long", "opt_idx_put_long", "opt_idx_call_short", "opt_idx_put_short",
    "opt_stk_call_long", "opt_stk_put_long", "opt_stk_call_short", "opt_stk_put_short",
    "total_long", "total_short",
]
_PARTICIPANT_HEADERS = {
    "futureindexlong": "fut_idx_long", "futureindexshort": "fut_idx_short",
    "futurestocklong": "fut_stk_long", "futurestockshort": "fut_stk_short",
    "optionindexcalllong": "opt_idx_call_long", "optionindexputlong": "opt_idx_put_long",
    "optionindexcallshort": "opt_idx_call_short", "optionindexputshort": "opt_idx_put_short",
    "optionstockcalllong": "opt_stk_call_long", "optionstockputlong": "opt_stk_put_long",
    "optionstockcallshort": "opt_stk_call_short", "optionstockputshort": "opt_stk_put_short",
    "totallongcontracts": "total_long", "totalshortcontracts": "total_short",
}
CLIENT_TYPES = {"client": "Client", "dii": "DII", "fii": "FII", "pro": "Pro", "total": "TOTAL"}


def _text(content: str | bytes) -> str:
    return content.decode("latin-1") if isinstance(content, bytes) else content


def _key(cell: str) -> str:
    """Header cell -> lower-case letters and digits only (drops stray tabs)."""
    return re.sub(r"[^0-9a-z]", "", cell.lower())


def _number(cell: str) -> float:
    return float(cell.strip().strip('"').replace(",", ""))


def parse_delivery(content: str | bytes) -> pd.DataFrame:
    """Security-wise delivery file -> ticker, traded_qty, deliverable_qty.

    Data rows look like ``20,<sr>,<SYMBOL>,<SERIES>,<traded>,<deliverable>,<%>``.
    The percentage is not kept; the share is recomputed from the quantities.
    """
    rows, n_records = [], 0
    for line in _text(content).splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 7 or cells[0] != "20":
            continue
        n_records += 1
        if cells[3].upper() != "EQ":
            continue
        name = map_symbol(cells[2])
        if name is None:
            continue
        try:
            traded, deliverable = _number(cells[4]), _number(cells[5])
        except ValueError:
            continue
        rows.append((to_ticker(name), traded, deliverable, cells[2].upper() != name))
    if n_records == 0:
        raise ValueError("no delivery records (lines starting with '20,') found")
    frame = pd.DataFrame(rows, columns=[*DELIVERY_COLS, "is_alias"])
    return _prefer_current_symbol(frame)[DELIVERY_COLS]


def delivery_date(content: str | bytes) -> pd.Timestamp | None:
    """Trade date written inside a delivery file, if any."""
    m = re.search(r"Trade Date\s*<(\d{2}-[A-Za-z]{3}-\d{4})>", _text(content))
    return pd.Timestamp(datetime.strptime(m.group(1).title(), "%d-%b-%Y")) if m else None


def _fo_table(content: bytes) -> pd.DataFrame:
    """The bhavcopy CSV inside the zip, as strings, with clean column names."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"expected one CSV in the bhavcopy zip, found {members}")
        raw = zf.read(members[0])
    table = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    table.columns = [str(c).strip().upper() for c in table.columns]
    needed = {"INSTRUMENT", "SYMBOL", "OPTION_TYP", "CONTRACTS", "OPEN_INT"}
    if not needed.issubset(table.columns):
        raise ValueError(f"bhavcopy lacks columns {sorted(needed - set(table.columns))}")
    return table


def _fo_totals(table: pd.DataFrame) -> pd.DataFrame:
    inst = table["INSTRUMENT"].str.strip().str.upper()
    opt = table["OPTION_TYP"].str.strip().str.upper()
    raw_symbol = table["SYMBOL"].str.strip().str.upper()
    stock = inst.isin(["FUTSTK", "OPTSTK"])
    if not stock.any():
        raise ValueError("bhavcopy has no FUTSTK or OPTSTK rows")
    name = raw_symbol.map(map_symbol)
    keep = stock & name.notna()
    oi = pd.to_numeric(table["OPEN_INT"], errors="coerce")
    contracts = pd.to_numeric(table["CONTRACTS"], errors="coerce")
    fut = inst == "FUTSTK"
    call = (inst == "OPTSTK") & opt.isin(["CE", "CA"])
    put = (inst == "OPTSTK") & opt.isin(["PE", "PA"])
    parts = pd.DataFrame({
        "raw": raw_symbol, "fut_oi": oi.where(fut), "fut_contracts": contracts.where(fut),
        "call_oi": oi.where(call), "put_oi": oi.where(put),
        "call_contracts": contracts.where(call), "put_contracts": contracts.where(put),
    })[keep]
    # min_count=1: a stock with no futures (or no options) gets NaN, not 0.
    totals = parts.groupby("raw", sort=True).sum(min_count=1).reset_index()
    names = totals["raw"].map(map_symbol)
    totals.insert(0, "ticker", names.map(to_ticker))
    totals["is_alias"] = totals["raw"] != names
    return _prefer_current_symbol(totals.drop(columns="raw"))[FO_COLS]


def parse_fo_bhavcopy(content: bytes) -> pd.DataFrame:
    """Zipped F&O bhavcopy -> per-stock totals over all expiries and strikes.

    ``fut_oi`` is stock-futures open interest (in shares) summed over expiries;
    ``call_oi`` and ``put_oi`` are stock-option open interest by type.
    """
    return _fo_totals(_fo_table(content))


def _fo_date(table: pd.DataFrame) -> pd.Timestamp | None:
    if "TIMESTAMP" not in table.columns:
        return None
    stamps = table["TIMESTAMP"].str.strip().str.title().unique()
    if len(stamps) != 1:
        return None
    return pd.Timestamp(datetime.strptime(stamps[0], "%d-%b-%Y"))


def parse_participant_oi(content: str | bytes) -> pd.DataFrame:
    """Participant-wise open interest -> one row per client type.

    The file starts with a title line (its quoting varies by year), then the
    header; header cells can carry stray tabs, so they are matched on their
    letters only.
    """
    reader = csv.reader(_text(content).splitlines())  # some years end lines with a bare CR
    columns, rows = None, []
    for cells in reader:
        cells = [c.strip().strip('"').strip() for c in cells]
        if not cells or not cells[0]:
            continue
        if columns is None:
            if _key(cells[0]) == "clienttype":
                columns = [_PARTICIPANT_HEADERS.get(_key(c)) for c in cells[1:]]
                missing = set(PARTICIPANT_COLS[1:]) - set(columns)
                if missing:
                    raise ValueError(f"participant file lacks columns {sorted(missing)}")
            continue
        client = CLIENT_TYPES.get(_key(cells[0]))
        if client is None:
            continue
        values = {c: _number(v) for c, v in zip(columns, cells[1:], strict=False) if c}
        rows.append({"client_type": client, **values})
    if columns is None:
        raise ValueError("no 'Client Type' header row in participant file")
    frame = pd.DataFrame(rows, columns=PARTICIPANT_COLS)
    if frame["client_type"].duplicated().any() or "FII" not in set(frame["client_type"]):
        raise ValueError("participant file has duplicate or missing client rows")
    return frame


# --------------------------------------------------------------------------
# Download and the per-day cache
# --------------------------------------------------------------------------

def nse_dir(cfg: Config, root: Path) -> Path:
    return Path(root) / cfg.data_dir / "nse"


def _day_path(base: Path, kind: str, day: pd.Timestamp, suffix: str) -> Path:
    return base / "days" / kind / f"{pd.Timestamp(day).date().isoformat()}{suffix}"


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


_local = threading.local()


def _session():
    import requests

    if not hasattr(_local, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*",
                          "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"})
        _local.session = s
    return _local.session


def fetch(url: str, attempts: int = 6, timeout: float = 30.0) -> tuple[int, bytes | None]:
    """GET with exponential backoff on transient errors.

    Returns (status, body); body is None unless the status is 200. Network
    errors and statuses in RETRY_STATUS are retried; after the last attempt
    the status is 0 (network) or the last HTTP status.
    """
    import requests

    status = 0
    for attempt in range(attempts):
        try:
            r = _session().get(url, timeout=timeout)
            status = r.status_code
            if status == 200:
                return 200, r.content
            if status not in RETRY_STATUS:
                return status, None
        except requests.RequestException as exc:
            status = 0
            log.debug("%s: %s", url, exc)
        if attempt < attempts - 1:
            time.sleep(min(60.0, 2.0 ** attempt) * (1 + random.random() / 2))
    return status, None


def parse_day(kind: str, content: bytes) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Parse one downloaded file and return it with the date written inside."""
    if kind == "delivery":
        return parse_delivery(content), delivery_date(content)
    if kind == "fo":
        table = _fo_table(content)
        return _fo_totals(table), _fo_date(table)
    if kind == "participants":
        return parse_participant_oi(content), None
    raise ValueError(f"unknown kind {kind!r}")


def fetch_day(kind: str, day: pd.Timestamp, base: Path) -> str:
    """Download, parse and cache one file. Returns ok, missing or error."""
    day = pd.Timestamp(day)
    url = url_for(kind, day)
    status, body = fetch(url)
    if status == 404:
        _write_atomic(_day_path(base, kind, day, ".missing"), f"404 {url}\n".encode())
        return "missing"
    if body is None:
        log.warning("%s %s: HTTP %s after retries", kind, day.date(), status or "error")
        return "error"
    try:
        frame, stamped = parse_day(kind, body)
    except (ValueError, KeyError, csv.Error, zipfile.BadZipFile, UnicodeDecodeError) as exc:
        log.warning("%s %s: could not parse (%s)", kind, day.date(), exc)
        return "error"
    if stamped is not None and stamped.normalize() != day.normalize():
        note = f"file is dated {stamped.date()} {url}\n"
        _write_atomic(_day_path(base, kind, day, ".missing"), note.encode())
        log.warning("%s %s: %s", kind, day.date(), note.strip())
        return "missing"
    _write_atomic(_day_path(base, kind, day, ".csv"), frame.to_csv(index=False).encode())
    return "ok"


def download(days, base: Path, kinds: tuple[str, ...] = KINDS, workers: int = MAX_WORKERS,
             retry_missing: bool = False) -> dict:
    """Fetch every (kind, day) not yet cached under ``base/days``.

    Resumable: days with a cached CSV are skipped, and so are recorded 404s
    unless ``retry_missing``. At most ``MAX_WORKERS`` requests run at once.
    """
    todo = []
    for kind in kinds:
        for day in pd.DatetimeIndex(days):
            if _day_path(base, kind, day, ".csv").exists():
                continue
            if not retry_missing and _day_path(base, kind, day, ".missing").exists():
                continue
            todo.append((kind, day))
    log.info("NSE download: %d files to fetch (%s)", len(todo), ", ".join(kinds))
    counts = {"ok": 0, "missing": 0, "error": 0}
    errors = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS))) as pool:
        futures = {pool.submit(fetch_day, kind, day, base): (kind, day) for kind, day in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            kind, day = futures[fut]
            try:
                outcome = fut.result()
            except Exception as exc:  # one bad day must not stop the rest
                log.error("%s %s: %r", kind, day.date(), exc)
                outcome = "error"
            counts[outcome] += 1
            if outcome == "error":
                errors.append(f"{kind} {day.date()}")
            if i % 200 == 0 or i == len(todo):
                log.info("NSE download: %d/%d done (%s), %.0f s", i, len(todo), counts,
                         time.monotonic() - started)
    return {"fetched": counts, "errors": sorted(errors)}


# --------------------------------------------------------------------------
# Snapshots
# --------------------------------------------------------------------------

def snapshot_paths(cfg: Config, root: Path, kind: str) -> tuple[Path, Path]:
    base = nse_dir(cfg, root) / f"{kind}_{cfg.start}_{cfg.end}"
    return base.with_suffix(".csv.gz"), base.with_suffix(".meta.json")


def _span(dates: list[str]) -> dict:
    return {"first": dates[0] if dates else None, "last": dates[-1] if dates else None}


def build_snapshot(days, base: Path, kind: str, csv_path: Path, meta_path: Path) -> dict:
    """Combine the cached days of one kind into a gzip CSV plus meta JSON."""
    frames, found, missing, absent = [], [], [], []
    for day in pd.DatetimeIndex(days):
        iso = day.date().isoformat()
        path = _day_path(base, kind, day, ".csv")
        if path.exists():
            f = pd.read_csv(path, **EXACT_FLOATS)
            f.insert(0, "date", iso)
            frames.append(f)
            found.append(iso)
        elif _day_path(base, kind, day, ".missing").exists():
            missing.append(iso)
        else:
            absent.append(iso)
    if not frames:
        raise RuntimeError(f"no cached {kind} files under {base}")
    table = pd.concat(frames, ignore_index=True)
    key = "client_type" if kind == "participants" else "ticker"
    table = table.sort_values(["date", key], kind="mergesort")
    text = table.to_csv(index=False).encode()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "wb") as fh:  # mtime=0 keeps the .gz bytes reproducible
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(text)
    meta = {
        "source": "NSE archives (nsearchives.nseindia.com)",
        "url_pattern": SOURCES[kind],
        "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "calendar_days": len(found) + len(missing) + len(absent),
        "days_found": len(found),
        "days_missing": len(missing),
        "days_not_downloaded": len(absent),
        "found_span": _span(found),
        "missing": missing,
        "not_downloaded": absent,
        "symbols": list(NSE_SYMBOLS),
        "symbol_aliases": SYMBOL_ALIASES,
        "rows": int(len(table)),
        "sha256": hashlib.sha256(text).hexdigest(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    log.info("NSE %s snapshot: %d of %d days, %d missing, %d not downloaded (sha256 %s)",
             kind, len(found), meta["calendar_days"], len(missing), len(absent),
             meta["sha256"][:12])
    return meta


def read_nse_snapshot(csv_path: Path, meta_path: Path) -> tuple[pd.DataFrame, dict]:
    """Read one snapshot back and check it against the hash in its meta file."""
    with gzip.open(csv_path, "rb") as gz:
        text = gz.read()
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    sha = hashlib.sha256(text).hexdigest()
    if meta.get("sha256") and meta["sha256"] != sha:
        raise RuntimeError(f"{csv_path} does not match the hash in {meta_path}")
    meta["sha256"] = sha
    frame = pd.read_csv(io.BytesIO(text), parse_dates=["date"], **EXACT_FLOATS)
    return frame, meta


def trading_calendar(cfg: Config, root: Path) -> pd.DatetimeIndex:
    """Trading days of the cleaned price snapshot (offline)."""
    from .data import load_prices

    prices, _ = load_prices(cfg, root, offline=True)
    return pd.DatetimeIndex(prices["date"].drop_duplicates().sort_values())


def update_nse(cfg: Config, root: Path, prices_root: Path | None = None,
               kinds: tuple[str, ...] = KINDS, workers: int = MAX_WORKERS,
               retry_missing: bool = False, calendar=None) -> dict:
    """Download whatever is not cached yet for every trading day, then
    rebuild the snapshots. Returns coverage per kind.

    The days are ``calendar`` if given, else the trading days of the price
    snapshot under ``prices_root`` (default ``root``).
    """
    if calendar is not None:
        days = pd.DatetimeIndex(pd.to_datetime(calendar)).unique().sort_values()
    else:
        days = trading_calendar(cfg, prices_root or root)
    base = nse_dir(cfg, root)
    report = {"download": download(days, base, kinds, workers, retry_missing)}
    for kind in kinds:
        meta = build_snapshot(days, base, kind, *snapshot_paths(cfg, root, kind))
        report[kind] = {k: meta[k] for k in ("days_found", "days_missing", "days_not_downloaded",
                                             "found_span", "missing", "rows", "sha256")}
    return report


def load_nse(cfg: Config, root: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """The three snapshots as frames, plus their meta data, keyed by kind."""
    frames, metas = {}, {}
    for kind in KINDS:
        csv_path, meta_path = snapshot_paths(cfg, root, kind)
        if not csv_path.exists():
            raise FileNotFoundError(f"{csv_path} not found; run python -m nifty_strategy.nse")
        frames[kind], metas[kind] = read_nse_snapshot(csv_path, meta_path)
    return frames, metas


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

NSE_STOCK_FEATURES: list[str] = [
    "nse_delivery_share", "nse_delivery_ratio_20",
    "nse_fut_oi_chg_5", "nse_fut_oi_chg_20",
    "nse_pcr_oi", "nse_pcr_oi_chg_5",
]
NSE_MARKET_FEATURES: list[str] = [
    "nse_fii_fut_long_share", "nse_fii_fut_long_chg_5",
    "nse_client_fut_long_share", "nse_fii_opt_position",
]
NSE_FEATURES: list[str] = NSE_STOCK_FEATURES + NSE_MARKET_FEATURES

# A value is carried over at most this many trading days with no new data.
MAX_FFILL = 3
# Fixed bounds, the same for every stock and date (nothing estimated from the
# data). Stock-futures OI is counted in shares, so a split or bonus multiplies
# it overnight; the bounds cap such jumps and F&O entries/exits. OI changes are
# capped at a factor of 1.5 (5 days) and 2 (20 days) in either direction.
CLIP_BOUNDS: dict[str, tuple[float, float]] = {
    "nse_delivery_share": (0.0, 1.0),
    "nse_delivery_ratio_20": (0.0, 3.0),
    "nse_fut_oi_chg_5": (-1 / 3, 0.5),
    "nse_fut_oi_chg_20": (-0.5, 1.0),
    "nse_pcr_oi": (0.0, 3.0),
    "nse_pcr_oi_chg_5": (-1.0, 1.0),
    "nse_fii_fut_long_share": (0.0, 1.0),
    "nse_fii_fut_long_chg_5": (-0.3, 0.3),
    "nse_client_fut_long_share": (0.0, 1.0),
    "nse_fii_opt_position": (-1.0, 1.0),
}


def _on_calendar(series: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Put a date-indexed series on the trading calendar and carry each value
    forward over at most MAX_FFILL days that have none (never backwards)."""
    s = series[~series.index.duplicated(keep="last")].reindex(calendar)
    return s.ffill(limit=MAX_FFILL)


def _clip(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.replace([np.inf, -np.inf], np.nan)
    for name in frame.columns:
        lo, hi = CLIP_BOUNDS[name]
        frame[name] = frame[name].clip(lo, hi)
    return frame


def stock_features(delivery: pd.DataFrame, fo: pd.DataFrame,
                   calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-stock NSE features on the trading calendar, one ticker at a time.

    delivery share = deliverable / traded quantity, and its ratio to its own
    20-day average (15 of 20 days needed); 5- and 20-day % change in total
    stock-futures OI; put/call ratio of stock-option OI and its 5-day change.
    """
    calendar = pd.DatetimeIndex(calendar)
    tickers = sorted(set(delivery["ticker"]) | set(fo["ticker"]))
    d_by = {t: g.set_index("date") for t, g in delivery.groupby("ticker", sort=False)}
    f_by = {t: g.set_index("date") for t, g in fo.groupby("ticker", sort=False)}
    empty = pd.DataFrame(index=pd.DatetimeIndex([], name="date"),
                         columns=[*DELIVERY_COLS[1:], *FO_COLS[1:]], dtype="float64")
    out = []
    for ticker in tickers:
        d, f = d_by.get(ticker, empty), f_by.get(ticker, empty)
        share = (d["deliverable_qty"] / d["traded_qty"]).where(d["traded_qty"] > 0)
        share = _on_calendar(share, calendar)
        fut_oi = _on_calendar(f["fut_oi"].where(f["fut_oi"] > 0), calendar)
        pcr = _on_calendar((f["put_oi"] / f["call_oi"]).where(f["call_oi"] > 0), calendar)
        feats = pd.DataFrame({
            "nse_delivery_share": share,
            "nse_delivery_ratio_20": share / share.rolling(20, min_periods=15).mean(),
            "nse_fut_oi_chg_5": fut_oi / fut_oi.shift(5) - 1,
            "nse_fut_oi_chg_20": fut_oi / fut_oi.shift(20) - 1,
            "nse_pcr_oi": pcr,
            "nse_pcr_oi_chg_5": pcr - pcr.shift(5),
        }, index=calendar)
        feats = _clip(feats)
        feats.insert(0, "ticker", ticker)
        out.append(feats.rename_axis("date").reset_index())
    return pd.concat(out, ignore_index=True)


def market_features(participants: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Market-wide positioning from participant OI, one row per date.

    FII and Client index-futures long share = long / (long + short); its
    5-day change for FII; and FII index-option positioning
    ((call long - call short) - (put long - put short)) / FII index-option OI,
    which is +1 for an all-bullish and -1 for an all-bearish book.
    """
    calendar = pd.DatetimeIndex(calendar)
    p = participants.set_index("date")

    def side(client: str) -> pd.DataFrame:
        return p[p["client_type"] == client]

    fii, client = side("FII"), side("Client")

    def long_share(rows: pd.DataFrame) -> pd.Series:
        total = rows["fut_idx_long"] + rows["fut_idx_short"]
        return _on_calendar((rows["fut_idx_long"] / total).where(total > 0), calendar)

    opt_total = (fii["opt_idx_call_long"] + fii["opt_idx_call_short"]
                 + fii["opt_idx_put_long"] + fii["opt_idx_put_short"])
    opt_net = ((fii["opt_idx_call_long"] - fii["opt_idx_call_short"])
               - (fii["opt_idx_put_long"] - fii["opt_idx_put_short"]))
    fii_share = long_share(fii)
    feats = pd.DataFrame({
        "nse_fii_fut_long_share": fii_share,
        "nse_fii_fut_long_chg_5": fii_share - fii_share.shift(5),
        "nse_client_fut_long_share": long_share(client),
        "nse_fii_opt_position": _on_calendar((opt_net / opt_total).where(opt_total > 0), calendar),
    }, index=calendar)
    return _clip(feats).rename_axis("date").reset_index()


def nse_features(delivery: pd.DataFrame, fo: pd.DataFrame, participants: pd.DataFrame,
                 calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """All NSE features: date, ticker and NSE_FEATURES, sorted by ticker, date.

    Every input series is first put on ``calendar`` (the trading days of the
    price snapshot). A value missing on a day, because that day's file is
    missing or the stock is not in it, is replaced by the stock's last earlier
    value for at most MAX_FFILL trading days and is NaN after that. Values are
    never filled backwards or interpolated, and changes and rolling averages
    look only backwards, so the row for day t uses files dated t or earlier,
    all published before the open of t+1. Market-level features are the same
    for every stock on a date. Rows where every feature is NaN are dropped.
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar)).sort_values().unique()
    stock = stock_features(delivery, fo, calendar)
    market = market_features(participants, calendar)
    feats = stock.merge(market, on="date", how="left", validate="many_to_one")
    feats = feats[feats[NSE_FEATURES].notna().any(axis=1)]
    feats = feats.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    return feats[["date", "ticker", *NSE_FEATURES]]


def build_nse_features(cfg: Config, root: Path, calendar=None,
                       prices_root: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Load the snapshots under ``root`` and compute the features.

    ``calendar`` is the list of trading days, e.g. ``prices["date"]`` of the
    prices already loaded; without it the calendar is read from the price
    snapshot under ``prices_root`` (default ``root``). Returns the features
    and the snapshot meta data.
    """
    frames, metas = load_nse(cfg, root)
    if calendar is None:
        calendar = trading_calendar(cfg, prices_root or root)
    feats = nse_features(frames["delivery"], frames["fo"], frames["participants"], calendar)
    log.info("NSE features: %d rows, %d tickers, %s to %s", len(feats), feats["ticker"].nunique(),
             feats["date"].min().date(), feats["date"].max().date())
    return feats, metas


def add_nse_features(data: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Left-join NSE features onto a modelling table on (date, ticker).

    Row order and count of ``data`` are kept; rows without NSE data get NaN,
    so callers choose whether to drop them (the model needs complete rows).
    """
    cols = ["date", "ticker", *NSE_FEATURES]
    clash = [c for c in NSE_FEATURES if c in data.columns]
    if clash:
        raise ValueError(f"data already has columns {clash}")
    return data.merge(feats[cols], on=["date", "ticker"], how="left", validate="many_to_one")


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m nifty_strategy.nse",
        description="Download NSE delivery, F&O and participant files for every trading day "
                    "of the price snapshot and build the snapshots in data/nse.")
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="repository root holding data/ (default: current directory)")
    parser.add_argument("--prices-root", type=Path, default=None,
                        help="root of the price snapshot used as calendar (default: --root)")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--retry-missing", action="store_true",
                        help="ask NSE again for days recorded as missing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    report = update_nse(Config(), args.root, args.prices_root, tuple(args.kinds), args.workers,
                        args.retry_missing)
    for kind in args.kinds:
        r = report[kind]
        log.info("%s: %d days found (%s to %s), %d missing, %d not downloaded", kind,
                 r["days_found"], r["found_span"]["first"], r["found_span"]["last"],
                 r["days_missing"], r["days_not_downloaded"])
    if report["download"]["errors"]:
        log.warning("%d files failed and will be retried on the next run",
                    len(report["download"]["errors"]))


if __name__ == "__main__":
    main()
