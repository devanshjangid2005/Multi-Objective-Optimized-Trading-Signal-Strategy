"""The cached bhavcopies as one long table: a row per stock and trading day.

Only main-board equity series are kept: EQ, BE (trade for trade) and BZ (non
compliant), so a stock that moves into surveillance keeps its price history.
If a symbol has rows in two series on one day, EQ wins, then BE.

Symbols are mapped to the name each company carries today: renames listed in
NSE's symbolchange.csv apply to rows dated before their effective date, and a
few renames missing from that list are found from the ISIN: when a symbol
stops trading and another with the same issuer code (the ISIN up to its
security type) starts within 30 days, they are one company.
"""

from __future__ import annotations

import io
import logging
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SERIES = ("EQ", "BE", "BZ")
COLUMNS = [
    "date",
    "raw_symbol",
    "series",
    "open",
    "high",
    "low",
    "close",
    "prevclose",
    "qty",
    "value",
    "isin",
]
OLD = {
    "SYMBOL": "raw_symbol",
    "SERIES": "series",
    "OPEN": "open",
    "HIGH": "high",
    "LOW": "low",
    "CLOSE": "close",
    "PREVCLOSE": "prevclose",
    "TOTTRDQTY": "qty",
    "TOTTRDVAL": "value",
    "ISIN": "isin",
}
UDIFF = {
    "TckrSymb": "raw_symbol",
    "SctySrs": "series",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "PrvsClsgPric": "prevclose",
    "TtlTradgVol": "qty",
    "TtlTrfVal": "value",
    "ISIN": "isin",
}
NUMBERS = ["open", "high", "low", "close", "prevclose", "qty", "value"]


def parse_bhavcopy(content: bytes, day: pd.Timestamp) -> pd.DataFrame:
    """One bhavcopy zip (either format) -> rows in COLUMNS for the kept series.
    Raises ValueError if the rows carry another date."""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), dtype=str, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    day = pd.Timestamp(day).normalize()
    if "TckrSymb" in df.columns:
        df = df[df["FinInstrmTp"].str.strip() == "STK"]
        stamp = pd.to_datetime(df["TradDt"].str.strip(), format="%Y-%m-%d", errors="coerce")
        out = df.rename(columns=UDIFF)
    else:
        stamp = pd.to_datetime(df["TIMESTAMP"].str.strip(), format="%d-%b-%Y", errors="coerce")
        out = df.rename(columns=OLD)
        if "isin" not in out.columns:  # the old format has no ISIN before 2011
            out["isin"] = np.nan
    bad = stamp.notna() & (stamp != day)
    if bad.any():
        raise ValueError(f"bhavcopy for {day.date()} has rows dated {stamp[bad].iloc[0].date()}")
    out = out[list(COLUMNS[1:])].copy()
    for c in ("raw_symbol", "series", "isin"):
        out[c] = out[c].astype("string").str.strip()
    out = out[out["series"].isin(SERIES)]
    for c in NUMBERS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out.insert(0, "date", day)
    return out


def _read(path: Path) -> pd.DataFrame:
    return parse_bhavcopy(path.read_bytes(), pd.Timestamp(path.stem))


def read_bhavcopies(base: Path, start=None, end=None, workers: int = 4) -> pd.DataFrame:
    """Every cached bhavcopy between ``start`` and ``end`` as one frame, one
    row per (date, raw_symbol), EQ before BE before BZ."""
    paths = sorted((Path(base) / "bhav").glob("*.zip"))
    if start is not None:
        paths = [p for p in paths if pd.Timestamp(p.stem) >= pd.Timestamp(start)]
    if end is not None:
        paths = [p for p in paths if pd.Timestamp(p.stem) <= pd.Timestamp(end)]
    if not paths:
        raise FileNotFoundError(f"no bhavcopies under {base}/bhav")
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_read, paths, chunksize=50))
    else:
        parts = [_read(p) for p in paths]
    df = pd.concat(parts, ignore_index=True)
    df["_rank"] = df["series"].map({s: i for i, s in enumerate(SERIES)})
    df = df.sort_values(["date", "raw_symbol", "_rank"], kind="mergesort")
    df = df.drop_duplicates(["date", "raw_symbol"]).drop(columns="_rank")
    return df.reset_index(drop=True)


def read_symbol_changes(path: Path) -> pd.DataFrame:
    """symbolchange.csv -> old, new, effective (sorted by date)."""
    sc = pd.read_csv(path, dtype=str, encoding="latin-1", skipinitialspace=True)
    sc.columns = [str(c).strip().upper() for c in sc.columns]
    sc = sc.rename(
        columns={"OLD SYMBOL": "old", "NEW SYMBOL": "new", "EFFECTIVE DATE": "effective"}
    )
    sc["old"], sc["new"] = sc["old"].str.strip(), sc["new"].str.strip()
    sc["effective"] = pd.to_datetime(
        sc["effective"].str.strip(), format="%d-%b-%Y", errors="coerce"
    )
    return sc.dropna(subset=["old", "new", "effective"]).sort_values("effective", kind="mergesort")


def current_name(symbol: str, day: pd.Timestamp, changes: dict) -> str:
    """The name a stock listed as ``symbol`` on ``day`` carries today: follow
    each rename that took effect after the name was in use."""
    name, since = symbol, pd.Timestamp(day)
    for _ in range(20):
        later = [(eff, new) for eff, new in changes.get(name, ()) if eff > since]
        if not later:
            return name
        since, name = later[0]
    raise ValueError(f"rename loop at {symbol}")


def apply_renames(df: pd.DataFrame, sc: pd.DataFrame) -> pd.Series:
    """Names after NSE's listed renames for the (raw_symbol, date) rows."""
    changes: dict[str, list] = {}
    for r in sc.itertuples(index=False):
        changes.setdefault(r.old, []).append((r.effective, r.new))
    pairs = df.loc[df["raw_symbol"].isin(changes), ["raw_symbol", "date"]].drop_duplicates()
    mapped = {(s, d): current_name(s, d, changes) for s, d in pairs.itertuples(index=False)}
    return pd.Series(
        [mapped.get((s, d), s) for s, d in zip(df["raw_symbol"], df["date"])],
        index=df.index,
        dtype="string",
    )


def isin_links(df: pd.DataFrame, max_gap_days: int = 30) -> dict[str, str]:
    """old symbol -> new symbol for renames missing from symbolchange.csv."""
    s = df.dropna(subset=["isin"])
    s = s[s["isin"].str.startswith("INE")]
    issuer = s.groupby("symbol")["isin"].last().str[:9]
    span = df.groupby("symbol")["date"].agg(["min", "max"]).loc[issuer.index]
    span["issuer"] = issuer
    links = {}
    for _, h in span.groupby("issuer"):
        if len(h) < 2:
            continue
        h = h.sort_values("min")
        names, firsts, lasts = list(h.index), list(h["min"]), list(h["max"])
        for i in range(len(h) - 1):
            if 0 < (firsts[i + 1] - lasts[i]).days <= max_gap_days:
                links[names[i]] = names[i + 1]
    return links


def follow_links(names: pd.Series, links: dict[str, str]) -> pd.Series:
    def follow(name: str) -> str:
        for _ in range(20):
            if name not in links:
                return name
            name = links[name]
        return name

    return names.map(lambda s: follow(s) if s in links else s).astype("string")


def current_names(
    symbols: pd.Series, dates: pd.Series, sc: pd.DataFrame, links: dict[str, str]
) -> pd.Series:
    """Today's names for symbols listed on the given dates (used for the
    corporate-action lists, which carry the symbol of their day)."""
    frame = pd.DataFrame({"raw_symbol": symbols.astype("string"), "date": dates})
    return follow_links(apply_renames(frame, sc), links)


def build_panel(base: Path, start=None, end=None, workers: int = 4) -> pd.DataFrame:
    """The long table with a ``symbol`` column holding each company's current
    name, sorted by symbol and date. ``attrs["isin_links"]`` holds the renames
    found from the ISIN."""
    df = read_bhavcopies(base, start, end, workers)
    sc = read_symbol_changes(Path(base) / "symbolchange.csv")
    df["symbol"] = apply_renames(df, sc)
    links = isin_links(df)
    for old, new in sorted(links.items()):
        log.info("Same company by ISIN: %s -> %s", old, new)
    df["symbol"] = follow_links(df["symbol"], links)
    df["_current"] = df["symbol"] == df["raw_symbol"]
    df = df.sort_values(
        ["date", "symbol", "_current", "value"],
        ascending=[True, True, False, False],
        kind="mergesort",
    ).drop_duplicates(["date", "symbol"])
    df = df.drop(columns="_current").sort_values(["symbol", "date"], kind="mergesort")
    df = df.reset_index(drop=True)
    df.attrs["isin_links"] = links
    return df
