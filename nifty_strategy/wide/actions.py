"""Corporate actions and the adjusted prices.

NSE's bhavcopy is not adjusted: on a bonus or split ex-date the price simply
halves (its PREVCLOSE column is the unadjusted close too). Each ex-date gets a
factor F, and every price before it is multiplied by F, as CRSP does:

* bonus a:b (a new shares for b held): F = b / (a + b)
* split or consolidation from face value x to y: F = y / x
* dividend D: F = 1 - D / previous close
* rights a:b at price S: F = (1 + r S / P) / (1 + r), r = a / b, P = previous
  close; NSE's list gives the premium, not the face value, so the face value
  (0, 1, 2, 5 or 10 rupees) that best explains the opening gap is used
* demerger: the parent's opening price in NSE's special session already
  excludes the business that left, so F = open / previous close (or close /
  previous close when the price was found during the day instead)

The numbers come from NSE's book-closure lists (archive.py), parsed from the
purpose text. Bonus, split and consolidation factors are checked against the
price: the opening gap on the ex-date must be within 20% of F, otherwise the
day within -5..+10 trading days whose gap fits is used, and a large factor
that fits no day is dropped. Some lists are missing or cut off (the purpose
text stops at about 25 characters), so finally an opening gap beyond 30%
after a normal trading day, which the 20% price bands never allow, is treated
as an action that was not listed: F = the gap.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_DATE = re.compile(r"^\s*(\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})?\s*$")
_FIELDS = ["RECORD_DT", "BC_STRT_DT", "BC_END_DT", "EX_DT", "ND_STRT_DT", "ND_END_DT"]
_NUM = r"(\d+(?:\.\d+)?)"
BONUS = re.compile(r"BON(?:US|S)?\s*[-:]?\s*(\d+)\s*:\s*(\d+)(?!\s*(?:DEB|PREF|DVR|NCD|CRPS|RPS))")
BONUS_OTHER = re.compile(
    r"BON(?:US|S)?\s*(?:\d+\s*)?(?:DEB|PREF|DVR|NCD|CRPS|RPS)"
    r"|BON(?:US|S)?\s*\d+\s*(?:DVR|PREF)"
)
SPLIT = re.compile(
    r"(?:SPLIT|SPLT|SPL\b|SPL-|SUB-?\s*DIV\w*|\bFVS\b)[^0-9]{0,12}?"
    + _NUM
    + r"\s*(?:/-)?\s*TO[^0-9]{0,8}?"
    + _NUM
)
CONSOL = re.compile(r"CONSOL\w*[^0-9]*?" + _NUM + r"[^0-9]*?TO[^0-9]*?" + _NUM)
RIGHTS = re.compile(r"RIGHTS?\s*[-@]?\s*(\d+)\s*:\s*(\d+)(.*)")
DEMERGER = re.compile(r"DEMERG|ARRANGE?ME?NT|ARRANGMNT|SCH OF AGMT|SCHEME")
CAPITAL_REDUCTION = re.compile(r"CAP\w*\.?\s*RED")
DIVIDEND = re.compile(r"DIV(?!ISION)")
EQUITY_SERIES = ("EQ", "BE", "BZ")


# --------------------------------------------------------------------------
# The book-closure lists
# --------------------------------------------------------------------------


def parse_bc(text: str, published: pd.Timestamp) -> list[dict]:
    """Rows of one Bc file. Commas inside the company name or the purpose are
    handled by locating the six date fields."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#") or line.upper().startswith("SERIES"):
            continue
        f = line.split(",")
        start = next(
            (i for i in range(3, len(f) - 5) if all(_DATE.match(x) for x in f[i : i + 6])), None
        )
        if start is None:
            continue
        row = {
            "series": f[0].strip(),
            "symbol": f[1].strip(),
            "purpose": ",".join(f[start + 6 :]).strip(),
            "published": published,
        }
        for k, x in zip(_FIELDS, f[start : start + 6]):
            row[k] = x.strip()
        rows.append(row)
    return rows


def read_bc_lists(base: Path) -> pd.DataFrame:
    """Every cached weekly list: series, symbol, ex_date, purpose (upper case,
    single spaces), published."""
    rows = []
    for path in sorted((Path(base) / "bc").glob("*.csv")):
        text = path.read_text(encoding="latin-1")
        first = text.splitlines()[0] if text else ""
        published = (
            pd.Timestamp(first.split()[-1])
            if first.startswith("# report of")
            else pd.Timestamp(path.stem)
        )
        rows.extend(parse_bc(text, published))
    if not rows:
        return pd.DataFrame(columns=["series", "symbol", "ex_date", "purpose", "published"])
    bc = pd.DataFrame(rows)
    a = pd.to_datetime(bc["EX_DT"], format="%d/%m/%Y", errors="coerce")
    b = pd.to_datetime(bc["EX_DT"], format="%Y-%m-%d", errors="coerce")
    bc["ex_date"] = a.fillna(b)
    bc["purpose"] = bc["purpose"].str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
    return bc[["series", "symbol", "ex_date", "purpose", "published"]]


def dividend_amount(purpose: str) -> tuple[float, bool]:
    """Rupees per share stated in a purpose text (NaN if none) and whether
    the dividend was given as a percentage of face value (amount unknown)."""
    if not DIVIDEND.search(purpose):
        return np.nan, False
    text = purpose
    for rx in (BONUS, SPLIT, CONSOL):
        text = rx.sub(" ", text)
    text = re.sub(r"RIGHTS?.*", " ", text)
    m = DIVIDEND.search(text)
    seg = text[max(0, m.start() - 12) :] if m else text
    seg = re.sub(
        r"\(?\s*(?:FV|FACE\s*VALUE|OF)[\s:\-]*(?:RS|RE)?\.?\s*" + _NUM + r"\s*(?:/-)?\s*\)?",
        " ",
        seg,
    )
    values = []
    for n in re.finditer(_NUM, seg):
        if seg[n.end() : n.end() + 2].strip().startswith("%"):
            return np.nan, True
        values.append(float(n.group(1)))
    return (float(sum(values)), False) if values else (np.nan, False)


def events_from_lists(bc: pd.DataFrame) -> pd.DataFrame:
    """One row per action found in a listing: symbol, ex_date, published,
    kind (bonus, split, consol, rights, dividend, demerger) and its numbers,
    with the series and the symbol it was listed under (listed_as)."""
    rows = []
    eq = bc[bc["series"].isin(EQUITY_SERIES) & bc["ex_date"].notna()]
    for r in eq.itertuples(index=False):
        p = r.purpose or ""
        base = {
            "symbol": r.symbol,
            "ex_date": r.ex_date,
            "published": r.published,
            "purpose": p,
            "series": r.series,
            "listed_as": r.symbol,
        }
        if not BONUS_OTHER.search(p):
            for m in BONUS.finditer(p):
                a, b = int(m.group(1)), int(m.group(2))
                if a > 0 and b > 0:
                    rows.append({**base, "kind": "bonus", "factor": b / (a + b)})
        for m in SPLIT.finditer(p):
            old, new = float(m.group(1)), float(m.group(2))
            if 0 < new < old:
                rows.append({**base, "kind": "split", "factor": new / old})
        for m in CONSOL.finditer(p):
            old, new = float(m.group(1)), float(m.group(2))
            if 0 < old < new:
                rows.append({**base, "kind": "consol", "factor": new / old})
        m = RIGHTS.search(p)
        if m:
            a, b, rest = int(m.group(1)), int(m.group(2)), m.group(3)
            prem = re.search(_NUM, rest)
            price = (
                float(prem.group(1)) if prem else (0.0 if re.search(r"\bPAR\b", rest) else np.nan)
            )
            rows.append({**base, "kind": "rights", "ratio": a / b if b else np.nan, "price": price})
        if (DEMERGER.search(p) and not BONUS.search(p)) or CAPITAL_REDUCTION.search(p):
            rows.append({**base, "kind": "demerger"})
        if DIVIDEND.search(p) and "REDEMPTION" not in p and "STP" not in p:
            amount, _ = dividend_amount(p)
            rows.append({**base, "kind": "dividend", "amount": amount})
    ev = pd.DataFrame(rows)
    for c in ("factor", "amount", "ratio", "price"):
        if c not in ev.columns:
            ev[c] = np.nan
    return ev


def dividend_totals(ev: pd.DataFrame) -> pd.DataFrame:
    """One dividend row per stock, ex-date and list. A list repeats each
    action once per series, and around a rename under both the old and the
    new symbol. Within one such copy, different amounts are separate payouts
    on the same day (interim, final, special) and add up, while one amount
    worded twice counts once; where the copies disagree, the largest total
    is kept. Rows without an amount and other actions pass through."""
    paid = (ev["kind"] == "dividend") & ev["amount"].notna()
    if not paid.any():
        return ev
    one = ["symbol", "ex_date", "published"]
    copy = one + [c for c in ("series", "listed_as") if c in ev.columns]
    lines = ev[paid].drop_duplicates(copy + ["amount"])
    per_copy = (
        lines.groupby(copy, sort=True, dropna=False)
        .agg(amount=("amount", "sum"), purpose=("purpose", " + ".join))
        .reset_index()
    )
    totals = per_copy.sort_values(one + ["amount"], kind="mergesort").drop_duplicates(
        one, keep="last"
    )
    totals = totals[one + ["amount", "purpose"]].assign(kind="dividend")
    return pd.concat([ev[~paid], totals], ignore_index=True)


def collapse(ev: pd.DataFrame) -> pd.DataFrame:
    """Merge the copies of each action (EQ and BE rows, repeated weekly
    listings); a stock's dividends on one day become one total per list
    (dividend_totals). A dividend listed with the same amount under ex-dates
    less than 60 days apart was postponed: the latest list's date wins. Share
    events keep every listed date; the price gap picks the real one."""
    ev = dividend_totals(ev.copy())
    ev["value"] = ev["factor"].fillna(ev["amount"]).fillna(ev["ratio"]).round(6)
    g = ev.groupby(["symbol", "kind", "ex_date", "value"], dropna=False, sort=True)
    out = g.agg(
        published=("published", "max"),
        purpose=("purpose", "last"),
        factor=("factor", "first"),
        amount=("amount", "first"),
        ratio=("ratio", "first"),
        price=("price", "first"),
    ).reset_index()
    div = out[(out["kind"] == "dividend") & out["amount"].notna()]
    drop = []
    for _, h in div.sort_values("ex_date").groupby(["symbol", "amount"]):
        rows = list(h.itertuples())
        cluster = rows[:1]
        for r in rows[1:] + [None]:
            if r is not None and (r.ex_date - cluster[-1].ex_date).days < 60:
                cluster.append(r)
                continue
            if len(cluster) > 1:
                keep = max(cluster, key=lambda x: (x.published, x.ex_date))
                drop.extend(x.Index for x in cluster if x.Index != keep.Index)
            cluster = [r] if r is not None else []
    return out.drop(index=drop).reset_index(drop=True)


# --------------------------------------------------------------------------
# Factors
# --------------------------------------------------------------------------


def adjust(panel: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Adjusted prices for ``panel`` (from panel.build_panel, sorted by
    symbol and date). ``events`` come from events_from_lists with symbols
    already mapped to current names. Returns the panel with F (the factor
    on each row), F_shares (the part of F that changes the number of shares:
    bonus, split, consolidation and unlisted gaps; the rest is paid out to the
    holder: dividends, rights and demergers), adj_open, adj_high, adj_low,
    adj_close and a report of what was applied."""
    p = panel.reset_index(drop=True).copy()
    prev_close = p.groupby("symbol", sort=False)["close"].shift(1).to_numpy()
    prev_date = p.groupby("symbol", sort=False)["date"].shift(1)
    open_, close = p["open"].to_numpy(dtype=float), p["close"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = open_ / prev_close
        nse_base = p["prevclose"].to_numpy(dtype=float) / prev_close
    report: dict = {}

    # each listed action lands on the stock's first trading day on/after it
    ev = collapse(events)
    ev = ev[ev["symbol"].isin(set(p["symbol"].unique()))]
    starts = p.groupby("symbol", sort=False).indices
    dates = p["date"].to_numpy(dtype="datetime64[ns]")
    land = np.full(len(ev), -1)
    for i, (sym, ex) in enumerate(
        zip(ev["symbol"], ev["ex_date"].to_numpy(dtype="datetime64[ns]"))
    ):
        rows = starts[sym]
        k = np.searchsorted(dates[rows], ex, side="left")
        if k < len(rows) and (dates[rows[k]] - ex) <= np.timedelta64(30, "D"):
            land[i] = rows[k]
    ev = ev.assign(row=land)[land >= 0]

    F = np.ones(len(p))
    S = np.ones(len(p))  # the share events within F
    structural = np.zeros(len(p), dtype=bool)

    # bonus, split, consolidation: verified against the opening gap
    shares = ev[ev["kind"].isin(["bonus", "split", "consol"])]
    shares = shares.drop_duplicates(["symbol", "kind", "row", "factor"])
    combined = (
        shares.groupby("row")
        .agg(
            symbol=("symbol", "first"),
            factor=("factor", "prod"),
            kinds=("kind", lambda x: "+".join(sorted(x))),
        )
        .reset_index()
    )
    placed, moved, dropped = {}, [], []
    for r in combined.itertuples(index=False):
        f, g = r.factor, gap[r.row]
        if np.isfinite(g) and abs(np.log(g / f)) < 0.2:
            placed[(r.row, round(f, 8))] = f
            continue
        rows = starts[r.symbol]
        k = int(np.searchsorted(rows, r.row))
        cand = rows[max(0, k - 5) : k + 11]
        g_c = gap[cand]
        with np.errstate(divide="ignore", invalid="ignore"):
            fits = np.isfinite(g_c) & (np.abs(np.log(g_c / f)) < 0.1) & (np.abs(np.log(g_c)) > 0.15)
        if fits.any():
            best = int(cand[fits][np.argmin(np.abs(np.log(g_c[fits] / f)))])
            placed[(best, round(f, 8))] = f
            moved.append(
                (r.symbol, str(p["date"].iat[r.row].date()), str(p["date"].iat[best].date()))
            )
        elif abs(np.log(f)) < 0.15:  # too small to see in the price: trust the list
            placed[(r.row, round(f, 8))] = f
        else:
            dropped.append((r.symbol, str(p["date"].iat[r.row].date()), r.kinds, round(f, 4)))
    for (row, _), f in placed.items():
        F[row] *= f
        S[row] *= f
        structural[row] = True
    report["share_events"] = {"applied": len(placed), "moved": moved, "dropped": dropped}

    # dividends: one amount per landing day, the latest list wins; sorted on
    # every key that matters, so no other row can change which one that is
    div = ev[(ev["kind"] == "dividend") & ev["amount"].notna()].sort_values(
        ["symbol", "row", "published", "ex_date", "amount"], kind="mergesort"
    )
    div = div.drop_duplicates(["symbol", "row"], keep="last")
    rows = div["row"].to_numpy()
    step = 1.0 - div["amount"].to_numpy() / prev_close[rows]
    ok = np.isfinite(step) & (step > 0.5)
    np.multiply.at(F, rows[ok], step[ok])
    report["dividends"] = {
        "applied": int(ok.sum()),
        "skipped": int((~ok).sum()),
        "listed_without_amount": int(((ev["kind"] == "dividend") & ev["amount"].isna()).sum()),
    }

    # rights: the face value that best explains the gap
    applied = 0
    for r in ev[ev["kind"] == "rights"].drop_duplicates(["symbol", "row"]).itertuples(index=False):
        pc, g = prev_close[r.row], gap[r.row] / F[r.row]
        if not (
            np.isfinite(pc) and np.isfinite(r.ratio) and np.isfinite(r.price) and np.isfinite(g)
        ):
            continue
        best = None
        for fv in (0.0, 1.0, 2.0, 5.0, 10.0):
            s = (1 + r.ratio * (r.price + fv) / pc) / (1 + r.ratio)
            if 0.2 < s < 1 and (best is None or abs(np.log(g / s)) < best[0]):
                best = (abs(np.log(g / s)), s)
        if best is not None and best[0] < 0.2:
            F[r.row] *= best[1]
            applied += 1
    report["rights"] = {"applied": applied}

    # demergers and capital reductions
    demergers = []
    for r in (
        ev[ev["kind"] == "demerger"].drop_duplicates(["symbol", "row"]).itertuples(index=False)
    ):
        if structural[r.row]:
            continue
        f = nse_base[r.row]
        if not (np.isfinite(f) and f < 0.995):
            f = gap[r.row] / F[r.row]
            if not (np.isfinite(f) and f < 0.97):
                continue
            intraday = close[r.row] / open_[r.row]
            if intraday < 0.8:  # no special session: the price found its level during the day
                f *= intraday
        F[r.row] *= f
        structural[r.row] = True
        demergers.append((r.symbol, str(p["date"].iat[r.row].date()), round(float(f), 4)))
    report["demergers"] = demergers

    # opening gaps no trading session allows: actions missing from the lists
    with np.errstate(divide="ignore", invalid="ignore"):
        residual = gap / F
        days = (p["date"] - prev_date).dt.days.to_numpy()
        wild = (
            np.isfinite(residual)
            & (residual > 0)
            & (np.abs(np.log(np.where(residual > 0, residual, 1))) > np.log(1.3))
            & (days <= 5)
            & ~structural
        )
    F[wild] *= residual[wild]
    S[wild] *= residual[wild]
    w = p.loc[wild, ["symbol", "date", "value"]].assign(gap=residual[wild])
    report["unlisted_gaps"] = {
        "count": int(wild.sum()),
        "largest_by_value": [
            (s, str(d.date()), round(float(g), 4))
            for s, d, g in w.sort_values("value", ascending=False)[["symbol", "date", "gap"]]
            .head(25)
            .itertuples(index=False)
        ],
    }

    # backward adjustment: rows before an ex-date are multiplied by its factor
    p["F"] = F
    p["F_shares"] = S
    after = (
        p["F"][::-1].groupby(p["symbol"][::-1], sort=False).cumprod()[::-1] / p["F"]
    ).to_numpy()
    for c in ("open", "high", "low", "close"):
        p["adj_" + c] = p[c].to_numpy(dtype=float) * after
    return p, report
