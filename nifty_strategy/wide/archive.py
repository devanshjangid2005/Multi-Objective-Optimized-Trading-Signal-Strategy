"""NSE's public end-of-day files for every listed stock, cached on disk.

Three sources, all on the NSE archive host (nse.ARCHIVE):

* the equity bhavcopy, one zip per trading day: the old format
  (``cmDDMONYYYYbhav.csv.zip``) up to 5 July 2024 and the UDiFF format
  (``BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip``) after it;
* NSE's list of book closures and record dates (the ``Bc`` file inside the
  daily ``PRddmmyy.zip`` report), one per week: it gives the bonus, split,
  consolidation, rights and dividend behind each ex-date;
* ``symbolchange.csv``, NSE's list of renamed symbols.

Beside them, for the names on the dashboard's stock pages, two lists that
are refreshed on each run when they can be: ``EQUITY_L.csv``, NSE's list of
listed equities, and NSE Indices' NIFTY Total Market list (``NAME_LISTS``).

Storage under ``<root>/data/nse_wide`` (git-ignored like the other data):
``bhav/YYYY-MM-DD.zip`` as downloaded, ``bc/YYYY-MM-DD.csv`` (the Bc text of
the report picked for the week starting that Monday), ``symbolchange.csv``
and the two lists.
A day or week NSE does not have gets a ``.missing`` file with the reason, so
reruns skip it; days in the last ``RECENT_DAYS`` are never marked missing,
because NSE publishes in the evening and a later run should find them.
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from ..nse import ARCHIVE, MAX_WORKERS, _write_atomic, fetch

log = logging.getLogger(__name__)

UDIFF_FROM = pd.Timestamp("2024-07-08")  # first day of the UDiFF bhavcopy
OLD_UNTIL = pd.Timestamp("2024-07-05")  # last day of the old format
RECENT_DAYS = 4  # never record these as missing
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def wide_dir(root: Path, data_dir: str = "data") -> Path:
    return Path(root) / data_dir / "nse_wide"


def bhav_url(day: pd.Timestamp) -> str:
    day = pd.Timestamp(day)
    if day >= UDIFF_FROM:
        return f"{ARCHIVE}/content/cm/BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    mon = _MONTHS[day.month - 1]
    name = f"cm{day:%d}{mon}{day.year}bhav.csv.zip"
    return f"{ARCHIVE}/content/historical/EQUITIES/{day.year}/{mon}/{name}"


def report_url(day: pd.Timestamp) -> str:
    return f"{ARCHIVE}/archives/equities/bhavcopy/pr/PR{pd.Timestamp(day):%d%m%y}.zip"


SYMBOL_CHANGES_URL = f"{ARCHIVE}/content/equities/symbolchange.csv"
NAME_LISTS = {
    "EQUITY_L.csv": f"{ARCHIVE}/content/equities/EQUITY_L.csv",
    "ind_niftytotalmarket_list.csv": (
        "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv"
    ),
}


def weekdays(start, end) -> pd.DatetimeIndex:
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    return days[days.day_of_week < 5]


def _recent(day: pd.Timestamp, today: pd.Timestamp) -> bool:
    return (today - pd.Timestamp(day)).days < RECENT_DAYS


def fetch_bhavcopy(day: pd.Timestamp, base: Path, today: pd.Timestamp) -> str:
    """Download one day's bhavcopy zip. Returns ok, missing or error."""
    day = pd.Timestamp(day)
    status, body = fetch(bhav_url(day))
    if status == 404:
        if not _recent(day, today):
            _write_atomic(
                base / "bhav" / f"{day.date()}.missing", f"404 {bhav_url(day)}\n".encode()
            )
        return "missing"
    if body is None:
        log.warning("bhavcopy %s: HTTP %s after retries", day.date(), status or "error")
        return "error"
    try:
        zipfile.ZipFile(io.BytesIO(body)).testzip()
    except zipfile.BadZipFile:
        log.warning("bhavcopy %s: not a zip file", day.date())
        return "error"
    _write_atomic(base / "bhav" / f"{day.date()}.zip", body)
    return "ok"


def fetch_week_report(monday: pd.Timestamp, base: Path, today: pd.Timestamp) -> str:
    """Save the Bc text of one daily report in the week (Wednesday first,
    then Thursday, Tuesday, Friday and Monday)."""
    monday = pd.Timestamp(monday)
    for offset in (2, 3, 1, 4, 0):
        day = monday + pd.Timedelta(days=offset)
        if day > today:
            continue
        status, body = fetch(report_url(day))
        if status == 404:
            continue
        if body is None:
            log.warning("report %s: HTTP %s after retries", day.date(), status or "error")
            return "error"
        try:
            z = zipfile.ZipFile(io.BytesIO(body))
            names = [n for n in z.namelist() if Path(n).name.lower().startswith("bc")]
            text = "".join(z.read(n).decode("latin-1") for n in names)
        except zipfile.BadZipFile:
            log.warning("report %s: not a zip file", day.date())
            return "error"
        if not names:
            continue
        _write_atomic(
            base / "bc" / f"{monday.date()}.csv",
            f"# report of {day.date()}\n{text}".encode("latin-1"),
        )
        return "ok"
    if not _recent(monday + pd.Timedelta(days=4), today):
        _write_atomic(base / "bc" / f"{monday.date()}.missing", b"no report with a Bc file\n")
    return "missing"


def _pending(folder: Path, keys) -> list[pd.Timestamp]:
    return [
        k
        for k in keys
        if not (folder / f"{k.date()}.zip").exists()
        and not (folder / f"{k.date()}.csv").exists()
        and not (folder / f"{k.date()}.missing").exists()
    ]


def update_archive(
    base: Path,
    start,
    end,
    workers: int = MAX_WORKERS,
    max_minutes: float | None = None,
    give_up_after: int = 40,
) -> dict:
    """Fetch every bhavcopy and weekly Bc list from ``start`` to ``end`` that
    is not cached yet, and refresh symbolchange.csv and the name lists.
    Resumable.

    Stops early, keeping what it fetched, and raises RuntimeError when the
    first ``give_up_after`` downloads all fail (NSE refusing this machine) or
    when it has run for ``max_minutes``; a later run continues from there."""
    base = Path(base)
    today = pd.Timestamp(end).normalize()
    days = _pending(base / "bhav", weekdays(start, end))
    mondays = pd.date_range(
        pd.Timestamp(start) - pd.Timedelta(days=pd.Timestamp(start).weekday()), today, freq="7D"
    )
    weeks = _pending(base / "bc", mondays)
    log.info("NSE archive: %d bhavcopies and %d weekly lists to fetch", len(days), len(weeks))
    counts = {"ok": 0, "missing": 0, "error": 0}
    errors = []
    stopped = None
    started = time.monotonic()
    jobs = [("bhav", d) for d in days] + [("bc", m) for m in weeks]
    with ThreadPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS))) as pool:
        futures = {
            pool.submit(fetch_bhavcopy if kind == "bhav" else fetch_week_report, d, base, today): (
                kind,
                d,
            )
            for kind, d in jobs
        }
        for i, fut in enumerate(as_completed(futures), 1):
            kind, d = futures[fut]
            try:
                outcome = fut.result()
            except Exception as exc:  # one bad file must not stop the rest
                log.error("%s %s: %r", kind, d.date(), exc)
                outcome = "error"
            counts[outcome] += 1
            if outcome == "error":
                errors.append(f"{kind} {d.date()}")
            if i % 500 == 0 or i == len(jobs):
                log.info(
                    "NSE archive: %d/%d (%s), %.0f s",
                    i,
                    len(jobs),
                    counts,
                    time.monotonic() - started,
                )
            if counts["error"] >= give_up_after and counts["ok"] + counts["missing"] == 0:
                stopped = f"NSE's archive refused the first {counts['error']} downloads"
            elif max_minutes is not None and time.monotonic() - started > 60 * max_minutes:
                stopped = f"the download ran for more than {max_minutes:g} minutes"
            if stopped:
                left = sum(f.cancel() for f in futures)
                break
    if stopped:
        raise RuntimeError(
            f"{stopped}; {left} files were not tried. The files fetched so far are kept, "
            "so the next run continues from there."
        )
    status, body = fetch(SYMBOL_CHANGES_URL)
    if body is not None:
        _write_atomic(base / "symbolchange.csv", body)
    elif not (base / "symbolchange.csv").exists():
        raise RuntimeError(f"could not download {SYMBOL_CHANGES_URL} (HTTP {status})")
    for name, url in NAME_LISTS.items():  # names only: the copy from an earlier run will do
        status, body = fetch(url)
        if body is not None:
            _write_atomic(base / name, body)
        else:
            log.warning("could not download %s (HTTP %s)", url, status)
    return {"fetched": counts, "errors": sorted(errors)}
