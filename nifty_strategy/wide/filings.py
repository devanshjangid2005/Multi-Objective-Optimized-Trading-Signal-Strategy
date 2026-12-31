"""NSE's company announcements, for the news step: the day's file of them in
NSE's PR zip (an*.txt), read for the stocks the dashboard shows, and the word
rules that pick out bad news (``kinds``).

The file gives each announcement's company, symbol, subject and a one-line
summary, not the document. Most are routine (trading windows, meetings,
investor calls); the rules keep the few that report a default on debt,
insolvency proceedings against the company, a statutory auditor or the
managing director, chief executive or chief financial officer leaving, a
raid or search, a fraud or forensic audit, an order or show-cause notice
from SEBI, the RBI or the NFRA, a US drug regulator's warning letter or
import alert, a rating downgrade, late results or a promoter's pledge being
invoked. They were fixed on 31 December 2026 and tested on the filings of
2012 to 2026: after a top executive left, the stock lagged five similar
stocks by about 2% over the next month; the other kinds did not differ
clearly. They are shown and sent as alerts; no strategy trades on them.
"""

from __future__ import annotations

import io
import re
import zipfile
from datetime import date, datetime, timedelta, timezone

PR = "https://nsearchives.nseindia.com/archives/equities/bhavcopy/pr/PR{:%d%m%y}.zip"
IST = timezone(timedelta(hours=5, minutes=30))
SOURCE = "NSE filing"
TEXT_CAP = 900  # characters of an announcement kept (subject, summary and what follows)


def pr_url(day: date) -> str:
    return PR.format(day)


# --------------------------------------------------------------------------
# Reading the file
# --------------------------------------------------------------------------

# A record starts at the left edge: "<company> <SYMBOL> : <subject and summary>".
_HEAD = re.compile(r"^(\S.{1,139}?)\s+([A-Z0-9][A-Z0-9&\-]{0,19})\s*:\s*(.*)$")
_COMPANY = re.compile(
    r"\b(limited|ltd\.?|company|corporation|bank|trust|fund|industries|inc\.?|plc|reit|invit)$",
    re.I,
)


def announcement_file(content: bytes) -> tuple[str, datetime | None]:
    """The announcement file's text in a PR zip, and when it was written (in
    UTC; NSE writes it at about 4:35 PM in India)."""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = [n for n in z.namelist() if re.match(r"an\d", n.rsplit("/", 1)[-1], re.I)]
        if not names:
            raise ValueError("no announcement file in the PR zip")
        info = z.getinfo(names[0])
        raw = z.read(info)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        written = datetime(*info.date_time, tzinfo=IST).astimezone(timezone.utc)
    except ValueError:
        written = None
    return text, written


def records(text: str, symbols: set[str]) -> list[dict]:
    """The announcements of ``symbols`` in the file: {symbol, company, text},
    where text is the subject and summary with the lines that continue them.
    A line starts a record when it begins with a company's name and symbol;
    the records of other companies are passed over."""
    out: list[dict] = []
    current: dict | None = None
    for line in text.splitlines()[1:]:
        line = line.rstrip()
        head = _HEAD.match(line)
        if head and (head[2] in symbols or _COMPANY.search(head[1].rstrip(" .,"))):
            current = None
            if head[2] in symbols:
                current = {"symbol": head[2], "company": head[1].strip(), "text": head[3].strip()}
                out.append(current)
        elif current is not None and line.strip() and len(current["text"]) < TEXT_CAP:
            current["text"] += " " + line.strip()
    for r in out:
        r["text"] = r["text"][:TEXT_CAP]
    return out


_INFORMED = re.compile(
    r"^.{0,160}?\bhas\s+(?:informed|intimated|submitted to|submitted)\s+the\s+exchange\s*"
    r"(?:regarding|about|that|of|with regard to|on)?\s*(?:a\s+|the\s+)?",
    re.I,
)


# subjects that say only that something was disclosed
_PLAIN = re.compile(
    r"^(general updates?|updates?|disclosure|announcement|intimation|press release)\b|"
    r"\bregulation \d+",
    re.I,
)


def title(record: dict) -> str:
    """A readable line for an announcement: its summary without the
    company's name and "has informed the Exchange regarding", else its
    subject; at most 220 characters."""
    rest, symbol, company = record["text"], record["symbol"], record["company"]
    subject, summary = rest, ""
    split = re.split(rf"\s{re.escape(symbol)}\s*:\s*", rest, maxsplit=1)
    if len(split) == 2:
        subject, summary = split
    else:
        at = rest.lower().find(company.lower())
        if at > 0:
            subject, summary = rest[:at], rest[at:]
    summary = _INFORMED.sub("", summary).strip(" .-:'\"")
    subject = re.sub(r"\s*-\s*XBRL\s*$", "", subject.strip(" .-:'\""), flags=re.I)
    if len(summary) < 15:
        line = subject
    elif subject and not _PLAIN.search(subject) and subject.lower()[:12] not in summary.lower():
        line = f"{subject}: {summary}"  # "Fraud/Default/Arrest: Disclosure in relation to Default"
    else:
        line = summary
    line = re.sub(r"\s+", " ", line)
    if len(line) > 220:
        line = line[:220].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
    return line[:1].upper() + line[1:]


# --------------------------------------------------------------------------
# Bad news in an announcement (fixed 31 December 2026; not to be tuned to returns)
# --------------------------------------------------------------------------

# About another company, or a standard text that names bad events without reporting one.
SKIP = re.compile(
    r"subsidiar|step[- ]?down|joint venture|associate company|whistle ?-?blower policy|"
    r"vigil mechanism|in case of leak|comments thereon, if any|\d\.\s*delay in payment|"
    r"auditor upon resignation of|release of encumbrance|debarred statement",
    re.I,
)
# kind: (what reports it, what makes it something else)
KINDS = {
    "default": (
        r"^\W*defaults? on payment|(default(s|ed)?|delay(s|ed)?|failure|failed|unable|"
        r"inability)\b.{0,50}\b(payment|repayment|servicing|redemption|pay)\b.{0,60}\b"
        r"(interest|principal|ncds?|debentures?|bonds?|loans?|debt|commercial paper)",
        r"erroneously",
    ),
    "insolvency": (
        r"(application|petition).{0,120}insolvency.{0,100}\bagainst\b|insolvency.{0,80}"
        r"\bagainst (the company|it)\b|admi(tted|ssion).{0,60}insolvency",
        r"resolution plan|resolution applicant|successful",
    ),
    "auditor leaves": (
        r"(resign\w*|vacat\w*).{0,70}\bauditors?\b|\bauditors?\b.{0,50}resign",
        r"secretarial auditor|internal auditor|cost auditor|mauritius",
    ),
    "top executive leaves": (
        r"(resign\w*|stepp?(ed|ing)? down|terminat\w*|remov(ed|al)).{0,110}(managing director|"
        r"\bM\.?D\b|chief executive|\bC\.?E\.?O\b|chief financial|\bC\.?F\.?O\b)|"
        r"(managing director|chief executive( officer)?|\bCEO\b|chief financial( officer)?|"
        r"\bCFO\b).{0,50}(resign\w*|stepp?(ed|ing) down)",
        r"independent|non[- ]?executive|nominee|retire|superannuat|re-?appoint|depositor|auditor",
    ),
    "raid": (
        r"\braid(s|ed|ing)?\b|search (and|&) seizure|(income[- ]tax|enforcement directorate|"
        r"\bCBI\b|central bureau|DGGI|SFIO|serious fraud|police|customs).{0,60}\b(search\w*|"
        r"survey|visited)\b|\b(search\w*|survey)\b.{0,50}(income[- ]tax|enforcement "
        r"directorate|\bCBI\b)",
        r"\bno raid|spurious|counterfeit",
    ),
    "fraud": (
        r"forensic audit|fraud/default/arrest|siphon\w* of|embezzl|fraudulent.{0,40}"
        r"transactions|serious fraud (investigation )?office|(officer|official|director|promoter|"
        r"president|chairman|employee|manager|\bMD\b|\bCEO\b).{0,60}(\barrest|\bfraud)|"
        r"(\barrest|\bfraud).{0,60}(officer|official|promoter|president|chairman|employee|"
        r"manager|\bMD\b|\bCEO\b)",
        r"press release|fraud (detection|prevention|risk|management|control)|anti-?fraud|"
        r"prevention of fraud|borrow|fraudulent (letter|mail|e-?mail|website)|cyber security",
    ),
    "regulator": (
        r"(sebi|securities and exchange board).{0,120}(interim order|ex-?parte|show[- ]cause|"
        r"debar\w*|restrain\w*)|(rbi|reserve bank).{0,120}(supervisory action|supervisory "
        r"restriction|prompt corrective|cease and desist|(stop|barred|restrict\w*).{0,40}"
        r"(onboarding|sourcing|issuing|sanction|lending))|\bnfra\b.{0,60}order",
        r"\bDRC\b|\bGST\b",
    ),
    "us drug regulator": (
        r"(warning letter|import alert|official action (indicated|initiated)|\bOAI\b)",
        r"exempt|\blift|clos(ed|ure|e-?out)|resol(ved|ution)|revok|remov|withdrawn|\bVAI\b|"
        r"voluntary action|establishment inspection report|\bEIR\b|no import alert|additional "
        r"details|prior to (the )?us ?-?fda import",
    ),
    "rating cut": (
        r"downgrad\w*|rating watch with negative|negative (rating )?watch",
        r"upgrad|sovereign|government of india|mines",
    ),
    "late results": (
        r"reasons? for (delayed|non)[^.]{0,30}submission of financial results|delay in (the )?"
        r"submission of.{0,40}results",
        None,
    ),
    "pledge invoked": (
        r"invo(cation|ked|king)\b.{0,80}pledged?\b.{0,80}promoter|promoter.{0,80}"
        r"invo(cation|ked)\b.{0,50}pledge",
        r"acqui",
    ),
}
# A kind is only checked where one of its words appears.
GATE = {
    "default": "default|delay|fail|unable|inability",
    "insolvency": "insolvency",
    "auditor leaves": "auditor",
    "top executive leaves": "resign|step|terminat|remov",
    "raid": "raid|search|survey|visited",
    "fraud": "forensic|arrest|siphon|embezz|fraud",
    "regulator": "interim order|parte|cause|debar|restrain|supervisory|prompt|cease|onboarding|"
    "sourcing|nfra",
    "us drug regulator": "warning letter|import alert|official action|oai",
    "rating cut": "downgrad|negative",
    "late results": "submission",
    "pledge invoked": "invo",
}
GATE = {k: v.split("|") for k, v in GATE.items()}
_FDA = re.compile(r"FDA|food and drug|inspection|facility", re.I)
_RX = {k: (re.compile(a, re.I), re.compile(b, re.I) if b else None) for k, (a, b) in KINDS.items()}
# the kind of serious headline each kind of filing tells, so one event alerts once
HEADLINE_KIND = {
    "default": "default",
    "insolvency": "default",
    "auditor leaves": "auditor",
    "top executive leaves": "exit",
    "raid": "probe",
    "fraud": "fraud",
    "regulator": "regulator",
    "us drug regulator": "regulator",
    "rating cut": "rating cut",
    "late results": "late results",
    "pledge invoked": "pledge",
}


def kinds(text: str) -> list[str]:
    """The kinds of bad news in one announcement's text; empty if none."""
    t = re.sub(r"\s+", " ", text)[:700]
    low = t.lower()
    out = [
        k
        for k, (a, b) in _RX.items()
        if any(g in low for g in GATE[k]) and a.search(t) and not (b and b.search(t))
    ]
    if "us drug regulator" in out and not _FDA.search(t):
        out.remove("us drug regulator")
    return out if out and not SKIP.search(t) else []


def quote_page(symbol: str) -> str:
    """NSE's page for the stock, where its announcements are listed."""
    return f"https://www.nseindia.com/get-quotes/equity?symbol={symbol}"
