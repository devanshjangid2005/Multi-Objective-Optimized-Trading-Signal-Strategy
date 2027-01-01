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

``notable`` picks, from the rest, the announcements worth reading beside the
headlines: an order, a deal, results, a fund-raise, a rating, a change at the
top, a press release. They are shown, not sent.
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

# A record: "<company> <SYMBOL> : <subject and summary>", then the lines that go on with it.
# (These are the rules the filings were tested with: a line starts a record when the name
# before the symbol reads as an issuer's, or the symbol is one of the stocks, or the line is
# indented four spaces or more.)
_HEAD = re.compile(r"^\s*(.{2,140}?)\s+([A-Z0-9&\-\*\$]{1,14})\s*:\s*(.*)$")
_ISSUER = re.compile(r"\b(Limited|Ltd|Fund|MF|Trust|Bank|Corporation|Company|Plan|ETF)\b", re.I)


def announcement_file(content: bytes) -> tuple[bytes, datetime | None]:
    """The announcement file in a PR zip, as written, and when it was
    written (in UTC; NSE writes it at about 4:35 PM in India)."""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = [n for n in z.namelist() if re.match(r"an\d", n.rsplit("/", 1)[-1], re.I)]
        if not names:
            raise ValueError("no announcement file in the PR zip")
        info = z.getinfo(names[0])
        raw = z.read(info)
    try:
        written = datetime(*info.date_time, tzinfo=IST).astimezone(timezone.utc)
    except ValueError:
        written = None
    return raw, written


def in_form(raw: bytes) -> bool:
    """Whether the file reads as NSE's announcement files do, most of its
    lines "COMPANY SYMBOL : subject : summary". One in another form would
    give no announcements, as a quiet day would."""
    lines = [line for line in raw.split(b"\n")[1:] if line.strip()]
    heads = sum(1 for line in lines if _HEAD.match(line.decode("latin-1").rstrip("\r")))
    return heads >= max(1, len(lines) // 2)


def _shown(line: bytes) -> str:
    try:
        return line.decode("utf-8")
    except UnicodeDecodeError:
        return line.decode("latin-1")


def records(raw: bytes | str, symbols: set[str]) -> list[dict]:
    """The announcements of ``symbols`` in the file: {symbol, company, text,
    shown}. ``text`` is the subject and summary with the lines that go on
    with them, read as the rules were tested (Latin-1); ``shown``, the same
    for reading (UTF-8). The records of other issuers are passed over."""
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    out: list[dict] = []
    current: dict | None = None
    for line in raw.split(b"\n")[1:]:
        tested, shown = line.decode("latin-1").rstrip("\r"), _shown(line).rstrip("\r")
        head = _HEAD.match(tested)
        indent = len(tested) - len(tested.lstrip())
        if (
            head
            and (head[2] in symbols or _ISSUER.search(head[1]) or indent >= 4)
            and not head[2].isdigit()
        ):
            current = None
            if head[2] in symbols:
                rest = _HEAD.match(shown)
                current = {
                    "symbol": head[2],
                    "company": head[1].strip(),
                    "text": head[3].strip(),
                    "shown": (rest[3] if rest else head[3]).strip(),
                }
                out.append(current)
        elif current is not None and tested.strip() and len(current["text"]) < TEXT_CAP:
            current["text"] += " " + tested.strip()
            current["shown"] += " " + shown.strip()
    return out


_INFORMED = re.compile(
    r"^.{0,160}?\bhas\s+(?:informed|intimated|submitted to|submitted)\s+the\s+exchange\s*"
    r"(?:regarding|about|that|of|with regard to|on)?\s*(?:a\s+|the\s+)?",
    re.I,
)


# words that say only under which rule something is disclosed
_BOILERPLATE = re.compile(
    r"^(general updates?|updates?)\b\s*[-:,]?\s*|"
    r"\b(disclosures?|intimations?)\s+(under|pursuant to|in terms of)\s+regulation\s+30\b"
    r"(\s+(of|read with)\b.{0,170}?regulations?,?\s*(20\d\d)?(\s*,?\s*as amended[\w ]{0,25})?"
    r"\s*(\(.{0,40}?\))?)?\s*[-:,.]?\s*|"
    r"^outcome of (the )?[\w ]{0,40}?meeting held on [\w ,.-]{4,30}$",
    re.I,
)
_PRESS = re.compile(
    r"^(?:press release dated [^,]{4,30}, 20\d\d,? titled|"
    r"(?:press|media) release (?:on the subject|titled|on|regarding)\b[\s:-]*)"
    r"\s*[\"']?(.+?)[\"']?$",
    re.I,
)
# subjects that say only that something was disclosed
_PLAIN = re.compile(
    r"^(general updates?|updates?|disclosure|announcement|intimation|press release)\b|"
    r"\bregulation \d+",
    re.I,
)


def _parts(record: dict) -> tuple[str, str]:
    """An announcement's subject and summary, without the boilerplate."""
    rest, symbol, company = record.get("shown", record["text"]), record["symbol"], record["company"]
    subject, summary = rest, ""
    split = re.split(rf"\s{re.escape(symbol)}\s*:\s*", rest, maxsplit=1)
    if len(split) == 2:
        subject, summary = split
    else:
        at = rest.lower().find(company.lower())
        if at > 0:
            subject, summary = rest[:at], rest[at:]
    summary = _BOILERPLATE.sub("", _INFORMED.sub("", summary)).strip(" .-:'\"")
    press = _PRESS.match(summary)
    if press:
        summary = press[1]
    subject = re.sub(r"\s*-\s*XBRL\s*$", "", subject.strip(" .-:'\""), flags=re.I)
    return subject, summary


def title(record: dict, with_subject: bool = True) -> str:
    """A readable line for an announcement: its summary without the
    company's name, "has informed the Exchange regarding" and the rule it is
    disclosed under (a press release's title), else its subject; at most 220
    characters. The subject goes first when the summary leaves it out, unless
    ``with_subject`` is False (the event's tag tells it)."""
    subject, summary = _parts(record)
    if not with_subject:
        subject = ""
    if len(summary) < 15:
        line = subject or summary
    elif subject and not _PLAIN.search(subject) and subject.lower()[:12] not in summary.lower():
        line = f"{subject}: {summary}"  # "Fraud/Default/Arrest: Disclosure in relation to Default"
    else:
        line = summary
    line = re.sub(r"\s+", " ", line)
    line = re.sub(r"(?<=[A-Za-z&]) s(?= )", "'s", line)  # NSE's files drop curly apostrophes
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


# --------------------------------------------------------------------------
# Notable announcements: not bad news, but worth reading beside the headlines
# --------------------------------------------------------------------------

# the event an announcement's subject tells, in the headlines' words (news.EVENTS)
NOTABLE = [
    ("order", r"bagging|receiving of orders|receipt of orders?|award of (orders?|contracts?)|"
              r"letter of award"),
    ("deal", r"acquisition|amalgamation|merger|demerger|scheme of arrangement|sale or disposal|"
             r"joint venture|arrangements for strategic|agreements|capacity addition|"
             r"commencement of (commercial )?(production|operation)"),
    ("fundraise", r"qualified institutional|rights issue|preferential issue|issue of securities|"
                  r"fund raising|allotment"),
    ("dividend", r"dividend|bonus|buy-?back|sub-?division|split"),
    ("rating", r"credit rating"),
    ("results", r"financial results|outcome of board meeting"),
    ("management", r"change in management|appointment|change in directors"),
    ("other", r"press release|rumou?r verification|licen[cs]es?\b"),
]  # fmt: skip
NOTABLE = [(k, re.compile(v, re.I)) for k, v in NOTABLE]
_TOP_ROLE = re.compile(
    r"managing director|\bM\.?D\b|chief executive|\bC\.?E\.?O\b|chief financial|\bC\.?F\.?O\b|"
    r"chairman|chairperson|whole[- ]time director",
    re.I,
)
_BOARD = re.compile(
    r"financial results|dividend|bonus|split|sub-?division|buy-?back|fund raising|rights issue|"
    r"qualified institutional|preferential|acquisition|merger|amalgamation|demerger",
    re.I,
)
# what a lender or a big employer files every week
_ROUTINE = re.compile(
    r"non[- ]convertible|\bNCDs?\b|commercial paper|debentures?|\bbonds?\b|\bESOP|\bESOS|\bESPS|"
    r"employee stock|stock options?|interest payment|payment of interest|newspaper|"
    r"reply to clarification",
    re.I,
)
_WORD = re.compile(r"[a-z0-9][a-z0-9&'-]*")
_MERGER = re.compile(r"\bscheme of (arrangement|amalgamation)|\bamalgamation\b|\bmerger\b", re.I)
# the machine-readable copy of a filing, which says only what kind of filing it is
_COPY = re.compile(r"XBRL|\(Sub-para", re.I)


def notable(record: dict) -> str | None:
    """The event a notable announcement tells (an order, a deal, a
    fund-raise, a dividend, a rating, results, a change at the top, or
    "other" for a press release or a licence), or None for routine filings
    and for those that only name their subject. Not bad news: that is
    ``kinds``."""
    subject, summary = _parts(record)
    event = next((k for k, rx in NOTABLE if rx.search(subject)), None)
    text = record.get("shown", record["text"])
    if event is None or _ROUTINE.search(text) or _COPY.search(text[: len(subject) + 12]):
        return None
    if event == "management" and not _TOP_ROLE.search(text):
        return None
    if event == "fundraise" and _MERGER.search(text):
        event = "deal"  # shares given in a merger raise nothing
    if event == "results":
        board = _BOARD.search(text)
        if not board:
            return None
        said = board.group(0)
        event = next((k for k, rx in NOTABLE if rx.search(said)), "results")
        if re.search("financial results", said, re.I):
            event = "results"
    # it must say more than its subject: six words of its own
    own = set(_WORD.findall(subject.lower()))
    if len([w for w in _WORD.findall(summary.lower()) if w not in own]) < 6:
        return None
    return event


def quote_page(symbol: str) -> str:
    """NSE's page for the stock, where its announcements are listed."""
    return f"https://www.nseindia.com/get-quotes/equity?symbol={symbol}"
