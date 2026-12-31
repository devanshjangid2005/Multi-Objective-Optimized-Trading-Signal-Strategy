"""News on the stocks the dashboard shows, collected once a day. It is shown
on the dashboard and sent as alerts; the momentum book, the machine-learned
ranking and the paper accounts do not trade on it.

    python -m nifty_strategy.wide.news [--out live] [--days N] [--max-minutes M]
        [--gap SECONDS] [--no-claude]

Sources:

* Google News: one search per stock for its name and usual short names in
  Indian English news (``TERMS``), keeping the headlines that name it;
* NSE's bulk and block deals of the last trading day (content/equities/
  bulk.csv and block.csv on nsearchives.nseindia.com);
* NSE's list of stocks with futures and options (content/fo/fo_mktlots.csv):
  a stock that joins or leaves it.

Each headline gets an event type (results, an order, a deal, a rating, a
regulator, a court, management, a pledge, a fund-raise, a dividend or split,
F&O, a price move, or other), a direction (good, bad or neutral), and a
"serious" mark for bad news of the kinds that have hit stocks hard: fraud, a
default or insolvency, a raid or a regulator's order, a pledge, a top
executive or auditor leaving, a lower circuit or a fall of 10% or more.
Headlines that list many stocks (market roundups) are kept, as mentions.
Word rules tag every headline; with ANTHROPIC_API_KEY set, Claude reads the
new ones instead (``CLAUDE_MODEL``), and the rules stay for the rest.

Writes OUT/wide/news/:

* ``latest.json``: the past week for each stock (its latest headlines,
  deals and F&O changes, and how many roundups named it), for the dashboard
  and the alerts, with what this run added;
* ``archive/YYYY-MM.csv``: every headline the first time it was seen, with
  its tags, never rewritten, so a forward test can use it later;
* ``deals/YYYY-MM.csv``: the bulk and block deals in those stocks;
* ``fo.csv``: the F&O list as last seen, to spot a stock joining it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlencode, urlparse

from .stocks import shown

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
GOOGLE = "https://news.google.com/rss/search"
NSE = "https://nsearchives.nseindia.com/"
NSE_FILES = {
    "bulk": NSE + "content/equities/bulk.csv",
    "block": NSE + "content/equities/block.csv",
    "fo": NSE + "content/fo/fo_mktlots.csv",
}
BROWSER = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36"
)
WEEK = 7  # days of news in latest.json
SHOWN_PER_STOCK = 15  # headlines about a stock in latest.json (roundups are counted)
SEEN_DAYS = 14  # a headline seen this recently is not new
CLAUDE_MODEL = "claude-opus-5-6"
CLAUDE_BATCH = 100  # headlines per request
CLAUDE_MAX = 800  # headlines per run
CLAUDE_PER_STOCK = 10  # new headlines per stock per run
ARCHIVE_COLS = [
    "first_seen",
    "published",
    "symbol",
    "source",
    "site",
    "title",
    "link",
    "event",
    "direction",
    "serious",
    "about",
    "tagger",
    "id",
]
DEAL_COLS = ["date", "kind", "symbol", "client", "side", "shares", "price", "value"]

# --------------------------------------------------------------------------
# Names to search for
# --------------------------------------------------------------------------

# The names a stock goes by in headlines, where its listed name alone would
# miss them or catch other companies. A term in capitals (ITC, HAL, SBI)
# matches only in capitals. Every other stock is searched for by its listed
# name without "Ltd." or "(India)".
TERMS = {
    "ACUTAAS": ["Acutaas", "Ami Organics"],
    "ADANIGREEN": ["Adani Green"],
    "ADANIPORTS": ["Adani Ports", "APSEZ"],
    "AMBER": ["Amber Enterprises"],
    "APLAPOLLO": ["APL Apollo"],
    "APOLLO": ["Apollo Micro Systems", "Apollo Micro"],
    "APOLLOHOSP": ["Apollo Hospitals"],
    "ATHERENERG": ["Ather Energy", "Ather"],
    "AUBANK": ["AU Small Finance Bank", "AU Bank", "AU SFB"],
    "BEL": ["Bharat Electronics", "BEL"],
    "BHARTIARTL": ["Bharti Airtel", "Airtel"],
    "BHEL": ["Bharat Heavy Electricals", "BHEL"],
    "BOSCHLTD": ["Bosch Ltd", "Bosch Limited", "Bosch India"],
    "BPCL": ["Bharat Petroleum", "BPCL"],
    "BRITANNIA": ["Britannia"],
    "BSE": ["BSE Ltd", "BSE shares", "BSE share", "BSE stock"],
    "CDSL": ["Central Depository Services", "CDSL"],
    "CGCL": ["Capri Global"],
    "CGPOWER": ["CG Power"],
    "CHENNPETRO": ["Chennai Petroleum", "CPCL"],
    "CHOLAFIN": ["Cholamandalam Investment", "Cholamandalam Finance", "Chola Finance"],
    "CUPID": ["Cupid Ltd", "Cupid Limited", "Cupid shares", "Cupid share", "Cupid stock"],
    "DIVISLAB": ["Divi's Laboratories", "Divi's Labs", "Divi's Lab", "Divis Lab"],
    "DIXON": ["Dixon Technologies", "Dixon Tech"],
    "DMART": ["Avenue Supermarts", "DMart", "D-Mart"],
    "DRREDDY": ["Dr Reddy's", "Dr. Reddy's", "Dr Reddys"],
    "EICHERMOT": ["Eicher Motors", "Royal Enfield"],
    "ENRIN": ["Siemens Energy India"],
    "ETERNAL": ["Eternal Ltd", "Eternal Limited", "Eternal shares", "Eternal share", "Zomato"],
    "FORTIS": ["Fortis Healthcare"],
    "GLENMARK": ["Glenmark"],
    "GMRAIRPORT": ["GMR Airports", "GMR Airport", "GMR Infra"],
    "GRASIM": ["Grasim"],
    "GROWW": ["Groww", "Billionbrains Garage"],
    "GVT&D": ["GE Vernova T&D", "GE T&D"],
    "HAL": ["Hindustan Aeronautics", "HAL"],
    "HCLTECH": ["HCL Technologies", "HCLTech", "HCL Tech"],
    "HDFCAMC": ["HDFC AMC", "HDFC Asset Management"],
    "HDFCLIFE": ["HDFC Life"],
    "HEROMOTOCO": ["Hero MotoCorp", "Hero Moto"],
    "HINDALCO": ["Hindalco"],
    "HINDPETRO": ["Hindustan Petroleum", "HPCL"],
    "HINDUNILVR": ["Hindustan Unilever", "HUL"],
    "HSCL": ["Himadri Speciality", "Himadri"],
    "HYUNDAI": ["Hyundai Motor India", "Hyundai India"],
    "ICICIGI": ["ICICI Lombard"],
    "IDEA": ["Vodafone Idea"],
    "INDHOTEL": ["Indian Hotels", "IHCL"],
    "INDIANB": ["Indian Bank"],
    "INDIGO": ["IndiGo", "InterGlobe Aviation", "InterGlobe"],
    "IOC": ["Indian Oil", "IOCL"],
    "ITC": ["ITC"],
    "JIOFIN": ["Jio Financial"],
    "KALYANKJIL": ["Kalyan Jewellers"],
    "KAYNES": ["Kaynes"],
    "KEI": ["KEI Industries"],
    "KOTAKBANK": ["Kotak Mahindra Bank", "Kotak Bank"],
    "LICHSGFIN": ["LIC Housing"],
    "LICI": ["Life Insurance Corporation", "LIC shares", "LIC share", "LIC stock"],
    "LODHA": ["Lodha", "Macrotech Developers"],
    "LT": ["Larsen & Toubro", "Larsen and Toubro", "L&T"],
    "LTM": ["LTIMindtree", "LTI Mindtree", "LTM Ltd", "LTM shares"],
    "M&M": ["Mahindra & Mahindra", "Mahindra and Mahindra", "M&M"],
    "MANAPPURAM": ["Manappuram"],
    "MARUTI": ["Maruti Suzuki", "Maruti"],
    "MAXHEALTH": ["Max Healthcare"],
    "MAZDOCK": ["Mazagon Dock", "Mazagaon Dock", "Mazagoan Dock"],
    "MCX": ["Multi Commodity Exchange", "MCX shares", "MCX share", "MCX stock"],
    "MFSL": ["Max Financial"],
    "MOTHERSON": ["Samvardhana Motherson", "Motherson"],
    "MRPL": ["Mangalore Refinery", "MRPL"],
    "MTARTECH": ["MTAR"],
    "NAM-INDIA": ["Nippon Life India Asset", "Nippon Life India AMC", "Nippon Life AMC"],
    "NATIONALUM": ["National Aluminium", "Nalco", "NALCO"],
    "NAUKRI": ["Info Edge", "Naukri"],
    "NETWEB": ["Netweb"],
    "NYKAA": ["Nykaa", "FSN E-Commerce"],
    "OFSS": ["Oracle Financial Services", "OFSS"],
    "ONGC": ["ONGC", "Oil and Natural Gas Corporation", "Oil & Natural Gas"],
    "PARAS": ["Paras Defence"],
    "PATANJALI": ["Patanjali Foods"],
    "PAYTM": ["Paytm", "One 97 Communications"],
    "PFC": ["Power Finance Corporation", "Power Finance Corp", "PFC"],
    "PIDILITIND": ["Pidilite"],
    "PNB": ["Punjab National Bank", "PNB"],
    "POLICYBZR": ["PB Fintech", "Policybazaar"],
    "POWERGRID": ["Power Grid Corporation", "Power Grid Corp", "Powergrid", "Power Grid shares"],
    "POWERINDIA": ["Hitachi Energy India"],
    "RADICO": ["Radico Khaitan", "Radico"],
    "RATNAVEER": ["Ratnaveer"],
    "RECLTD": ["REC Ltd", "REC Limited", "REC shares", "REC share"],
    "RELIANCE": ["Reliance Industries", "RIL", "Reliance Jio", "Jio Platforms", "Reliance Retail"],
    "RRKABEL": ["RR Kabel", "R R Kabel"],
    "SAIL": ["Steel Authority of India", "SAIL"],
    "SBILIFE": ["SBI Life"],
    "SBIN": ["State Bank of India", "SBI"],
    "SOLARINDS": ["Solar Industries"],
    "SONACOMS": ["Sona BLW", "Sona Comstar"],
    "STLTECH": ["Sterlite Technologies", "Sterlite Tech"],
    "SUNPHARMA": ["Sun Pharmaceutical", "Sun Pharma"],
    "SUZLON": ["Suzlon"],
    "SYRMA": ["Syrma SGS", "Syrma"],
    "TATACONSUM": ["Tata Consumer"],
    "TATAPOWER": ["Tata Power"],
    "TCS": ["Tata Consultancy Services", "TCS"],
    "TDPOWERSYS": ["TD Power Systems", "TD Power"],
    "TFCILTD": ["Tourism Finance Corporation", "TFCI"],
    "TITAN": ["Titan Company", "Titan shares", "Titan share", "Titan stock"],
    "TMCV": ["Tata Motors", "TMCV"],
    "TMPV": ["Tata Motors Passenger Vehicles", "Tata Motors PV", "TMPV"],
    "TORNTPHARM": ["Torrent Pharma"],
    "TRENT": ["Trent Ltd", "Trent Limited", "Trent shares", "Trent share", "Trent stock", "Zudio"],
    "UJJIVANSFB": ["Ujjivan"],
    "ULTRACEMCO": ["UltraTech"],
    "UNIONBANK": ["Union Bank of India", "Union Bank"],
    "VEDL": ["Vedanta"],
    "WAAREEENER": ["Waaree Energies", "Waaree"],
    "WOCKPHARMA": ["Wockhardt"],
    "ZEEL": ["Zee Entertainment", "ZEEL"],
    "ZYDUSLIFE": ["Zydus Lifesciences", "Zydus"],
}

# Other companies whose names contain a stock's terms: taken out of a
# headline before it is matched against that stock (in any case, unless
# written in capitals).
NOT = {
    "BANKINDIA": [
        "State Bank of India",
        "Reserve Bank of India",
        "Central Bank of India",
        "Union Bank of India",
        "Export-Import Bank of India",
        "Small Industries Development Bank of India",
        "Industrial Development Bank of India",
    ],
    "BHARTIARTL": ["Airtel Africa", "Bharti Hexacom"],
    "GLENMARK": ["Glenmark Life Sciences"],
    "INDIANB": ["South Indian Bank"],
    "INDIGO": ["Indigo Paints"],
    "ITC": ["ITC Hotels"],
    "LICI": ["LIC Housing"],
    "LT": ["L&T Finance", "L&T Technology", "L&T Tech", "L&T Infotech", "L&T Mutual"],
    "M&M": ["M&M Financial", "M&M Fin", "M&M'S"],  # M&M'S in capitals: the sweets
    "MOTHERSON": ["Motherson Sumi Wiring", "Motherson Wiring"],
    "NMDC": ["NMDC Steel"],
    "NTPC": ["NTPC Green"],
    "PNB": ["PNB Housing", "PNB Gilts", "PNB MetLife"],
    "SBIN": [
        "SBI Life",
        "SBI Card",
        "SBI Mutual",
        "SBI MF",
        "SBI Funds",
        "SBI General",
        "SBI Securities",
    ],
    "SUNPHARMA": ["Sun Pharma Advanced"],
    "TMCV": ["Tata Motors Passenger", "Tata Motors PV"],
    "WAAREEENER": ["Waaree Renewable", "Waaree RTL"],
    "ZYDUSLIFE": ["Zydus Wellness"],
}

_SUFFIX = re.compile(r"[\s,]*\b(limited|ltd\.?|co\.)\s*$", re.I)


def clean_name(name: str) -> str:
    """A listed name as headlines write it: "Cummins India Ltd." -> "Cummins
    India", "Tata Power Co. Ltd." -> "Tata Power", "Data Patterns (India)
    Ltd." -> "Data Patterns"."""
    n = re.sub(r"\s+", " ", str(name or "")).strip()
    for _ in range(2):
        n = _SUFFIX.sub("", n).strip()
    n = re.sub(r"\s*\((india|i)\)\s*", " ", n, flags=re.I).strip()
    return re.sub(r"^the\s+", "", n, flags=re.I)


def terms_for(symbol: str, name: str = "") -> list[str]:
    if symbol in TERMS:
        return TERMS[symbol]
    cleaned = clean_name(name)
    return [cleaned] if cleaned else [symbol]


def _quote_marks(text: str) -> str:
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def _pattern(term: str) -> re.Pattern:
    """A term as a whole word or phrase; capitals only if written in capitals."""
    body = r"\s+".join(re.escape(part) for part in term.split())
    flags = 0 if term.isupper() and len(term) <= 6 else re.I
    return re.compile(rf"(?<![\w&]){body}(?![\w&])", flags)


class Matcher:
    """Finds which stocks a headline names."""

    def __init__(self, names: dict[str, str]):
        self.terms = {s: terms_for(s, n) for s, n in names.items()}
        self.patterns = {s: [_pattern(t) for t in ts] for s, ts in self.terms.items()}
        self.nots = {
            s: [
                re.compile(r"\s+".join(map(re.escape, p.split())), 0 if p.isupper() else re.I)
                for p in NOT[s]
            ]
            for s in self.terms
            if s in NOT
        }

    def names(self, symbol: str, title: str) -> bool:
        text = _quote_marks(title)
        for other in self.nots.get(symbol, []):
            text = other.sub(" ", text)
        return any(p.search(text) for p in self.patterns.get(symbol, []))

    def named(self, title: str) -> set[str]:
        return {s for s in self.patterns if self.names(s, title)}


def search_query(terms: list[str], days: int) -> str:
    quoted = [f'"{t}"' for t in terms]
    body = quoted[0] if len(quoted) == 1 else "(" + " OR ".join(quoted) + ")"
    return f"{body} when:{days}d"


def search_url(terms: list[str], days: int) -> str:
    q = {"q": search_query(terms, days), "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    return GOOGLE + "?" + urlencode(q)


# --------------------------------------------------------------------------
# Reading the sources
# --------------------------------------------------------------------------


def parse_feed(content: bytes) -> list[dict]:
    """A Google News feed's items: title (without the " - Source" at its
    end), link, published (UTC, ISO), source and site (the source's domain)."""
    root = ET.fromstring(content)
    out = []
    for item in root.iter("item"):
        title = re.sub(r"\s+", " ", item.findtext("title") or "").strip()
        src = item.find("source")
        source = (src.text or "").strip() if src is not None else ""
        site = urlparse(src.get("url", "")).netloc.removeprefix("www.") if src is not None else ""
        if source and title.endswith(" - " + source):
            title = title[: -len(source) - 3].rstrip()
        try:
            when = parsedate_to_datetime(item.findtext("pubDate") or "")
            when = (
                when.astimezone(timezone.utc) if when.tzinfo else when.replace(tzinfo=timezone.utc)
            )
        except (TypeError, ValueError):
            continue
        if not title:
            continue
        out.append(
            {
                "title": title,
                "link": (item.findtext("link") or "").strip(),
                "published": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source": source,
                "site": site,
            }
        )
    return out


def _rows(content: bytes) -> list[list[str]]:
    text = content.decode("utf-8-sig", errors="replace")
    return [[c.strip() for c in row] for row in csv.reader(io.StringIO(text)) if row]


def _number(s: str) -> float:
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return float("nan")


def parse_deals(content: bytes, kind: str) -> list[dict]:
    """NSE's bulk.csv or block.csv: one row per deal."""
    rows = _rows(content)
    if not rows:
        return []
    head = [c.lower() for c in rows[0]]

    def col(word: str) -> int:
        return next(i for i, c in enumerate(head) if word in c)

    try:
        i_date, i_sym, i_client = col("date"), col("symbol"), col("client")
        i_side, i_qty, i_price = col("buy"), col("quantity"), col("price")
    except StopIteration:
        raise ValueError(f"{kind}.csv has none of the expected columns: {rows[0]}") from None
    out = []
    for r in rows[1:]:
        if len(r) <= max(i_date, i_sym, i_client, i_side, i_qty, i_price):
            continue
        try:
            day = datetime.strptime(r[i_date].title(), "%d-%b-%Y").date().isoformat()
        except ValueError:
            continue
        shares, price = _number(r[i_qty]), _number(r[i_price])
        if not (shares > 0 and price > 0):
            continue
        out.append(
            {
                "date": day,
                "kind": kind,
                "symbol": r[i_sym].upper(),
                "client": re.sub(r"\s+", " ", r[i_client]),
                "side": r[i_side].lower(),
                "shares": int(shares),
                "price": price,
                "value": round(shares * price, 2),
            }
        )
    return out


def parse_fo(content: bytes) -> set[str]:
    """The symbols in NSE's F&O lot-size file (stocks and indices)."""
    out = set()
    for r in _rows(content):
        if len(r) > 1 and r[1] and r[1].upper() != "SYMBOL" and r[0].upper() != "UNDERLYING":
            out.add(r[1].upper())
    return out


# --------------------------------------------------------------------------
# Tags: event, direction and seriousness, from word rules
# --------------------------------------------------------------------------

EVENTS = [
    ("fo", r"\bF&O\b|\bF ?& ?O\b|\bfutures (and|&) options\b|\bderivatives? segment\b"),
    (
        "results",
        r"\b(Q[1-4]|quarter(ly)?|results?|earnings|net profit|PAT|EBITDA|revenue|guidance|"
        r"business update|profit (rises|falls|jumps|drops|surges|declines|grows|slumps|"
        r"plunges|doubles|up|down))\b",
    ),
    ("deals", r"\b(bulk|block) deals?\b"),
    (
        "order",
        r"\b(bags?|bagged|wins?|won|secures?|secured|receives?|received|grabs?|bag)\b.{0,60}"
        r"\b(orders?|contracts?|projects?|LoA|letters? of (award|intent))\b|\border (win|book|"
        r"inflows?)s?\b|\bnew orders?\b",
    ),
    (
        "regulator",
        r"\b(SEBI|RBI|CCI|DGCA|USFDA|US ?FDA|FDA|CDSCO|IRDAI|TRAI|ED|Enforcement Directorate|"
        r"CBI|income[- ]tax|I-T department|GST|tax demand|show[- ]cause|penalt(y|ies)|fined|"
        r"probe|raids?|search operation|warning letter|import alert|Form 483|observations?|"
        r"debarr?ed|blacklist\w*)\b",
    ),
    (
        "court",
        r"\b(court|Supreme Court|High Court|NCLT|NCLAT|tribunal|arbitration|lawsuit|sued|"
        r"litigation|verdict|judgment|FIR|arrest\w*|insolvency|bankruptcy|IBC|winding up)\b",
    ),
    ("pledge", r"\bpledg\w*|\bencumb\w*"),
    (
        "fundraise",
        r"\b(QIP|qualified institutional|rights issue|fund ?rais\w*|raises? (Rs|₹|INR|\$)|NCDs?|"
        r"debentures?|preferential (issue|allotment)|warrants|OFS|offer for sale|IPO|stake sale)\b",
    ),
    ("dividend", r"\b(dividends?|bonus|stock split|share split|record date|buy-?backs?|ex-date)\b"),
    (
        "deal",
        r"\b(acquir\w*|acquisition|merger|merges?|amalgamation|demerger|stake|joint venture|JV|"
        r"takeover|open offer|divest\w*|tie-?up|partnership|MoU|collaborat\w*)\b",
    ),
    (
        "rating",
        r"\b(upgrades?|downgrades?|target price|price target|initiates? coverage|ratings?|"
        r"overweight|underweight|outperform|underperform|buy call|sell call|brokerages?|"
        r"Jefferies|Morgan Stanley|Goldman Sachs|CLSA|Nomura|Macquarie|Motilal Oswal|Citi|"
        r"JPMorgan|UBS|HSBC|Bernstein|Nuvama|CRISIL|ICRA|CARE Ratings|Moody's|Fitch)\b",
    ),
    (
        "management",
        r"\b(CEO|CFO|COO|MD|managing director|chairman|chairperson|chief executive|director|"
        r"resign\w*|steps? down|quits?|appoint\w*|auditor)\b",
    ),
    (
        "price",
        r"\b(upper|lower) circuit\b|\b52-week (high|low)\b|\b(all-time|record) (high|low)\b|"
        r"\b(shares?|stocks?|scrip)\b.{0,40}\b(surg|soar|jump|rall|zoom|gain|ris|rose|climb|"
        r"spurt|rocket|plung|crash|tank|slump|fall|fell|drop|declin|dip|slid|sink|sank|tumbl|"
        r"plummet|crack)\w*",
    ),
]
EVENTS = [(name, re.compile(rx, re.I)) for name, rx in EVENTS]
_CASE = {"PAT", "ED", "MD", "FIR", "IBC", "OFS", "IPO", "QIP", "JV", "MoU", "LoA"}
GOOD = re.compile(
    r"\b(surg\w*|soar\w*|jump\w*|rall(y|ies|ied)|zoom\w*|gains?|gained|rises?|rising|rose|"
    r"climb\w*|spurt\w*|skyrocket\w*|rocket\w*|upper circuit|record high|all-time high|"
    r"52-week high|upgrad\w*|beats?|strong|robust|wins?|won|bags?|bagged|secures?|secured|"
    r"approv\w*|growth|grows|outperform\w*|overweight|bullish|top gainers?|doubles|expan\w*|"
    r"record (profit|revenue|sales|order)\w*|multibagger)\b",
    re.I,
)
BAD = re.compile(
    r"\b(plung\w*|crash\w*|tank(s|ed|ing)?|slump\w*|falls?|falling|fell|drops?|dropped|"
    r"declin\w*|dips?|dipped|slid(e|es|ing)?|sinks?|sank|tumbl\w*|plummet\w*|crack(s|ed)?|"
    r"lower circuit|52-week low|all-time low|downgrad\w*|miss(es|ed)?|weak\w*|loss(es)?|"
    r"disappoint\w*|penalt\w*|fined|probe\w*|raid\w*|fraud\w*|default\w*|insolven\w*|"
    r"bankrupt\w*|resign\w*|quits?|steps? down|bans?|banned|suspend\w*|halt\w*|warning|"
    r"sell-?off|bearish|underweight|underperform\w*|top losers?|pledg\w*|delay\w*|recall\w*|"
    r"import alert|show[- ]cause|tax demand|lawsuit|sued|arrest\w*|scam|irregularit\w*|"
    r"whistleblower|forensic|investigat\w*|halves|slowdown|headwinds?|cuts? (target|guidance|"
    r"rating|forecast|outlook|stake)|shed\w*|erod\w*|wipe\w*)\b",
    re.I,
)
SERIOUS = re.compile(
    r"\b(fraud\w*|default\w*|insolven\w*|bankrupt\w*|NCLT|raid\w*|search operation|"
    r"Enforcement Directorate|CBI|money laundering|arrest\w*|lower circuit|pledg\w*|"
    r"resign\w*|steps? down|quits?|auditor|whistleblower|forensic|scam|irregularit\w*|"
    r"show[- ]cause|import alert|warning letter|OAI|suspend\w*|delist\w*|winding up|"
    r"SEBI (order|bars?|bans?|probe|action|penalty|interim)\w*|probe\w*|investigat\w*|"
    r"crash\w*|plung\w*|plummet\w*)\b",
    re.I,
)
ED = re.compile(r"\bED\b")  # the Enforcement Directorate, in capitals only
PLEDGE_OFF = re.compile(
    r"pledg\w*.{0,30}\b(releas|revok|reduc|repa|free)\w*|\b(releas|revok|reduc|repa|free)\w*.{0,30}"
    r"pledg\w*",
    re.I,
)
# a fall in profit or sales is not a fall in the share price
NOT_PRICE = re.compile(
    r"\b(profit|revenue|sales|margin|EBITDA|PAT|income|earnings|volumes?|output|production|"
    r"orders?|deliveries|dispatches|loans?|deposits?|NII|AUM)\b",
    re.I,
)
_FALL = re.compile(
    r"\b(fall|fell|drop|crash|plung|tank|slump|slid|tumbl|sink|sank|declin|lose|lost|shed|"
    r"down|cracks?|plummet|erod|wipe)\w*\b[^.%]{0,30}?(\d+(\.\d+)?)\s*(%|per ?cent)",
    re.I,
)
# headlines that list stocks, whatever they name
ROUNDUP = re.compile(
    r"\b(stocks to (watch|buy|sell|track)|stocks? in (news|focus|action)|buzzing stocks|"
    r"top (gainers|losers)|(market|share market|stock market) (live|today|wrap|highlights|"
    r"update)|closing bell|opening bell|trade setup|stock picks|stocks? (for|to) (today|"
    r"tomorrow)|week ahead|pre-market|premarket|big movers|movers and shakers|\d+ stocks|"
    r"these stocks|stocks like|market outlook|live updates|live blog)\b",
    re.I,
)
# phrases that make a headline naming two stocks a roundup
LISTS = re.compile(
    r"\b(Sensex|Nifty|midcap|smallcap|Dalal Street|F&O ban|ban list|midday|mid-day)\b", re.I
)
# a quote page or a live blog, not news: "Cupid Share Price", "... Share Price Today - NSE/BSE"
QUOTE_PAGE = re.compile(
    r"\b(share|stock)\s+price(\s+(today|live|chart|history|nse|bse|target))*\s*(\||-|,|$)|"
    r"\b(share|stock) price (today )?live\b",
    re.I,
)


def _event_search(rx: re.Pattern, title: str) -> bool:
    for m in rx.finditer(title):
        word = m.group(0)
        if word.upper() in {w.upper() for w in _CASE} and word not in _CASE:
            continue  # "Pat", "Ed" and "md" are not PAT, ED and MD
        return True
    return False


def big_fall(title: str) -> bool:
    """A fall of 10% or more in the share price ("crashes 20%", "down 12.5
    per cent"), not in profit or sales ("profit falls 30%")."""
    for m in _FALL.finditer(title):
        if float(m.group(2)) >= 10 and not NOT_PRICE.search(
            title[max(0, m.start() - 40) : m.start()]
        ):
            return True
    return False


def rule_tags(title: str, named: int = 1) -> dict:
    """Tags for a headline that names ``named`` of the stocks."""
    title = _quote_marks(title)
    roundup = (
        named >= 3 or bool(ROUNDUP.search(title)) or (named >= 2 and bool(LISTS.search(title)))
    )
    event = next((name for name, rx in EVENTS if _event_search(rx, title)), "other")
    if event == "pledge" and PLEDGE_OFF.search(title):
        score = 1  # promoters releasing pledged shares
    else:
        score = len(GOOD.findall(title)) - len(BAD.findall(title))
    direction = "good" if score > 0 else "bad" if score < 0 else "neutral"
    serious = (
        not roundup
        and direction == "bad"
        and (bool(SERIOUS.search(title)) or bool(ED.search(title)) or big_fall(title))
    )
    return {
        "event": "roundup" if roundup else event,
        "direction": direction,
        "serious": serious,
        "about": not roundup,
        "tagger": "rules",
    }


# --------------------------------------------------------------------------
# Tags from Claude (only with ANTHROPIC_API_KEY)
# --------------------------------------------------------------------------

CLAUDE_EVENTS = [
    "results",
    "order",
    "deal",
    "rating",
    "regulator",
    "court",
    "management",
    "pledge",
    "fundraise",
    "dividend",
    "fo",
    "deals",
    "price",
    "roundup",
    "other",
]
CLAUDE_SYSTEM = """You tag Indian stock-market headlines for an investor who holds the stock.
Each line gives an id, the stock (NSE symbol and company name), the headline and its source.
For each headline return:
- about: true if the headline is mainly about this company; false if it is a market roundup
  or a list of several stocks, or if the name refers to something else.
- event: what happened. results (quarterly results, business updates, guidance), order (an
  order or contract won or lost), deal (an acquisition, merger, stake, partnership), rating (a
  broker's or a credit rating agency's call or target), regulator (an action or probe by SEBI,
  RBI, a tax authority, the ED, the US FDA or another regulator), court (a court, tribunal or
  insolvency case), management (an executive, director or auditor joining or leaving), pledge
  (promoter shares pledged or released), fundraise (QIP, rights, bonds, IPO, stake sale),
  dividend (dividend, bonus, split, buyback), fo (joining or leaving the futures and options
  segment, or an F&O ban), deals (bulk or block deals), price (a share-price move with no other
  news), roundup (market roundup), other.
- direction: good, bad or neutral for the company's shareholders.
- serious: true only for bad news of a kind that has hit share prices hard: fraud or
  governance concerns, a default or insolvency, a raid or a regulator's or court's order
  against the company, a large pledge or forced selling by promoters, the chief executive,
  finance chief or auditor leaving suddenly, a lost licence or major order, or a share-price
  fall of 10% or more or a lower circuit. Routine news, small moves and roundups are never
  serious.
Judge only from the headline. Return one entry for every id."""


CLAUDE_SCHEMA = {
    "type": "object",
    "properties": {
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "about": {"type": "boolean"},
                    "event": {"type": "string", "enum": CLAUDE_EVENTS},
                    "direction": {"type": "string", "enum": ["good", "bad", "neutral"]},
                    "serious": {"type": "boolean"},
                },
                "required": ["id", "about", "event", "direction", "serious"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["tags"],
    "additionalProperties": False,
}


def claude_tags(items: list[dict], names: dict[str, str], client=None) -> tuple[int, list[str]]:
    """Tag ``items`` (dicts with symbol, title, source) with Claude, in
    place; returns how many were tagged and the problems met. Items Claude
    did not tag keep their rule tags."""
    if not items:
        return 0, []
    if client is None:
        import anthropic

        client = anthropic.Anthropic(max_retries=4)
    done, problems = 0, []
    for start in range(0, len(items), CLAUDE_BATCH):
        batch = items[start : start + CLAUDE_BATCH]
        lines = [
            f"{i} | {it['symbol']} ({names.get(it['symbol']) or it['symbol']}) | "
            f"{it['title']} | {it['source']}"
            for i, it in enumerate(batch)
        ]
        try:
            with client.beta.messages.stream(
                model=CLAUDE_MODEL,
                max_tokens=16000,
                system=CLAUDE_SYSTEM,
                messages=[{"role": "user", "content": "\n".join(lines)}],
                thinking={"type": "adaptive"},
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": CLAUDE_SCHEMA},
                },
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                msg = stream.get_final_message()
        except Exception as e:  # the rules' tags stay
            problems.append(f"Claude request failed: {e.__class__.__name__}: {str(e)[:200]}")
            continue
        if msg.stop_reason != "end_turn":
            problems.append(
                f"Claude stopped with {msg.stop_reason}; rule tags kept for {len(batch)}"
            )
            continue
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        try:
            tags = json.loads(text)["tags"]
        except (ValueError, KeyError, TypeError):
            problems.append("Claude's answer was not the expected JSON; rule tags kept")
            continue
        model = getattr(msg, "model", CLAUDE_MODEL) or CLAUDE_MODEL
        for t in tags:
            i = t.get("id")
            if not isinstance(i, int) or not 0 <= i < len(batch):
                continue
            it = batch[i]
            about = bool(t["about"])
            it.update(
                {
                    "about": about,
                    "event": "roundup" if not about else t["event"],
                    "direction": t["direction"],
                    "serious": bool(t["serious"]) and about,
                    "tagger": model,
                }
            )
            done += 1
    return done, problems


# --------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------


class Google:
    """Google News searches, one at a time, ``gap`` seconds apart, waiting
    longer each time Google asks to slow down."""

    def __init__(self, gap: float = 2.0, timeout: float = 30.0):
        import requests

        self.base, self.gap, self.timeout, self.ok = gap, gap, timeout, 0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": BROWSER, "Accept-Language": "en-IN,en;q=0.9"})
        self.last = 0.0

    def get(self, url: str, attempts: int = 5) -> bytes | None:
        import requests

        for attempt in range(attempts):
            wait = self.last + self.gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            try:
                r = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as e:
                log.debug("%s: %s", url, e)
                status, retry = 0, None
            else:
                if r.status_code == 200:
                    self.ok += 1
                    if self.gap > self.base and self.ok % 20 == 0:
                        self.gap = max(self.base, self.gap / 2)
                    return r.content
                status, retry = r.status_code, r.headers.get("Retry-After")
                if status not in (429, 500, 502, 503, 504):
                    log.warning("Google News answered HTTP %s", status)
                    return None
            if status == 429:
                self.gap = min(30.0, self.gap * 2)
            pause = float(retry) if retry and retry.isdigit() else 15 * (attempt + 1)
            time.sleep(min(120.0, pause) * (1 + random.random() / 4))
        return None


def _nse(url: str) -> bytes | None:
    from ..nse import fetch

    status, body = fetch(url, attempts=4)
    if body is None:
        log.warning("%s: HTTP %s", url, status or "error")
    return body


# --------------------------------------------------------------------------
# The files
# --------------------------------------------------------------------------


def item_id(symbol: str, title: str, source: str) -> str:
    key = f"{symbol}|{re.sub(r'[^a-z0-9]+', ' ', title.lower()).strip()}|{source.lower()}"
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _months(now: datetime, back: int) -> list[str]:
    """This month and the ``back`` months before it, as YYYY-MM."""
    y, m, out = now.year, now.month, []
    for _ in range(back + 1):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return out


def read_csvs(folder: Path, months: list[str]) -> list[dict]:
    rows = []
    for month in sorted(months):
        path = folder / f"{month}.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
    return rows


def append_csv(folder: Path, rows: list[dict], columns: list[str], month_of) -> None:
    """Add ``rows`` to the month files in ``folder`` (``month_of(row)`` names
    the month), writing the header in a new file."""
    folder.mkdir(parents=True, exist_ok=True)
    by_month: dict[str, list[dict]] = {}
    for r in rows:
        by_month.setdefault(month_of(r), []).append(r)
    for month, part in sorted(by_month.items()):
        path = folder / f"{month}.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(part)


def stock_names(wide: Path) -> dict[str, str]:
    """The stocks in the dashboard's files and their names (names.csv of
    the stock pages, when written)."""
    symbols = shown(wide)
    named = {}
    path = wide / "stocks" / "names.csv"
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            named = {r["symbol"]: r.get("name") or "" for r in csv.DictReader(f)}
    return {s: named.get(s, "") for s in symbols}


def held(wide: Path) -> dict[str, list[str]]:
    """{symbol: [the accounts holding it]} for the two paper accounts."""
    out: dict[str, list[str]] = {}
    for label, path in (
        ("momentum", wide / "paper" / "holdings.csv"),
        ("ml", wide / "ml" / "paper" / "holdings.csv"),
    ):
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("symbol"):
                        out.setdefault(r["symbol"], []).append(label)
    return out


def in_order(wide: Path, symbols: list[str]) -> list[str]:
    """Holdings first, then the books, then the rest by today's rank, so a
    run that is short of time covers what matters most."""
    first = list(held(wide))
    for path in (wide / "book.csv", wide / "ml" / "book.csv", wide / "ranking.csv"):
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                first += [r["symbol"] for r in csv.DictReader(f) if r.get("symbol")]
    order = {s: i for i, s in reversed(list(enumerate(first)))}
    return sorted(symbols, key=lambda s: (order.get(s, len(first)), s))


def window(previous: dict, now: datetime, days: int | None) -> int:
    """Days to search back: from a day before the last run, 2 to 7."""
    if days:
        return max(1, min(30, days))
    try:
        last = datetime.fromisoformat(previous["run_at"].replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        return WEEK
    gap = (now - last).total_seconds() / 86400
    return max(2, min(WEEK, int(gap) + 2))


def _fo_entries(folder: Path, now_fo: set[str] | None, today: str) -> tuple[list[dict], dict]:
    """Stocks that joined or left the F&O list since the last run; keeps
    fo.csv (symbol, since) up to date."""
    path = folder / "fo.csv"
    before: dict[str, str] = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            before = {r["symbol"]: r["since"] for r in csv.DictReader(f)}
    if now_fo is None:
        return [], before
    changes = []
    if before:
        changes += [{"symbol": s, "event": "fo_in"} for s in sorted(now_fo - set(before))]
        changes += [{"symbol": s, "event": "fo_out"} for s in sorted(set(before) - now_fo)]
    since = {s: before.get(s, today if before else "") for s in sorted(now_fo)}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "since"])
        w.writerows(since.items())
    return changes, since


def collect(
    out: Path,
    now: datetime | None = None,
    days: int | None = None,
    gap: float = 2.0,
    max_minutes: float | None = None,
    use_claude: bool | None = None,
    google=None,
    nse=None,
    claude_client=None,
) -> dict:
    """Search the news for the stocks in OUT/wide and write OUT/wide/news.
    ``google`` and ``nse`` (url -> bytes or None) and ``claude_client`` stand
    in for the network in tests. Returns latest.json's contents."""
    now = (now or datetime.now(timezone.utc)).replace(microsecond=0)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    wide = Path(out) / "wide"
    folder = wide / "news"
    folder.mkdir(parents=True, exist_ok=True)
    previous = {}
    if (folder / "latest.json").exists():
        try:
            previous = json.loads((folder / "latest.json").read_text())
        except ValueError:
            previous = {}
    names = stock_names(wide)
    if not names:
        raise SystemExit(f"no stocks found in {wide}: run python -m nifty_strategy.wide first")
    match = Matcher(names)
    span = window(previous, now, days)
    if use_claude is None:
        use_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if google is None:
        google = Google(gap).get
    if nse is None:
        nse = _nse

    # what is already in the archive
    months = _months(now, 1)
    archive = read_csvs(folder / "archive", months)
    cutoff = (now - timedelta(days=SEEN_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    seen = {r["id"] for r in archive if r.get("first_seen", "") >= cutoff}

    # Google News
    started, searched, failed, skipped = time.monotonic(), [], [], []
    new: list[dict] = []
    for symbol in in_order(wide, list(names)):
        if max_minutes and time.monotonic() - started > 60 * max_minutes:
            skipped.append(symbol)
            continue
        body = google(search_url(match.terms[symbol], span))
        try:
            feed = parse_feed(body) if body else None
        except ET.ParseError:
            feed = None
        if feed is None:
            failed.append(symbol)
            continue
        searched.append(symbol)
        if len(searched) % 25 == 0:
            log.info("searched %d of %d stocks", len(searched), len(names))
        for it in feed:
            if QUOTE_PAGE.search(it["title"]) or not match.names(symbol, it["title"]):
                continue
            key = item_id(symbol, it["title"], it["source"])
            if key in seen:
                continue
            seen.add(key)
            tags = rule_tags(it["title"], len(match.named(it["title"])))
            new.append({"first_seen": stamp, "symbol": symbol, "id": key, **it, **tags})

    # NSE: deals and the F&O list
    nse_status = {}
    deals: list[dict] = []
    for kind in ("bulk", "block"):
        body = nse(NSE_FILES[kind])
        try:
            got = parse_deals(body, kind) if body else None
        except ValueError as e:
            log.warning("%s", e)
            got = None
        nse_status[kind] = "ok" if got is not None else "failed"
        deals += [d for d in got or [] if d["symbol"] in names]
    old_deals = read_csvs(folder / "deals", _months(now, 1))
    have = {tuple(str(d[c]) for c in DEAL_COLS) for d in old_deals}
    fresh_deals = []
    for d in deals:
        key = tuple(str(d[c]) for c in DEAL_COLS)
        if key not in have:
            have.add(key)
            fresh_deals.append(d)
    append_csv(folder / "deals", fresh_deals, DEAL_COLS, lambda d: d["date"][:7])

    body = nse(NSE_FILES["fo"])
    fo_now = parse_fo(body) if body else None
    nse_status["fo"] = "ok" if fo_now else "failed"
    changes, _ = _fo_entries(folder, fo_now or None, now.date().isoformat())
    for c in changes:
        if c["symbol"] not in names:
            continue
        title = (
            "Joins NSE's futures and options list"
            if c["event"] == "fo_in"
            else "Leaves NSE's futures and options list"
        )
        new.append(
            {
                "first_seen": stamp,
                "published": stamp,
                "symbol": c["symbol"],
                "source": "NSE",
                "site": "nseindia.com",
                "title": title,
                "link": NSE_FILES["fo"],
                "event": "fo",
                "direction": "neutral",
                "serious": False,
                "about": True,
                "tagger": "nse",
                "id": item_id(c["symbol"], title, stamp[:10]),
            }
        )

    # Claude reads the new headlines about a stock (when a key is set)
    tagged, problems = 0, []
    if use_claude:
        per: dict[str, int] = {}
        chosen = []
        for it in sorted(new, key=lambda x: x["published"], reverse=True):
            if it["tagger"] != "rules" or not it["about"]:
                continue
            if per.get(it["symbol"], 0) >= CLAUDE_PER_STOCK or len(chosen) >= CLAUDE_MAX:
                continue
            per[it["symbol"]] = per.get(it["symbol"], 0) + 1
            chosen.append(it)
        tagged, problems = claude_tags(chosen, names, claude_client)
        for p in problems:
            log.warning("%s", p)

    for it in new:
        it["serious"] = int(bool(it["serious"]))
        it["about"] = int(bool(it["about"]))
    append_csv(folder / "archive", new, ARCHIVE_COLS, lambda r: r["first_seen"][:7])

    latest = build_latest(
        archive + new,
        old_deals + fresh_deals,
        names,
        held(wide),
        now,
        fo_since=_fo_entries(folder, None, "")[1],
    )
    latest.update(
        {
            "run_at": stamp,
            "searched_days": span,
            "new": [it["id"] for it in new],
            "tagger": (CLAUDE_MODEL if use_claude and tagged else "rules"),
            "claude": {"tagged": tagged, "problems": problems[:5]} if use_claude else None,
            "sources": {
                "google_news": {
                    "searched": len(searched),
                    "failed": failed,
                    "not_reached": skipped,
                },
                **nse_status,
            },
        }
    )
    (folder / "latest.json").write_text(
        json.dumps(latest, ensure_ascii=False, separators=(",", ":"))
    )
    return latest


def build_latest(
    rows: list[dict],
    deals: list[dict],
    names: dict[str, str],
    holdings: dict[str, list[str]],
    now: datetime,
    fo_since: dict[str, str] | None = None,
) -> dict:
    """The past week for each stock: its latest headlines about it (serious
    ones first among the same day), how many roundups named it, its bulk and
    block deals, and whether it has futures and options."""
    since = (now - timedelta(days=WEEK)).strftime("%Y-%m-%dT%H:%M:%SZ")
    day_since = since[:10]
    stocks: dict[str, dict] = {}
    for s in names:
        stocks[s] = {
            "items": [],
            "roundups": 0,
            "deals": [],
            "counts": {"good": 0, "bad": 0, "serious": 0},
        }
    for r in rows:
        s = r.get("symbol")
        if s not in stocks or r.get("published", "") < since:
            continue
        entry = stocks[s]
        if str(r.get("about", "1")) in ("0", "False", "false"):
            entry["roundups"] += 1
            continue
        serious = str(r.get("serious", "0")) in ("1", "True", "true")
        direction = r.get("direction", "neutral")
        if direction in ("good", "bad"):
            entry["counts"][direction] += 1
        entry["counts"]["serious"] += serious
        entry["items"].append(
            {
                "id": r["id"],
                "t": r["title"],
                "src": r.get("source", ""),
                "site": r.get("site", ""),
                "url": r.get("link", ""),
                "at": r.get("published", ""),
                "seen": r.get("first_seen", ""),
                "ev": r.get("event", "other"),
                "dir": direction,
                "serious": serious,
                "by": r.get("tagger", "rules"),
            }
        )
    for d in deals:
        s = d.get("symbol")
        if s in stocks and str(d.get("date", "")) >= day_since:
            stocks[s]["deals"].append(
                {
                    "date": d["date"],
                    "kind": d["kind"],
                    "client": d["client"],
                    "side": d["side"],
                    "shares": int(float(d["shares"])),
                    "price": float(d["price"]),
                    "value": float(d["value"]),
                }
            )
    for s, entry in stocks.items():
        items = entry["items"]
        items.sort(key=lambda x: (x["at"][:10], x["serious"], x["at"]), reverse=True)
        entry["count"] = len(items)
        entry["items"] = items[:SHOWN_PER_STOCK]
        entry["deals"].sort(key=lambda d: (d["date"], d["value"]), reverse=True)
        if fo_since is not None:
            entry["fo"] = s in fo_since
            if fo_since.get(s):
                entry["fo_since"] = fo_since[s]
        if s in holdings:
            entry["held_by"] = holdings[s]
    return {"week_from": day_since, "stocks": stocks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--out", type=Path, default=ROOT / "live", help="the daily run's folder (default live/)"
    )
    ap.add_argument(
        "--days", type=int, help="days to search back (default: since the last run, 2 to 7)"
    )
    ap.add_argument("--gap", type=float, default=2.0, help="seconds between searches (default 2)")
    ap.add_argument("--max-minutes", type=float, help="stop searching after this long")
    ap.add_argument("--no-claude", action="store_true", help="tag with the word rules only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    latest = collect(
        args.out,
        days=args.days,
        gap=args.gap,
        max_minutes=args.max_minutes,
        use_claude=False if args.no_claude else None,
    )
    g = latest["sources"]["google_news"]
    stocks = latest["stocks"]
    new = set(latest["new"])
    serious = [
        (s, it["t"])
        for s, e in stocks.items()
        for it in e["items"]
        if it["serious"] and it["id"] in new
    ]
    src = latest["sources"]
    print(
        f"news: searched {g['searched']} stocks over {latest['searched_days']} days, "
        f"{len(latest['new'])} new headlines, {sum(e['count'] for e in stocks.values())} about a "
        f"stock this week, {len(serious)} new serious; tags by {latest['tagger']}; "
        f"bulk deals {src['bulk']}, block deals {src['block']}, F&O list {src['fo']}"
    )
    for s, t in serious[:20]:
        print(f"  serious: {s}: {t}")
    if g["failed"]:
        failed = ", ".join(g["failed"][:20])
        print(f"::warning::Google News did not answer for {len(g['failed'])} stocks: {failed}")
    if g["not_reached"]:
        print(
            f"::warning::Out of time before {len(g['not_reached'])} stocks; the next run has them."
        )
    # a run that found nothing at all failed
    return 1 if g["searched"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
