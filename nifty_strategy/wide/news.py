"""News on the stocks the dashboard shows, collected once a day. It is shown
on the dashboard and sent as alerts; the momentum book, the machine-learned
ranking and the paper accounts do not trade on it.

    python -m nifty_strategy.wide.news [--out live] [--days N] [--max-minutes M]
        [--gap SECONDS] [--no-claude]

Sources:

* Google News: one search per stock for its name and usual short names in
  Indian English news (``TERMS``), keeping the headlines that name it (not
  another company of the same name, a quote or price page, a video, an old
  page under a new date or a site abroad); a busy stock's search, which
  Google News cuts at 100 items, again a day at a time;
* NSE's closing prices (wide/stocks/prices.csv, written by the step before):
  a stock's fall of 10% or more in a day, serious news even when no headline
  tells of it;
* NSE's company announcements of each day searched (the an*.txt file in
  NSE's daily PR zip): the few that report bad news of the kinds tested in
  ``filings`` (a default, insolvency, a raid, fraud, a regulator's order, a
  top executive or the auditor leaving and the like), shown as serious, and
  the notable others (an order, a deal, results, a fund-raise, a rating, a
  change at the top, a press release), shown beside the headlines, so the
  main events of a company show even on a day Google News does not answer;
* NSE's bulk and block deals of the last trading day (content/equities/
  bulk.csv and block.csv on nsearchives.nseindia.com);
* NSE's list of stocks with futures and options (content/fo/fo_mktlots.csv):
  a stock that joins or leaves it.

Each headline gets an event type (results, an order, a deal, a rating, a
regulator, a court, management, a pledge, a fund-raise, a dividend or split,
F&O, a price move, or other), a direction (good, bad or neutral), and a
"serious" mark for bad news of the kinds that have hit stocks hard: fraud, a
default or insolvency, a raid or a regulator's order, a pledge, a top
executive or auditor leaving, a lower circuit or a fall of 10% or more in a
day (a fraud on a bank's customers, a cyber attack or a case against an
employee is bad news, not serious). Headlines that list many stocks (market
roundups) are kept, as mentions. Word rules tag every headline; with
ANTHROPIC_API_KEY set, Claude reads the new ones instead (``CLAUDE_MODEL``),
and the rules stay for the rest. The headlines that tell one story are
grouped (``stories``), so a story shows once with how many reports told it.

Writes OUT/wide/news/:

* ``latest.json``: the past week in short, for the dashboard and the alerts:
  for each stock its counts, F&O status and serious stories (a holding's
  first stories too), with what this run added;
* ``stocks/SYMBOL.json``: a stock's past week, for its page: its latest
  stories, its bulk and block deals and its F&O changes;
* ``archive/YYYY-MM.csv``: every headline the first time it was seen, with
  its tags, never rewritten, so a forward test can use it later;
* ``deals/YYYY-MM.csv``: the bulk and block deals in those stocks;
* ``fo.csv``: the F&O list as last seen, to spot a stock joining it.

The files are written at the end of the run, each whole or not at all, so a
run that fails or is stopped midway leaves the last run's, and the next run
finds the same news anew.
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
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlencode, urlparse

from . import filings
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
SHOWN_PER_STOCK = 10  # stories about a stock on its page (roundups are counted)
TOP_FOR_HELD = 3  # a holding's first stories in latest.json (with every serious one)
SEEN_DAYS = 14  # a headline seen this recently is not new
FRESH_DAYS = 4  # serious news published longer ago than this is shown, not sent
GIVE_UP = 5  # Google News failing for this many stocks in a row is a block: wait, then stop
COOL_DOWN = 150  # seconds to wait, once a run, before trying Google News again
BIG_FALL = 0.10  # a fall of this much in a day at NSE's close is serious news
PRICES = "NSE prices"  # the source of the falls
FILINGS_SECONDS = 240  # at most this long on NSE's announcement files
FULL = 100  # Google News gives at most this many items a search
BY_DAY_MAX = 90  # searches a run spends on reading full searches a day at a time
EMPTY_RUN = 20  # this many searches answered, all without a single item, are no answer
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
    "kinds",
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
    "BDL": ["Bharat Dynamics", "BDL"],
    "BEL": ["Bharat Electronics", "BEL"],
    "BHARTIARTL": ["Bharti Airtel", "Airtel"],
    "BHEL": ["Bharat Heavy Electricals", "BHEL"],
    "BOSCHLTD": ["Bosch Ltd", "Bosch Limited", "Bosch India"],
    "BPCL": ["Bharat Petroleum", "BPCL"],
    "BRITANNIA": ["Britannia"],
    "BSE": ["BSE Ltd", "BSE Limited", "BSE shares", "BSE share", "BSE stock"],
    "CDSL": ["Central Depository Services", "CDSL"],
    "CGCL": ["Capri Global"],
    "CGPOWER": ["CG Power"],
    "CHENNPETRO": ["Chennai Petroleum", "CPCL"],
    "CHOLAFIN": ["Cholamandalam Investment", "Cholamandalam Finance", "Chola Finance"],
    "CUPID": [
        "Cupid Ltd",
        "Cupid Limited",
        "Cupid shares",
        "Cupid share",
        "Cupid stock",
    ],
    "DIVISLAB": ["Divi's Laboratories", "Divi's Labs", "Divi's Lab", "Divis Lab"],
    "DIXON": ["Dixon Technologies", "Dixon Tech"],
    "DMART": ["Avenue Supermarts", "DMart", "D-Mart"],
    "DRREDDY": ["Dr Reddy's", "Dr. Reddy's", "Dr Reddys"],
    "EICHERMOT": ["Eicher Motors", "Royal Enfield"],
    "ENRIN": ["Siemens Energy India"],
    "ETERNAL": [
        "Eternal Ltd",
        "Eternal Limited",
        "Eternal shares",
        "Eternal share",
        "Zomato",
    ],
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
    "INDIGO": ["IndiGo", "InterGlobe Aviation", "InterGlobe", "Indigo"],  # "Indigo": SHARED
    "IOC": ["Indian Oil", "IOCL"],
    "ITC": ["ITC"],
    "JIOFIN": ["Jio Financial"],
    "KALYANKJIL": ["Kalyan Jewellers"],
    "KAYNES": ["Kaynes"],
    "KEI": ["KEI Industries"],
    "KOTAKBANK": ["Kotak Mahindra Bank", "Kotak Bank"],
    "LENSKART": ["Lenskart"],
    "LICHSGFIN": ["LIC Housing"],
    "LICI": ["Life Insurance Corporation", "LIC shares", "LIC share", "LIC stock"],
    "LODHA": [
        "Lodha Developers",
        "Macrotech Developers",
        "Macrotech",
        "Lodha Group",
        "Lodha shares",
        "Lodha share",
        "Lodha stock",
    ],
    "LT": ["Larsen & Toubro", "Larsen and Toubro", "L&T"],
    "LTM": ["LTIMindtree", "LTI Mindtree", "LTM Ltd", "LTM Limited", "LTM shares"],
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
    "NAM-INDIA": [
        "Nippon Life India Asset",
        "Nippon Life India AMC",
        "Nippon Life AMC",
    ],
    "NATIONALUM": ["National Aluminium", "Nalco", "NALCO"],
    "NAUKRI": ["Info Edge", "Naukri"],
    "NAVINFLUOR": ["Navin Fluorine"],
    "NETWEB": ["Netweb"],
    "NYKAA": ["Nykaa", "FSN E-Commerce"],
    "OFSS": ["Oracle Financial Services", "OFSS"],
    "OLAELEC": ["Ola Electric"],
    "ONGC": ["ONGC", "Oil and Natural Gas Corporation", "Oil & Natural Gas"],
    "PARAS": ["Paras Defence"],
    "PATANJALI": ["Patanjali Foods"],
    "PAYTM": ["Paytm", "One 97 Communications"],
    "PFC": ["Power Finance Corporation", "Power Finance Corp", "PFC"],
    "PIDILITIND": ["Pidilite"],
    "PNB": ["Punjab National Bank", "PNB"],
    "POLICYBZR": ["PB Fintech", "Policybazaar"],
    "POLYCAB": ["Polycab"],
    "POWERGRID": [
        "Power Grid Corporation",
        "Power Grid Corp",
        "Powergrid",
        "Power Grid shares",
    ],
    "POWERINDIA": ["Hitachi Energy India"],
    "RADICO": ["Radico Khaitan", "Radico"],
    "RATNAVEER": ["Ratnaveer"],
    "RECLTD": ["REC Ltd", "REC Limited", "REC shares", "REC share"],
    "RELIANCE": [
        "Reliance Industries",
        "RIL",
        "Reliance Jio",
        "Jio Platforms",
        "Reliance Retail",
    ],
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
    "TORNTPHARM": ["Torrent Pharma", "Torrent Pharmaceuticals"],
    "TRENT": [
        "Trent Ltd",
        "Trent Limited",
        "Trent shares",
        "Trent share",
        "Trent stock",
        "Zudio",
    ],
    "TVSMOTOR": ["TVS Motor"],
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
    "DLF": ["DLF Golf"],  # its golf course, where the Indian Open is played
    "BANKINDIA": [
        "State Bank of India",
        "Reserve Bank of India",
        "Central Bank of India",
        "Union Bank of India",
        "Export-Import Bank of India",
        "Small Industries Development Bank of India",
        "Industrial Development Bank of India",
    ],
    "BHARTIARTL": [
        "Airtel Africa",
        "Bharti Hexacom",
        *(  # Airtel Africa's own companies
            f"Airtel {c}"
            for c in (
                "Nigeria Uganda Kenya Tanzania Zambia Malawi Rwanda Congo DRC Gabon Chad Niger "
                "Madagascar Seychelles Money"
            ).split()
        ),
        "Airtel Mobile Commerce",
    ],
    # the two exchanges together: "NSE & BSE Stock Screener"
    "BSE": [
        "NSE & BSE",
        "NSE and BSE",
        "NSE/BSE",
        "NSE, BSE",
        "BSE & NSE",
        "BSE and NSE",
        "BSE/NSE",
    ],
    "GLENMARK": ["Glenmark Life Sciences"],
    # and the country's banks: "3 Indian Bank Stocks Built To Handle Rising Cyber Costs"
    "INDIANB": ["South Indian Bank", "Indian banks", "Indian bank stocks"],
    "INDIGO": ["Indigo Paints"],
    "INFY": ["Infosys Theater", "Infosys Theatre"],  # at Madison Square Garden
    "ITC": ["ITC Hotels"],
    "LICI": ["LIC Housing"],
    "LT": ["L&T Finance", "L&T Technology", "L&T Tech", "L&T Infotech", "L&T Mutual"],
    "M&M": ["M&M Financial", "M&M Fin", "M&M'S"],  # M&M'S in capitals: the sweets
    "MOTHERSON": ["Motherson Sumi Wiring", "Motherson Wiring"],
    "NMDC": ["NMDC Steel"],
    "NTPC": ["NTPC Green", "NTPC Renewable"],
    "PNB": ["PNB Housing", "PNB Gilts", "PNB MetLife", "PNB banka"],
    "POWERGRID": ["Northern Powergrid"],  # Britain's
    "SOLARINDS": ["Saatvik Solar Industries"],
    "SBIN": [
        "SBI Life",
        "SBI Card",
        "SBI Mutual",
        "SBI MF",
        "SBI Funds",
        "SBI General",
        "SBI Securities",
        *("SBI Sec", "SBI Caps", "SBICAPS", "SBI Capital Markets"),  # its brokers and bankers
        "SBI Pension Fund",
        "SBI Foundation",
        "SBI Research",  # its economists on the economy
    ],
    "SUNPHARMA": ["Sun Pharma Advanced"],
    "TITAN": [
        *("Titan Intech", "Titan Biotech", "Titan Securities", "Titan Machinery"),
        *("Titan Acquisition", "Titan International", "Titan Cement", "Titan Mining"),
    ],
    "TMCV": ["Tata Motors Passenger", "Tata Motors PV"],
    "UNIONBANK": ["City Union Bank"],
    "VEDL": [
        "Vedanta Aluminium",
        "Vedanta Aluminum",
        "Vedanta Oil & Gas",
        "Vedanta Oil and Gas",
        "Vedanta Oil",
        "Vedanta Power",
        "Vedanta Iron",
        "Vedanta Steel",
        "Vedanta Kalinga Lancers",  # a hockey team
    ],
    "WAAREEENER": ["Waaree Renewable", "Waaree RTL"],
    "ZYDUSLIFE": ["Zydus Wellness"],
}

# Headlines about another company or thing of the same name: skipped whole.
ELSEWHERE = {
    "BDL": ["Fortinet", "FortiGate"],  # a product code
    "BEL": ["BEL 20", "BEL20", "Belgium", "Belgian"],  # Brussels' index
    # Airtel Africa's companies before their regulators and rivals: "NCC grants Airtel approval
    # to acquire 20MHz NTEL spectrum" (not NCC Ltd in "Stocks to watch: Airtel, NCC")
    "BHARTIARTL": [
        *("ntel", "MTN", "NATCOM", "Mafab"),
        re.compile(r"(?-i:\bNCC\b)(?:'s)?\s+(?:final\s+)?(?:approv\w*|nods?|grants?|clears?)\b"),
    ],
    "BHEL": ["bhel puri", "bhel-puri", "bhelpuri"],  # a snack
    "HAL": [
        *("HALO Technologies", "Halliburton", "HAL Holding"),
        # its football club's matches: "National United SC vs Hindustan Aeronautics Limited"
        re.compile(r"(?-i:\b[SF]C\b)\s+vs?\.?\s|\svs?\.?\s+.{0,40}(?-i:\b[SF]C\b)"),
    ],
    "HINDUNILVR": ["Hull"],  # Hull City: "HUL v LIV"
    # the country's hotels and oil companies, not the company's: "Domestic travel cushions Indian
    # hotels from global headwinds", "Indian oil companies face rising debt risks in FY27"
    "INDHOTEL": [
        re.compile(r"(?-i:\bIndian hotels\b)|\bIndian hotels? (industry|sector|market)\b")
    ],
    "IOC": [
        re.compile(
            r"\bIndian oil (companies|firms|refiners|importers|imports|demand|consumption|sector|"
            r"industry|majors|PSUs|marketing companies|retailers)\b"
        )
    ],
    "KAYNES": ["Seven Deadly Sins", "Meliodas"],  # a game's hero
    # ITC in GST news is the input tax credit
    "ITC": [
        "input tax credit",
        "GSTAT",
        "GSTR",
        "GST ITC",
        "Rule 37A",
        "claim ITC",
        "claiming ITC",
        "reclaiming ITC",
        "losing ITC",
        "ITC claim",
        "ITC reversal",
        "reverse ITC",
        "ITC refund",
        "ITC mismatch",
        "ITC relief",
        "ITC denial",
        "deny ITC",
        "denied ITC",
        "avail ITC",
        "availing ITC",
        "eligible ITC",
        "ineligible ITC",
        "blocked ITC",
        "ITC blocked",
        "ITC blocking",
        "blocking of ITC",
        "unutilised ITC",
        "unutilized ITC",
        # the hotels of ITC Hotels, a company of its own: "ITC Narmada Ahmedabad Appoints New
        # Executive Chef", "Exporters' Meet at ITC Royal Bengal"
        re.compile(
            r"(?-i:\bITC\s+(Narmada|Royal Bengal|Maratha|Maurya|Mughal|Sonar|Windsor|Gardenia|"
            r"Kohenur|Kakatiya|Rajputana|Ratnadipa|Grand\s+[A-Z]\w+))\b"
        ),
        # GST news that does not name the company
        re.compile(
            r"^(?!.*\b(ITC('s|\s+(Ltd|Limited|shares?|stock))|cigarettes?|FMCG|Sanjiv\s+Puri)\b)"
            r".*\bGST\b"
        ),
    ],
    "LUPIN": [
        *("Lupin III", "Lupin the Third", "Lupin the 3rd", "Arsène Lupin", "Arsene Lupin"),
        *("Divorced Singles", "Dolsing"),  # a Korean show's
    ],
    "MARICO": ["Marico Bangladesh"],
    "NTPC": [
        "RRB NTPC",
        "NTPC UG",
        "NTPC Graduate",
        "NTPC CBT",
        "NTPC Admit Card",
        "NTPC Answer Key",
        "NTPC Exam",
        "NTPC Result",
        "RRB",  # the railways' exams for clerks ("NTPC" posts)
    ],
    "PNB": ["Philippine National Bank", "Permodalan Nasional", "PNB Holdings", "Malaysia"],
    "SAIL": ["SailPoint"],
    # Japan's SBI Holdings and Ukraine's State Bureau of Investigation; its economists' reports on
    # the economy ("India's Limited AI Exposure May Turn Into Market Advantage, SBI Report Says")
    "SBIN": [
        *("SBI Holdings", "SBI Shinsei", "Evernorth", "XRP", "Zelensky", "Kyiv"),
        re.compile(r"(?-i:\bRipple\b)"),  # not "a ripple effect"
        *("SBI Report", "SBI Ecowrap"),
    ],
    # tax collected at source
    "TCS": [
        "TDS, TCS",
        "TDS and TCS",
        "TDS/TCS",
        "TDS & TCS",
        "TCS deposit",
        "tax collected at source",
        # the races it gives its name to
        "TCS World 10K",
        "TCS London Marathon",
        "TCS New York City Marathon",
        "TCS NYC Marathon",
        "TCS Amsterdam Marathon",
        "TCS Sydney Marathon",
        "TCS Toronto Waterfront Marathon",
    ],  # fmt: skip
    # the chess tournaments and the race it gives its name to
    "TATASTEEL": [
        *("Tata Steel Chess", "Tata Steel Masters", "Tata Steel Challengers"),
        *("Tata Steel World 25K", "Tata Steel 25K"),
    ],
    "TECHM": ["Global Chess League"],
    "TITAN": ["OceanGate", "submersible", "Saturn", "Tech Titan"],
    "TRENT": [
        *("Severn Trent", "Trent Boult", "Stoke-on-Trent", "Burton-on-Trent", "Nottingham"),
        *("Alexander-Arnold", "Trent Bridge", "River Trent", "Reznor"),
    ],
    "UNIONBANK": [
        *("Union Bank of Nigeria", "EFCC", "Nigeria", "Naira", "Arik Air"),
        *("Union Bank Report", "Union Bank of India Report"),  # its economists' reports
    ],
}

# Names that are also words, searched for only with "Ltd" or "shares" (the bare word would fill
# a search with Valentine's Day and Saturn's moon): written as they are, they count in a
# headline about business ("Multibagger Cupid jumps 8% ahead of F&O entry", "Eternal gets Rs
# 98.51 crore GST demand"), not elsewhere ("Cupid's arrow", "the eternal question").
WORD_NAMES = {
    "CUPID": "Cupid",
    "TITAN": "Titan",
    "TRENT": "Trent",
    "ETERNAL": "Eternal",
    "LODHA": "Lodha",
}
BUSINESS = re.compile(
    r"₹|\b(shares?|stocks?|scrip|Sensex|Nifty|NSE|BSE|F&O|circuits?|multibaggers?|brokerages?|"
    r"target price|price target|m-?cap|market cap\w*|Q[1-4]|FY\s?'?\d\d|results|revenue|profits?|"
    r"EBITDA|PAT|margins?|earnings|guidance|crores?|cr|lakhs?|Rs|INR|GST|tax|IPO|stake|dividends?|"
    r"ratings?|top gainers?|top losers?)\b|"
    r"\b(jump|surg|soar|rall|gain|ris|rose|climb|slip|fall|fell|drop|declin|plung|crash|tank|"
    r"slump|slid|sink|sank|tumbl)\w*\s+(\w+\s+){0,2}\d+(\.\d+)?\s?(%|per ?cent)",
    re.I,
)

# A name that two of the stocks have: "Tata Motors" is Tata Motors Ltd (TMCV), the trucks and
# buses, and Tata Motors Passenger Vehicles (TMPV), the cars and Jaguar Land Rover. A headline
# that calls one of them only "Tata Motors" is about the cars one when it tells of cars and
# not of trucks or buses ("Tata Motors to launch 1st 3-row Safari EV"), and about the other
# one otherwise. The first one's search finds these headlines for both.
SPLIT_NAMES = {"Tata Motors": ("TMCV", "TMPV")}
_CARS = re.compile(
    r"\b(cars?|SUVs?|hatchbacks?|sedans?|passenger\s+(vehicles?|cars?)|(?-i:PVs?|EVs?)|JLR|"
    r"Jaguar|Land\s+Rover|Range\s+Rover|Shailesh\s+Chandra|"
    r"(?-i:Nexon|Harrier|Safari|Sierra|Curvv|Avinya|Altroz|Tiago|Tigor))\b",
    re.I,
)
_TRUCKS = re.compile(
    r"\b(trucks?|bus|buses|(?-i:CVs?|SCVs?|LCVs?|MHCVs?|M&HCVs?)|commercial\s+vehicles?|"
    r"tippers?|lorr(y|ies)|Iveco|Girish\s+Wagh|(?-i:Ace|Intra|Yodha|Prima|Signa|Winger))\b",
    re.I,
)


def tells_of_cars(text: str) -> bool:
    """A headline about cars, not about trucks or buses (``SPLIT_NAMES``)."""
    return bool(_CARS.search(text)) and not _TRUCKS.search(text)


# Terms that match only as written: "Indian Bank" but not "a major Indian bank", "IndiGo"
# (written otherwise it is SHARED), "Lupin" but not the plant.
CASED = {"Indian Bank", "Union Bank", "IndiGo", "Lupin"}

# Names that other things share: SBI (the bureaus of investigation of Ukraine and of US
# states, Japan's SBI Holdings), HAL (Halliburton, HAL 9000), BEL (Belgium's country code),
# PFC, HUL and UPL (football clubs and leagues), ITC (the US International Trade
# Commission), DLF (Dynasty League Football), BDL (Lebanon's central bank), CPCL (a school's
# team), PNB (banks in the Philippines and Malaysia), M&M (the sweets), Britannia (British
# hotels, ships and bridges), Redington (American towns and schools), Union Bank (banks in
# Nigeria and Bangladesh) and Indigo (the colour, hotels, apps). A headline that names a
# stock by these alone is taken as the stock's when it shows that it means the Indian
# company (``confirmed``).
SHARED = {
    *("SBI", "HAL", "BEL", "PFC", "HUL", "UPL", "ITC", "DLF", "BDL", "CPCL", "PNB", "M&M"),
    *("Britannia", "Redington", "Union Bank", "Indigo"),
}
# Words that place a headline in India: its money, fiscal years, markets, regulators, states
# and cities.
INDIA = re.compile(
    r"₹|\bRs\.?\s?\d|\bINR\b|\b(crores?|lakhs?|rupees?)\b|\bIndia(n|ns|'s)?\b|"
    r"\b(FY\s?'?\d\d|Q[1-4]\s?FY|Govt|UPI|PSBs?|NPAs?|MSMEs?)\b|"
    r"\b(NSE|BSE|Sensex|Nifty|SEBI|RBI|PSUs?|Navratna|Maharatna|Miniratna|Dalal Street|D-Street|"
    r"Lok Sabha|Rajya Sabha|Delhi|Mumbai|Bengaluru|Bangalore|Chennai|Kolkata|Hyderabad|Pune|"
    r"Ahmedabad|Gurugram|Gurgaon|Noida|Kochi|Lucknow|Patna|Jaipur|Bhubaneswar|Visakhapatnam|"
    r"Nagpur|Indore|Bhopal|Surat|Vadodara|Odisha|Gujarat|Maharashtra|Karnataka|Kerala|"
    r"Tamil Nadu|Telangana|Andhra Pradesh|Bihar|Rajasthan|Punjab|Haryana|Uttar Pradesh|Assam|"
    r"West Bengal|Jharkhand|Chhattisgarh|Madhya Pradesh|Goa|Uttarakhand|Himachal|Sikkim)\b",
    re.I,
)

# A ticker on another exchange ("NASDAQ:SAIL", "ASX:HAL") is not the NSE stock.
FOREIGN_TICKER = re.compile(
    r"\b(NASDAQ|NYSE|ASX|TSX|TSXV|LSE|LON|DSE|SGX|HKEX|HKG|TSE|TYO|KRX|NZX|JSE|OTC|OTCMKTS)\s*:"
    r"\s*[A-Z0-9.-]+"
)

# Sources left out: videos, reposts and posts, sites that put old pages under new dates, and sites
# whose pages on Indian stocks are written by machine from the day's prices ("X climbs
# Wednesday, outperforms competitors", "X Share Price Today: 5.08% Drop and Valuation View").
SKIP_SITES = {
    "youtube.com",
    "youtu.be",
    "m.youtube.com",
    "linkedin.com",
    # posts on social networks
    "facebook.com",
    "m.facebook.com",
    "instagram.com",
    "x.com",
    "twitter.com",
    "threads.net",
    "threads.com",
    "reddit.com",
    "steady.page",
    "scanx.trade",
    "bfsi.eletsonline.com",
    "multibagg.ai",
    "marketsmojo.com",
    "univest.in",
    "marketwatch.com",
    "news.jkn.co.kr",
    "lsbr.uk",
    "ad-hoc-news.de",
    "fourweekmba.com",
    "equitymaster.com",
    "simplywall.st",
    "stockinvest.us",
    "news.stocktradersdaily.com",
    "newsbreak.com",
    # sports, betting and flight pages
    "football.com",
    "maxpreps.com",
    "transfermarkt.com",
    "besoccer.com",
    "judoinside.com",
    "dynastyleaguefootball.com",
    "flightradar24.com",
    # car and bike model pages and directories of companies
    "cartrade.com",
    "cardekho.com",
    "yespress.io",
    "envantermedya.com",
}
# Pages of those sites shared through another that hides them (a link posted on X, which
# Google lists as "Howl.Link") still end with the site's name, or are an X post or profile:
# "Suzlon Share (SUZLON): ₹24.70 of Debt in 2020, 19 Paise Now - FourWeekMBA",
# "Best Dubs of 2026 [Poppy Playtime, Indigo Park Comic Dub Compilation] - YouTube",
# "Electric Indigo Workshop (@WorkshopIndigo) on X".
SKIPPED_PAGE = re.compile(
    r"\s[-|\u2013\u2014]\s*(YouTube|LinkedIn|Facebook|Instagram|Threads|Reddit|ScanX|"
    r"Multibagg( AI)?|Markets ?Mojo|Univest|MarketWatch|Equitymaster|Simply Wall St( News)?|"
    r"StockInvest\.us|Stock Traders Daily|NewsBreak|FourWeekMBA|CarTrade|CarDekho)\s*$|"
    r"\(@\w+\)\s*(on X\b|/ X\s*$)|\s/ X\s*$|:\s*r/\w+\s*$|"
    # a newspaper from abroad on a newsstand's site: "Adrian Perera joins Union Bank Board | Daily
    # FT - newspaper" (Sri Lanka's)
    r"\|\s*(Daily FT|Daily Mirror|Ceylon Today|The Island|Sunday Observer|The Sunday Times|Dawn|"
    r"The Nation|Business Recorder|The Express Tribune|The Star|New Straits Times|The Edge|"
    r"Khaleej Times|Gulf News|The Daily Star|The Kathmandu Post|The Himalayan Times)"
    r"\s*-\s*newspaper\s*$",
    re.I,
)
# Forums that carry news beside their members' own posts, which are left out: "Life with my
# Maruti XL6 MT: Road trip with parents", "Royal Enfield Himalayan 440 vs 450: What's your
# choice?" (not "Tata Motors PV annual sales cross 7 lakh units for the first time").
FORUMS = {"team-bhp.com"}
_FIRST_PERSON = re.compile(r"\b(?:my|your)\b|(?-i:\bI\b)", re.I)
# Sites in these countries write about their own banks and firms of the same name
# (Union Bank in Nigeria and Sri Lanka, PNB in the Philippines, Latvia and Malaysia, SBI in
# Ukraine, UPL in Uganda).
FOREIGN_TLDS = {
    "pk",
    "ng",
    "lk",
    "lv",
    "ph",
    "my",
    "ca",
    "au",
    "jp",
    "bd",
    "np",
    "za",
    "ke",
    "gh",
    "nz",
    "ua",
    "ug",
}


def skip_site(site: str) -> bool:
    site = (site or "").lower().split(":")[0]
    return site in SKIP_SITES or site.rsplit(".", 1)[-1] in FOREIGN_TLDS


def forum_post(title: str, site: str) -> bool:
    """A member's own post on a forum (``FORUMS``): written in the first person."""
    return (site or "").lower().split(":")[0] in FORUMS and bool(_FIRST_PERSON.search(title))


_QUARTER = re.compile(r"\bQ([1-4])\s*FY\s*'?(\d{2}|\d{4})\b", re.I)
_FY_RESULTS = re.compile(
    r"\bFY\s*'?(\d{2})\b[^.]{0,30}\b(results?|net profit|profit|PAT|revenue|earnings)\b",
    re.I,
)
_MONTH_QUARTER = re.compile(
    r"\b(March|Mar|June|Jun|September|Sept|Sep|December|Dec)[- ]quarter\b", re.I
)
_QUARTER_END = {"mar": 3, "jun": 6, "sep": 9, "dec": 12}
STALE_DAYS = 100  # results news this long after the quarter ended is an old story


def stale(title: str, published: str) -> bool:
    """News of a quarter's results long after it ended: a republished old
    page ("Q1FY27 results" in December, "BHEL tanks on weak March quarter
    earnings" in December)."""
    try:
        when = datetime.fromisoformat(published.replace("Z", "+00:00")).date()
    except (AttributeError, ValueError):
        return False
    ends = []
    for m in _QUARTER.finditer(title):
        q, fy = int(m.group(1)), int(m.group(2)) % 100 + 2000
        month = {1: 6, 2: 9, 3: 12, 4: 3}[q]
        ends.append(date(fy - 1 if q < 4 else fy, month, 30 if month in (6, 9) else 31))
    for m in _FY_RESULTS.finditer(title):
        ends.append(date(int(m.group(1)) + 2000, 3, 31))
    for m in _MONTH_QUARTER.finditer(title):
        month = _QUARTER_END[m.group(1)[:3].lower()]
        year = when.year if month <= when.month else when.year - 1
        ends.append(date(year, month, 30 if month in (6, 9) else 31))
    return bool(ends) and (when - max(ends)).days > STALE_DAYS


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


# letters with accents as the plain letter, one for one: "Nestlé India" is "Nestle India"
_LATIN = "àáâãäåèéêëìíîïòóôõöùúûüçñýÿ"
_ACCENTS = str.maketrans({c: unicodedata.normalize("NFD", c)[0] for c in _LATIN + _LATIN.upper()})


def _as_read(text: str) -> str:
    """The text as the rules read it, of the same length: straight quote marks
    and letters without their accents."""
    return (
        text.translate(_ACCENTS)
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def _short(term: str) -> bool:
    """A short name in capitals ("SBI", "L&T"): it matches only as written."""
    return term.isupper() and len(term) <= 6


def _pattern(term: str) -> re.Pattern:
    """A term as a whole word or phrase; capitals only if written in capitals
    (or listed in CASED)."""
    body = r"\s+".join(re.escape(part) for part in term.split())
    flags = 0 if _short(term) or term in CASED else re.I
    return re.compile(rf"(?<![\w&]){body}(?![\w&])", flags)


def in_capitals(title: str) -> bool:
    """Written all in capitals ("GAIL BEVERLEY FAVORS"), so that capitals say
    nothing of what a short name means."""
    letters = _LETTERS.findall(title)
    return len(letters) >= 10 and sum(c.isupper() for c in letters) >= 0.9 * len(letters)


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
        self.elsewhere = {
            s: re.compile(
                "|".join(  # whole words: "Hull", not "hullabaloo"
                    p.pattern if isinstance(p, re.Pattern) else rf"(?<!\w){re.escape(p)}(?!\w)"
                    for p in ELSEWHERE[s]
                ),  # fmt: skip
                re.I,
            )
            for s in self.terms
            if s in ELSEWHERE
        }
        self.words = {
            s: re.compile(rf"(?<![\w&]){re.escape(WORD_NAMES[s])}(?![\w&])")
            for s in self.terms
            if s in WORD_NAMES
        }
        # a name two stocks have (SPLIT_NAMES): for each, the name, and whether it means
        # the stock in a headline about cars; and the stock whose search finds the other's
        self.split: dict[str, tuple[str, re.Pattern, bool]] = {}
        self.also: dict[str, list[str]] = {}
        for name, (other, cars) in SPLIT_NAMES.items():
            for s, about_cars in ((other, False), (cars, True)):
                if s in self.terms:
                    self.split[s] = (name, _pattern(name), about_cars)
            if other in self.terms and cars in self.terms:
                self.also[other] = [cars]

    def _plain(self, symbol: str, title: str) -> str | None:
        """The headline with other exchanges' tickers and the other companies
        of the stock's name taken out; None if it is about another thing of
        the same name (``ELSEWHERE``)."""
        text = FOREIGN_TICKER.sub(" ", _as_read(title))
        if symbol in self.elsewhere and self.elsewhere[symbol].search(text):
            return None
        for other in self.nots.get(symbol, []):
            text = other.sub(" ", text)
        return text

    def _found(self, symbol: str, text: str) -> list[str]:
        """The stock's terms in the text; a name it has with another stock
        (``SPLIT_NAMES``) only in the headlines that mean it."""
        found = [
            t for t, p in zip(self.terms.get(symbol, []), self.patterns.get(symbol, []))
            if p.search(text)
        ]  # fmt: skip
        if symbol in self.split:
            name, pattern, about_cars = self.split[symbol]
            found = [t for t in found if t != name]
            if tells_of_cars(text) == about_cars and pattern.search(text):
                found.append(name)
        return found

    def names(self, symbol: str, title: str) -> bool:
        text = self._plain(symbol, title)
        if text is None:
            return False
        if self._found(symbol, text):
            return True
        word = self.words.get(symbol)  # a name that is also a word: in business news only
        return bool(word and word.search(text) and BUSINESS.search(text))

    def by_shared(self, symbol: str, title: str) -> bool:
        """The headline names the stock only by short names that other things
        share (``SHARED``), or, written all in capitals, only by short capital
        names: whether it means the company is for ``confirmed`` to say."""
        text = self._plain(symbol, title)
        if text is None:
            return False
        caps = in_capitals(title)
        found = self._found(symbol, text)
        return bool(found) and all(t in SHARED or (caps and _short(t)) for t in found)

    def named(self, title: str) -> set[str]:
        return {s for s in self.patterns if self.names(s, title)}

    def as_units(self, symbol: str, title: str) -> str:
        """The headline with the other companies of the stock's name (``NOT``)
        written as "its unit", so that their people at the top are not taken
        for the stock's: "CFOs of Vedanta Oil & Gas and Vedanta Aluminium
        resign"."""
        text = _as_read(title)
        for other in self.nots.get(symbol, []):
            text = other.sub("its unit", text)
        return text

    def spans(self, symbol: str, title: str) -> list[tuple[int, int]]:
        """Where the headline names the stock."""
        text = _as_read(title)  # the same length as the title
        found = list(self.patterns.get(symbol, []))
        if symbol in self.words and BUSINESS.search(text):
            found.append(self.words[symbol])
        if symbol in self.split:  # the name it has with another stock, where it means this one
            name, pattern, about_cars = self.split[symbol]
            if name not in self.terms[symbol] and tells_of_cars(text) == about_cars:
                found.append(pattern)
        return sorted(m.span() for p in found for m in p.finditer(text))


def _any_of(terms: list[str]) -> str:
    """The terms for a search, each once: Google reads "IndiGo" and "Indigo" as one."""
    once = [t for i, t in enumerate(terms) if t.lower() not in map(str.lower, terms[:i])]
    quoted = [f'"{t}"' for t in once]
    return quoted[0] if len(quoted) == 1 else "(" + " OR ".join(quoted) + ")"


def search_query(terms: list[str], days: int) -> str:
    return f"{_any_of(terms)} when:{days}d"


def _google_url(query: str) -> str:
    return GOOGLE + "?" + urlencode({"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})


def search_url(terms: list[str], days: int) -> str:
    return _google_url(search_query(terms, days))


def day_urls(terms: list[str], days: int, now: datetime) -> list[str]:
    """The same search a day at a time, newest first, for a stock whose
    search came back full: Google News gives at most ``FULL`` items, the most
    relevant first, so a busy stock's search leaves some out. Google's days
    run from midnight in California: 8:00 UTC, 7:00 in summer."""
    last = (now - timedelta(hours=7)).date()
    day = (now - timedelta(days=days, hours=8)).date()
    out = []
    while day <= last:
        out.append(_google_url(f"{_any_of(terms)} after:{day} before:{day + timedelta(days=1)}"))
        day += timedelta(days=1)
    return out[::-1]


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
    try:
        return [[c.strip() for c in row] for row in csv.reader(io.StringIO(text)) if row]
    except csv.Error as e:  # a page in its place, say, with a quote left open
        raise ValueError(f"not a CSV file: {e}") from None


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
        # not a vote's result ("Postal Ballot Voting Results", "EGM Vote Result")
        r"\b(Q[1-4]|quarter(ly)?|(?<!vote )(?<!voting )(?<!ballot )(?<!poll )results?|"
        # not the Revenue, the tax department, as a party: "Revenue's appeal dismissed"
        r"earnings|net profit|PAT|EBITDA|revenue(?!'s\s+(appeal|plea|petition|challenge|case))|"
        r"guidance|net loss|"
        r"business update|profit (rises|falls|jumps|drops|surges|declines|grows|slumps|"
        r"plunges|doubles|up|down)|"
        # "Fusion Finance swings to Rs 86.5 crore profit", "Ola Electric slips into loss"
        r"(swings?|swung|turns?|turned|returns?|returned|slips?|slipped)\s+(in)?to\s+(a\s+|the\s+)?"
        r"(net\s+)?([\w₹.,]+\s+){0,3}?(profit|loss))\b",
    ),
    ("deals", r"\b(bulk|block) deals?\b"),
    (
        "order",
        r"\b(bags?|bagged|wins?|won|secures?|secured|receives?|received|grabs?|bag)\b.{0,60}"
        r"\b(orders?|contracts?|deals?|projects?|LoA|LoI|letters? of (award|intent|acceptance)|"
        r"LNTP|(limited\s+)?notices?\s+to\s+proceed)\b|"
        r"\b(gets?|got|lands?|landed|clinch\w*|awarded|signs?|signed|inks?|inked|locks?|locked|"
        r"books|booked)\b.{0,50}"
        r"\b(orders?|contracts?|LoA|LoI|letters? of (award|intent|acceptance)|LNTP|"
        r"(limited\s+)?notices?\s+to\s+proceed)\b|"
        r"\border (win|book|inflows?)s?\b|\bnew orders?\b|\b(L1|L-1|lowest)[- ]bid(der)?s?\b",
    ),
    (
        "regulator",
        r"\b(SEBI|RBI|CCI|DGCA|USFDA|US ?FDA|FDA|CDSCO|DCGI|IRDAI|PFRDA|TRAI|FSSAI|ED|"
        r"Enforcement Directorate|"
        r"CBI|income[- ]tax|I-T department|GST|tax demand|show[- ]cause|penalt(y|ies)|fined|"
        r"ITAT|CESTAT|GSTAT|AAR|AAAR|service tax|tax refunds?|input tax credits?|"
        r"probe|raids?|search operation|warning letter|import alert|Form 483|observations?|"
        r"debarr?ed|blacklist\w*)\b",
    ),
    (
        "court",
        r"\b(court|Supreme Court|High Court|HC|SC(?!\s+(Ventures|Lowy|Johnson))|NCLT|NCLAT|"
        r"tribunal|arbitration|lawsuit|sued|"
        r"litigation|verdict|judgment|FIR|arrest\w*|insolvency|bankruptcy|IBC|winding up|"
        r"class[- ]actions?|lead plaintiffs?|consumer (commission|forum|panel|disputes?)|"
        r"NCDRC|SCDRC|DCDRC|DCDRF|commission (orders?|directs?|asks?|holds?))\b",
    ),
    ("pledge", r"\bpledg\w*|\bencumb\w*"),
    (
        "fundraise",
        r"\b(QIP|qualified institutional|rights issue|fund ?rais\w*|raises? (Rs|₹|INR|\$)|NCDs?|"
        r"debentures?|preferential (issue|allotment)|warrants|OFS|offer for sale|IPO|stake sale)\b",
    ),
    (
        "dividend",
        r"\b(dividends?|bonus|stock split|share split|record date|buy-?backs?|ex-date)\b",
    ),
    (
        "deal",
        r"\b(acquir\w*|(?<!talent )acquisition|merger|merges?|amalgamation|demerger|stake|"
        r"joint venture|JV|takeover|open offer|divest\w*|tie-?up|partnership|MoU|collaborat\w*|"
        r"(take|takes|taking|took|get|gets|buy|buys|acquire|acquires) control)\b|"
        # a deal signed or sized, or two parties' ("Yes Bank-SMBC deal"), not "exits bad deals"
        r"\b(sign|ink|seal|strike|struck|clinch|announc|complet|finali[sz]|enter|clear|approv)\w*"
        r"\b.{0,50}\bdeals?\b|\bdeals? (with|for|worth|to buy|to acquire|to sell)\b|"
        r"\b(crore|cr|bn|billion|million|mn)\b.{0,20}\bdeals?\b|\w[-\u2013]\w+ deals?\b|"
        r"\bdeal (announcement|value|size|talks?)\b",
    ),
    (
        "rating",
        # a broker's upgrade, not a data plan's or a fleet's ("Emkay upgrades IndiGo to Buy")
        r"\b((upgrad|downgrad)\w*\s+(\w+\s+){0,3}?(to|stock|shares?|rating|outlook|target)|"
        r"(rating|outlook|earnings|estimates?) (upgrades?|downgrades?)|"
        r"target price|price target|initiates? coverage|ratings?|"
        r"overweight|underweight|outperform|underperform|buy call|sell call|brokerages?|"
        r"Jefferies|Morgan Stanley|Goldman Sachs|CLSA|Nomura|Macquarie|Motilal Oswal|Citi|"
        r"JPMorgan|UBS|HSBC|Bernstein|Nuvama|CRISIL|ICRA|CARE Ratings|Moody's|Fitch)\b|"
        # a broker's call in brackets: "Broker's Call: Solar Industries (Add)"
        r"\((buy|add|accumulate|hold|sell|reduce|outperform|underperform|neutral|overweight|"
        r"underweight|equal[- ]weight)\)",
    ),
    (
        "management",
        r"\b(CEOs?|CFOs?|COOs?|MD|(?-i:MDs)|managing directors?|chairman|chairperson|"
        r"chief executive|director|"
        r"resign\w*|steps? down|quits?|appoint\w*|auditor|succession|"
        r"leadership (transition|change|rejig|shake-?up|reshuffle)\w*)\b",
    ),
    (
        "price",
        r"\b(upper|lower) circuit\b|\b52-week (high|low)\b|\b(all-time|record) (high|low)\b|"
        r"\b(shares?|stocks?|scrip)\b.{0,40}\b(surg|soar|jump|rall|zoom|gain|ris|rose|climb|"
        r"spurt|rocket|plung|crash|tank|slump|fall|fell|drop|declin|dip|slid|slip|sink|sank|tumbl|"
        r"plummet|crack|div(?:e|es|ed|ing)|skid)\w*|\bprofit[- ]?(booking|taking)\b",
    ),
]
EVENTS = [(name, re.compile(rx, re.I)) for name, rx in EVENTS]
# an order of a tax office, a regulator or a court, not a customer's: "receives GST penalty
# order", "order confirming tax demand", "appellate order dismissing penalties"
LEGAL_ORDER = re.compile(
    r"\b(tax|GST|CGST|SGST|IGST|VAT|excise|customs|penalty|assessment|rectification|appellate|"
    r"adjudicat\w*|attachment|court|tribunal|NCLT|NCLAT|CESTAT|ITAT|SEBI|RBI|regulator\w*|"
    r"interim|stay|arbitral)(\s+(?!and\b|or\b)[\w-]+){0,2}\s+orders?\b|\bdemand orders?\b|"
    r"\borders?\s+(confirming|imposing|levying|raising|setting aside|dismissing|quashing|"
    r"upholding|reducing|with (a )?(tax )?demand|of (tax )?demand)|"
    # one it appeals, or a court's on a merger: "to challenge order in appeal", "Tata Steel
    # Gets Certified Order on Neelachal Merger"
    r"\b(challeng|appeal|contest)\w*\s+(the\s+|this\s+|an?\s+)?orders?\b|\bcertified orders?\b|"
    r"\borders?\s+(on|approving|sanctioning)\s+(the\s+)?(\w+\s+){0,2}?"
    r"(merger|amalgamation|demerger|scheme)",
    re.I,
)
# a change at the top or trouble of the people there, not their word on something else: "Tata
# Power CEO Sees Demand", "SMBC deal to help Yes Bank grow faster: CEO Vinay Tonse" are not news
# of the management
_TOP = (
    r"(CEOs?|CFOs?|COOs?|MD|(?-i:MDs)|managing directors?|chairman|chairperson|"
    r"chief\s+\w+(\s+officer)?|directors?|president|head|auditors?|boss|board)"
)
MANAGEMENT_CHANGE = re.compile(
    r"\b(resign\w*|steps? down|stepping down|step down|quit\w*|appoint\w*|names?|named|elevat\w*|"
    r"promot\w*|takes? (over|charge)|took (over|charge)|assum\w* (charge|office)|joins?|joined|"
    r"exit\w*|leaves?|leaving|ousted|sacked|fired|remov\w*|succession|successors?|succeed\w*|"
    r"superannuat\w*|cessation|ceases?|ceased|retir\w*|re-?designat\w*|tenure|vacat\w*|"
    r"relinquish\w*|bows? out|hires?|hired|ropes? in|roped in|inducts?|inducted|onboard\w*|"
    r"re-?elect\w*|elected|nominat\w*|nominee|independent directors?|auditors?|"
    r"rejig\w*|shake-?up|reshuffle\w*|overhaul\w*|transition|"
    r"probe|investigation|inquiry|allegations?|alleged|accused|charged|arrest\w*|misconduct|"
    r"(new|interim|acting|joint|now|as)\s+(the\s+)?(\w+\s+)?" + _TOP + r"|" + _TOP + r"\s+changes?|"
    r"changes? (of|in|at) (the\s+)?(\w+\s+)?" + _TOP + r")\b",
    re.I,
)
_CASE = {"PAT", "ED", "MD", "FIR", "IBC", "OFS", "IPO", "QIP", "JV", "MoU", "LoA", "HC", "SC"}
# a company's bonds and other debt, whose trading stops before they are repaid
_DEBT = r"(debentures?|bonds?|NCDs?|commercial papers?|CPs?|preference shares)"
# those whose approval is news for a company, not its own board or members
# a cut or a hike in rates or taxes, not in a company's outlook or targets: "RBI rate cut outlook
# boosts banks"
_NOT_RATE = r"(?<!rate )(?<!rates )(?<!repo )(?<!tax )(?<!price )(?<!duty )(?<!GST )(?<!tariff )"
_APPROVERS = (
    r"(SEBI|RBI|CCI|DGCA|US ?FDA|FDA|EMA|CDSCO|DCGI|IRDAI|PFRDA|TRAI|FSSAI|DoT|NCLT|NCLAT|CERC|"
    r"PNGRB|courts?|HC|SC|tribunal|Cabinet|government|govt|Centre|ministry|lenders|CoC|"
    r"creditors|regulators?|authorit(y|ies)|commission|India|US|UK|EU|China|Beijing|Japan|states?)"
)
GOOD = re.compile(
    r"\b(surg\w*|soar\w*|jump\w*|rall(y|ies|ied)|zoom\w*|rises?|rising|rose|"
    r"(?<!hackers )(?<!attackers )(?<!fraudsters )gains?|"  # not "as hackers gain AI tools"
    r"gained(?!\s+(\w+\s+)?access)|"  # not "hackers gained unauthorised access"
    r"climb\w*|spurt\w*|skyrocket\w*|rocket\w*|upper circuit|record high|all-time high|"
    r"52-week highs?|record highs?|all-time highs?|new highs?|fresh highs?|upgrad\w*|beats?|"
    r"(lifetime|multi-?year|\d+-(day|week|month|year)) highs?|"
    r"strong(?![- ]?rooms?\b)|robust|wins?|won|turn(s|ed)?[- ]?around|rebound\w*|"
    # services back, not a threat ("virtual threat to banks resumes")
    r"restored|back online|(resum(e|es|ed|ption)|restart(s|ed|ing)?)\s+([\w,-]+\s+){0,3}?"
    r"(services?|operations?|production|flights?|trading|work|supply|supplies|deliveries|exports?|"
    r"shipments?|plants?|units?)|"
    r"(services?|operations?|production|flights?|trading|work|supply|deliveries|exports?|plants?)"
    r"\s+(\w+\s+){0,2}?(to\s+)?(resum(e|es|ed|ption)|restart(s|ed)?)|top\s+(\w+\s+)?picks?|"
    # a plant or a line started: "Waaree Energies commissions 170 MW Unit 3", "Ather Energy
    # Starts Trial Production At New Factory", "lubricant plant in India has been commissioned"
    r"(?<!yet )(to\s+commission|commissions|commissioned|inaugurat(es?|ed|ing))\s+"
    r"((?!(from|of|on|for|paid|earned|income)\b)[\w₹$.,&'-]+\s+){0,5}?(plants?|units?|lines?|"
    r"capacity|facilit(y|ies)|factor(y|ies)|projects?|complex(es)?|MW|GW|MTPA|KTPA|TPA|"
    r"refiner(y|ies)|smelters?|mills?|kilns?)|"
    r"(plants?|units?|lines?|capacity|facilit(y|ies)|factor(y|ies)|projects?|complex(es)?|"
    r"refiner(y|ies)|smelters?)\s+((in|at|near)\s+([\w.-]+\s+){1,2}?)?((has|have)\s+been\s+|is\s+|"
    r"was\s+|were\s+|to\s+be\s+|will\s+be\s+)?commissioned|"
    r"(?<!yet to )(?<!fails to )(?<!failed to )(?<!unable to )(?<!not )"
    r"(starts?|started|begins?|began|commences?|commenced)\s+((?!(from|of|on|for|wind\w*|shut\w*|"
    r"clos\w*|scal\w*|exit\w*|halt\w*|suspend\w*|cut\w*|reduc\w*|curtail\w*)\b)[\w.-]+\s+){0,4}?"
    r"(production|operations|manufacturing)(?!\s+(cuts?|halts?|loss(es)?|hit|impact|"
    r"disruptions?)\b)|"
    r"(production|manufacturing)\s+((?!(cuts?|halts?|shutdown)\b)\w+\s+){0,2}?(begins|began|"
    r"starts|started|commences|commenced)|"
    # picked for a programme or a project: "Bharat Forge-led consortium selected for India's AMCA
    # fighter programme", "India Confirms Bharat Forge Selection For AMCA"
    r"(?<!not )(?<!n't )(selected|shortlisted|chosen)\s+(as|for|to)\s+([\w'’.,&-]+\s+){0,6}?"
    r"(programmes?|programs?|projects?|contracts?|orders?|tenders?|schemes?|PLI|incentives?|"
    r"partners?|suppliers?|vendors?|developers?|development|prototypes?|bids?|bidders?|"
    r"aircraft|missions?)|(?<!seat )(L1\s+)?selection\s+(for|as)|"
    r"(edges?|edged|inch(es|ed)?)\s+(up|higher)|"
    # its promoters buying its shares: "HFCL promoter group acquires 7 lakh shares"
    # (and named: "Edelweiss Financial Says Rashesh Shah, Promoter, Buys 302,750 Shares", "Reliance
    # promoter entities buy ₹1,360 crore worth of shares", "Sees Promoter Share Purchase")
    r"promoters?(\s+group)?(\s+(entit(y|ies)|members?|HUF))?(,?\s+[\w.&'-]+){0,4}?,?\s+(buys?|"
    r"bought|acquires?|acquired|purchases?|purchased|adds?|added|picks? up|picked up|raises?|"
    r"raised|hikes?|hiked|increases?|increased|ups|upped|lifts?|lifted)\s+(its\s+|their\s+|his\s+|"
    r"her\s+)?([\w,.₹$-]+\s+){0,4}?(worth\s+of\s+)?(more\s+)?(shares|stake|holding)|"
    r"promoters?(\s+group)?\s+(share\s+)?(purchases?|buying)\b|"
    # a broker's call to buy: "Motilal Oswal recommends buying IIFL", "Buy Dixon Technologies;
    # target of Rs 14,900", "Brokerage sets Buy on IndusInd Bank", "its highest target price"
    r"(recommends?|recommended|suggests?|advises?)\s+(buying|to buy|a buy|accumulating|adding)|"
    r"(sets?|maintains?|retains?|reiterates?|keeps?|initiates?\s+(\w+\s+)?with|initiat(es?|ed)|"
    r"sticks?\s+to|stuck\s+to|stays?\s+with|assigns?|gives?|with)\s+(a\s+)?['‘’\"]?"
    r"(buy|outperform|overweight|accumulate|add)(?![\w-])|"
    # "TCS share price: Citi Buy rating" (not "a Buy, Hold or Sell rating")
    r"(?<!or )(?<!, )(buy|outperform|overweight|accumulate)['’\"]?\s+(ratings?|tags?|"
    r"calls?(?!\s+options?))|"
    r"^buy\s+(?!(or|and|now|the|on|rating|call|calls|these|this|stocks?|shares?)\b)(?=\w)|"
    r"highest target|favou?rs|favou?red|better bets?|best bets?|"
    # a drug regulator's inspection closed clean: "plant clears USFDA inspection with zero
    # observations", "gets VAI status from USFDA", "receives FDA Establishment Inspection Report"
    r"(zero|no|nil|without\s+any)\s+([\w.-]+\s+){0,2}?observations?|VAI|voluntary action indicated|"
    r"EIRs?|establishment inspection reports?|(no|without)\s+(any\s+)?regulatory action|"
    r"inspection (is\s+|was\s+)?closed|"
    r"(rating )?watch (with )?positive|"
    r"(outlook|watch)\s+(\w+\s+){0,2}?(to\s+)?(?<!from )['‘’\"]?positive|"
    # its outlook raised, or back to stable: "changes outlook for Vodafone Idea to positive from
    # stable", "outlook changed to stable from negative"
    r"(outlook|watch)\s+([\w&'‘’.-]+\s+){0,5}?to\s+['‘’\"]?(positive|stable['‘’\"]?\s+from\s+"
    r"['‘’\"]?negative)|"
    r"positive outlook|"
    # an approval it gets, not one of its board's or members' ("Waaree Energies approves
    # reclassification of promoter group entity", "Shareholders Approve Articles Change")
    r"(?<!board )(?<!board-)(?<!members )(?<!members' )(?<!shareholders )(?<!shareholders' )"
    r"(?<!shareholder )(approvals?|approved|nods?)|"
    # a win secured, not a loan or debt ("Bajaj Finance Allots ₹1,120 Crore Secured NCDs")
    r"bags?|bagged|(secures?|secured)(?!\s*,?\s+([\w₹$.,'-]+\s+){0,4}?(non-convertible|NCDs?|"
    r"debentures?|bonds?|loans?|creditors?|lenders?|lending|debt|borrowings?|notes|finance|"
    r"financing|(credit|loan)\s+facilit(y|ies))\b)|growth|grows|outperform\w*|overweight|bullish|"
    r"(?<!no )(?<!little )improv(e|es|ed|ing|ement|ements)|"  # "Asset Quality Improves"
    r"top gainers?|doubles|expan\w*|record (profit|revenue|sales|order)\w*|"
    # what lifts it, not a stake another lifts in it ("SMBC to lift Yes Bank stake to 62%")
    r"(?<!fails to )(?<!failed to )(boost(s|ed|ing)?|lift(s|ed)?)(?!\s+([\w'’.-]+\s+){0,3}?stake)|"
    + _NOT_RATE
    + r"(rais|hik|lift)\w*\s+(its\s+|the\s+)?(\w+\s+){0,2}?(targets?|estimates?|guidance)|"
    r"\d+(\.\d+)?\s?(%|per ?cent) upside|(L1|L-1|lowest)[- ]bid(der)?s?|"
    r"(profits?|revenues?|EBITDA|sales|income|PAT|earnings|margins?|volumes?|deposits?|"
    r"advances|loans|AUM|NII|orders?|premiums?|disbursements?|collections?|bookings?|GMV|"
    r"output|production)\s+((is|are|was|were)\s+)?(up|higher)\s+(\w+\s+)?\d+(\.\d+)?"
    r"(?=\s?(%|pc\b|per ?cent|bps|basis points))|"
    r"(gets?|got|lands?|landed|clinch\w*|receiv\w*|locks?|locked|books|booked)\s+"
    r"([\w₹$.,\u2013-]+\s+){0,4}?"
    r"(orders?|contracts?|LoA|LoI|letters? of (award|intent|acceptance)|LNTP|"
    r"(limited\s+)?notices?\s+to\s+proceed)|"
    # a mark its business crosses: "Tata Motors PV annual sales cross 7 lakh units for the first
    # time", "daily order value tops Rs 500 crore", "cybersecurity business crosses $1 billion"
    r"(sales|revenues?|orders?|order (book|value)|AUM|deposits?|profits?|market cap\w*|m-?cap|"
    r"subscribers|users|customers|business|bookings|volumes?|exports|deliveries|pipeline)\s+"
    r"(\w+\s+){0,2}?(cross(es|ed|ing)?|surpass\w*|tops?|topped|hits?|breach\w*)\s+(the\s+)?"
    r"(Rs\.?\s?|₹\s?|US\$\s?|\$\s?|INR\s?)?(\d[\d,.]*\s*(lakh|crores?|cr|million|mn|billion|bn|"
    r"trillion|tn|GW|MW|units|vehicles|cars|customers|users|subscribers|thousand|k)|"
    r"\d{1,3}(,\d{2,3})+)|"
    # a clearance it gets: "GAIL receives environment clearance", "Joint MDs Cleared by RBI"
    r"(gets?|got|receiv\w*|grant\w*|obtain\w*)\s+([\w-]+\s+){0,2}?clearances?|"
    r"(cleared|okayed)\s+by\s+(the\s+)?" + _APPROVERS + r"|"
    r"(snap|snaps|snapped|end|ends|ended|break|breaks|broke)\s+(a\s+)?(\w+[- ]){0,2}?losing "
    r"(streak|run))\b",
    re.I,
)
# an approval by a regulator, a court or a government: "USFDA approves Lupin's generic",
# "Tata Steel receives NCLT order copy approving Neelachal Ispat merger"
APPROVED_BY = re.compile(
    r"\b" + _APPROVERS + r"\s+([\w'-]+\s+){0,3}?(?P<verb>approv(e|es|ing))\b", re.I
)
BAD = re.compile(
    r"\b(plung\w*|crash\w*|tank(s|ed|ing)?|slump\w*|falls?|falling|fell|drops?|dropped|"
    r"declin\w*|dips?|dipped|slid(e|es|ing)?(?!\s*:)|"  # not a results deck: "Q2 FY27 slides:"
    r"slip(s|ped|ping)?|sinks?|sank|tumbl\w*|plummet\w*|crack(s|ed)?|"
    r"(?<!deep )(?<!deep-)div(?:e|es|ed|ing)|skid\w*|pressures?|"
    r"(rating )?watch (with )?negative|"
    r"(outlook|watch)\s+(\w+\s+){0,2}?(to\s+)?(?<!from )['‘’\"]?negative|"
    # its outlook lowered, or down to stable: "revises France's outlook from 'stable' to
    # 'negative'", "outlook on Tata Motors to stable from positive"
    r"(outlook|watch)\s+([\w&'‘’.-]+\s+){0,5}?to\s+['‘’\"]?(negative|stable['‘’\"]?\s+from\s+"
    r"['‘’\"]?positive)|"
    r"negative outlook|"
    r"lower circuit|52-week lows?|all-time lows?|new lows?|fresh lows?|downgrad\w*|"
    r"(record|lifetime|multi-?year|\d+-(day|week|month|year)) lows?|"
    r"worr(y|ies|ied)\s+(investors|markets?|the street|analysts)|spook(s|ed)?|rattl(es|ed)|"
    r"jolt(s|ed)?|batter(ed|ing)|hammer(ed|ing)|pummel\w*|bruised|beaten[- ]down|rout|"
    r"lags?|lagged|lagging|trails|trailed|trailing|"  # not a money trail
    r"miss(es|ed)?|weak\w*|(?<!stop )(?<!stop-)loss(es)?|"  # not a trader's stop loss
    # a quarter that disappoints, a margin squeezed: "Asset Quality Deteriorates", "NIM contracts
    # to 3.4%", "margins shrink", "seasonal softness weighs on TCS"
    r"worsen\w*|deteriorat\w*|lacklust\w*|sluggish|dismal|underwhelm\w*|weigh(s|ed|ing)?\s+on|"
    r"(margins?|NIMs?|spreads?|OPM)\s+(\w+\s+)?(contract(s|ed|ing)?|compress\w*|shrinks?|shrank|"
    r"shrunk|narrow(s|ed|ing)?|squeez\w*)|"
    r"profit[- ]?booking|"
    r"disappoint\w*|penalt\w*|fined|probe\w*|raid\w*|fraud\w*|default\w*|insolven\w*|"
    r"bankrupt\w*|resign\w*|quits?|steps? down|stepping down|stepped down|bans?|banned|"
    r"suspend\w*|halt\w*|warning|(moves?|moved)\s+against|"
    r"suspensions?(?!\s+of\s+trading\s+in\s+(the\s+)?(\w+\s+)?" + _DEBT + r")|"
    r"sell-?off|bearish|underweight|underperform\w*|top losers?|pledg\w*|delay\w*|recall\w*|"
    r"import alert|show[- ]cause|tax demand|lawsuit|sued|arrest\w*|scam|irregularit\w*|"
    # what a drug regulator finds or turns down: "USFDA issues 7 observations to NATCO Pharma's
    # Hyderabad facility", "gets US FDA's Official Action Indicated classification", "receives
    # USFDA CRL for saroglitazar NDA" (not "with one observation")
    r"OAI|official action indicated|Form[- ]?483s?|complete response letters?|"
    r"CRLs?(?=\s+(for|from|on)\b)|(?<!no )violations?|"
    r"([2-9]|[1-9]\d|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|several|multiple|many)\s+([\w.-]+\s+){0,2}?observations|"
    r"(GST|duty|customs|excise|income[- ]tax|I-T|VAT|cess|royalty)\s+demands?|"
    r"(GST|tax)\s+notices?|demand notices?|"
    # "Receives Tax Order For Demand Of 169.9 Million Rupees", "GST order with a demand of",
    # "HDFC Life GST Order Rs 254.87 Crore"
    r"(tax|GST|duty|customs|excise|assessment)\s+orders?\s+((for|with|of|totall?ing|worth|"
    r"confirming|raising)\s+)?(a\s+|the\s+)?((tax\s+)?demands?|(Rs\.?|₹|INR)\s?\d[\d,.]*|"
    r"\d[\d,.]*\s+(million|billion|crores?|lakhs?)\b|([\w₹.,-]+\s+){1,3}?demands?)|"
    r"demands?\s+of\s+((Rs\.?|₹|INR)\s?\d[\d,.]*|\d[\d,.]*\s+(million|billion)\s+rupees)|"
    # the sum first: "Receives ₹5.52 Crore GST Order", "Faces Over Rs 505 Crore Demand",
    # "receives demand order of INR 36,57,208"
    # (from the figure: no word starts at "₹")
    r"(?:(?<=₹)|(?<=₹ )|(?<=Rs)|(?<=Rs )|(?<=Rs\.)|(?<=Rs\. )|(?<=INR)|(?<=INR ))"
    r"\d[\d,.]*\s*(crores?|cr|lakhs?|million|billion)?\s+(tax|GST|demand|penalty|assessment)\s+"
    r"orders?|demand orders?|"
    r"(faces?|facing|gets?|got|receives?|received|slapped with|served with)\s+(a\s+|an\s+)?"
    r"((over|nearly|about|around)\s+)?(Rs\.?|₹|INR)\s?\d[\d,.]*\s*(crores?|cr|lakhs?|million|"
    r"billion)?\s+(tax\s+|GST\s+)?demands?|"
    # a demand upheld or raised: "GST authority upholds ₹229 crore demand against ICICI Bank"
    r"(upholds?|upheld|confirms?|confirmed|raises?|raised|slaps?|slapped|imposes?|imposed)\s+"
    r"(a\s+|the\s+)?([\w₹.,-]+\s+){0,3}?(tax\s+|GST\s+)?demands?(?!\s+(outlook|forecast|growth|"
    r"estimates?|for|from|in)\b)|"
    # a regulator's warning or a probe agency's questions: "SEBI Warns Aegis Logistics Over
    # Non-Disclosure", "Deal Under Lens", "CBI Questions NALCO AGM"
    r"(SEBI|RBI|NSE|BSE|CCI|IRDAI|DGCA|TRAI|US ?FDA|FDA|regulators?|exchanges?)\s+"
    r"(warns?|warned|cautions?|cautioned|admonish\w*|reprimand\w*|censur\w*|raps?|rapped|"
    r"pulls? up|pulled up)|under\s+(the\s+)?(\w+\s+)?(lens|scanner|scrutiny|cloud)|"
    r"(CBI|ED|SFIO|police|I-T department|income[- ]tax department)\s+(questions?|questioned|"
    r"quizz\w*|grills?|grilled|summons?|summoned|books?|booked)|"
    r"whistleblower|forensic|investigat\w*|halves|slowdown|headwinds?|"
    + _NOT_RATE
    + r"cuts? (target|guidance|"
    r"rating|forecast|outlook|stake)|shed\w*|erod\w*|wipe\w*|force majeure|"
    r"(cut|cuts|slash\w*|lower\w*|trim\w*)\s+(its\s+|the\s+)?(\w+\s+){0,2}?(targets?|estimates?)|"
    r"target (price )?cuts?|\d+(\.\d+)?\s?(%|per ?cent) downside|nosediv\w*|"
    r"(profits?|revenues?|EBITDA|sales|income|PAT|earnings|margins?|volumes?|deposits?|"
    r"advances|loans|AUM|NII|orders?|premiums?|disbursements?|collections?|bookings?|GMV|"
    r"output|production)\s+((is|are|was|were)\s+)?(down|lower)\s+(\w+\s+)?\d+(\.\d+)?"
    r"(?=\s?(%|pc\b|per ?cent|bps|basis points))|"
    r"(snap|snaps|snapped|end|ends|ended|break|breaks|broke)\s+(a\s+)?(\w+[- ]){0,2}?winning "
    r"(streak|run)|"
    r"cyber[- ]?attacks?|hack(s|ed|ers?|ing)?|(data )?breach(es|ed)?|leak(s|ed)?|ransomware|"
    r"glitch(es)?|intrusions?|"
    r"outages?|cyber ?(security )?(incidents?|alerts?|scares?|storms?)|"
    r"unauthori[sz]ed (access|transactions?|debits?|withdrawals?|payments?|transfers?)|"
    # a cyber attack it tells of: "SBI Life flags security event", "Info Edge Discloses Data
    # Security Incident", "Bandhan Bank detects cyber threat", "SBI Life spots suspicious activity"
    r"(reports?|reported|flags?|flagged|detects?|detected|spots?|spotted|discloses?|disclosed|"
    r"confirms?|confirmed)\s+(an?\s+|fresh\s+|new\s+|another\s+)?((cyber ?(security )?|data "
    r"(security )?|security )?(incidents?|threats?)|(cyber ?|data )?security events?|"
    r"suspicious activit(y|ies))|"
    # a fire, a blast or an accident at a plant, a mine or a supplier's, and what it costs: "a fire
    # at its supplier's facility", "production impact of up to 35,000 units", "Mine Tragedy"
    r"(fires?|blaze|explosions?|blasts?)\s+(at|in|on|hits?|breaks? out|broke out|guts?|gutted)|"
    r"under fire|traged(y|ies)|hit by|hard[- ]hit|hit hard|collaps\w*|"
    # an airline's incidents and what the investigators found: "AAIB blames pilot inputs for
    # IndiGo tail strike", "IndiGo jet landed short", "AAIB Flags IndiGo A321neo Training Gap"
    r"tail[- ]?strikes?|(landed|landing|touch(ed|es)?\s+down)\s+short|emergency landings?|"
    r"bird[- ]?(hits?|strikes?)|near[- ]miss(es)?|runway excursions?|"
    r"(engine|technical|tech|software|system)\s+(failures?|snags?|fires?|shut\s?downs?)|"
    r"hits?\s+(a\s+)?snags?|blames?\s+(the\s+)?(pilots?|crew)|"
    r"(planes?|aircraft|jets?|fleet|flights?)\s+((is|are|was|were)\s+)?grounded|"
    # a strike by its staff and a plant shut: "IDBI Bank strike gets bigger", "receives strike
    # notice from unions", "Adani's Godda plant as unit is shut down"
    r"(bank|workers'?|employees'?|staff|unions?|labou?r|nationwide|indefinite|pilots'?)\s+"
    r"strikes?(?!\s+(an?\s+)?(deals?|pacts?|partnerships?|agreements?|tie-?ups?|alliances?|back|"
    r"gold|prices?)\b)|strike notices?|"
    r"(go|goes|went|going|are|is|were|remain|remains|continue|continues)\s+on\s+(an?\s+)?(\w+\s+)?"
    r"strike|(plants?|units?|factor(y|ies)|mines?|refiner(y|ies)|smelters?)\s+"
    r"((is|are|was|were|been|being)\s+)?shut(\s+down)?|"
    r"(plants?|factor(y|ies)|mines?|refiner(y|ies)|smelters?)\s+((is|are|was|were)\s+)?closed|"
    r"shuts?\s+(down\s+)?(its\s+|the\s+|all\s+)?(\w+\s+){0,2}?"
    r"(plants?|units?|factor(y|ies)|operations|mines?|refiner(y|ies)|smelters?)|"
    # a protest at its project: "AASU Intensifies Protest Against UltraTech Cement Project"
    r"(protests?|agitations?|stir)\s+against\s+(the\s+|its\s+)?(proposed\s+|planned\s+)?"
    r"([\w'’.&-]+\s+){0,4}?(projects?|plants?|units?|mines?|factor(y|ies)|refiner(y|ies)|ports?|"
    r"expansion|acquisition|merger|takeover|sale|privati[sz]ation|disinvestment)|"
    r"grounds?\s+(?!(of|for|that)\b)(\w+\s+){0,2}?(planes?|aircraft|jets?|fleet|flights?)|"
    r"(safety|security|compliance|disclosure|audit|regulatory|operational|governance|KYC|AML|"
    r"training|serious|major|critical)\s+(lapses?|gaps?)|"
    # a failure: "How DLF Failed To Provide The Road", "users report login, payment failures",
    # "ICICI Bank app and net banking fail for many users" (not "failed UPSC 4 times")
    r"fail(s|ed|ing)?\s+to|(payments?|logins?|transactions?|apps?|servers?|network|services?|"
    r"banking|UPI|ATMs?|deliver(y|ies)|product|audit|governance|compliance)\s+failures?|"
    r"(apps?|net ?banking|services?|systems?|servers?|UPI|payments?|site|website|platforms?)\s+"
    r"fail(s|ed)?|"
    r"(takes?|took|taking|suffer\w*)\s+(a\s+)?([\w₹$.,-]+\s+){0,3}?hit|"
    # trouble faced or flagged, a deal called off, a service down, the worst day
    r"(faces?|facing|flags?|flagged|flagging|sparks?|sparked|triggers?|triggered)\s+(\w+\s+){0,2}?"
    r"(concerns?|worries|fears?|woes|questions|scrutiny|backlash|flak|criticism|headwinds|hurdles|"
    r"challenges|trouble|uncertainty|risks?|dilution|issues)|"
    # its users' trouble: "SBI customers flag app and digital transaction issues"
    r"(users?|customers?|subscribers?|clients?)\s+(report|flag|face|complain)\w*\s+(of\s+)?"
    r"([\w,&-]+\s+){0,4}?(issues|problems|trouble|difficult(y|ies)|glitch(es)?|errors?|"
    r"outages?|failures?|disruptions?)|"
    r"(stays|turns|remains|turned|stayed)\s+cautious|(?<=\w\s)(remain|stay|turn)\s+cautious|"
    r"(deal|JV|joint venture|merger|acquisition|agreement|pact|partnership|tie-?up|MoU)s?\s+"
    r"(\w+\s+){0,2}?(cancel\w*|scrap\w*|terminat\w*|called off|calls? off|falls? through|"
    r"fell through|ends?(?=\s*($|[,;:|.!?\u2013\u2014-]))|ended|exit|withdrawn|derailed|"
    r"stall(s|ed)?|on hold)|"
    r"(cancel\w*|scrap\w*|terminat\w*|call(s|ed|ing)? off|"
    r"exit(s|ed|ing)?(?!\s+(bad|loss-making|unprofitable|non-core|low-margin)\b)|withdraw(s|n|ing)?|"
    r"withdrew)\s+(\w+\s+){0,3}?(deal|JV|joint venture|merger|acquisition|agreement|pact|"
    r"partnership|tie-?up|MoU)s?|"
    r"(servers?|apps?|site|website|services?|systems?|network|UPI|net ?banking|platforms?)\s+"
    r"((is|are|goes|went)\s+)?down|DDoS|denial of service|"
    # its services disrupted, not flights added amid the weather's ("amid weather disruptions")
    r"(?<!weather )(?<!fog )(?<!rain )(?<!snow )(?<!storm )(?<!flood )disrupted|"
    r"(services?|supply|operations?|flights?|banking|digital|production|network|payments?|UPI|"
    r"apps?|IT|systems?|merchant|hours-long|hours of|major|widespread|outage)\s+disruptions?|"
    # "internet banking services face disruption", "merchant services face disruption"
    r"(services?|apps?|banking|operations?|systems?|platforms?)\s+(face[ds]?|facing|hit by|"
    r"suffer\w*|see|sees|saw)\s+(an?\s+|major\s+|brief\s+|technical\s+)?disruptions?|"
    r"(edges?|edged|inch(es|ed)?)\s+(down|lower)|"
    # a broker's call to sell: "Citi retains Sell rating"
    r"(recommends?|recommended|suggests?|advises?)\s+(selling|to sell|a sell|reducing)|"
    r"(sets?|maintains?|retains?|reiterates?|keeps?|initiates?\s+(\w+\s+)?with|initiat(es?|ed)|"
    r"sticks?\s+to|stuck\s+to|stays?\s+with|assigns?|gives?|with)\s+(a\s+)?['‘’\"]?"
    r"(sell|underperform|underweight|reduce)(?![\w-])|"
    # "TCS share price: Citi Sell rating, target ₹2,085"
    r"(?<!or )(?<!, )(sell|underperform|underweight)['’\"]?\s+(ratings?|tags?|"
    r"calls?(?!\s+options?))|"
    r"^sell\s+(?!(or|and|now|the|on|rating|call|calls|these|this|stocks?|shares?|off)\b)(?=\w)|"
    r"lowest target|"
    r"worst\s+(day|week|month|session|quarter|year|fall|drop|run|streak|performance|performers?)|"
    r"loot(s|ed|ing)?|robber(y|ies)|robbed|(?<!anti-)(?<!anti )theft|heists?|stolen|"
    r"burglar(y|ies|s)?|break-ins?|"
    r"embezzl\w*|siphon\w*|misappropriat\w*|penalis\w*|penaliz\w*|"
    r"brib(e|es|ed|ery|ing)|graft|kickbacks?|disproportionate assets|class[- ]actions?|"
    r"lead plaintiffs?|"
    r"production (impact|loss(es)?|hit|halt\w*|disruption\w*|cuts?))\b",
    re.I,
)
# Serious: rare news that can sink a stock. A price fall counts from 10% (big_fall),
# a resignation or an arrest only of the people at the top.
SERIOUS = re.compile(
    r"\b(fraud\w*|default(s|ed|ing)?|insolven\w*|bankrupt\w*|NCLT|raid(s|ed|ing)?|"
    r"search operations?|Enforcement Directorate|CBI|money laundering|PMLA|lower circuits?|"
    r"pledg\w*|whistle-?blower\w*|scam\w*|irregularit\w*|show[- ]cause|import alert|"
    r"forensic (audit|probe|investigat|review|examin|report|scrutiny|accounting)\w*|"
    r"warning letter|OAI|official action indicated|delist\w*|winding up|going concern|"
    r"SEBI (order|bars?|bans?|probe|action|penalty|interim|restrains?|impounds?)\w*|"
    # not the trading of its bonds, halted before they are repaid: "Suspension of Trading in
    # Debentures of Bank Of Baroda"
    r"trading (suspended|suspension)(?!\s+in\s+(the\s+)?(\w+\s+)?" + _DEBT + r")|"
    r"suspen\w* (of )?(trading(?!\s+in\s+(the\s+)?(\w+\s+)?" + _DEBT + r")|licen[cs]es?|"
    r"operations|production|manufacturing|plants?))\b",
    re.I,
)
TOP = re.compile(
    r"\b((?-i:CEOs?|CFOs?|COOs?|MDs?|CMDs?)|managing director|chairman|chairperson|chief executive|"
    r"chief financial officer|finance chiefs?|auditors?|founders?|co-founders?|promoters?|"
    r"whole-time director|executive director|independent directors?|board members?)\b",
    re.I,
)
EXIT = re.compile(
    r"\b(resign\w*|steps? down|stepping down|stepped down|quits?|quitting|exits?|exited|"
    r"sacked|fired|ousted|removed|leaves|to leave|departure)\b",
    re.I,
)
ARREST = re.compile(r"\barrest\w*", re.I)
# a unit's or a subsidiary's people at the top are not the company's: "Vedanta group's
# aluminium and oil units' finance chiefs resign", "CEO of its subsidiary quits"
_UNITS = (
    r"(units?|subsidiar(y|ies)|arms?|divisions?|step-?down|JVs?|joint ventures?|"
    r"(group|demerged|sister)\s+(compan(y|ies)|firms?|entit(y|ies)))"
)
_UNIT_BEFORE = re.compile(rf"\b{_UNITS}'?s?\s+([\w&.'-]+\s+){{0,3}}$", re.I)
_UNIT_AFTER = re.compile(rf"^\W*(of|at)\s+([\w&.'-]+,?\s+){{0,6}}?{_UNITS}\b", re.I)
# Roles one person holds: more than one of them ("two CFO resignations", "CFOs
# quit") are the people of several companies of a group, not the company's own.
_ONE_HOLDER = re.compile(
    r"(?-i:CEO|CFO|COO|MD|CMD)s?|managing director|chairman|chairperson|chief executive|"
    r"chief financial officer|finance chiefs?",
    re.I,
)
_COUNTED = re.compile(r"\b(two|three|four|five|both|2|3|4|5)\s+([\w&.'-]+\s+){0,4}$", re.I)
# the one coming in: "Rahul Arora named interim CFO"
_APPOINTED = re.compile(
    r"\b(named|appointed|appoints|names|elevated|elevates|interim|acting)\s+(as\s+)?(the\s+)?$",
    re.I,
)


def top_role(title: str) -> bool:
    """The headline names someone at the top of the company (TOP) who is not
    of one of its units or subsidiaries, not one of several of a group's
    companies and not the one coming in."""
    for m in TOP.finditer(title):
        before, after = title[max(0, m.start() - 60) : m.start()], title[m.end() :]
        role = m.group(0)
        if _ONE_HOLDER.fullmatch(role) and (role[-1] in "sS" or _COUNTED.search(before)):
            continue
        if _APPOINTED.search(before):
            continue
        if not (_UNIT_BEFORE.search(before) or _UNIT_AFTER.search(after)):
            return True
    return False


AUDITOR_FLAGS = re.compile(
    r"\bauditors?\b.{0,40}\b(flag\w*|qualifi\w*|concerns?|red flags?|adverse|disclaimer)",
    re.I,
)
# Frauds on a bank's customers, cyber attacks and their arrests: bad news, not serious.
NOT_SERIOUS = re.compile(
    r"\b(cyber|card|credit card|debit card|online|UPI|digital|phishing|KYC|OTP|SIM[- ]swap|"
    r"loan app|job|jobs|investment|share market|stock market|trading|insurance|courier|parcel|"
    r"customer|customers'?|FD|deposit|e-?commerce|refund|ATM|lottery|recharge|SIM|telecom|SMS|"
    r"WhatsApp|gift|offer|reward|voucher|task|part-time|work-from-home|digital arrest|crypto|"
    r"QR code)[- ]?(fraud\w*|scam\w*|"
    r"heist|cheat\w*|racket|crime)|\bfraudsters?\b|\bfraud alerts?\b|\bcyber[- ]?(attacks?|"
    r"heist|incidents?|security|crime|breach)\w*|\bmule accounts?\b|\bhack(ers?|ed|ing)?\b",
    re.I,
)
# A scam aimed at a company's users: "Rs. 399 Annual Recharge Scam: Jio, Airtel, Vi, BSNL Users
# Warned", "Beware of fake offers targeting Airtel users"
USERS_WARNED = re.compile(
    r"\b(users?|customers?|subscribers?|consumers?|people|public|policyholders?|account ?holders?)"
    r"\s+((are|were|get|got)\s+)?(warned|alerted|cautioned|targeted)\b|"
    r"\b(warns?|warned|alerts?|alerted|cautions?|cautioned)\s+(its\s+|the\s+)?([\w-]+\s+)?"
    r"(users?|customers?|subscribers?|consumers?|people|public|policyholders?|account ?holders?)\b|"
    r"\bbeware\b|\btargeting\s+([\w,&-]+\s+){0,4}?(users?|customers?|subscribers?|consumers?)\b",
    re.I,
)
# Cyber attacks and frauds by hackers: bad for a bank, but small next to it.
CYBER = re.compile(
    r"\b(cyber\w*|hack\w*|phishing|OTP|UPI|malware|ransomware|data breach|multi-factor|MFA|"
    r"online banking|internet banking|mobile banking|digital banking|mule accounts?)\b",
    re.I,
)
# A raid, an arrest or a fraud of an employee, not of the people at the top.
STAFF = re.compile(
    r"\b(officials?|officers?|employees?|ex-employees?|staff(ers?)?|ex-staffers?|managers?|GMs?|"
    r"(?-i:AGMs?|DGMs?)|((assistant|deputy|joint)\s+)?general managers?|clerks?|cashiers?|agents?|"
    r"delivery (executive|partner|agent|boy)s?|disproportionate assets|assets case)\b",
    re.I,
)
# old cases the papers keep coming back to
OLD_CASES = re.compile(
    r"\b(Nirav Modi|Nirav|Mehul Choksi|Choksi|Gitanjali|Purvi Modi|Vijay Mallya|Mallya|"
    r"PNB (fraud|scam)|Chanda Kochhar|Kochhar|Venugopal Dhoot|Videocon)\b",
    re.I,
)
ED = re.compile(r"\bED\b")  # the Enforcement Directorate, in capitals only
PLEDGE_OFF = re.compile(
    r"pledg\w*.{0,30}\b(releas|revok|reduc|repa|free)\w*|\b(releas|revok|reduc|repa|free)\w*.{0,30}"
    r"pledg\w*",
    re.I,
)
# "H-1B approvals rise for Infosys and TCS as registrations fall", "Approved H-1B visa
# petitions and denial rates for new hirings by Amazon, Google, TCS"
VISA_COUNT = re.compile(
    r"\bH-?1-?Bs?\b.{0,40}\b(approvals?|petitions?|registrations?|filings?|denials?|"
    r"applications?|lottery)\b|\b(approv\w*|petitions?|registrations?|denials?)\b.{0,20}"
    r"\bH-?1-?Bs?\b",
    re.I,
)
# a fall in profit or sales is not a fall in the share price
NOT_PRICE = re.compile(
    r"\b(profit|revenue|sales|margin|EBITDA|PAT|income|earnings|volumes?|output|production|"
    r"orders?|deliveries|dispatches|loans?|deposits?|NII|AUM|machines|terminals|users|"
    r"subscribers|downloads|exports|imports|shipments|traffic|demand|bookings|registrations|"
    r"footfalls?|market share|NPAs?|GNPA|bad loans|arrivals|tariffs?|fares?|emissions|staff|"
    r"jobs|headcount|filings|applications|approvals|visas|H-1Bs?|enrolments|"
    r"(?<!share )(?<!stock )prices?|rates?|yields?)\b",
    re.I,
)
# "crashes 20%", "down nearly 12.5 per cent", "sink another 20%": only filler words
# between the fall and the number
_FALL = re.compile(
    r"\b(fall|fell|drop|crash|plung|tank|slump|slid|slip|tumbl|sink|sank|declin|lose|lost|shed|"
    r"down|cracks?|plummet|erod|wipe|nosediv|div(?:e|es|ed|ing)|skid)\w*"
    r"((?:\s+(?:by|over|nearly|almost|about|around|up to|upto|more than|as much as|another|"
    r"sharply|further|steeply|close to|roughly|a|an|whopping|massive))*)"
    r"\s+(\d+(?:\.\d+)?)\s*(%|per ?cent|percent)",
    re.I,
)
# or told as a noun: "extend losses with another 30% fall", "record 23% single-day fall" (not
# "a 30% fall in profit")
_FALL_NOUN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(%|per ?cent|percent)\s+((single|one)[- ]day\s+|intraday\s+)?"
    r"(fall|drop|crash|plunge|slump|decline|slide|tumble|nosedive|sell-?off)\b"
    r"(?!\s+(in|of)\s+(its\s+|the\s+)?(net\s+)?(profit|revenue|sales|income|earnings|margins?|"
    r"volumes?|output|production|orders?|PAT|EBITDA|prices?|demand|exports?|imports?)\b)",
    re.I,
)
# a fall over three days or more, months, from a peak or this year is not the day's news (in
# the same clause: "crash over 44% in two days, stock hits 5-month low" and "crashes 18% in
# record intraday fall" are)
_OVER_TIME = re.compile(
    r"^\s*(in|over|since|from|this|so far|YTD|during)\b[^,;:|]{0,25}?\b(months?|years?|quarters?|"
    r"YTD|peaks?|highs?|top|listing|IPO|20\d\d|year)\b|^\s*(YTD|year to date|so far)|"
    r"^\s*(in|over)( the past| the last| last)? ((\d{2,}|[3-9]|three|four|five|six|seven|eight|"
    r"nine|ten) (days|sessions|trading sessions)|(\d+|a|one|two|three|four) weeks?)\b",
    re.I,
)
# what fell, named just before the fall, is not the share: "Adani Group's net debt falls 10%",
# "FII holding in HDFC Bank falls 11%", "Mutual fund inflows into Cupid drop 30%", "Yes Bank's
# slippages fall 20%", "Ola Electric's net loss falls 40%"
_NOT_SHARE_BEFORE = re.compile(
    r"\b(debt|borrowings?|stakes?|holdings?|shareholding|premiums?|collections?|capex|spending|"
    r"inflows?|outflows?|costs?|expenses|provisions?|investments?)\s+((in|into|of|from)\s+)?"
    r"([\w&'.-]+\s+){0,2}?$|"
    # right before it (not "shares extend losses with another 30% fall")
    r"\b(loss(es)?|NPAs?|GNPAs?|NNPAs?|bad loans|slippages?|delinquenc\w*|defaults?|attrition)\s+"
    r"((in|for)\s+(Q[1-4]|the\s+quarter)\s+)?$",
    re.I,
)
# the share, named after what else fell: "Cupid Q2 profit falls 30%, stock crashes 15%"
_SHARE_WORD = re.compile(r"\b(shares?|stocks?|scrip|share price)\b", re.I)
# "first annual loss since 2013; stock ends 2026 down over 14%": the year's fall
_YEAR_BEFORE = re.compile(
    r"\b(annual|yearly|ends? 20\d\d|ended 20\d\d|20\d\d so far|this year|YTD|year[- ]to[- ]date|"
    r"calendar year)\b",
    re.I,
)
# headlines that list stocks, whatever they name
ROUNDUP = re.compile(
    r"\b(stocks to (watch|buy|sell|track)|stocks? in (news|focus|action)|buzzing stocks|"
    r"top (gainers|losers)|(market|share market|stock market) (live|today|wrap|highlights|"
    r"update)|closing bell|opening bell|trade setup|stock picks|stocks? (for|to) (today|"
    r"tomorrow)|week ahead|pre-market|premarket|big movers|movers and shakers|\d+ stocks|"
    r"these stocks|stocks like|market outlook|live updates|live blog|\w+ stocks today|"
    r"brokerage (calls|picks|radar)|calls today|stock recommendations|full list|trade spotlight|"
    r"how (should you|to) trade|"
    r"\d+ ([\w&-]+ ){1,3}stocks|\d+ (multibaggers|picks|counters|shares to)|these \d+|"
    # "Ashok Leyland, 16 Others Hit 52-Week Lows" (not "Meesho, 4 others to join NSE F&O list")
    r"(\d+|two|three|four|five|six|seven|eight|nine|ten) others (hit|touch|fall|fell|rise|rose|"
    r"gain|drop|surge|jump|tank|crash|rall|slump|"
    r"declin|slip|tumbl|plung|soar|climb)\w*|"
    r"stocks (fall|rise|crash|rally|surge|tank|jump|gain|drop|declin|slump|plung|soar|tumbl|"
    r"sink|crack)\w* (up to|upto|as much as))\b",
    re.I,
)
# phrases that make a headline naming two stocks a roundup
LISTS = re.compile(
    r"\b(Sensex|Nifty|midcap|smallcap|Dalal Street|F&O ban|ban list|midday|mid-day)\b",
    re.I,
)
# The figures that a page written by machine lists ("Stock: Price Action, Debt and Cash Readings")
_FIGURES = (
    r"(price( action)?|valuation|balance sheet|market value|momentum( readings)?|debt|RSI|"
    r"financials|cash( readings)?|liquidity)"
)
# a quote page or a live blog, not news: "Cupid Share Price", "... Share Price Today - NSE/BSE"
QUOTE_PAGE = re.compile(
    r"\b(share|stock)\s+price(\s+(today|live|chart|history|nse|bse|target))*\s*(\||-|,|$)|"
    r"\b(share|stock) price (today )?live\b|\b(share|stock)( price)? (forecast|prediction)s?\b|"
    r"\bstock analysis\s*$|^compare\b|^\W*(\S+\s+){0,5}(ltd\.?|limited)(\s+(stocks?|shares?))?\W*$|"
    r"\b(live price quote|price quote|options? chain|live NSE|interactive stock chart)\b|"
    # pages of figures written by machine: Yahoo's ("SYRMA SGS TECHNOLOGY LTD (SYRMA-BL.NS)
    # balance sheet"), TradingView's ("DLF FUTURES Chart & Price — NSE:DLFH2027"), Kalkine's
    # ("Infosys Shares: Valuation, Balance Sheet and Momentum") and the like
    r"(?-i:\(\s*[A-Z0-9][A-Z0-9&=-]+\.[A-Z]{1,3}\s*\))|"  # a symbol on Yahoo: (LTO.HA)
    r"\bseasonal returns chart\b|\bhistorical (data|prices)\b|\bforum & discussion\b|"
    r"\blatest stock news (&|and) headlines\b|\binsider ownership\b|\badvanced charts?\b|"
    r"\banalyst ratings, estimates\b|\bcompany profile and facts\b|\bvaluation measures\b|"
    r"\bchart & price\b|\bmarket cap\s*[–—-]\s*[A-Z]+:|\btrade ideas\s*[–—-]\s*[A-Z]+:|"
    r"\btrader analysis\b|\bstock heatmap\b|\bP/E & financials\b|\bNSE/BSE charts?\b|"
    rf"\b(stock|shares?)( analysis)?:\s*{_FIGURES}(\s*(,|and|&)\s*{_FIGURES})+\s*$|"
    r"\bfinancials:\s*(income statement|balance sheet|cash flow)|\bput call ratio\b|"
    r"^\s*technical analysis of\b|\bdividend history\b|\bcapital structure: equity, debt\b|"
    r"\b(share|stock) price targets? 20\d\d(\s*(,|to|-|–)\s*20\d\d)*\s*$|"
    r"^\s*read all latest updates on and about\b|\bearnings date and estimates\b|"
    r":\s*company profile\s*$|"
    r"^\s*(?-i:[A-Z][\w&.'-]*\s+){1,4}news\s*$",  # "Sun Pharma news", not "Cupid jumps on news"
    re.I,
)
# Not news about the company: a vehicle's price pages ("Bullet 350 price in Indore - December
# 2026 on road price"), used cars for sale, job and exam notices and results, insiders'
# trading windows, ESOP allotments, videos ("Video | IIFL Finance's Nirmal Jain On ...") and
# obituaries.
NOT_NEWS = re.compile(
    r"\bon[- ]road price\b|\bex-showroom price\b|\bphoto gallery\b|\b(images?|colou?rs) \(\d{4}\)|"
    r"\bprice, (mileage|specs|features)\b|#shorts?\b|^\s*#\w|(#\w+\s*){3}|"
    r"\b(variants?|mileage) explained\b|\bownership review\b|\bspy shots?\b|"
    r"\brenders? (out|revealed|leaked)\b|"
    r"\b(facelift|prototype|test mule|CNG|EV|SUV|MPV|hatchback|sedan|bike|scooter|motorcycle)s? "
    r"(spotted|spied)\b|\b(spotted|spied) (again|testing|on test)\b|"
    r"\b(specifications|specs|features|prices) compared\b|\breal[- ]world mileage\b|"
    r"(?<!share )(?<!stock )\bprice in (?!focus\b|news\b|the\b|a\b|an\b)[a-z]+( [a-z]+){0,2}"
    r"(\s*[-|(]|\s*$)|"
    r"\bfor sale (at|in)\b|\bsecond[- ]hand\b|\brecruitment 20\d\d\b|\bvacanc(y|ies)\b|"
    r"\bapply online\b|\badmit card\b|\banswer key\b|\bsarkari\b|\btrading window\b|"
    r"^\W*videos?\s*[|:]|[|:]\s*videos?\W*$|\(video\)|"
    r"\b(under|of) ESOPs?\b|\bESOP (allotment|scheme)s?\b|"
    r"\bmerit list\b|\bselection list\b|\bdocument verification\b|\bobituar(y|ies)\b|"
    r"\bexam (dates?|calendar|schedule)\b|"
    r"\b(PO|apprentice|clerk|exam)( 20\d\d)? (final )?results?\b|"
    r"\bselected candidates\b|\bcandidates (provisionally )?selected\b|"
    # a society of the company's staff: "Canara Bank Employees Co-operative Society"
    r"\b(employees'?|staff)\s+co-?operative\b|"
    # the day's gold prices at the jewellers: "Gold rate today Tanishq vs Malabar vs Kalyan
    # Jewellers", "Gold, silver prices today, 28 Dec, Monday"
    r"^\W*(gold|silver)((,|\s+and)\s+silver)?\s+(rates?|prices?)\s+today\b|"
    # a fund's page and the banks' holidays: "Bajaj Finserv Large Cap Fund - Regular Plan -
    # Growth", "Bank Holiday Today: Are SBI, HDFC Bank, ICICI Bank open"
    r"\b(Regular|Direct)\s+Plan\b|\bIDCW\b|\b(Small|Mid|Large|Flexi|Multi)\s?cap mutual funds?\b|"
    r"\bbank holidays?\b|\bbanks?\s+(\w+\s+){0,2}?(open|closed)\s+(or\s+(open|closed)\s+)?"
    r"(today|tomorrow|on)\b",
    re.I,
)
_LETTERS = re.compile(r"[^\W\d_]")


def english(title: str) -> bool:
    """Mostly in Latin letters: the word rules read English only."""
    letters = _LETTERS.findall(title)
    return not letters or sum(c.isascii() for c in letters) >= 0.8 * len(letters)


def address(title: str) -> bool:
    """A page's address or tag in place of a headline, all in small letters
    ("stock of the day buy dr reddys futures nomura 1730 dec 28", "idfc first
    bank share price fall after fraud") or words joined with no space between
    ("Maruti+suzuki+four+million+units+production")."""
    title = title.strip()
    return bool(_LETTERS.search(title)) and (
        title == title.lower() or (" " not in title and len(re.findall(r"[+_-]", title)) >= 2)
    )


# a rise in something bad, or worries raised, is bad news: "RBI flags rising gold loan NPAs",
# "as cybersecurity risks rise", "Copper Surge Raises Cost Worries"
BAD_RISE = re.compile(
    r"\b(rising|rise in|rises in|surge in|spike in|jump in|growing|mounting|higher|increased|"
    r"elevated)\s+(\w+\s+){0,3}?"
    r"(threats?|attacks?|frauds?|scams?|NPAs?|GNPAs?|NNPAs?|bad loans|defaults?|slippages?|"
    r"complaints|delinquenc\w*|stress|provisions?|losses|costs?|risks?|concerns?|worries|fears?|"
    r"pressure|debt|outflows?|attrition|competition|tensions?|uncertaint\w*|cases|incidents|"
    r"glitches)\b|"
    # "GNPA rises to 1.4%", "gross NPA ratio rises", "Stage 3 assets rise", "provisions up 93%"
    r"\b(threats?|attacks?|frauds?|NPAs?|GNPAs?|NNPAs?|bad loans|defaults?|slippages?|costs?|"
    r"losses|provisions?|risks?|concerns?|worries|pressure|debt|outflows?|attrition|"
    r"delinquenc\w*|stressed\s+(assets|loans)|stage[- ]?(2|3|II|III)\s+(assets|loans))\s+"
    r"((ratios?|levels?|pool)\s+)?(rise|rises|rose|rising|surge\w*|jump\w*|soar\w*|spike\w*|"
    r"climb\w*|grow|grows|mount\w*|increase[sd]?|up|higher|edges?\s+up|inch(es|ed)?\s+up|"
    r"balloon\w*|doubles?|doubled|triples?|tripled)\b|"
    r"\brais(e|es|ed|ing)\s+(\w+\s+){0,2}?(worries|concerns?|fears?|doubts?|red flags?)\b|"
    # short of what was expected, with the growth it tells of: "Sales Growth Below 10% Guidance"
    r"\b([\w%.,-]+\s+){0,3}?(below|short of|lower than|miss(es|ed)?)\s+(the\s+|its\s+)?"
    r"([\w%.-]+\s+){0,2}?"
    r"(guidance|estimates?|expectations?|forecasts?|consensus)\b",
    re.I,
)
# a setback told in good words: a share far below its high ("Down 32% From Its 52-Week High"),
# a customer's win against the company ("Mumbai Man Wins Consumer Case Against Paytm") and the
# company told to pay ("Consumer Commission Orders IndiGo To Pay Rs 60,583")
_UNDO = (
    r"(pay|refund|compensate|reimburse|unfreeze|defreeze|de-freeze|unlock|release|reinstate|"
    r"restore|return)"
)
SETBACK = re.compile(
    r"\b(down|off|fell|falls?|fallen|slipped|crashed|plunged|tumbled|corrected|declined|lost|"
    r"lower|slumped|dropped|eroded|shed)\s+(\w+\s+)?\d+(\.\d+)?\s?(%|pc|per ?cent)\s+"
    r"(from|below|off)\s+(its\s+|the\s+|their\s+|a\s+)?([\w-]+\s+){0,2}?"
    r"(highs?|peaks?|tops?|levels|(IPO|issue|listing) price)\b|"
    r"\b[1-9]\d(\.\d+)?\s?(%|pc|per ?cent)\s+(below|off|lower than|away from)\s+"
    r"(its\s+|the\s+|their\s+|a\s+)?([\w-]+\s+){0,2}?(highs?|peaks?|tops?)\b|"
    r"\b(man|woman|customers?|consumers?|passengers?|policyholders?|borrowers?|farmers?|"
    r"famil(y|ies)|widows?|employees?|pensioners?|depositors?|buyers?|students?|couples?|"
    r"homebuyers?|patients?|users?|flyers?|travell?ers?|complainants?|petitioners?|victims?)\s+"
    r"(wins?|won|gets?|got|secures?|secured|awarded|receives?|received)\s+"
    r"([\w₹$.,'-]+\s+){0,4}?(case|suit|battle|fight|plea|dispute|compensation|refund|relief|"
    r"damages|claim)\b|"
    # or to undo what it did: "Gujarat High Court orders Axis Bank to unfreeze ₹12 lakh account"
    r"\b(ordered|told|directed|asked|made)\s+to\s+" + _UNDO + r"\b|"
    r"\b(orders?|directs?|asks?|tells?)\s+([\w&.'-]+\s+){1,4}?to\s+" + _UNDO + r"\b|"
    # a consumer commission's ruling, always on a customer's case against the company
    r"\bconsumer\s+(disputes?\s+redressal\s+)?(commission|court|forum|panel)\s+(\w+\s+){0,2}?"
    r"(orders?|ordered|directs?|directed|holds?|held|penalis\w*|penaliz\w*|fines?|fined|slaps?|"
    r"slapped|raps?|rapped)\b|"
    r"\b(orders?|ordered|directs?|directed|upholds?|upheld)\s+([\w₹$.,-]+\s+){0,4}?"
    r"(compensation|refund|damages|award|payout)\b|"
    r"\bholds?\s+([\w&.'-]+\s+){1,4}?liable\b|\b(held|found)\s+liable\b|"
    r"\b(award|compensation|payout|penalty|order)\s+against\b|"
    # weak growth or none: "may see muted Q3 growth", "Signals No Margin Expansion in Q3"
    r"\b(muted|tepid|sluggish|subdued|lacklust\w*|weak(er)?|slow(er)?|soft(er)?|flat|dismal|no|"
    r"nil|zero|without)\s+([\w-]+\s+){0,2}?(growth|expansion|gains?|improvement|recovery|upside|"
    r"rally|pick-?up|revival|turnaround)\b|"
    # or growth that fades: "Airtel's 5G fixed wireless growth fades as fiber takes priority"
    r"\b(growth|momentum|demand|sales)\s+(\w+\s+)?(fades?|faded|fading|wanes?|waned|waning|"
    r"stalls?|stalled|stalling|tapers?|tapered|tapering|fizzles?|fizzled)\b",
    re.I,
)

# a demand, penalty or ban dropped, quashed or set aside is good news: "Delhi tax authorities
# drop ₹164 crore GST demand", "Orders Setting Aside GST Penalties", "GST demand quashed"
_LEVY = (  # a tax office's demand, not the market's: "drops on weak demand" is no relief
    r"(tax demands?|demands?(?!\s+(forecast|outlook|growth|estimates?|slowdown|weakness|for|from|"
    r"in|of\s+(the\s+)?(market|consumers?|customers?|buyers?)))|penalt\w*|bans?|charges|"
    r"suspension|curbs?|fines?)"
)
RELIEF = re.compile(
    r"\b(drops?|dropped|withdraws?|withdrawn|withdrew|quash\w*|sets? aside|setting aside|"
    r"waives?|waived|cancels?|cancelled|revokes?|revoked|lifts?|lifted|dismiss\w*|scraps?|"
    r"scrapped|deletes?|deleted|reduc(e|es|ed|ing)|lower(s|ed|ing)?)\s+(the\s+|a\s+|its\s+|an\s+)?"
    r"((?!(as|amid|on|after|with|despite|due|over|in)\b)[\w₹.,-]+\s+){0,4}?" + _LEVY + r"\b|"
    r"\b" + _LEVY + r"\s+(\w+\s+){0,2}?"
    r"(dropped|withdrawn|quashed|set aside|waived|cancelled|revoked|lifted|dismissed|scrapped|"
    r"deleted|cut|reduced|lowered|slashed|trimmed|halved)\b|"
    # a strike called off: "Samsung India workers call off strike", "bank strike deferred"
    r"\b(call(s|ed|ing)?\s+off|end(s|ed)?|withdraws?|withdrew|withdrawn|defers?|deferred|"
    r"postpones?|postponed|averts?|averted)\s+(the\s+|their\s+|its\s+|a\s+)?"
    r"((?!(as|amid|on|after|with|despite|due|over|in|while|and)\b)[\w'-]+\s+){0,2}?strikes?\b|"
    r"\bstrikes?\s+(([\w-]+\s+){0,3}?((is|was|has\s+been|have\s+been)\s+)?(called off|withdrawn|"
    r"deferred|postponed|averted)|ends?|ended)\b|"
    # the company's relief, not a customer's from it: "woman gets Rs 70,000 relief" from PNB
    r"(?<!woman )(?<!man )(?<!customer )(?<!consumer )(?<!passenger )(?<!policyholder )"
    r"(?<!borrower )(?<!farmer )(?<!family )(?<!widow )(?<!employee )(?<!pensioner )"
    r"(?<!depositor )(?<!investor )(?<!buyer )(?<!student )"
    r"\b(gets?|got|wins?|won|secures?|secured|receives?|received)\s+([\w₹.,-]+\s+){0,4}?relief\b"
    # and what the relief is in: "gets relief in Rs 42.12-cr GST demand"
    r"(\s+(in|on|from|over|against)\s+(the\s+|a\s+|its\s+)?([\w₹.,-]+\s+){0,3}?" + _LEVY + r"\b)?|"
    # a court's stay: "Bombay High Court Stays Rs 9,292 Cr Penalty Proceedings Against IIFL"
    r"\b(court|HC|SC|tribunal|NCLAT|CESTAT|ITAT|SAT)\s+(stays?|stayed|halts?|halted)\s+"
    r"(the\s+|a\s+)?([\w₹.,-]+\s+){0,3}?(tax demands?|demands?|penalt\w*|proceedings|orders?|bans?|"
    r"recovery|attachment|FIRs?|probe|investigation)\b|"
    # an order for a probe of it set aside: "Sets Aside Magistrate's Order Directing Further
    # Investigation"
    r"\b(quash\w*|sets? aside|setting aside|stays?|stayed)\s+(the\s+|a\s+)?([\w'’-]+\s+){0,2}?"
    r"orders?\s+(directing|ordering|for|seeking)\s+(\w+\s+){0,2}?(investigation|probe|inquiry|"
    r"prosecution|recovery|attachment|arrest)\b|"
    # a case against it quashed: "High Court Quashes Cheating FIR Against Kotak Mahindra Bank"
    r"\b(quash\w*|sets? aside|setting aside|dismiss\w*|drops?|dropped|withdraws?|withdrawn|"
    r"withdrew|closes?|closed)\s+(the\s+)?([\w'’-]+\s+){0,2}?(FIRs?|cases?|proceedings|"
    r"complaints?|charge-?sheets?|prosecution|orders?|demands?|notices?|limitation|penalt\w*|"
    r"assessments?|attachments?|recovery)\s+against\b|"
    # a tax tribunal's ruling for it: "GSTAT allows ITC to Bharti Airtel", "Service Tax Refund
    # Allowed", "Revenue's appeal dismissed" (the Revenue is the tax department)
    r"\b(allows?|allowed|grants?|granted)\s+(the\s+|its\s+)?([\w'.-]+\s+){0,3}?(ITC|input tax "
    r"credits?|refunds?|deductions?|tax credits?|exemptions?|rebates?)\b|"
    r"\b(ITC|input tax credits?|refunds?|deductions?|exemptions?)\s+(\w+\s+)?(allowed|granted|"
    r"upheld)\b|"
    r"\b(Revenue|department|dept|taxman)('s)?\s+(appeal|plea|petition|challenge)s?\s+(\w+\s+){0,2}?"
    r"(dismissed|rejected|quashed|set aside|turned down)\b",
    re.I,
)

# a share up from its low: "Up 492% from 52-week low", "rebounds from day's low"
COMEBACK = re.compile(
    r"\b(up|rose|ris(e|es|en)|rall(y|ies|ied)|gain(s|ed)?|jump\w*|surg\w*|climb\w*|soar\w*|"
    r"rebound\w*|recover\w*|zoom\w*|bounce[ds]?)\s+(\w+\s+)?\d+(\.\d+)?\s?(%|pc|per ?cent|x|"
    r"times)\s+(from|off)\s+(its\s+|the\s+|their\s+|a\s+)?([\w-]+\s+){0,2}?(lows?|bottoms?)\b|"
    r"\b(rebound\w*|recover\w*|bounce[ds]?)\s+(\w+\s+){0,2}?from\s+([\w'-]+\s+){0,3}?"
    r"(lows?|bottoms?|losses|falls?|declines?|slump|dips?|sell-?offs?|correction)\b|"
    # losses trimmed, not losses cut to a figure ("pares losses to 5%" is still a fall)
    r"\b(pare[ds]?|paring|trim(s|med|ming)?|erase[ds]?|erasing|recoup\w*|revers(e|es|ed|ing))\s+"
    r"(\w+\s+){0,4}?"
    r"(losses|falls?|declines?)\b(?!\s+to\s+\d)|"
    r"\bbuying\s+(interest\s+|support\s+)?in\b",
    re.I,
)
# a fall in something bad, a loss narrowed or a profit after a loss is good news: "NPAs fall",
# "Swiggy Q3 net loss narrows", "net profit at ₹500 crore vs loss of ₹1,200 crore a year ago",
# "Paytm posts first-ever quarterly profit" (a share's losses cut to a figure are still a fall)
_BAD_THINGS = (
    r"(NPAs?|GNPAs?|NNPAs?|bad loans|slippages?|delinquenc\w*|defaults?|provisions?|debt|"
    r"attrition|(credit|input|raw material)\s+costs?|stressed\s+(assets|loans)|"
    r"stage[- ]?(2|3|II|III)\s+(assets|loans))"
)
# a sum: "₹1,176 crore", "Rs 445 cr", "86.5 crore"
_SUM = r"(Rs\.?\s?|₹\s?|INR\s?)?\d[\d,.]*\s*(crores?|cr|lakhs?|million|billion|mn|bn)?"
_LESS = (
    r"(falls?|fell|drops?|dropped|declines?|declined|eases?|eased|narrows?|narrowed|shrinks?|"
    r"shrank|reduces?|reduced|dips?|dipped|moderates?|moderated|halves|halved|lower|down)\b"
)
BAD_FALL = re.compile(
    r"\b" + _BAD_THINGS + r"\s+(\w+\s+)?" + _LESS + r"(?!\s+due\b)|"
    # at their lowest, or lower: "gross, net NPAs hit multi-year lows", "on lower provisions"
    r"\b" + _BAD_THINGS + r"\s+(\w+\s+)?(hits?|at|touch(es|ed)?|near)\s+(a\s+|the\s+)?"
    r"([\w-]+\s+){0,2}?lows?\b|"
    r"\b(lower|reduced|falling|declining|fewer|easing|softer)\s+(\w+\s+)?" + _BAD_THINGS + r"\b|"
    r"\b(net\s+)?loss(es)?\s+(\w+\s+)?" + _LESS + r"(?!\s+to\s+[\d.]+\s?%)|"
    r"\b(fall|drop|decline|dip|reduction)\s+in\s+(\w+\s+)?("
    + _BAD_THINGS
    + r"|(net\s+)?loss(es)?)\b|"
    r"\b(narrower|smaller|reduced)\s+(\w+\s+)?(net\s+)?loss(es)?\b|"
    r"\b(narrows?|narrowed|narrowing|reduces?|reduced|halves|halved)\s+(its\s+)?(net\s+)?"
    r"loss(es)?\b(?!\s+to\s+[\d.]+\s?%)|"
    # with its sum: "profit of Rs 1,176 crore vs Rs 445 crore loss", "swings to Rs 86.5 crore
    # profit"
    r"\bprofits?\b[^;:|]{0,60}\b(vs|versus|against|compared\s+(to|with))\s+(a\s+)?(net\s+)?"
    r"(" + _SUM + r"\s+)?(net\s+)?loss\b|"
    r"\b(swings?|swung|turns?|turned|returns?|returned|back)\s+(to|in|into)\s+(the\s+|a\s+)?"
    r"(net\s+)?(" + _SUM + r"\s+)?(net\s+)?(black|profit|profitability)\b|"
    r"\b(turns|turned)\s+(\w+\s+){0,2}?(profitable|positive)\b|"
    r"\b(first|maiden)(-ever|\s+ever)?\s+(\w+\s+){0,2}?profits?\b",
    re.I,
)
# a company's profit says more of its quarter than its sales do: "Profit falls 7% YoY to
# ₹6,106 crore; revenue up 2%" is bad news, "Net profit up 5%, revenue down 1.2%" good
_PROFIT = r"(profits?|PAT|net income|earnings|EBITDA|bottom ?line)"
_UP = (
    r"rises?|rose|risen|jumps?|jumped|surges?|surged|soars?|soared|climbs?|climbed|grows?|grew|"
    r"up|higher|increases?|increased|doubles?|doubled|triples?|tripled|zooms?|zoomed|advances?|"
    r"advanced|leaps?|leapt"
)
_DOWN = (
    r"falls?|fell|fallen|drops?|dropped|declines?|declined|dips?|dipped|slips?|slipped|slumps?|"
    r"slumped|plunges?|plunged|tanks?|tanked|crash(es|ed)|tumbles?|tumbled|sinks?|sank|shrinks?|"
    r"shrank|halves|halved|down|lower|contracts?|contracted|decreases?|decreased|slides?|slid"
)
_THEN = (  # its margin or guidance is another thing ("EBITDA margin contracts"), and so is what
    # moved it ("net profit on lower provisions"); a sum may come first
    r"(\s+((?!(margins?|guidance|on|as|amid|with|by|due|from|despite|helped|aided|driven|led|"
    r"backed|thanks|while|but|vs|versus|against|" + _UP + "|" + _DOWN + r")\b)\w+\s+){0,2}?|"
    r"\s+(at|of)\s+" + _SUM + r"\s*,?\s+)"
)
PROFIT_UP = re.compile(
    r"\b" + _PROFIT + _THEN + r"(" + _UP + r")\b|"
    r"\b(rise|jump|surge|growth|increase)\s+in\s+(\w+\s+)?" + _PROFIT + r"\b",
    re.I,
)
PROFIT_DOWN = re.compile(
    r"\b" + _PROFIT + _THEN + r"(" + _DOWN + r")\b|"
    r"\b(fall|drop|decline|dip|plunge|slump)\s+in\s+(\w+\s+)?" + _PROFIT + r"\b",
    re.I,
)
# and so does a loss that grows, or a profit turned into one: "Instamart loss widens to ₹764
# crore", "firm slips into loss in Q3"
LOSS_UP = re.compile(
    r"\b(net\s+)?loss(es)?\s+(\w+\s+)?(widens?|widened|widening|deepens?|deepened|swells?|"
    r"swelled|balloons?|ballooned|jumps?|jumped|rises?|rose|surges?|surged|increases?|"
    r"increased|doubles?|doubled|triples?|tripled|mounts?|mounted)\b|"
    r"\b(swings?|swung|slips?|slipped|slides?|slid|falls?|fell|plunges?|plunged|turns?|turned|"
    r"sinks?|sank)\s+(in)?to\s+(a\s+|the\s+)?(net\s+)?(loss|red)\b|"
    r"\b(wider|bigger|larger|deeper|higher)\s+(\w+\s+)?(net\s+)?loss(es)?\b",
    re.I,
)
# and so does the year ahead that it guides to: "Cupid raises FY27 revenue guidance to ₹880
# crore", "Infosys cuts FY27 guidance; Q2 net profit rises 6.2%" (not what it guides its costs
# or its capex to: "After Cost Guidance Cut")
_GUIDE = r"(guidance|outlook|forecasts?)"
_NOT_COST = r"(?<!cost )(?<!costs )(?<!capex )(?<!expense )(?<!expenses )(?<!tax )(?<!debt )"
_GUIDE_FOR = (
    r"((?!(costs?|capex|expenses?|tax|debt|loss|losses|attrition|NPAs?|provisions?|concerns?|"
    r"worries|fears?|doubts?|questions?|hopes?|but|over|on|about|in|from|amid|to|at|with|as|"
    r"after|despite|by)\b)[A-Za-z][\w&%.+-]*,?\s+){0,4}?"
)
GUIDANCE_UP = re.compile(
    r"\b"
    + _NOT_RATE
    + r"(rais(e|es|ed|ing)|hik(e|es|ed|ing)|lift(s|ed|ing)?|ups|upped|upgrad(e|es|ed|ing)|"
    r"increas(e|es|ed|ing)|boost(s|ed|ing)?|revis(e|es|ed|ing)\s+up(wards?)?)\s+(its\s+|the\s+)?"
    + _GUIDE_FOR
    + _GUIDE
    + r"\b|"
    r"\b" + _NOT_COST + _GUIDE + r"\s+(\w+\s+)?(raised|raise|hiked|hike|lifted|upped|upgraded|"
    r"upgrade|increased|rises|rose|revised\s+up(wards?)?)\b|"
    r"\b"
    + _NOT_RATE
    + r"(higher|raised|upgraded|improved|better)\s+"
    + _GUIDE_FOR
    + r"(guidance|forecasts?)\b|"
    r"\b(positive|upward)\s+revisions?\s+(in|of|to)\s+(its\s+|the\s+)?"
    + _GUIDE_FOR
    + _GUIDE
    + r"\b|"
    r"\b(beats?|tops?|topped|exceeds?|exceeded|exceeding|surpass\w*|above)\s+(the\s+|its\s+)?"
    + _GUIDE_FOR
    + r"guidance\b",
    re.I,
)
GUIDANCE_DOWN = re.compile(
    r"\b"
    + _NOT_RATE
    + r"(cut(s|ting)?|lower(s|ed|ing)?|slash(es|ed|ing)?|trim(s|med|ming)?|reduc(e|es|ed|ing)|"
    r"pare(s|d)?|paring|downgrad(e|es|ed|ing)|revis(e|es|ed|ing)\s+down(wards?)?|"
    r"withdr(aw|aws|awn|ew)|scrap(s|ped)?|drop(s|ped)?|temper(s|ed)?)\s+(its\s+|the\s+)?"
    + _GUIDE_FOR
    + _GUIDE
    + r"\b|"
    r"\b" + _NOT_COST + _GUIDE + r"\s+(\w+\s+)?(cut|cuts|lowered|slashed|trimmed|reduced|pared|"
    r"downgraded|downgrade|revised\s+down(wards?)?|withdrawn|falls?|fell)\b|"
    r"\b"
    + _NOT_RATE
    + r"(lower|reduced|weaker|softer|cut)\s+"
    + _GUIDE_FOR
    + r"(guidance|forecasts?)\b|"
    r"\b(negative|downward)\s+revisions?\s+(in|of|to)\s+(its\s+|the\s+)?"
    + _GUIDE_FOR
    + _GUIDE
    + r"\b",
    re.I,
)
# an approval refused or taken back: "Govt rejects clearance given to Vedanta's project"
DENIED = re.compile(
    r"\b(rejects?|rejected|revokes?|revoked|cancels?|cancell?ed|withdraws?|withdrew|withdrawn|"
    r"denies|denied|refuses?|refused)\s+"
    # what it was for may come first: "PFRDA Cancels Paytm Payments Bank's Atal Pension Yojana
    # Registration"
    r"((?!(to|for|after|as|amid|and|but|on|over|despite|with)\b)[\w'’-]+\s+){0,8}?"
    r"(clearances?|approvals?|licen[cs]es?|permits?|permissions?|nods?|registrations?)\b|"
    r"\b(clearances?|approvals?|licen[cs]es?|permits?|permissions?|nods?|registrations?)\s+"
    r"((is|was|were|are|has been|have been|gets?|got)\s+)?"
    r"(rejected|revoked|cancell?ed|denied|withdrawn|refused)\b",
    re.I,
)
# a broker's call in brackets: "Broker's Call: Solar Industries (Add)", "Dixon Tech (Buy)"
BROKER_UP = re.compile(r"\((buy|add|accumulate|outperform|overweight)\)", re.I)
BROKER_DOWN = re.compile(r"\((sell|reduce|underperform|underweight)\)", re.I)
# a breach or a leak it denies or rules out, which counts neither way: "Bank of Baroda says no
# fresh data leak", "ICICI Bank outage: Internal technical issue, not cyber breach"
NO_BREACH = re.compile(
    r"\b((denies|denied|deny|dismiss(es|ed)?|rejects?|rejected|refutes?|refuted|rules?\s+out|"
    r"ruled\s+out|ruling\s+out)\s+(any\s+|a\s+|the\s+|reports?\s+of\s+(an?\s+)?)?"
    r"(fresh\s+|new\s+|further\s+)?|"
    r"(says|said|confirms?|confirmed|clarifies|clarified)\s+(there\s+(is|was|has\s+been)\s+)?no\s+"
    r"(fresh\s+|new\s+|further\s+)?|no\s+evidence\s+of\s+(any\s+|a\s+)?(fresh\s+|new\s+)?|"
    r"\bnot\s+(a\s+)?|\bno\s+)"
    r"(cyber\s*(security\s+)?)?(data\s+)?(breach(es)?|leaks?|hacks?|hacking|cyber[- ]?attacks?|"
    r"intrusions?|incidents?)"
    # and the claims it answers: "rejects data leak claims", "Responds To 5TB Data Leak Claims"
    r"(\s+(claims?|reports?|allegations?))?\b|"
    r"\b(responds?|responded|reacts?|reacted)\s+to\s+(the\s+)?([\w.-]+\s+){0,2}?(cyber\s*)?"
    r"(data\s+)?(breach|leak|hack|cyber[- ]?attack)s?\s+(claims?|reports?|allegations?)\b",
    re.I,
)
# phrases that cut one way whatever their words, counted before the words and then left out
PHRASES = [
    *((BROKER_UP, 1), (BROKER_DOWN, -1), (DENIED, -1), (NO_BREACH, 0)),
    *((RELIEF, 1), (COMEBACK, 1), (BAD_RISE, -1), (SETBACK, -1), (BAD_FALL, 1)),
    *((GUIDANCE_UP, 2), (GUIDANCE_DOWN, -2)),
    *((PROFIT_UP, 2), (PROFIT_DOWN, -2), (LOSS_UP, -2)),
]

# what the news holds against itself, to the clause's end, is not the way it cuts: "BofA cut
# its target price despite strong growth outlook", "shares rise 3% despite CEO's exit"
DESPITE = re.compile(
    # to the end of the clause, a sum's commas and points with it ("despite Rs 9,292-crore")
    r"\b(despite|in spite of|notwithstanding|even (with|after|as|though))\b"
    r"([^,;:|.?!\u2013\u2014]|(?<=\d)[,.](?=\d))*|"
    # and what it is held against: "No Q3 Margin Expansion Against 50-70 Bps Expansion Guidance"
    r"\b(against|versus|vs\.?)\s+(a\s+|the\s+|its\s+)?([\w.%-]+\s+){0,4}?(guidance|estimates?|"
    r"expectations?|forecasts?|consensus)\b|"
    # what a sum is made of: "Drops Tax Demand Of 1.64 Billion Rupees Including Interest And
    # Penalty"
    r"\b(including|incl\.?|inclusive of)\s+(the\s+)?(interest|penalty|penalties)"
    r"(\s*(,|and|&)\s*(interest|penalty|penalties))?\b",
    re.I,
)

# the move before the news is not the news: "Yes Bank shares slips after rally"
PAST_MOVE = re.compile(
    r"\bafter\s+(a\s+|the\s+|its\s+|their\s+)?((recent|sharp|strong|big|massive|early|initial|"
    r"multibagger|stellar|blistering|record|steep|brief|January|February|March|April|May|June|July|"
    r"August|September|October|November|December|\d+(\.\d+)?\s?%|[\w-]+-(day|session|week|month|"
    r"year))\s+){0,2}(rally|rallies|gains|surge|run-?up|upmove|fall|falls|decline|slump|drop|"
    r"losses|sell-?off|correction|crash)\b|"
    # "Groww Shares Slip a Day After Hitting Record High"
    r"\bafter\s+(hitting|touching|scaling|reaching|a)\s+(a\s+)?(fresh\s+|new\s+)?(record|all-time|"
    r"52-week|lifetime)\s+(highs?|peaks?|lows?)\b",
    re.I,
)

# the market's move beside the stock's ("rises despite market fall", "bucking broader
# market decline") says nothing about the stock
MARKET_MOVE = re.compile(
    r"\b(despite|amid|as|bucking|defying|in|on|with)\s+(a\s+|the\s+)?(weak\s+|broad(er)?\s+|"
    r"overall\s+)?(markets?|Sensex|Nifty|indices|benchmarks?|Dalal Street|D-Street)\s+(\w+\s+)?"
    r"(falls?|fell|drops?|declines?|weakness|sell-?off|crash\w*|rout|slump\w*|rall\w*|gains?|"
    r"rises?|surg\w*)\b",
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
    """A fall of 10% or more in the share price on the day ("crashes 20%",
    "down 12.5 per cent"), not in profit or sales ("profit falls 30%"), not
    over months ("down 38% in 3 months") and not a range over a group of
    stocks ("jewellery stocks fall up to 10%")."""
    falls = [(m, m.group(3), m.group(2)) for m in _FALL.finditer(title)]
    for m in _FALL_NOUN.finditer(title):
        clause = re.split(r"[:;|]", title[: m.start()])[-1]
        if not re.search(r"\b(shares?|stocks?|scrip|share price)\b", clause, re.I) or re.search(
            r"\bafter\s+(\w+\s+){0,2}$", clause, re.I
        ):
            continue  # a fall of the share's, told in its clause, and not the one before the news
        filler = re.search(r"((up ?to|upto|as much as|nearly|over|about)\s+)?$", clause)
        falls.append((m, m.group(1), filler.group(0)))
    for m, size, filler in falls:
        if float(size) < 10:
            continue
        before = title[max(0, m.start() - 40) : m.start()]
        # what fell is named in the same clause, and the share not after it ("Volume shocker:
        # Kaynes tanks 10%" and "Revenue misses estimates, Cupid stock falls 12%" are the share's)
        clause = re.split(r"[:;|]", before)[-1]
        named = [w.end() for w in NOT_PRICE.finditer(clause)]
        if named and not _SHARE_WORD.search(clause, named[-1]):
            continue
        if _OVER_TIME.search(title[m.end() :]):
            continue
        if _YEAR_BEFORE.search(before) or _NOT_SHARE_BEFORE.search(before):
            continue
        if re.search(r"up ?to", filler, re.I) and re.search(r"\bstocks\b|,", before, re.I):
            continue
        return True
    return False


# the kind of serious news each of SERIOUS's words tells
_KINDS = [
    ("fall", re.compile(r"lower circuit", re.I)),
    ("pledge", re.compile(r"pledg", re.I)),
    ("default", re.compile(r"default|insolven|bankrupt|NCLT|winding up|going concern", re.I)),
    ("probe", re.compile(r"raid|search operation|Enforcement|CBI|laundering|PMLA", re.I)),
    ("fraud", re.compile(r"fraud|scam|forensic|irregularit|whistle", re.I)),
    ("delisting", re.compile(r"delist", re.I)),
    ("suspension", re.compile(r"suspen", re.I)),
    (
        "regulator",
        re.compile(
            r"SEBI|show[- ]cause|import alert|warning letter|OAI|official action indicated", re.I
        ),
    ),
]


def serious_kinds(title: str, moves: str | None = None) -> set[str]:
    """What makes a headline serious news: "fraud", "default", "probe",
    "regulator", "exit" (of the people at the top), "arrest", "auditor",
    "fall" (a lower circuit or a fall of 10%) and the like; none when it is
    not. Frauds on customers and cyber attacks are taken out first (bad for a
    bank, but not what sinks it). ``moves``: the part of the headline that
    tells of the stock's own share price, when the rest tells of another's."""
    if OLD_CASES.search(title):
        return set()
    top = top_role(title)
    text = NOT_SERIOUS.sub(" ", title)
    if USERS_WARNED.search(title):  # a scam aimed at its users, not one of its own
        text = re.sub(r"\b(fraud\w*|scam\w*|cheat\w*|rackets?)\b", " ", text, flags=re.I)
    if CYBER.search(title) or (STAFF.search(title) and not top):
        # the case is the hackers' or an employee's: its fraud, raid or arrest is not serious
        text = re.sub(
            r"\b(fraud\w*|scam\w*|raid(s|ed|ing)?|search operations?|CBI|money laundering|PMLA|"
            r"Enforcement Directorate|forensic|irregularit\w*)\b",
            " ",
            text,
            flags=re.I,
        )
        text = ED.sub(" ", text)
    kinds = {
        next((kind for kind, rx in _KINDS if rx.search(m.group(0))), "other")
        for m in SERIOUS.finditer(text)
    }
    if ED.search(text):
        kinds.add("probe")
    if top and EXIT.search(text):
        kinds.add("exit")
    if top and ARREST.search(text):
        kinds.add("arrest")
    if AUDITOR_FLAGS.search(text):
        kinds.add("auditor")
    if big_fall(text):
        kinds.add("fall")
    if moves is not None:
        kinds.discard("fall")
        if re.search(r"\blower circuits?\b", moves, re.I) or big_fall(moves):
            kinds.add("fall")
    return kinds


def serious_news(title: str, moves: str | None = None) -> bool:
    return bool(serious_kinds(title, moves))


# The stock as the one going to court or sending the notice, so the insolvency or the
# show-cause notice is the other side's: "NCLT admits AU Small Finance Bank's insolvency
# plea against SLN Projects", "Bank of Baroda moves NCLT against Go First", "de-empanelment
# of an advocate by Bank of Baroda".
_ACTS_AFTER = re.compile(
    r"^(?:'s?)?\s+(?:[\w-]+\s+){0,3}?(?:plea|petition|application|case|suit|complaint|claim)s?"
    r"\s+against\b|^\s+(?:files?|filed|moves?|moved|drags?|takes?|initiates?|seeks?|"
    r"approaches)\b.{0,60}?\bagainst\b",
    re.I,
)
_ACTS_BEFORE = re.compile(r"\b(?:filed|moved|initiated|brought|sought|by)\s+(?:the\s+)?$", re.I)
# A fraud on a bank and the agencies' work against those who did it: "ED attaches
# properties in Rs 255-crore Bank of Baroda fraud probe", "CBI books firm for cheating SBI",
# "SBI classifies the company's loan account as fraud", "Pune police arrest couple in Bank of
# Maharashtra's Rs 92.54-crore fraud case".
_BANK_FRAUD_AFTER = re.compile(
    r"^(?:'s)?\s+(?:(?:Rs\.?|₹|INR)\s?[\d.,]+\s*-?\s*(?:crores?|cr|lakhs?)?\s+)?(?:loan\s+)?"
    r"(?:fraud|scam)\b",
    re.I,
)
_DEFRAUDED_BEFORE = re.compile(
    r"\b(?:cheat(?:s|ed|ing)?|defraud\w*|dup(?:e|es|ed|ing)|(?:fraud|scam)\s+(?:on|against|with))"
    r"\s+(?:the\s+)?$",
    re.I,
)
_FRAUD_AT_BEFORE = re.compile(r"\b(?:fraud|scam)\s+(?:at|in)\s+(?:the\s+)?$", re.I)
_CALLS_IT_FRAUD = re.compile(
    r"^\s+(?:classif|declar|tag|label|report)\w*\b.{0,60}?\bas\s+(?:a\s+)?(?:wilful\s+)?fraud",
    re.I,
)
# A fraud on a bank this big (in crore of rupees) is the bank's own serious news: "Rs
# 11,400-crore fraud at PNB: CBI arrests 3".
BIG_FRAUD = 1000
_AMOUNT = re.compile(
    r"(?:(?P<usd>US\$|\$|USD)|Rs\.?|₹|INR)\s?(?P<n>\d[\d,]*(?:\.\d+)?)\s*-?\s*"
    r"(?P<unit>lakh[-\s]crores?|crores?|cr|lakhs?|billion|bn|million|mn)?\b",
    re.I,
)
_RUPEES = {"lakh crore": 1e12, "crore": 1e7, "cr": 1e7, "lakh": 1e5, "billion": 1e9, "bn": 1e9}
_RUPEES |= {"million": 1e6, "mn": 1e6, "": 1.0}


def amount_crore(title: str) -> float:
    """The largest sum a headline names, in crore of rupees (a dollar taken
    as 85 rupees): "Rs 92.54-crore" is 92.54, "₹1.2 lakh crore" 120,000."""
    best = 0.0
    for m in _AMOUNT.finditer(title):
        unit = re.sub(r"[-\s]+", " ", (m["unit"] or "").lower())
        unit = "lakh crore" if "crore" in unit and "lakh" in unit else unit.rstrip("s")
        rupees = float(m["n"].replace(",", "")) * _RUPEES[unit] * (85 if m["usd"] else 1)
        best = max(best, rupees / 1e7)
    return best


# The stock's goods stolen or copied: "Stolen Harley-Davidson, Royal Enfield bikes reappear
# after fraud arrest", "Counterfeit Colgate toothpaste seized".
_STOLEN_BEFORE = re.compile(
    r"\b(?:stolen|counterfeit|spurious|pirated)\s+(?:[\w&.'-]+,?\s+){0,3}$", re.I
)
# A borrower's default on a bank's loan: "Has the Indian Bank interest default been resolved?",
# "Jet Airways defaults on payments to SBI-led consortium".
_LENT_AFTER = re.compile(
    r"^(?:'s)?\s+(?:loan|interest|dues|debt|repayment|payment)s?\s+defaults?\b", re.I
)
_DEFAULTED_ON_BEFORE = re.compile(r"\bdefault\w*\s+(?:on|to)\s+(?:[\w-]+\s+){0,3}$", re.I)
_AGAINST_THEM = re.compile(
    r"\b(?:attach\w*|arrest\w*|chargesheet\w*|book(?:s|ed)|convict\w*|sentenc\w*|seiz\w*|"
    r"freez\w*|auction\w*|recover\w*|question\w*|examin\w*|interrogat\w*|detain\w*|"
    r"nab(?:s|bed)?|suspects?|accused|custody|held|caught|busted|police|cops|routed|trail)\b",
    re.I,
)


# the stock named as where an order comes from: "SPML Infra wins Rs 532 crore order from
# Power Grid Corporation of India", "Ion Exchange Bags ₹162 Crore Contract From BPCL"
_ORDER_FROM_BEFORE = re.compile(
    r"\b(orders?|contracts?|deals?|projects?|LoA|LoI|letters? of (award|intent|acceptance)|LNTP|"
    r"notices? to proceed)\b[^,;:|]{0,60}\b(from|by)\s+(the\s+)?$|"
    # or where money another has raised or got comes from: "NDTV secures Rs 287 crore from Adani
    # Enterprises", "VB Group secures INR 125 crore construction finance from AU Small Finance Bank"
    r"\b(gets?|got|secures?|secured|raises?|raised|receives?|received|avails?|availed|"
    r"mobilis\w*|mobiliz\w*)\s+[^,;:|]{0,20}?(Rs\.?|₹|INR|USD|\$)\s?[\d,.]+[^,;:|]{0,50}\bfrom\s+"
    r"(the\s+)?$|"
    # or for it, after another won it: "Pace Digitek subsidiary bags ₹367 crore BESS order for
    # NTPC Mouda project" (not "Big order for BHEL")
    r"\b(gets?|got|bags?|bagged|wins?|won|secures?|secured|receives?|received|lands?|landed|"
    r"clinch\w*|grabs?)\s+[^,;:|]{0,60}\b(orders?|contracts?|LoA|LoI)\s+for\s+(the\s+)?$|"
    # or just after it, as the one the work is for: "Magellanic Cloud Arm Bags ₹110 Crore
    # Surveillance LOI, Bank Of Maharashtra To Secure 1,400+ Sites"
    r"\b(gets?|got|bags?|bagged|wins?|won|secures?|secured|receives?|received|lands?|landed|"
    r"clinch\w*|grabs?)\s+[^;:|]{0,60}\b(orders?|contracts?|LoA|LoI)\s*,\s*$",
    re.I,
)
# or as whose order another has won: "Magellanic Cloud Gets ₹110-Crore Bank Of Maharashtra LOI"
_WON_BEFORE = re.compile(
    r"\b(gets?|got|bags?|bagged|wins?|won|secures?|secured|receives?|received|lands?|landed|"
    r"clinch\w*|grabs?)\s+[^,;:|]{0,30}$",
    re.I,
)
# "Leighton Asia wins Vedanta Gulf of Cambay contract"
_ORDER_AFTER = re.compile(r"^('s)?\s+(\w+\s+){0,3}?(orders?|contracts?|LoA|LoI)\b", re.I)
# or as whose award, title or meet another has won: "School Wins Prestigious Wipro Earthian
# National Award", "Safari Royals, Shiksha Niketan win Tata Motors cricket titles"
_PRIZE_AFTER = re.compile(
    r"^('s|s')?\s+((?!(is|was|as|wins?|won|bags?|bagged|gets?|got|receives?|received|secures?|"
    r"secured|clinch\w*|lifts?|lifted)\b)[\w'-]+\s+){0,3}?(awards?|titles?|troph(y|ies)|"
    r"prizes?|cups?|scholarships?|fellowships?|medals?|meets?|summits?)\b",
    re.I,
)
# the stock named as the one to be paid: "tribunal directs NHAI to pay ₹1,200 crore to IRB"
_PAID_BEFORE = re.compile(
    r"\bto\s+(pay|refund|compensate)\b([^,;:|]|(?<=\d),(?=\d)){0,60}"
    r"\b(to|in favou?r of)\s+(the\s+)?$",
    re.I,
)
# the stock named as the one beaten: "Jio Beats Airtel on Network Latency", "Zomato Retains
# Edge Over Swiggy", "cybersecurity business overtakes TCS"
_BEATEN_BEFORE = re.compile(
    r"\b(beats?|beaten|outpaces?|outpaced|outpace|overtakes?|overtook|overtaken|pips?|pipped|"
    r"outshines?|outshone|outperforms?|outperformed|trumps?|edges? out|dethrones?|dethroned|"
    r"displaces?|displaced|replaces?|replaced|(retains?|keeps?|has|holds?|widens?|extends?)\s+"
    r"(its\s+|an?\s+)?(edge|lead)\s+over)\s+(rivals?\s+|the\s+|its\s+rival\s+)?$|"
    # or the one a contract was won over: "Bharat Forge wins contract over Tata, L&T"
    r"\b(wins?|won|bags?|bagged|secures?|secured|beats?)\s+[^;:|]{0,40}?\bover\s+(rivals?\s+)?"
    r"([\w&.'-]+,?\s+(and\s+)?){0,3}$",
    re.I,
)
# or as the one ahead: "Yes Bank lags Federal Bank in valuation", "Reliance Jio Loses Ground to
# Airtel"
_AHEAD_BEFORE = re.compile(
    r"\b((lags?|lagged|lagging|trails|trailed|trailing)\s+(behind\s+)?|"
    r"(falls?|fell|falling|slips?|slipped)\s+behind\s+|"
    r"(loses?|lost|losing|cedes?|ceded|ceding)\s+(out|ground|(market\s+)?share|customers|"
    r"subscribers|users|(the\s+)?top spot|(the\s+)?crown|(the\s+|its\s+)?lead|(its\s+)?edge)"
    r"\s+to\s+)(rivals?\s+|the\s+)?$",
    re.I,
)
# the stock named as the one a contract is given to or signed with: "NTPC awards ₹2,000 crore
# order to BHEL", "Defence Ministry signs ₹440-crore contract with BEL", "Duopharma signs
# 10-year contract with Biocon to manufacture insulin" (not "L&T signs contract with Reliance":
# either side signs)
_GIVEN = r"(awards?|awarded|places?|placed|gives?|gave|hands?|handed|issues?|issued)"
_CONTRACT = (
    r"(an?\s+|the\s+)?([\w₹$.,-]+\s+){0,5}?(contracts?|orders?|LoA|LoI|letters? of (award|intent))"
)
_SUPPLIER_BEFORE = re.compile(
    r"\b(" + _GIVEN + r"\s+" + _CONTRACT + r"\s+(to|on|with)|"
    r"(ministry|MoD|government|govt|Centre|Army|Navy|Air Force|IAF|Coast Guard|Railways|NHAI|"
    r"DRDO|ISRO|authority)\s+(signs?|signed|inks?|inked|finali[sz]es?|finali[sz]ed)\s+"
    + _CONTRACT
    + r"\s+with)\s+(the\s+)?$",
    re.I,
)
_SIGNED_BEFORE = re.compile(
    r"\b(signs?|signed|inks?|inked|finali[sz]es?|finali[sz]ed)\s+"
    + _CONTRACT
    + r"\s+with\s+(the\s+)?$",
    re.I,
)
_SUPPLIES_AFTER = re.compile(
    r"^('s)?\s+(\w+\s+){0,2}?(to|for)\s+(the\s+)?(suppl(y|ying)|manufactur\w*|build\w*|mak(e|ing)|"
    r"develop\w*|deliver\w*|provid\w*|construct\w*|install\w*|execut\w*|produc\w*)\b",
    re.I,
)
# the stock named as the one that gives it: "NTPC awards ₹2,000 crore order to BHEL"
_GIVES_AFTER = re.compile(
    r"^('s)?\s+(\w+\s+){0,2}?" + _GIVEN + r"\s+" + _CONTRACT + r"\s+(to|on)\b", re.I
)
# the stock named as the side a ruling is for: "CESTAT Rules in Favour of PNB"
_FAVOUR_BEFORE = re.compile(
    r"\b(rules?|ruled|ruling|verdict|order|award)\s+in favou?r of\s+$", re.I
)
# the stock named as the side whose case was thrown out: "SC dismisses Vodafone Idea plea
# against AGR dues", "Supreme Court Dismisses Appeal by Life Insurance Corporation", "BPCL's
# appeal dismissed"; or upheld: "Supreme Court Upholds Tata Steel's Claim for Royalty Refund"
_SUIT = r"(appeals?|pleas?|petitions?|challenges?|suits?|review petitions?|claims?)"
_LOST_BEFORE = re.compile(
    r"\b(dismiss(es|ed)?|rejects?|rejected|junks?|junked|throws? out|threw out|turns? down|"
    r"turned down)\s+(the\s+|an?\s+)?(?P<by>" + _SUIT + r"\s+(filed\s+|moved\s+)?by\s+)?$",
    re.I,
)
_UPHELD_BEFORE = re.compile(r"\b(upholds?|upheld|allows?|allowed|accepts?|accepted)\s+$", re.I)
# or the side a case thrown out was against: "SC dismisses plea against Vodafone Idea"
_THROWN_AGAINST = re.compile(
    r"\b(dismiss(es|ed)?|rejects?|rejected|junks?|junked|throws? out|threw out|turns? down|"
    r"turned down|quash(es|ed)?)\s+(the\s+|an?\s+)?" + _SUIT + r"\s+(filed\s+|moved\s+)?"
    r"against\s+$",
    re.I,
)
_SUIT_AFTER = re.compile(r"^('s|s')?\s+([\w.&-]+('s)?\s+){0,2}?" + _SUIT + r"\b", re.I)
_SUIT_ENDED = r"\s+((is|was|were|are|gets?|got)\s+)?"
_LOST_AFTER = re.compile(
    r"^('s|s')?\s+([\w.&-]+\s+){0,2}?"
    + _SUIT
    + _SUIT_ENDED
    + r"(dismissed|rejected|junked|thrown out|turned down|struck down)\b",
    re.I,
)
_UPHELD_AFTER = re.compile(
    r"^('s|s')?\s+([\w.&-]+\s+){0,2}?" + _SUIT + _SUIT_ENDED + r"(allowed|accepted|upheld)\b",
    re.I,
)


def _case_side(read: str, start: int, end: int) -> int:
    """-1 when the stock named at ``read[start:end]`` lost its case, 1 when its
    case was upheld or one against it thrown out, else 0."""
    before, after = read[:start], read[end:]
    lost = _LOST_BEFORE.search(before)
    if (lost and (lost["by"] or _SUIT_AFTER.match(after))) or _LOST_AFTER.match(after):
        return -1
    if (
        (_UPHELD_BEFORE.search(before) and _SUIT_AFTER.match(after))
        or _UPHELD_AFTER.match(after)
        or _THROWN_AGAINST.search(before)
    ):
        return 1
    return 0


def customer(title: str, spans: list[tuple[int, int]]) -> bool:
    """The stock is the customer of an order another has won: the headline
    names it only as where the order comes from, or as whose it is; or it is
    the one whose award or title another has won."""
    title = _as_read(title)
    return bool(spans) and all(
        _ORDER_FROM_BEFORE.search(title[:start])
        or (_WON_BEFORE.search(title[:start]) and _ORDER_AFTER.search(title[end:]))
        or (_WON_BEFORE.search(title[:start]) and _PRIZE_AFTER.match(title[end:]))
        or _GIVES_AFTER.match(title[end:])
        for start, end in spans
    )


def others_case(title: str, spans: list[tuple[int, int]], bank: bool) -> set[str]:
    """The kinds of serious news (serious_kinds) in a headline that are
    another's: the stock is the one going to court or sending the notice, its
    goods are the ones stolen or copied, or, for a bank, it is the one
    defrauded or the lender a borrower did not repay. ``spans``: where the
    headline names the stock. When it names the people at the top, nothing is
    set aside."""
    title = _as_read(title)
    if TOP.search(title):
        return set()
    out = set()
    for start, end in spans:
        before, after = title[:start], title[end:]
        if _ACTS_AFTER.search(after) or _ACTS_BEFORE.search(before):
            out |= {"default", "regulator"}
        if _STOLEN_BEFORE.search(before):
            out |= {"fraud", "probe", "regulator"}
        if bank and (_LENT_AFTER.search(after) or _DEFAULTED_ON_BEFORE.search(before)):
            out.add("default")
        if bank and (
            _DEFRAUDED_BEFORE.search(before)
            or _CALLS_IT_FRAUD.search(after)
            or (
                (_BANK_FRAUD_AFTER.search(after) or _FRAUD_AT_BEFORE.search(before))
                and _AGAINST_THEM.search(title)
                and amount_crore(title) < BIG_FRAUD
            )
        ):
            out |= {"fraud", "probe"}
    return out


def item_kinds(item: dict) -> set[str]:
    """serious_kinds of a headline; for an NSE filing, the kinds its rules
    found, in the headlines' words ("top executive leaves" is "exit")."""
    if item.get("kinds"):
        return {filings.HEADLINE_KIND.get(k, k) for k in item["kinds"].split("; ")}
    return serious_kinds(item["t"])


# where a headline about several stocks turns from one to the next
_CLAUSE = re.compile(r"\s*(?:;|\||\s[-\u2013\u2014]\s)\s*")
# words of a share price's move
# the share's move with its size: "Yes Bank shares fall 7% after board approves SMBC deal"
_STATED = re.compile(
    r"\b(shares?|stocks?|scrip|share price)\s+(\w+\s+){0,2}?(?:(?P<up>rise|rose|rising|jump|"
    r"surg|soar|rall|gain|climb|zoom|spurt|rocket|advanc|rebound|recover)|(?P<down>fall|fell|drop|"
    r"declin|slip|slid|tumbl|plung|crash|tank|slump|sink|sank|dip|skid|plummet|shed|lose|lost|"
    r"div(?:e|es|ed|ing)))"
    r"\w*\s+(\w+\s+){0,3}?\d+(\.\d+)?\s?(%|pc|per ?cent)|"
    # or the day it closed: "Yes Bank shares close 4% higher", "shares end nearly 6 pc lower"
    r"\b(shares?|stocks?|scrip|share price)\s+(\w+\s+){0,2}?(close[sd]?|closing|end(s|ed|ing)?|"
    r"settle[sd]?|settling|trade[sd]?|trading|open(s|ed|ing)?)\s+(\w+\s+)?\d+(\.\d+)?\s?"
    r"(%|pc|per ?cent)\s+(?:(?P<up2>higher|up)|(?P<down2>lower|down))\b|"
    # or where it stands: "Zee Entertainment stock down 3%", "shares are up 11% on Thursday"
    r"\b(shares?|stocks?|scrip|share price)\s+((is|are|was|were|trades?|traded|trading)\s+)?"
    r"(?:(?P<up3>up)|(?P<down3>down))\s+(\w+\s+){0,2}?\d+(\.\d+)?\s?(%|pc|per ?cent)",
    re.I,
)
_MOVE = re.compile(
    r"\b(surg|soar|jump|rall|zoom|gain|rise|rising|rose|climb|spurt|rocket|plung|crash|tank|"
    r"slump|fall|fell|drop|declin|dip|slid|sink|sank|tumbl|plummet|crack|div(?:e|es|ed|ing)|"
    r"skid)\w*|"
    r"\b(upper|lower) circuit|\bhits? (a )?(new|fresh|record|52-week|all-time) (high|low)",
    re.I,
)


def own_part(title: str, symbol: str, match: Matcher) -> str:
    """The part of a headline about several stocks that tells of this one:
    its clauses (split at semicolons, bars and dashes) that name it. In "New
    F&O stocks: Groww hits new high; Cupid tanks 10%", Cupid's fall is not
    Groww's."""
    parts = [p for p in _CLAUSE.split(title) if p.strip()]
    mine = [p for p in parts if match.names(symbol, p)]
    return "; ".join(mine) if len(parts) > 1 and mine else title


def rule_tags(
    title: str, named: int = 1, part: str | None = None, others: set[str] = frozenset()
) -> dict:
    """Tags for a headline that names ``named`` of the stocks. ``part``: the
    part of it about the stock (own_part). When the headline names other
    stocks of the 200 too, its tags come from that part; when that part tells
    of the stock's own move ("Groww hits new high; Cupid tanks 10%"), that
    part gives its direction and its falls. ``others``: kinds of serious news
    in it that are another's (others_case)."""
    title = whole = _as_read(title)
    roundup = (
        named >= 3 or bool(ROUNDUP.search(title)) or (named >= 2 and bool(LISTS.search(title)))
    )
    moves = None
    if part is not None and named > 1:
        title = _as_read(part)
    elif part is not None and _MOVE.search(part):
        moves = _as_read(part)
    event = next(
        (
            name
            for name, rx in EVENTS
            if _event_search(rx, title)
            and not (name == "order" and LEGAL_ORDER.search(title))
            and not (name == "management" and not MANAGEMENT_CHANGE.search(title))
        ),
        "regulator" if LEGAL_ORDER.search(title) else "other",
    )
    if event == "pledge" and PLEDGE_OFF.search(title):
        score = 1  # promoters releasing pledged shares
    else:
        own = MARKET_MOVE.sub(" ", title if moves is None else moves)
        rest = PAST_MOVE.sub(" ", DESPITE.sub(" ", own))
        score = sum(sign * len(rx.findall(rest)) for rx, sign in PHRASES)
        for rx, _ in PHRASES:
            rest = rx.sub(" ", rest)
        legal = [m.span() for m in LEGAL_ORDER.finditer(rest)]  # a tax order got is no win
        wins = [m.span() for m in GOOD.finditer(rest)]
        wins += [m.span("verb") for m in APPROVED_BY.finditer(rest)]
        good = [(s, e) for s, e in wins if not any(a < e and s < b for a, b in legal)]
        score += len(good) - len(BAD.findall(rest))
        if VISA_COUNT.search(whole):
            score = 0  # a count of the visas its staff got is not news of its business
        stated = _STATED.search(own)
        closed = stated and (stated["up2"] or stated["down2"])
        if closed and stated.start() > len(_CLAUSE.split(own)[0]):
            stated = None  # a close told after the news ("| shares closed 0.79% higher") is a note
        if stated:  # the share's own move, as the headline puts it first, is the way it cuts
            score = 1 if stated["up"] or stated["up2"] or stated["up3"] else -1
        if big_fall(own) or re.search(r"\blower circuit", own, re.I):
            score = min(score, -1)  # a fall of 10% or a lower circuit is bad news, whatever else
    direction = "good" if score > 0 else "bad" if score < 0 else "neutral"
    serious = not roundup and direction == "bad" and bool(serious_kinds(title, moves) - others)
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


def claude_tags(
    items: list[dict], names: dict[str, str], client=None, deadline: float | None = None
) -> tuple[int, list[str]]:
    """Tag ``items`` (dicts with symbol, title, source) with Claude, in
    place; returns how many were tagged and the problems met. Items Claude
    did not tag keep their rule tags. No request starts after ``deadline``
    (a time.monotonic() value)."""
    if not items:
        return 0, []
    if client is None:
        try:
            import anthropic
        except ImportError:
            return 0, ["the anthropic package is not installed (pip install -r requirements.txt)"]
        client = anthropic.Anthropic(max_retries=2, timeout=120.0)  # the step has 25 minutes
    done, problems = 0, []
    for start in range(0, len(items), CLAUDE_BATCH):
        if deadline is not None and time.monotonic() > deadline:
            problems.append(f"out of time: rule tags kept for {len(items) - start} headlines")
            break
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
        self.failing = 0  # searches in a row that got no answer
        self.slowed = 0  # times it asked to slow down (HTTP 429)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": BROWSER, "Accept-Language": "en-IN,en;q=0.9"})
        self.last = 0.0

    def get(self, url: str, attempts: int = 5) -> bytes | None:
        """The feed, or None. After a search without an answer, the next tries
        twice only, so a run that Google has stopped answering ends soon."""
        import requests

        if self.failing:
            attempts = min(attempts, 2)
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
                    self.failing = 0
                    if self.gap > self.base and self.ok % 20 == 0:
                        self.gap = max(self.base, self.gap / 2)
                    return r.content
                status, retry = r.status_code, r.headers.get("Retry-After")
                if status not in (429, 500, 502, 503, 504):
                    log.warning("Google News answered HTTP %s", status)
                    self.failing += 1
                    return None
            if status == 429:
                self.slowed += 1
                if self.gap < 30.0:
                    self.gap = min(30.0, self.gap * 2)
                    log.info("Google News asked to slow down: %.0f s between searches", self.gap)
            if attempt == attempts - 1:
                break
            pause = float(retry) if retry and retry.isdigit() else 15 * (attempt + 1)
            time.sleep(min(120.0, pause) * (1 + random.random() / 4))
        self.failing += 1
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
    """The rows of the month files, without any line cut short or run
    together with another (a run stopped while it wrote)."""
    rows = []
    for month in sorted(months):
        path = folder / f"{month}.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                part = list(csv.DictReader(f))
            whole = [r for r in part if None not in r and None not in r.values()]
            if len(whole) < len(part):
                log.warning("%s: broken lines left out: %d", path, len(part) - len(whole))
            rows.extend(whole)
    return rows


def append_csv(folder: Path, rows: list[dict], columns: list[str], month_of) -> None:
    """Add ``rows`` to the month files in ``folder`` (``month_of(row)`` names
    the month), writing the header in a new file. A file written with other
    columns (an older version's) is first rewritten with these, so every
    line keeps to its header."""
    folder.mkdir(parents=True, exist_ok=True)
    by_month: dict[str, list[dict]] = {}
    for r in rows:
        by_month.setdefault(month_of(r), []).append(r)
    for month, part in sorted(by_month.items()):
        path = folder / f"{month}.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if header != columns:
                _write_csv(path, read_csvs(folder, [month]), columns)
        old = path.read_bytes() if path.exists() else b""
        old = old[: old.rfind(b"\n") + 1]  # a last line cut short would run into the next
        with whole(path) as tmp:
            tmp.write_bytes(old)
            with open(tmp, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
                if not old:
                    w.writeheader()
                w.writerows(part)


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with whole(path) as tmp, open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


@contextmanager
def whole(path: Path):
    """Write a file whole or not at all: the caller writes the file this
    gives, which then takes ``path``'s place. A run stopped halfway leaves
    the last complete file."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text(path: Path, text: str) -> None:
    with whole(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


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


def in_order(wide: Path, symbols: list[str], since: dict | None = None) -> list[str]:
    """Holdings first, then the books, so a run that is short of time covers
    what matters most; then the rest, those Google News last answered for
    longest ago first (``since``, from last_searched: runs cut short take
    turns at the end of the list), then by today's rank."""
    lists = [list(held(wide))]
    for path in (wide / "book.csv", wide / "ml" / "book.csv", wide / "ranking.csv"):
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                lists.append([r["symbol"] for r in csv.DictReader(f) if r.get("symbol")])
        else:
            lists.append([])
    first = [s for chosen in lists[:3] for s in chosen]
    top = {s: i for i, s in reversed(list(enumerate(first)))}
    rank = {s: i for i, s in reversed(list(enumerate(lists[3])))}
    since = since or {}

    def key(s: str) -> tuple:
        if s in top:
            return (0, top[s], "", 0, s)
        return (1, 0, since.get(s) or "", rank.get(s, len(rank)), s)

    return sorted(symbols, key=key)


def window(previous: dict, now: datetime, days: int | None) -> int:
    """Days to search back: from a day before the last run, 2 to 7."""
    if days:
        return max(1, min(30, days))
    return since_days(previous.get("run_at"), now)


def since_days(at: str | None, now: datetime) -> int:
    """Days to search back to reach a day before ``at``, 2 to 7; 7 when
    there is no ``at``."""
    try:
        last = datetime.fromisoformat(at.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return WEEK
    gap = (now - last).total_seconds() / 86400
    return max(2, min(WEEK, int(gap) + 2))


def last_searched(previous: dict, symbols) -> dict[str, str | None]:
    """When Google News last answered for each stock, from the run before:
    the stocks that run did not get keep their time in ``behind``; the rest
    were searched in it. None for a stock never searched."""
    g = (previous.get("sources") or {}).get("google_news") or {}
    behind = g.get("behind")
    if behind is None:  # written before ``behind``: those it missed count as never searched
        behind = dict.fromkeys((g.get("failed") or []) + (g.get("not_reached") or []))
    known = previous.get("stocks") or {}
    run_at = previous.get("run_at")
    return {s: behind[s] if s in behind else (run_at if s in known else None) for s in symbols}


def cut_short(now_fo: set[str], before) -> bool:
    """An F&O list that drops more than a fifth of the names at once (and
    more than ten): a broken or cut-off file, for NSE adds and drops a few
    stocks at a time."""
    gone = len(set(before) - now_fo)
    return gone > 10 and gone > len(before) / 5


def _fo_entries(folder: Path, now_fo: set[str] | None, today: str) -> tuple[list[dict], dict]:
    """Stocks that joined or left the F&O list since the last run (fo.csv),
    and the list now with since when each is on it, for fo.csv."""
    path = folder / "fo.csv"
    before: dict[str, str] = {}
    if path.exists():  # a file without its columns counts as none, and is written anew
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("symbol")]
        before = {r["symbol"]: r.get("since") or "" for r in rows}
    if now_fo is None:
        return [], before
    changes = []
    if before:
        changes += [{"symbol": s, "event": "fo_in"} for s in sorted(now_fo - set(before))]
        changes += [{"symbol": s, "event": "fo_out"} for s in sorted(set(before) - now_fo)]
    since = {s: before.get(s, today if before else "") for s in sorted(now_fo)}
    return changes, since


def read_deals(nse, folder: Path, names: dict[str, str], now: datetime) -> tuple[dict, list, list]:
    """NSE's bulk and block deals in the stocks: (each file's status, the
    deals on record this month and last, the new ones for deals/)."""
    status, deals = {}, []
    for kind in ("bulk", "block"):
        body = nse(NSE_FILES[kind])
        try:
            got = parse_deals(body, kind) if body else None
        except ValueError as e:
            log.warning("%s", e)
            got = None
        status[kind] = "ok" if got is not None else "failed"
        deals += [d for d in got or [] if d["symbol"] in names]
    old = read_csvs(folder / "deals", _months(now, 1))
    have = {tuple(str(d.get(c, "")) for c in DEAL_COLS) for d in old}
    fresh = []
    for d in deals:
        key = tuple(str(d[c]) for c in DEAL_COLS)
        if key not in have:
            have.add(key)
            fresh.append(d)
    return status, old, fresh


def fo_news(nse, folder: Path, names: dict[str, str], stamp: str) -> tuple[str, list, dict]:
    """The stocks that joined or left NSE's F&O list since the last run:
    (the file's status, an item for each, the list's names and since when)."""
    body = nse(NSE_FILES["fo"])
    try:
        fo_now = parse_fo(body) if body else None
    except ValueError as e:
        log.warning("NSE's F&O list: %s", e)
        fo_now = None
    if fo_now and cut_short(fo_now, _fo_entries(folder, None, "")[1]):
        log.warning("NSE's F&O list has %d names, too few to be whole: not used", len(fo_now))
        fo_now = None  # else every stock missing from it would leave F&O
    changes, since = _fo_entries(folder, fo_now or None, stamp[:10])
    items = []
    for c in changes:
        if c["symbol"] not in names:
            continue
        title = (
            "Joins NSE's futures and options list"
            if c["event"] == "fo_in"
            else "Leaves NSE's futures and options list"
        )
        items.append(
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
    return ("ok" if fo_now else "failed"), items, since


def price_falls(wide: Path, names: dict[str, str], now: datetime, stamp: str) -> list[dict] | None:
    """The stocks' falls of 10% or more in a day in the past week, from NSE's
    closing prices (wide/stocks/prices.csv: splits, bonuses and dividends
    taken out): serious news that needs no headline to tell it. None when
    the file is missing."""
    path = wide / "stocks" / "prices.csv"
    try:
        with open(path, newline="", encoding="utf-8") as f:
            header, *rows = list(csv.reader(f))
    except (OSError, ValueError):
        return None
    since = (now - timedelta(days=WEEK)).date().isoformat()
    out = []
    for col, symbol in enumerate(header[1:], start=1):
        if symbol not in names:
            continue
        last = None
        for r in rows:
            try:
                close = float(r[col])
            except (IndexError, ValueError):
                continue  # it did not trade that day
            if not close > 0:
                continue  # not a price
            if last and r[0] >= since and close <= last * (1 - BIG_FALL):
                title = f"Shares fell {100 * (1 - close / last):.1f}% at the close"
                out.append(
                    {
                        "first_seen": stamp,
                        "published": f"{r[0]}T10:00:00Z",  # NSE closes at 3:30 PM in India
                        "symbol": symbol,
                        "source": PRICES,
                        "site": "nseindia.com",
                        "title": title,
                        "link": filings.quote_page(symbol),
                        "event": "price",
                        "direction": "bad",
                        "serious": True,
                        "about": True,
                        "tagger": "nse",
                        "kinds": "",
                        "id": item_id(symbol, f"{title} {r[0]}", PRICES),  # one a day
                    }
                )
            last = close
    return out


def read_filings(
    nse,
    names: dict[str, str],
    now: datetime,
    days: int,
    stamp: str,
    seconds: float = FILINGS_SECONDS,
) -> tuple[list[dict], dict]:
    """The announcements by the stocks in ``names`` in NSE's files of the
    past ``days`` days (weekdays in India, up to today) that report bad news
    (filings.kinds: serious) or something else worth reading
    (filings.notable: an order, a deal, results, a fund-raise...), and which
    files were read. A day without a file (a holiday, or
    today before about 4:35 PM) is passed over; the next run reads it. After
    ``seconds`` the files not yet read are left for the next run. A file in
    another form than NSE's files have had is left out and reported."""
    today = (now + timedelta(hours=5, minutes=30)).date()
    wanted = set(names)
    read, missing, changed, items = [], [], [], []
    started = time.monotonic()
    for back in range(days - 1, -1, -1):
        day = today - timedelta(days=back)
        if day.weekday() >= 5:
            continue
        if time.monotonic() - started > seconds:
            missing.append(day.isoformat())
            continue
        body = nse(filings.pr_url(day))
        try:
            raw, written = filings.announcement_file(body) if body else (None, None)
        except (ValueError, zipfile.BadZipFile, KeyError) as e:
            log.warning("NSE's announcements of %s: %s", day, e)
            raw, written = None, None
        if raw is None:
            missing.append(day.isoformat())
            continue
        if not filings.in_form(raw):
            log.warning("NSE's announcements of %s are not in the form the rules read", day)
            changed.append(day.isoformat())
            continue
        read.append(day.isoformat())
        at = written or datetime(day.year, day.month, day.day, 11, 5, tzinfo=timezone.utc)
        published = at.strftime("%Y-%m-%dT%H:%M:%SZ")
        for r in filings.records(raw, wanted):
            kinds = filings.kinds(r["text"])
            if kinds:  # bad news, by the tested rules
                line = filings.title(r)
                tags = {"event": "filing", "direction": "bad", "serious": True}
            else:  # an order, a deal, results and the like: shown, never sent
                event = filings.notable(r)
                if event is None:
                    continue
                line = filings.title(r, with_subject=False)
                if event == "other":  # a press release and the like
                    event = "filing"
                tags = {"event": event, "direction": rule_tags(line)["direction"], "serious": False}
            items.append(
                {
                    "first_seen": stamp,
                    "published": published,
                    "symbol": r["symbol"],
                    "source": filings.SOURCE,
                    "site": "nseindia.com",
                    "title": line,
                    "link": filings.quote_page(r["symbol"]),
                    **tags,
                    "about": True,
                    "tagger": "nse",
                    "kinds": "; ".join(kinds),
                    "id": item_id(r["symbol"], line, filings.SOURCE),
                }
            )
    status = "ok" if read else "failed"
    return items, {"read": read, "missing": missing, "changed": changed, "status": status}


def kept(it: dict, symbol: str, match: Matcher) -> bool:
    """A Google News item that is news (not a quote or price page, a video or
    a post, another language, a site abroad or an old page under a new date)
    and names the stock."""
    title = it["title"]
    return not (
        QUOTE_PAGE.search(title)
        or NOT_NEWS.search(title)
        or not english(title)
        or address(title)
        or skip_site(it.get("site", ""))
        or SKIPPED_PAGE.search(title)
        or forum_post(title, it.get("site", ""))
        or stale(title, it.get("published", ""))
    ) and match.names(symbol, title)


def indian_sites(rows: list[dict]) -> set[str]:
    """The sites with two or more headlines placed in India (``INDIA``)."""
    counts: dict[str, int] = {}
    for r in rows:
        if INDIA.search(r.get("title") or ""):
            site = (r.get("site") or "").lower().split(":")[0]
            counts[site] = counts.get(site, 0) + 1
    return {site for site, n in counts.items() if n >= 2}


def confirmed(it: dict, symbol: str, match: Matcher, sites: set[str]) -> bool:
    """A headline that names the stock only by a name other things share
    (``Matcher.by_shared``) is the stock's when it shows that it means the
    Indian company: it comes from an Indian site (an .in address, the Times
    of India's, or one of ``sites``), has a word that places it in India, or
    names another of the stocks ("SBI, Axis Bank among banks hit by
    cyberattacks"). Not: "Buncombe County DA calls for SBI probe", "PFC
    Levski Sofia: ticket information"."""
    title = it["title"]
    if not match.by_shared(symbol, title):
        return True
    site = (it.get("site") or "").lower().split(":")[0]
    if site.endswith((".in", ".indiatimes.com")) or site in sites or INDIA.search(title):
        return True
    return any(not match.by_shared(s, title) for s in match.named(title) - {symbol})


def tags_for(title: str, symbol: str, match: Matcher, banks: set[str]) -> dict:
    """rule_tags for a headline about ``symbol``: its own part, the other
    side's case set aside and the companies of the same name read as units."""
    part = match.as_units(symbol, own_part(title, symbol, match))
    spans = match.spans(symbol, title)
    others = others_case(title, spans, symbol in banks)
    tags = rule_tags(match.as_units(symbol, title), len(match.named(title)), part, others)
    if tags["event"] in ("order", "deal", "other") and customer(title, spans):  # another's win
        tags.update(event="other", direction="neutral", serious=False)
    read = _as_read(title)
    if (
        tags["direction"] == "neutral"
        and spans
        and all(
            _SUPPLIER_BEFORE.search(read[:start])
            or (_SIGNED_BEFORE.search(read[:start]) and _SUPPLIES_AFTER.match(read[end:]))
            for start, end in spans
        )
    ):  # the one a contract is given to or signed with
        tags.update(event="order", direction="good")
    if spans and all(
        _PAID_BEFORE.search(read[:start]) or _FAVOUR_BEFORE.search(read[:start])
        for start, _ in spans
    ):  # the one paid, not the one paying; the side a ruling is for
        tags.update(direction="good", serious=False)
    sides = {_case_side(read, start, end) for start, end in spans}
    if sides == {-1}:
        tags.update(direction="bad")  # the side whose case was thrown out
    elif sides == {1}:
        tags.update(direction="good", serious=False)  # the side whose case was upheld
    if spans and all(_BEATEN_BEFORE.search(read[:start]) for start, _ in spans):
        tags.update(direction="bad", serious=False)  # the one beaten, not the one that beat it
    elif spans and all(_AHEAD_BEFORE.search(read[:start]) for start, _ in spans):
        tags.update(direction="good")  # the one ahead, not the one that lags
    return tags


def retag(
    rows: list[dict], match: Matcher, banks: set[str], since: str, sites: set[str]
) -> list[dict]:
    """The week's headlines by today's rules: one they now leave out (``kept``,
    ``confirmed`` with the Indian ``sites``) is left out and the rest are
    tagged anew, so a rule made better shows at once. The archive keeps each
    line as it was first seen and tagged."""
    out, names = [], match.terms
    for r in rows:
        symbol = r.get("symbol")
        if r.get("tagger") != "rules" or r.get("published", "") < since or symbol not in names:
            out.append(r)
            continue
        if not (kept(r, symbol, match) and confirmed(r, symbol, match, sites)):
            continue
        tags = tags_for(r["title"], symbol, match, banks)
        out.append({**r, **tags, "serious": int(tags["serious"]), "about": int(tags["about"])})
    return out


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
    started = time.monotonic()  # max_minutes counts from here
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
    banks = {s for s, n in names.items() if re.search(r"\bbank\b", n, re.I)}
    span = window(previous, now, days)
    if use_claude is None:
        use_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
    client = None
    if google is None:
        client = Google(gap)
        google = client.get
    if nse is None:
        nse = _nse

    # what is already in the archive
    months = _months(now, 1)
    archive = read_csvs(folder / "archive", months)
    cutoff = (now - timedelta(days=SEEN_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    seen = {r["id"] for r in archive if r.get("first_seen", "") >= cutoff}

    # NSE's company announcements: the bad news among them
    new: list[dict] = []
    try:
        found, filings_status = read_filings(nse, names, now, span, stamp)
    except Exception as e:  # one source's trouble does not stop the others
        log.warning("NSE's announcements could not be read: %r", e)
        found, filings_status = [], {"read": [], "missing": [], "status": "failed"}
    # NSE's closing prices: the falls of 10% or more
    falls = price_falls(wide, names, now, stamp)
    for it in found + (falls or []):
        if it["id"] not in seen:
            seen.add(it["id"])
            new.append(it)

    # NSE's deals and F&O list (before Google News: the run clock counts them)
    try:
        nse_status, old_deals, fresh_deals = read_deals(nse, folder, names, now)
    except Exception as e:  # one source's trouble does not stop the others
        log.warning("NSE's deals could not be read: %r", e)
        nse_status, old_deals, fresh_deals = {"bulk": "failed", "block": "failed"}, [], []
    try:
        nse_status["fo"], fo_items, fo_since = fo_news(nse, folder, names, stamp)
    except Exception as e:
        log.warning("NSE's F&O list could not be read: %r", e)
        nse_status["fo"], fo_items, fo_since = "failed", [], {}
    new += fo_items

    # Google News: each stock back to a day before its last answered search, so
    # a run it did not answer leaves no gap. One that went unanswered is asked
    # again at the end; after GIVE_UP in a row, the run waits once, then stops.
    def time_left() -> float | None:
        return 60 * max_minutes - (time.monotonic() - started) if max_minutes else None

    def take(symbol: str, feed: list[dict]) -> None:
        for it in feed:
            for s in (symbol, *match.also.get(symbol, [])):  # "Tata Motors" finds both's
                if not kept(it, s, match):
                    continue
                key = item_id(s, it["title"], it["source"])
                if key in seen:
                    continue
                seen.add(key)
                tags = tags_for(it["title"], s, match, banks)
                new.append({"first_seen": stamp, "symbol": s, "id": key, **it, **tags})

    def read(url: str) -> list[dict] | None:
        body = google(url)
        try:
            return parse_feed(body) if body else None
        except ET.ParseError:
            return None

    since = last_searched(previous, list(names))
    order = in_order(wide, list(names), since)
    queue, tried, again, searched, full, items = list(order), set(), set(), [], [], 0
    in_a_row, paused, stopped = 0, 0, False
    for symbol in queue:  # grows as stocks are put back
        left = time_left()
        if left is not None and left <= 0:
            break
        tried.add(symbol)
        reach = span if days else since_days(since[symbol], now)
        feed = read(search_url(match.terms[symbol], reach))
        if feed is None:
            in_a_row += 1
            if symbol not in again:
                again.add(symbol)
                queue.append(symbol)
            if in_a_row >= GIVE_UP:
                if paused or (left is not None and left < COOL_DOWN + 60):
                    stopped = True  # blocked, or down: the next run tries again
                    log.warning("Google News did not answer for %d stocks in a row: stopping",
                                in_a_row)  # fmt: skip
                    break
                paused += 1
                log.warning("Google News did not answer for %d stocks in a row: waiting %d s",
                            in_a_row, COOL_DOWN)  # fmt: skip
                time.sleep(COOL_DOWN)
            continue
        in_a_row = 0
        searched.append(symbol)
        if len(searched) % 25 == 0:
            log.info("searched %d of %d stocks", len(searched), len(names))
        items += len(feed)
        if len(feed) >= FULL:
            full.append((symbol, reach))
        take(symbol, feed)

    # Google News answering every search with nothing is a block in disguise:
    # the next run searches these stocks again, back to their last search
    empty = len(searched) >= EMPTY_RUN and not items
    if empty:
        log.warning("Google News answered %d searches without a single item: taken as no answer",
                    len(searched))  # fmt: skip
        searched = []

    # A search that came back full is read again a day at a time, holdings
    # first, in the time left; once Google News does not answer, no more.
    by_day, budget = [], BY_DAY_MAX
    for symbol, reach in full if not stopped else []:
        urls = day_urls(match.terms[symbol], reach, now)
        left = time_left()
        if len(urls) > budget or (left is not None and left < 60 + 3 * len(urls)):
            break
        budget -= len(urls)
        answered = 0
        for url in urls:
            feed = read(url)
            if feed is None:
                break
            take(symbol, feed)
            answered += 1
        if answered < len(urls):
            log.warning("Google News did not answer a search by day: no more of them this run")
            break
        by_day.append(symbol)
    if full:
        log.info("%d searches came back full, %d read a day at a time", len(full), len(by_day))

    # A headline that names a stock only by a short name other things share
    # is kept if it shows that it means the Indian company
    sites = indian_sites(archive + new)
    new[:] = [
        it for it in new if it["tagger"] != "rules" or confirmed(it, it["symbol"], match, sites)
    ]  # fmt: skip

    done = set(searched)
    failed = [s for s in order if s in tried and s not in done]  # it did not answer for them
    skipped = [s for s in order if s not in tried]  # stopped, or out of time, first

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
        deadline = started + 60 * max_minutes if max_minutes else None
        try:
            tagged, problems = claude_tags(chosen, names, claude_client, deadline)
        except Exception as e:  # the rule tags stay for those not yet tagged
            tagged = sum(1 for it in chosen if it["tagger"] != "rules")
            problems = [f"Claude's tags stopped: {e.__class__.__name__}: {str(e)[:200]}"]
        for p in problems:
            log.warning("%s", p)

    for it in new:
        it["serious"] = int(bool(it["serious"]))
        it["about"] = int(bool(it["about"]))

    week = (now - timedelta(days=WEEK)).strftime("%Y-%m-%dT%H:%M:%SZ")
    latest = build_latest(
        retag(archive, match, banks, week, sites) + new,
        old_deals + fresh_deals,
        names,
        held(wide),
        now,
        fo_since=fo_since,
        new={it["id"] for it in new},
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
                    "stopped": stopped,
                    "paused": paused,
                    "slowed": client.slowed if client else 0,  # asked to slow down, times
                    "empty": empty,  # it answered every search with nothing
                    "full": [s for s, _ in full],  # Google News gave all it gives
                    "by_day": by_day,  # of those, read again a day at a time
                    # when it last answered for each stock it did not answer now
                    "behind": {s: since[s] for s in failed + skipped},
                },
                "filings": filings_status,
                "prices": "ok" if falls is not None else "failed",
                **nse_status,
            },
        }
    )
    # the files last, once the run has all it found: a run that fails before
    # this leaves them as they were, and the next one finds the same news anew
    append_csv(folder / "deals", fresh_deals, DEAL_COLS, lambda d: d["date"][:7])
    append_csv(folder / "archive", new, ARCHIVE_COLS, lambda r: r["first_seen"][:7])
    if nse_status["fo"] == "ok":
        fo = [{"symbol": k, "since": v} for k, v in fo_since.items()]
        _write_csv(folder / "fo.csv", fo, ["symbol", "since"])
    write_week(folder, latest)
    return latest


# Words that say nothing about which story a headline tells.
_STORY_STOP = frozenset(
    """a an the and or of to in on at for from by with as is are was were be been being has have
    had it its it's this that these those after amid over under into about than then up down out
    off new more most less why what how who whom when where which will may can could should would
    must says said say report reports reported reporting news today now live update updates check
    here know details key all top big just still also another first second third one two three
    four five six seven eight nine ten share shares stock stocks price prices market markets rs inr
    crore crores cr lakh lakhs bn mn billion million thousand per cent percent pc ltd limited
    company companies co corp group india indian nse bse sensex nifty trade trades trading traded
    session sessions day days week weeks month months year years quarter high low higher lower
    record
    hits hit rises rise rising rose falls fall falling fell gains gain gained jumps jump jumped
    surges surge surged plunges plunge plunged crashes crash crashed tanks tank tanked drops drop
    dropped slips slip slipped declines decline declined rally rallies rallied soars soar soared
    climbs climb climbed sinks sink sank slumps slump slumped tumbles tumble tumbled buy sell hold
    target targets analyst analysts brokerage brokerages investors investor investing invest
    outlook sees see view views upside downside rating ratings bullish bearish should you your
    behind explained reason reasons things need levels technical chart charts momentum valuation
    get gets got set sets make makes made take takes took via vs amid against despite ahead
    while than near nearly over around about up-to intraday early late mid points point level
    percent% why's here's what's who's lakh-crore inshorts tap more""".split()
)
STORY_HOURS = 48  # headlines this close in time that share two telling words tell one story


def _story_words(title: str, own: set[str]) -> set[str]:
    """The telling words of a headline (the first six letters of each, so
    "resigns" and "resignation" agree), without the stock's own name."""
    out = set()
    for w in re.findall(r"\d+(?:\.\d+)?|[a-z][a-z&']*", _as_read(title).lower()):
        w = w.removesuffix("'s").strip("'")
        if not w or w in _STORY_STOP or w in own or re.fullmatch(r"20\d\d", w):
            continue
        if w.isalpha():
            if len(w) < 3:
                continue
            w = w[:6]
        out.add(w)
    return out


def own_words(terms: list[str], symbol: str) -> set[str]:
    words = {symbol.lower()}
    for t in terms:
        words |= {w.removesuffix("'s") for w in re.findall(r"[a-z][a-z&']*", _as_read(t).lower())}
    return words


def _stamp(at: str) -> datetime:
    try:
        return datetime.fromisoformat(at.replace("Z", "+00:00"))
    except ValueError:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)


def _move(it: dict) -> str | None:
    """The day (in India) and direction of a headline on the share price's
    move: the reports of a stock's move on one day tell one story, however
    they word its reason."""
    if not (it["serious"] or it["ev"] in ("price", "fo")) or it["dir"] not in (
        "good",
        "bad",
    ):
        return None
    # in India's time, and a report before the market opens (9:15) is of the day before
    day = (
        _stamp(it["at"]) + timedelta(hours=5, minutes=30) - timedelta(hours=9, minutes=15)
    ).date()
    return f"~{day}{it['dir']}"


def stories(items: list[dict], own: set[str]) -> list[list[dict]]:
    """A stock's headlines grouped into stories. In time order, a headline
    joins the story whose core words it shares most, two at least, if the
    story's last headline came within STORY_HOURS ("Dixon ... tank 14% after
    firm terminates agreement with HKC" and "Dixon Tech shares crash 10% after
    JV termination with China's HKC"); else it starts a story. Reports of the
    share price's move on the same day and in the same direction count as two
    shared words, and once a story has told of a move, every later report of
    that move joins it. A fall at NSE's close (PRICES) joins only the story
    of that day's move: its words are the same each day. A story's core
    words are those of a third of its headlines or more (all of them while it
    has one or two), so a story does not drift from one subject to the next.
    Each story's headlines in time order; the stories in order of their
    first."""
    window = timedelta(hours=STORY_HOURS)
    groups: list[dict] = []
    moves: dict[str, dict] = {}  # move -> the story that told of it
    for it in sorted(items, key=lambda x: x["at"]):
        words = set() if it.get("src") == PRICES else _story_words(it["t"], own)
        when, move = _stamp(it["at"]), _move(it)
        if move:
            words = words | {move}
        best, most = None, 1
        told = moves.get(move) if move else None
        if told is not None and when - told["last"] <= window:
            best = told
        else:
            for g in groups:
                if when - g["last"] > window:
                    continue
                shared = words & g["core"]
                score = len(shared) + (move in shared)
                if score > most or (score == most and best is not None and score > 1):
                    best, most = g, score
        if best is None:
            groups.append({"items": [it], "words": [words], "core": set(words), "last": when})
            if move:
                moves[move] = groups[-1]
            continue
        if move:
            moves.setdefault(move, best)
        best["items"].append(it)
        best["words"].append(words)
        best["last"] = when
        n = len(best["words"])
        if n <= 2:
            best["core"] = set().union(*best["words"])
        else:
            counts: dict[str, int] = {}
            for ws in best["words"]:
                for w in ws:
                    counts[w] = counts.get(w, 0) + 1
            best["core"] = {w for w, c in counts.items() if 3 * c >= n}
    return [g["items"] for g in groups]


def _central(group: list[dict]) -> dict:
    """The headline that tells a story best: the one with the most of the
    story's words (those of a third of its headlines or more), the first of
    equals; the first while the story has one or two. "IndiGo Adds Daily
    Pune–Bhubaneswar Flights" came first, but the story of 48 reports is
    "IndiGo to start international flights from Navi Mumbai Airport"."""
    if len(group) <= 2:
        return group[0]
    words = [_story_words(x["t"], set()) for x in group]
    counts: dict[str, int] = {}
    for ws in words:
        for w in ws:
            counts[w] = counts.get(w, 0) + 1
    core = {w for w, c in counts.items() if 3 * c >= len(group)}
    return max(zip(group, words), key=lambda p: len(p[1] & core))[0]


def story_entry(group: list[dict], new: set[str] | None = None) -> dict:
    """One line for a story: its first serious headline, or the one that
    tells it best (_central), with the story's direction (serious is bad; else
    most of its headlines'), its event (the most common one), how many
    headlines told it and when the last came. ``fresh`` (with ``new``, this
    run's ids): its serious news is new today, so it has not been sent
    before."""
    serious = [x for x in group if x["serious"]]
    lead = serious[0] if serious else _central(group)
    good = sum(x["dir"] == "good" for x in group)
    bad = sum(x["dir"] == "bad" for x in group)
    direction = "bad" if serious or bad > good else "good" if good > bad else "neutral"
    events = [x["ev"] for x in group if x["ev"] != "other"]
    event = max(events, key=events.count) if events else lead["ev"]
    if lead["ev"] in events and events.count(lead["ev"]) == events.count(event):
        event = lead["ev"]
    entry = {
        **lead,
        "ev": event,
        "dir": direction,
        "serious": bool(serious),
        "n": len(group),
        "last": group[-1]["at"],
    }
    if new is not None:
        entry["fresh"] = bool(serious) and all(x["id"] in new for x in serious)
    return entry


def build_latest(
    rows: list[dict],
    deals: list[dict],
    names: dict[str, str],
    holdings: dict[str, list[str]],
    now: datetime,
    fo_since: dict[str, str] | None = None,
    new: set[str] | None = None,
) -> dict:
    """The past week for each stock: the stories about it (the headlines that
    tell one story grouped, latest first, serious ones first among the same
    day), how many headlines and roundups named it, its bulk and block deals,
    and whether it has futures and options. The counts of good, bad and
    serious news count stories."""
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
        entry["items"].append(
            {
                "id": r["id"],
                "t": r["title"],
                "src": r.get("source", ""),
                "url": r.get("link", ""),
                "at": r.get("published", ""),
                "ev": r.get("event", "other"),
                "dir": r.get("direction", "neutral"),
                "serious": str(r.get("serious", "0")) in ("1", "True", "true"),
                "by": r.get("tagger", "rules"),
                **({"kinds": r["kinds"]} if r.get("kinds") else {}),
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
    match = Matcher(names)
    for s, entry in stocks.items():
        groups = stories(entry["items"], own_words(match.terms[s], s))
        told = [story_entry(g, new) for g in groups]
        for st in told:
            if st.get("fresh") and _stamp(st["at"]) < now - timedelta(days=FRESH_DAYS):
                st["fresh"] = False  # first seen now, but old news: shown, not sent
        earlier: list[set[str]] = []
        for st, g in zip(told, groups):
            if not st["serious"]:
                continue
            # a later story of the same serious news (the CEO's exit told again with a
            # broker's view) is a follow-up: shown, but not sent again; a new fall is news
            kinds = set().union(*(item_kinds(x) for x in g if x["serious"])) - {"fall"}
            if kinds and any(kinds <= k for k in earlier):
                st["follow_up"] = True
                if "fresh" in st:
                    st["fresh"] = False
            earlier.append(kinds)
        for st in told:
            if st["dir"] in ("good", "bad"):
                entry["counts"][st["dir"]] += 1
            entry["counts"]["serious"] += st["serious"]
        told.sort(key=lambda x: (x["last"][:10], x["serious"], x["last"]), reverse=True)
        entry["count"] = len(entry["items"])
        entry["stories"] = len(told)
        entry["items"] = told[:SHOWN_PER_STOCK]
        entry["deals"].sort(key=lambda d: (d["date"], d["value"]), reverse=True)
        if fo_since is not None:
            entry["fo"] = s in fo_since
            if fo_since.get(s):
                entry["fo_since"] = fo_since[s]
        if s in holdings:
            entry["held_by"] = holdings[s]
    return {"week_from": day_since, "stocks": stocks}


def write_week(folder: Path, latest: dict) -> None:
    """latest.json, which the dashboard loads with every page: the run, and
    for each stock its counts, its F&O status, its serious stories and, for a
    holding, its first stories too; and stocks/SYMBOL.json with all of a
    stock's stories and deals, which its page loads when it opens."""
    folder = Path(folder)
    pages = folder / "stocks"
    pages.mkdir(parents=True, exist_ok=True)
    summary = {k: v for k, v in latest.items() if k not in ("stocks", "new")}
    summary["added"] = len(latest.get("new") or [])  # the stories carry whether they are new
    summary["stocks"] = {}
    written = set()
    for symbol, entry in latest["stocks"].items():
        page = {
            "symbol": symbol,
            "run_at": latest.get("run_at"),
            "week_from": latest.get("week_from"),
        }
        name = f"{symbol}.json"
        write_text(
            pages / name, json.dumps({**page, **entry}, ensure_ascii=False, separators=(",", ":"))
        )
        written.add(name)
        short = {k: v for k, v in entry.items() if k not in ("items", "deals")}
        short["deals"] = len(entry["deals"])
        top = entry["items"][:TOP_FOR_HELD] if entry.get("held_by") else []
        short["items"] = top + [x for x in entry["items"] if x["serious"] and x not in top]
        summary["stocks"][symbol] = short
    for old in pages.glob("*.json"):
        if old.name not in written:
            old.unlink()  # a stock no longer shown
    write_text(
        folder / "latest.json", json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "live",
        help="the daily run's folder (default live/)",
    )
    ap.add_argument(
        "--days",
        type=int,
        help="days to search back (default: since the last run, 2 to 7)",
    )
    ap.add_argument("--gap", type=float, default=2.0, help="seconds between searches (default 2)")
    ap.add_argument("--max-minutes", type=float, help="stop searching after this long")
    who = ap.add_mutually_exclusive_group()
    who.add_argument(
        "--claude",
        action="store_true",
        help="tag the new headlines with Claude, with any credentials the Anthropic SDK finds "
        "(default: only when ANTHROPIC_API_KEY is set)",
    )
    who.add_argument("--no-claude", action="store_true", help="tag with the word rules only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    latest = collect(
        args.out,
        days=args.days,
        gap=args.gap,
        max_minutes=args.max_minutes,
        use_claude=True if args.claude else False if args.no_claude else None,
    )
    g = latest["sources"]["google_news"]
    stocks = latest["stocks"]
    serious = [(s, it) for s, e in stocks.items() for it in e["items"] if it.get("fresh")]
    src = latest["sources"]
    print(
        f"news: searched {g['searched']} stocks over {latest['searched_days']} days, "
        f"{len(latest['new'])} new headlines, {sum(e['count'] for e in stocks.values())} about a "
        f"stock this week in {sum(e['stories'] for e in stocks.values())} stories, "
        f"{len(serious)} newly serious; tags by {latest['tagger']}; "
        f"NSE announcements of {len(src['filings']['read'])} days, "
        f"bulk deals {src['bulk']}, block deals {src['block']}, F&O list {src['fo']}"
    )
    for s, it in serious[:20]:
        print(f"  serious: {s}: {it['t']} ({it['n']} report{'s' if it['n'] > 1 else ''})")
    for line in problems(latest):
        print(f"::warning::{line}")
    return status(latest)


def problems(latest: dict) -> list[str]:
    """What went wrong in a run, in a line each."""
    src = latest.get("sources") or {}
    g = src.get("google_news") or {}
    out = []
    if g.get("empty"):
        out.append(
            "Google News answered every search without a single headline, taken as no answer; "
            "the next run searches those stocks back to their last search"
        )
    elif g.get("failed"):
        n = len(g["failed"])
        more = f" and {n - 20} more" if n > 20 else ""
        out.append(f"Google News did not answer for {n} stock{'' if n == 1 else 's'}: "
                   f"{', '.join(g['failed'][:20])}{more}")  # fmt: skip
    left = len(g.get("not_reached") or [])
    stocks = f"{left} stock{'' if left == 1 else 's'}"
    if g.get("stopped"):
        out.append(f"Google News stopped answering before {stocks}; the next run searches them, "
                   "and those it did not answer for, back to their last search")  # fmt: skip
    elif left:
        slowed = g.get("slowed") or 0
        asked = f", Google News having asked {slowed} times to slow down" if slowed else ""
        out.append(f"Out of time before {stocks}{asked}; the next run searches them first, back to "
                   "their last search")  # fmt: skip
    elif g.get("paused"):
        out.append("Google News stopped answering for a while, and answered again after a wait")
    f = src.get("filings") or {}
    if f.get("changed"):
        days = ", ".join(f["changed"])
        out.append(
            f"NSE's announcement files of {days} are not in the form they had (a company, its "
            "symbol and the subject on each line): left out, the rules need a look"
        )
    if f.get("status") == "failed":
        out.append("NSE's announcement files could not be read")
    if src.get("prices") == "failed":
        out.append("The stocks' closing prices (wide/stocks/prices.csv) could not be read")
    for key, what in (("bulk", "bulk deals"), ("block", "block deals"), ("fo", "F&O list")):
        if src.get(key) == "failed":
            out.append(f"NSE's {what} could not be read")
    return out


def status(latest: dict) -> int:
    """0 when any source answered (the rest is kept from earlier runs and
    reported), 1 when none did."""
    src = latest.get("sources") or {}
    worked = (
        (src.get("google_news") or {}).get("searched", 0) > 0
        or (src.get("filings") or {}).get("status") == "ok"
        or any(src.get(k) == "ok" for k in ("bulk", "block", "fo"))
    )
    return 0 if worked else 1


if __name__ == "__main__":
    sys.exit(main())
