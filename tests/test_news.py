"""Tests for the daily news step (no network: Google, NSE and Claude are replaced)."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
from xml.sax.saxutils import escape

import pytest

from nifty_strategy import alerts
from nifty_strategy.wide import news


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(news, "COOL_DOWN", 0)  # the wait for Google News to answer again


def _write(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def _feed(items):
    """A Google News search feed with (title, source, site, published) items."""
    body = "".join(
        f"<item><title>{escape(t)} - {src}</title><link>https://news.google.com/rss/articles/{i}</link>"
        f'<pubDate>{when}</pubDate><source url="https://www.{site}">{src}</source></item>'
        for i, (t, src, site, when) in enumerate(items)
    )
    return f'<?xml version="1.0"?><rss version="2.0"><channel>{body}</channel></rss>'.encode()


DEAL_HEAD = (
    b"Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,Trade Price / Wght. Avg. "
)
BULK = (
    DEAL_HEAD
    + b"""Price,Remarks
30-DEC-2026,CUPID,Cupid Limited,SOME FUND LTD,SELL,500000,292.05,-
30-DEC-2026,OTHER,Other Ltd,A TRADER,BUY,1000,10.00,-
"""
)
BLOCK = (
    DEAL_HEAD
    + b"""Price
30-DEC-2026,DIVISLAB,Divi's Laboratories Limit,SOCIETE GENERALE,BUY,75000,12655.97
"""
)
FO = b"""UNDERLYING                          ,SYMBOL    ,JAN-27     ,FEB-27
NIFTY 50                            ,NIFTY     ,65         ,65
CUPID LIMITED                       ,CUPID     ,1200       ,1200
DIVI'S LABORATORIES LTD             ,DIVISLAB  ,100        ,100
"""


def _wide(tmp_path):
    """A daily run's folder with the files the news step reads."""
    wide = tmp_path / "wide"
    _write(wide / "ranking.csv", [{"symbol": s} for s in ("DIVISLAB", "CUPID", "LT", "TRENT")],
           ["symbol"])  # fmt: skip
    _write(wide / "paper" / "holdings.csv", [{"symbol": "CUPID"}], ["symbol"])
    _write(wide / "ml" / "paper" / "holdings.csv", [{"symbol": "CUPID"}, {"symbol": "LT"}],
           ["symbol"])  # fmt: skip
    _write(
        wide / "stocks" / "names.csv",
        [
            {"symbol": "DIVISLAB", "name": "Divi's Laboratories Ltd."},
            {"symbol": "CUPID", "name": "Cupid Ltd."},
            {"symbol": "LT", "name": "Larsen & Toubro Ltd."},
            {"symbol": "TRENT", "name": "Trent Ltd."},
        ],
        ["symbol", "name"],
    )
    return wide


def test_clean_name_and_search_terms():
    assert news.clean_name("Cummins India Ltd.") == "Cummins India"
    assert news.clean_name("Tata Power Co. Ltd.") == "Tata Power"
    assert news.clean_name("Data Patterns (India) Ltd.") == "Data Patterns"
    assert news.terms_for("CUMMINSIND", "Cummins India Ltd.") == ["Cummins India"]
    assert news.terms_for("CUPID", "Cupid Ltd.")[0] == "Cupid Ltd"
    # the name the news uses, not the full one: "Lenskart", not "Lenskart Solutions"
    assert news.terms_for("LENSKART", "Lenskart Solutions Ltd.") == ["Lenskart"]
    m = news.Matcher({"TORNTPHARM": "Torrent Pharmaceuticals Ltd.", "BDL": "Bharat Dynamics Ltd."})
    assert m.names("TORNTPHARM", "Torrent Pharmaceuticals shares rise 2%")
    assert m.names("BDL", "HAL, BEL, BDL shares decline up to 6%")
    assert not m.names("BDL", "Fortinet FortiGate 30G FG 30G BDL 809 12 DC Power Input")
    nestle = news.Matcher({"NESTLEIND": "Nestle India Ltd."})  # with or without the accent
    assert nestle.names("NESTLEIND", "NCLT questions firm’s ownership of Nestlé India shares")
    assert nestle.spans("NESTLEIND", "Nestlé India Q3 profit rises") == [(0, 12)]
    q = news.search_query(["Larsen & Toubro", "L&T"], 2)
    assert q == '("Larsen & Toubro" OR "L&T") when:2d'
    q = news.search_query(["IndiGo", "InterGlobe", "Indigo"], 2)  # Google reads them as one
    assert q == '("IndiGo" OR "InterGlobe") when:2d'
    assert "%26" in news.search_url(["L&T"], 3) and "when%3A3d" in news.search_url(["L&T"], 3)


def test_matcher_keeps_other_companies_out():
    m = news.Matcher({s: "" for s in ("SBIN", "LT", "HAL", "ITC", "TMCV", "TMPV", "M&M")} | {
        "BANKINDIA": "Bank of India", "LTF": "L&T Finance Ltd."})  # fmt: skip
    assert not m.names("BANKINDIA", "State Bank of India Q3 results beat estimates")
    assert m.names("BANKINDIA", "Bank of India shares rise 3%")
    assert m.names("SBIN", "State Bank of India Q3 results beat estimates")
    assert not m.names("SBIN", "SBI Life Q3 profit rises")
    assert not m.names("LT", "L&T Finance shares jump 5%") and m.names("LTF", "L&T Finance shares")
    assert m.names("LT", "L&T bags a mega order")
    assert m.names("HAL", "HAL bags Rs 10,000 crore order") and not m.names("HAL", "Hal Leonard")
    assert not m.names("ITC", "ITC Hotels Q3") and m.names("ITC", "ITC’s shares fall")
    assert not m.names("TMCV", "Tata Motors Passenger Vehicles Q3")
    # "Tata Motors" alone is the trucks company, or the cars one in a headline about cars
    assert m.named("Tata Motors to launch 1st 3-row Safari EV in 2027") == {"TMPV"}
    assert m.named("Tata Motors Car and SUV Sales Cross 700,000 for the First Time") == {"TMPV"}
    assert m.named("Tata Motors, Suryoday SFB sign commercial vehicle finance MoU") == {"TMCV"}
    assert m.named("Tata Motors shares fall 3% as Iveco deal nears") == {"TMCV"}
    assert m.named("Tata Motors launches Ace EV and Intra pickups") == {"TMCV"}
    assert m.named("Tata Motors CV and Tata Motors PV shares rise") == {"TMCV", "TMPV"}
    assert m.spans("TMPV", "Tata Motors to launch a Safari EV") == [(0, 11)]
    assert m.also == {"TMCV": ["TMPV"]}  # the trucks company's search finds the cars one's
    assert not m.names("M&M", "Hackettstown tests M&M’S Ball Drop for New Year’s Eve")
    assert m.names("M&M", "M&M's Q3 profit rises 20%")
    assert m.named("SBI, L&T and HAL lead the gains") == {"SBIN", "LT", "HAL"}
    # the people at the top of a company of the same group are not the stock's
    vedanta = news.Matcher({"VEDL": "Vedanta Ltd."})
    title = "Vedanta group: CFO of Vedanta Aluminium resigns"
    assert vedanta.names("VEDL", title) and news.rule_tags(title)["serious"]
    assert not news.rule_tags(vedanta.as_units("VEDL", title))["serious"]
    assert news.rule_tags(vedanta.as_units("VEDL", "Vedanta group CFO resigns"))["serious"]
    airtel = news.Matcher({"BHARTIARTL": "Bharti Airtel Ltd."})
    assert not airtel.names("BHARTIARTL", "Airtel Uganda SIM Registration Suspended as Users "
                            "Allege Fraud With Stolen IDs")  # fmt: skip
    assert airtel.names("BHARTIARTL", "Airtel hikes tariffs; Airtel Africa shares rise")


def test_matcher_skips_namesakes_foreign_tickers_and_plain_words():
    m = news.Matcher(
        {
            "UNIONBANK": "Union Bank of India",
            "VEDL": "Vedanta Ltd.",
            "TRENT": "Trent Ltd.",
            "SAIL": "Steel Authority of India Ltd.",
            "ITC": "ITC Ltd.",
            "INDIANB": "Indian Bank",
            "LODHA": "Lodha Developers Ltd.",
            "NTPC": "NTPC Ltd.",
            "DLF": "DLF Ltd.",
        }
    )
    assert m.names("UNIONBANK", "Union Bank of India plans Rs 10,000-crore bond issue")
    assert not m.names("UNIONBANK", "City Union Bank expects 20-22% credit growth")
    assert not m.names("UNIONBANK", "Arik Air: EFCC Witness Admits Union Bank Did Not Lend")
    assert not m.names(
        "UNIONBANK", "Union Bank Report Warns of Downside Risks to India Industrial Growth"
    )
    assert m.names("UNIONBANK", "Union Bank of India reports Q3 net profit of ₹5,000 crore")
    assert m.names("VEDL", "Vedanta posts 50% profit growth, bets on AI")
    assert not m.names("VEDL", "Vedanta Aluminium appoints Rahul Arora as interim CFO")
    assert not m.names("TRENT", "Severn Trent stock: GBP 1.3m river funding reported")
    assert m.names("SAIL", "SAIL shareholders approve all AGM resolutions")
    assert not m.names("SAIL", "Q3 Results: SailPoint (NASDAQ:SAIL) Stock Sees Unusual Volume")
    assert m.names("ITC", "ITC shares fall after cigarette tax hike")
    assert not m.names("ITC", "GST Supplier Default: Why Bona Fide Buyers Risk Losing ITC?")
    assert m.names("INDIANB", "Indian Bank raises $300 million")
    assert not m.names("INDIANB", "Sumitomo Mitsui Financial intends to buy major Indian bank")
    assert not m.names("INDIANB", "3 Indian Bank Stocks Built To Handle Rising Cyber Costs")
    assert not m.names("INDIANB", "Cyberattacks hit 8 Indian banks in two weeks")
    assert m.names("INDIANB", "Indian banks report record profit; Indian Bank tops the list")
    assert m.names("LODHA", "Lodha Developers places Rs 2 billion debentures")
    assert not m.names("LODHA", "Maharashtra minister Lodha seeks inquiry into renovation work")
    assert not m.names("NTPC", "RRB NTPC UG Admit Card 2026 OUT: Get Direct Link")
    assert not m.names(
        "DLF", "Why the 17th at DLF Golf & Country Club could be crucial at the Open"
    )
    assert m.names("DLF", "DLF sells luxury flats worth Rs 11,000 crore in Gurugram")


def test_other_things_of_a_stock_s_name_are_not_the_stock():
    m = news.Matcher(
        {
            "SBIN": "State Bank of India",
            "BEL": "Bharat Electronics Ltd.",
            "BHEL": "Bharat Heavy Electricals Ltd.",
            "HINDUNILVR": "Hindustan Unilever Ltd.",
            "ITC": "ITC Ltd.",
            "LUPIN": "Lupin Ltd.",
            "TCS": "Tata Consultancy Services Ltd.",
            "PNB": "Punjab National Bank",
            "HAL": "Hindustan Aeronautics Ltd.",
            "BHARTIARTL": "Bharti Airtel Ltd.",
            "POWERGRID": "Power Grid Corporation of India Ltd.",
            "VEDL": "Vedanta Ltd.",
            "KAYNES": "Kaynes Technology India Ltd.",
            "INFY": "Infosys Ltd.",
            "BSE": "BSE Ltd.",
            "TATASTEEL": "Tata Steel Ltd.",
            "TECHM": "Tech Mahindra Ltd.",
        }
    )
    assert not m.names("BSE", "Stocks Under ₹500: NSE & BSE Stock Screener and Prices")
    assert not m.names("BSE", "Stock market holiday: NSE, BSE stock trading shut today")
    assert m.names("BSE", "BSE shares rise as NSE and BSE volumes hit a record")
    assert m.names("BSE", "BSE Limited falls 6.3% to ₹3,966 amid profit booking")
    assert not m.names("SBIN", "SBI Holdings shares rise as XRP rallies")
    assert not m.names("SBIN", "Ripple and SBI VC Trade in a new pact")
    assert m.names("SBIN", "SBI rate cut to have a ripple effect on home loans")
    assert not m.names("SBIN", "Ukraine's SBI detains an official in Kyiv")
    assert not m.names("SBIN", "SBI Research sees GDP growth at 7.5% in FY27")  # its economists
    assert not m.names(
        "SBIN", "India's Limited AI Exposure May Turn Into Market Advantage, SBI Report Says"
    )
    assert m.names("SBIN", "SBI reports 20% rise in Q3 net profit")
    assert not m.names("SBIN", "SBI Sec bullish on Daawat rice maker, LT Foods")  # its brokers
    assert m.names("SBIN", "SBI raises Rs 7,500 crore via infra bonds")
    assert not m.names("BEL", "BEL 20 closes higher as Belgian banks gain")
    assert not m.names("BHEL", "WHY BHEL PURI IS MUMBAI'S FAVOURITE SNACK")
    assert not m.names("HINDUNILVR", "Hull City vs Leeds (HUL v LEE): live score")
    assert not m.names("ITC", "Refund of unutilised ITC on inverted duty structure")
    assert not m.names("ITC", "GST: ITC cannot be denied for a supplier's default, HC rules")
    assert m.names("ITC", "ITC shares fall as GST council raises cess on cigarettes")
    assert not m.names("LUPIN", "Lupin III: The Castle of Cagliostro returns to cinemas")
    assert not m.names("LUPIN", "Texas fields of lupin in bloom")
    assert m.names("LUPIN", "Lupin gets USFDA nod for a generic drug")
    assert not m.names("TCS", "New TDS and TCS rules from April 1")
    assert m.names("TCS", "TCS bags a $1 billion deal")
    assert not m.names("PNB", "PNB Holdings cuts ASB dividend")
    assert not m.names("HAL", "HAL Holding posts a record profit")
    assert not m.names("HAL", "National United SC vs Hindustan Aeronautics Limited")  # football
    assert m.names("HAL", "SC upholds HAL's contract with the IAF")
    assert not m.names("BHARTIARTL", "NCC grants Airtel approval to acquire 20MHz NTEL spectrum")
    assert not m.names("BHARTIARTL", "Spectrum Race: MTN's Big ₦754bn Win, Airtel Takes 20MHz")
    assert not m.names("BHARTIARTL", "Airtel Mobile Commerce (LSE:AMC) dips on New Year's Eve")
    assert m.names("BHARTIARTL", "Stocks to watch: Bharti Airtel, NCC, RVNL, Indian Bank")
    assert m.names("BHARTIARTL", "Airtel Q3 profit falls 54% on Nigerian naira devaluation")
    assert not m.names("POWERGRID", "Northern Powergrid issues New Year fireworks safety warning")
    assert not m.names("VEDL", "Vedanta Kalinga Lancers begin training ahead of 2026-27 HIL")
    assert not m.names("KAYNES", "The Seven Deadly Sins: Origin adds Meliodas and Kaynes")
    assert not m.names("INFY", "Farruko tour dates: New York on May 22 at Infosys Theater")
    assert m.names("INFY", "Infosys bags a $1.5 billion deal")
    assert m.names("HINDUNILVR", "HUL Q3: a hullabaloo over price cuts")  # whole words
    assert not m.names("ITC", "Karnataka HC: ITC Blocked Without Hearing Set Aside")
    # the country's oil companies and hotels, not Indian Oil's or Indian Hotels'
    india = news.Matcher(
        {"IOC": "Indian Oil Corporation Ltd.", "INDHOTEL": "The Indian Hotels Company Ltd."}
    )
    assert not india.names("IOC", "Indian oil companies face rising debt risks in FY27")
    assert india.names("IOC", "Indian Oil Q3 profit jumps 40%")
    assert not india.names("INDHOTEL", "Domestic travel cushions Indian hotels from headwinds")
    assert not india.names("INDHOTEL", "Indian hotel industry sees record occupancy")
    assert india.names("INDHOTEL", "Indian Hotels shares rise 3% on Taj expansion")
    # the hotels of ITC Hotels
    assert not m.names("ITC", "ITC Narmada Ahmedabad Appoints New Executive Chef")
    assert not m.names("ITC", "Exporters' Meet at ITC Royal Bengal, Kolkata")
    assert not m.names("ITC", "ITC Grand Chola hosts New Year gala")
    assert m.names("ITC", "ITC shares rise 2% as cigarette volumes grow")
    # the chess tournaments and races they give their names to
    assert not m.names("TATASTEEL", "Vidit pulls out of Tata Steel chess")
    assert not m.names(
        "TATASTEEL", "Results & Standings - Tata Steel Chess India 2027 | Open Rapid"
    )
    assert not m.names("TATASTEEL", "Kartik and Lili lead Indian challenge at Tata Steel World 25K")
    assert not m.names("TECHM", "Dubov vs Aravindh - Tech Mahindra Global Chess League 2026")
    assert not m.names("TCS", "Kenya's Kipruto wins the TCS London Marathon")
    assert m.names("TATASTEEL", "Tata Steel shares rise 3% as steel prices firm up")
    assert m.names("TCS", "TCS shares gain 3% ahead of January 12 results")


def test_a_name_other_things_share_is_the_stock_s_when_the_headline_shows_it():
    m = news.Matcher(
        {
            "SBIN": "State Bank of India",
            "AXISBANK": "Axis Bank Ltd.",
            "HAL": "Hindustan Aeronautics Ltd.",
            "INDIGO": "InterGlobe Aviation Ltd.",
            "GAIL": "GAIL (India) Ltd.",
            "PFC": "Power Finance Corporation Ltd.",
        }
    )
    assert m.by_shared("SBIN", "Selma turns over homicide case to SBI")
    assert not m.by_shared("SBIN", "State Bank of India (SBI) hikes lending rates")
    assert m.by_shared("INDIGO", "Indigo Urgent Care to open in Enumclaw")
    assert not m.by_shared("INDIGO", "IndiGo cancels 200 flights as fog hits Delhi")
    # written all in capitals, a short name in capitals says nothing
    assert news.in_capitals("GAIL BEVERLEY FAVORS") and not news.in_capitals("GAIL PO")
    assert m.by_shared("GAIL", "GAIL BEVERLEY FAVORS")
    assert not m.by_shared("GAIL", "GAIL to build a 1 GW solar plant")
    sites = news.indian_sites(
        [
            {"title": "SBI raises Rs 7,500 crore via bonds", "site": "smallpaper.com"},
            {"title": "Axis Bank Q3 profit rises to ₹7,000 crore", "site": "SmallPaper.com:443"},
            {"title": "HAL bags a Rs 10,000 crore order", "site": "onlyonce.com"},
            {"title": "HAL 9000 at 25", "site": "denofgeek.com"},
            {"title": "HAL 9000 at 26", "site": "denofgeek.com"},
        ]
    )
    assert sites == {"smallpaper.com"}

    def ok(symbol, title, site):
        return news.confirmed({"title": title, "site": site}, symbol, m, sites)

    assert not ok("SBIN", "Buncombe County DA calls for SBI probe of city leaders", "wlos.com")
    assert not ok("PFC", "PFC Levski Sofia (H): updated ticket dates", "safc.com")
    assert not ok("INDIGO", "Indigo Urgent Care to open in Enumclaw", "courierherald.com")
    assert not ok("GAIL", "GAIL BEVERLEY FAVORS", "miamitimesonline.com")
    assert ok("SBIN", "SBI hikes lending rates by 10 bps", "smallpaper.com")  # a site of India
    assert ok("INDIGO", "MEDICAL EMERGENCY ON INDIGO FLIGHT", "travelworldonline.in")
    assert ok("SBIN", "SBI cuts FD rates", "timesofindia.indiatimes.com")
    assert ok("HAL", "HAL shares fall 3% as Sensex slips", "example.com")  # a word of India
    assert ok("SBIN", "SBI, Axis Bank among lenders hit by app outage", "example.com")
    assert ok("SBIN", "State Bank of India hikes lending rates", "wlos.com")  # its own name


def test_a_name_that_is_also_a_word_counts_in_business_news():
    m = news.Matcher(
        {
            "CUPID": "Cupid Ltd.",
            "TITAN": "Titan Company Ltd.",
            "TRENT": "Trent Ltd.",
            "ETERNAL": "Eternal Ltd.",
            "TFCILTD": "Tourism Finance Corporation of India Ltd.",
        }
    )
    # searched for only as "Cupid Ltd", "Cupid shares" and the like
    assert '"Cupid"' not in news.search_query(m.terms["CUPID"], 7)
    assert m.names("CUPID", "Multibagger Cupid jumps over 8% ahead of F&O entry")
    assert m.names("CUPID", "Cupid expects FY27 revenue to breach Rs 880 crore guidance")
    assert m.names("ETERNAL", "Eternal Gets Rs 98.51 Cr GST Demand For FY23")
    assert m.names("TITAN", "Kalyan Jewellers Falls Nearly 4%, Titan Slips Over 2%")
    assert m.names("TRENT", "Nifty 50 Top Gainers & Losers: Trent Up 1.87%")
    assert not m.names("CUPID", "Cupid's arrow: how to find love this Valentine's Day")
    assert not m.names("ETERNAL", "The eternal question of love and loss")
    assert not m.names("TITAN", "Titan unveils a new campaign with Sobhita Dhulipala")
    assert not m.names("TITAN", "Titan Biotech shares hit upper circuit")  # another company
    assert not m.names("TITAN", "Tech Titan Musk sells $5 billion of Tesla stock")
    assert not m.names("TRENT", "Trent Alexander-Arnold shares an emotional message")
    # and a headline of two stocks names both
    title = "Cupid hits 28% lower circuit: TFCI, other Halwasiya stocks crash up to 20%"
    assert m.named(title) == {"CUPID", "TFCILTD"} and m.spans("CUPID", title) == [(0, 5)]


def test_old_pages_and_foreign_sites_are_left_out():
    assert news.skip_site("scanx.trade") and news.skip_site("youtu.be")
    assert news.skip_site("leadership.ng") and news.skip_site("kalkine.com.au")
    assert not news.skip_site("livemint.com") and not news.skip_site("hospitalitynet.org:8443")
    day = "2026-12-30T10:00:00Z"
    assert news.stale("Vedanta Power posts Rs 423 cr Q1FY27 loss", day)
    assert news.stale("BHEL Shares Tank 13% On Weak March Quarter Earnings", day)
    assert news.stale("Chennai Petroleum FY26: Rs 3,062 Cr Net Profit, Files Audited Results", day)
    assert not news.stale("Angel One Q3FY27 results: board meeting on January 14", day)
    assert not news.stale("Vedanta Aluminium shares down nearly 20% in Dec quarter", day)
    assert not news.stale("Infosys Q2FY27 results: net profit up 12%", "2026-10-20T10:00:00Z")
    assert not news.stale("Syrma SGS revises FY27 growth guidance to 40-45%", day)


def test_parse_feed_strips_the_source_and_reads_dates_in_utc():
    items = news.parse_feed(
        _feed(
            [
                (
                    "Cupid Ltd falls 20% & hits lower circuit",
                    "Mint",
                    "livemint.com",
                    "Wed, 30 Dec 2026 16:09:48 GMT",
                )
            ]
        )  # fmt: skip
    )
    assert items == [
        {
            "title": "Cupid Ltd falls 20% & hits lower circuit",
            "link": "https://news.google.com/rss/articles/0",
            "published": "2026-12-30T16:09:48Z",
            "source": "Mint",
            "site": "livemint.com",
        }
    ]


def test_the_customer_of_an_order_another_won_is_not_tagged_with_it():
    m = news.Matcher(
        {
            "POWERGRID": "Power Grid Corporation of India Ltd.",
            "RELIANCE": "Reliance Industries Ltd.",
            "MAHABANK": "Bank of Maharashtra",
            "BHEL": "Bharat Heavy Electricals Ltd.",
            "NTPC": "NTPC Ltd.",
            "VEDL": "Vedanta Ltd.",
        }
    )
    for title, symbol in [
        ("SPML Infra wins Rs. 532 crore order from Power Grid Corporation of India", "POWERGRID"),
        (
            "LCC Projects Bags ₹46.97 Crore Reliance Industries Contract With 180-Day Deadline",
            "RELIANCE",
        ),
        (
            "Magellanic Cloud Unit Secures ₹110 Crore Letter Of Intent From Bank of Maharashtra; "
            "Shares Fall 1.9%",
            "MAHABANK",
        ),
        ("BHEL bags ₹2,000 crore order from NTPC", "NTPC"),
        ("Pace Digitek subsidiary bags ₹367 crore BESS order for NTPC Mouda project", "NTPC"),
        ("26-mile subsea pipelines: Leighton Asia wins Vedanta Gulf of Cambay contract", "VEDL"),
        (
            "Magellanic Cloud Arm Bags ₹110 Crore Surveillance LOI, Bank Of Maharashtra To Secure"
            " 1,400+ Sites",
            "MAHABANK",
        ),
        ("Sterling and Wilson receives LNTP from NTPC for 1 GW solar project", "NTPC"),
        # nor is the one the money another raised comes from
        ("NDTV secures Rs 287 crore from Vedanta", "VEDL"),
        (
            "VB Group secures INR 125 crore construction finance from Bank of Maharashtra",
            "MAHABANK",
        ),
    ]:
        tags = news.tags_for(title, symbol, m, {"MAHABANK"})
        assert (tags["event"], tags["direction"]) == ("other", "neutral"), title
    tags = news.tags_for("BHEL bags ₹2,000 crore order from NTPC", "BHEL", m, set())
    assert (tags["event"], tags["direction"]) == ("order", "good")
    tags = news.tags_for("Big order for BHEL: company bags ₹2,000 crore contract", "BHEL", m, set())
    assert (tags["event"], tags["direction"]) == ("order", "good")
    # the one a contract is given to or signed with is the one that won it, and the one that
    # gives it is the customer; either side signs, so the other side of a signing is neither
    for title in [
        "Defence Ministry signs ₹440-crore contract with BHEL for Navy power systems",
        "NTPC awards ₹2,000 crore order to BHEL",
        "Duopharma signs 10-year contract with BHEL to supply turbines",
    ]:
        tags = news.tags_for(title, "BHEL", m, set())
        assert (tags["event"], tags["direction"]) == ("order", "good"), title
    tags = news.tags_for("NTPC awards ₹2,000 crore order to BHEL", "NTPC", m, set())
    assert (tags["event"], tags["direction"]) == ("other", "neutral")
    tags = news.tags_for(
        "Siemens signs contract with NTPC for turbine maintenance", "NTPC", m, set()
    )
    assert tags["direction"] == "neutral"
    # nor is the one whose award, title or meet another has won
    m = news.Matcher({"WIPRO": "Wipro Ltd.", "ANGELONE": "Angel One Ltd.", "TATAPOWER": ""})
    for title, symbol in [
        ("Dharmanagar PM SHRI Girls School Wins Prestigious Wipro Earthian National Award 2026, "
         "First for Tripura", "WIPRO"),
        ("Wethonic Financial Services Wins 'Commodity King Award' at Angel One Elite Meet in "
         "Phuket, Thailand", "ANGELONE"),
        ("Adani Green wins best company award at Tata Power summit", "TATAPOWER"),
    ]:  # fmt: skip
        tags = news.tags_for(title, symbol, m, set())
        assert (tags["event"], tags["direction"]) == ("other", "neutral"), title
    for title in [
        "Wipro Wins National Energy Conservation Award 2026",
        "Big win for Wipro as it bags top employer award",
    ]:
        assert news.tags_for(title, "WIPRO", m, set())["direction"] == "good", title


def test_the_one_told_to_pay_is_not_the_one_paid():
    m = news.Matcher(
        {
            "NTPC": "NTPC Ltd.",
            "BHEL": "Bharat Heavy Electricals Ltd.",
            "PNB": "Punjab National Bank",
        }
    )
    title = "Arbitral tribunal directs BHEL to pay ₹1,200 crore to NTPC"
    assert news.tags_for(title, "BHEL", m, set())["direction"] == "bad"
    assert news.tags_for(title, "NTPC", m, set())["direction"] == "good"
    title = "CESTAT Rules in Favour of PNB"  # the side a ruling is for
    assert news.tags_for(title, "PNB", m, set())["direction"] == "good"


def test_the_side_that_lost_a_case_is_not_the_side_that_won_it():
    m = news.Matcher(
        {
            "LICI": "Life Insurance Corporation of India",
            "IDEA": "Vodafone Idea Ltd.",
            "BPCL": "Bharat Petroleum Corporation Ltd.",
            "TATASTEEL": "Tata Steel Ltd.",
        }
    )
    for symbol, title, direction in [
        (
            "LICI",
            "Supreme Court Dismisses Appeal by Life Insurance Corporation of India Against High"
            " Court Ruling on Deposit Repayment",
            "bad",
        ),
        ("IDEA", "SC dismisses Vodafone Idea plea against AGR dues", "bad"),
        ("IDEA", "SC dismisses plea against Vodafone Idea", "good"),
        (
            "BPCL",
            "Delhi High Court says Section 21 notice mandatory for arbitration; BPCL's appeal"
            " dismissed",
            "bad",
        ),
        ("TATASTEEL", "Supreme Court Upholds Tata Steel's Claim for Royalty Refund", "good"),
    ]:
        assert news.tags_for(title, symbol, m, set())["direction"] == direction, title


def test_the_one_beaten_is_not_the_one_that_beat_it():
    m = news.Matcher(
        {"TCS": "Tata Consultancy Services Ltd.", "INFY": "Infosys Ltd.", "SWIGGY": "Swiggy Ltd."}
    )
    title = "Infosys discloses $1 billion cybersecurity revenue, outpaces rival TCS"
    assert news.tags_for(title, "TCS", m, set())["direction"] == "bad"
    assert news.tags_for(title, "INFY", m, set())["direction"] != "bad"
    title = "Zomato Retains Edge Over Swiggy In Quick Commerce: CLSA"
    assert news.tags_for(title, "SWIGGY", m, set())["direction"] == "bad"
    m = news.Matcher({"YESBANK": "Yes Bank Ltd.", "FEDERALBNK": "The Federal Bank Ltd."})
    title = "Yes Bank lags Federal Bank in valuation despite 65% Q2 profit surge"
    assert news.tags_for(title, "YESBANK", m, set())["direction"] == "bad"
    assert news.tags_for(title, "FEDERALBNK", m, set())["direction"] == "good"  # the one ahead
    m = news.Matcher({"RELIANCE": "Reliance Industries Ltd.", "BHARTIARTL": "Bharti Airtel Ltd."})
    title = (
        "Reliance Jio Loses Ground to Airtel as Its Active Subscriber Ratio Declines in 77 Percent"
        " of Circles"
    )
    assert news.tags_for(title, "RELIANCE", m, set())["direction"] == "bad"
    assert news.tags_for(title, "BHARTIARTL", m, set())["direction"] == "good"
    m = news.Matcher({"LT": "Larsen & Toubro Ltd.", "BHARATFORG": "Bharat Forge Ltd."})
    title = "Bharat Forge wins contract over Tata, L&T to build India's next-gen fighter jet"
    assert news.tags_for(title, "LT", m, set())["direction"] == "bad"
    assert news.tags_for(title, "BHARATFORG", m, set())["direction"] == "good"


@pytest.mark.parametrize(
    "title, named, event, direction, serious",
    [
        (
            "Cupid Ltd Drops 37.83% Over Two Sessions After F&O Debut",
            1,
            "fo",
            "bad",
            True,
        ),
        ("Cupid shares hit 20% lower circuit for second day", 1, "price", "bad", True),
        (
            "HAL bags Rs 10,000 crore order from defence ministry",
            1,
            "order",
            "good",
            False,
        ),
        (
            "Infosys Q3 results: net profit rises 12%, beats estimates",
            1,
            "results",
            "good",
            False,
        ),
        (
            "Vedanta Q3 profit falls 30%",
            1,
            "results",
            "bad",
            False,
        ),  # profit, not the price
        ("ED raids premises of Cupid promoters", 1, "regulator", "bad", True),
        ("Ed Sheeran concert boosts Cupid sales", 1, "other", "good", False),
        (
            "Glenmark gets USFDA warning letter for Goa plant",
            1,
            "regulator",
            "bad",
            True,
        ),
        ("Dr Reddy's CFO resigns", 1, "management", "bad", True),
        ("Promoter releases pledge on 5% stake in Cupid", 1, "pledge", "good", False),
        (
            "Jefferies upgrades Trent to buy; target price Rs 6,500",
            1,
            "rating",
            "good",
            False,
        ),
        (
            "Stocks to watch today: Cupid, TFCI, HAL, BEL",
            4,
            "roundup",
            "neutral",
            False,
        ),
        ("Sensex, Nifty fall; HDFC Bank, ICICI Bank drag", 2, "roundup", "bad", False),
        (
            "Sona BLW, Aegis Logistics among 7 NIFTY500 stocks to hit record highs despite market fall",
            2,
            "roundup",
            "good",
            False,
        ),
        # the market's fall is not the stock's; a crash is bad news whatever else the headline says
        (
            "Trent shares gain over 1 percent bucking broader market decline",
            1,
            "price",
            "good",
            False,
        ),
        (
            "Cupid Share Price Crashes Around 20% After Rebound Despite Over 250% Gains in 2026",
            1,
            "price",
            "bad",
            True,
        ),
        ("Cupid shares see profit booking at year end", 1, "price", "bad", False),
        ("Axis Bank detects cybersecurity incident, shares slip 1%", 1, "price", "bad", False),
        # a tax office's or a court's order is not a customer's
        (
            "Dr. Reddy's Receives ₹18,82,366 GST Penalty Order for FY 2022-23",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "HDFC Life Receives Tax Order From Deputy Commissioner Of State Tax",
            1,
            "regulator",
            "neutral",
            False,
        ),
        (
            "UltraTech Cement Receives Order Confirming INR 132 Million Tax Demand",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "Tata Steel receives NCLT order copy approving Neelachal Ispat merger",
            1,
            "court",
            "good",
            False,
        ),
        # an approval it gets is good news, its own board's or members' is not
        (
            "Zydus Cadila's Anti-Diabetic Drug Gets USFDA Marketing Nod",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "Union Cabinet Approves Merger Of Dena Bank, Vijaya Bank With Bank of Baroda",
            1,
            "deal",
            "good",
            False,
        ),
        (
            "Waaree Energies approves reclassification of promoter group entity",
            1,
            "other",
            "neutral",
            False,
        ),
        ("Adani Power EGM: Shareholders Approve Articles Change", 1, "other", "neutral", False),
        (
            "IDFC FIRST Bank's Rs 7,500 Crore Raise Gets Shareholder Nod",
            1,
            "other",
            "neutral",
            False,
        ),
        # a count of the visas its staff got is not news of its business
        (
            "H-1B approvals rise for Infosys and TCS as registrations fall",
            2,
            "other",
            "neutral",
            False,
        ),
        (
            "TCS, Infosys H-1B registrations plunge over 90% despite rise in US visa approvals"
            " in FY26",
            2,
            "other",
            "neutral",
            False,
        ),
        (
            "BHEL bags final order for 97 locomotives from a tax-free zone",
            1,
            "order",
            "good",
            False,
        ),
        ("Strong demand and order inflows lift BEL", 1, "order", "good", False),
        # a trader's stop loss is no loss; a class action is a court's; talent acquisition, a hire
        (
            "Religare Broking picks Meesho; check target price, stop loss",
            1,
            "rating",
            "neutral",
            False,
        ),
        (
            "HDFC Bank faces US investor class action over alleged payments",
            1,
            "court",
            "bad",
            False,
        ),
        (
            "Chirag Agarwal Appointed Director - Talent Acquisition at Coforge",
            1,
            "management",
            "neutral",
            False,
        ),
        # a deal signed, sized or between two named parties; not one in passing
        (
            "Japan's SMBC to take control of Yes Bank in Rs 70,000 crore deal",
            1,
            "deal",
            "neutral",
            False,
        ),
        ("Yes Bank-SMBC deal: What investors need to know", 1, "deal", "neutral", False),
        (
            "Zydus, Formycon sign licensing deal for a biosimilar in Europe",
            1,
            "deal",
            "neutral",
            False,
        ),
        ("TCS bags a $1 billion deal from a UK insurer", 1, "order", "good", False),
        ("Nomura names Infosys top IT pick as firm exits bad deals", 1, "rating", "good", False),
        ("IHCL Unveils Festive Offers and December Stay Deals", 1, "other", "neutral", False),
        (
            "G V Prasad To Oversee Leadership Transition At Dr. Reddy's",
            1,
            "management",
            "neutral",
            False,
        ),
        # the share's own move, where the headline gives it, is the way the news cuts
        ("Yes Bank shares fall 7 pc after board approves SMBC deal", 1, "deal", "bad", False),
        (
            "Bandhan Bank shares surge over 5% after removal from F&O ban list",
            1,
            "fo",
            "good",
            False,
        ),
        (
            "Patanjali Foods share price today jumps 8% after brutal 23% single-day fall",
            1,
            "price",
            "good",
            False,
        ),
        # a High Court or the Supreme Court by its initials, not SC Ventures
        (
            "Delhi HC Orders LinkedIn to Remove Posts Accusing Vodafone Idea of Corruption",
            1,
            "court",
            "neutral",
            False,
        ),
        (
            "SC says Haryana agencies passed the buck in DLF homebuyers' case",
            1,
            "court",
            "neutral",
            False,
        ),
        ("SC Ventures picks up stake in Paytm's payments arm", 1, "deal", "neutral", False),
        ("Cupid shares see profitbooking in year end", 1, "price", "bad", False),
        # an attack on its systems, a leak or an outage is bad news, and so is a rise in
        # something bad
        (
            "Jeevansathi hit by cyberattack, Info Edge says hackers gained unauthorised access",
            1,
            "other",
            "bad",
            False,
        ),
        # and so is one it tells of or flags, however it puts it
        (
            "Info Edge reports unauthorized access at Jeevansathi and Zwayam",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Bandhan Bank detects cyber threat, says digital banking services remain unaffected",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Cyber scare leaves Bank of India customers without certain digital services this"
            " Christmas",
            1,
            "other",
            "bad",
            False,
        ),
        ("Fresh cyber scare as BOI, SBI Life flag suspicious activity", 2, "other", "bad", False),
        (
            "CSB Bank flags unauthorised transactions after suspected cyber incident; digital"
            " services restored",
            1,
            "other",
            "bad",
            False,
        ),
        ("Axis Bank latest to be hit as hackers gain AI tools", 1, "other", "bad", False),
        # but not one it denies or rules out; its services' disruption still counts
        (
            "Bank of Baroda says no fresh data leak, links reports to July 2026 incident",
            1,
            "other",
            "neutral",
            False,
        ),
        (
            "ICICI Bank denies cyber breach after mobile app, internet banking services face"
            " disruption",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "SBI data breach affected 4,280 customers, govt tells Lok Sabha",
            1,
            "other",
            "bad",
            False,
        ),
        ("SBI restores digital banking services after hours-long outage", 1, "other", "bad", False),
        (
            "Petronet LNG declares force majeure on gas supplies to GAIL amid Qatar disruption",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Muthoot Finance in focus as RBI flags rising gold loan NPAs",
            1,
            "regulator",
            "bad",
            False,
        ),
        ("Syrma SGS Shares Drop as Copper Surge Raises Cost Worries", 1, "price", "bad", False),
        ("HDFC Bank gained market share in home loans", 1, "other", "good", False),
        # a broker's upgrade, not a data plan's; a target raised or cut; what the news holds
        # against itself ("despite ...") is not the way it cuts
        (
            "Emkay upgrades IndiGo to Buy, raises December 2027 target price by 30%",
            1,
            "rating",
            "good",
            False,
        ),
        ("Airtel Upgrades Rs 49, Rs 99 Data Plans", 1, "other", "good", False),
        ("Tata Power advances Mumbai grid upgrade for data centres", 1, "other", "good", False),
        (
            "Paytm Share Price: Why has BofA cut its target price despite strong growth outlook?",
            1,
            "rating",
            "bad",
            False,
        ),
        ("Lupin Shares Fall Despite Japanese Biosimilar Approval", 1, "price", "bad", False),
        ("BoFA projects 14.5% upside for Paytm even with UPI MDR delay", 1, "other", "good", False),
        (
            "Nomura names Infosys top IT pick, sees 33% upside as firm exits bad deals",
            1,
            "rating",
            "good",
            False,
        ),
        (
            "IndiGo shares snap 7-day losing streak despite weak market sentiment",
            1,
            "other",
            "good",
            False,
        ),
        ("HDFC Bank down 13% YTD, set to snap 12-yr winning run", 1, "other", "bad", False),
        # an order got, landed or signed, or a bid won; a tax office's order got is no win
        ("Solar Industries India Gets Order Worth 34 Billion Rupees", 1, "order", "good", False),
        (
            "Bharat Forge-led consortium emerges as L1 bidder for India's AMCA fighter programme",
            1,
            "order",
            "good",
            False,
        ),
        (
            "Defence Ministry signs ₹440-crore contract with BEL for Navy electronic warfare",
            1,
            "order",
            "neutral",
            False,
        ),
        (
            "HDFC Life Insurance gets ₹255 crore GST demand for FY23, to challenge order in appeal",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "Muthoot Finance Gets Order Raising Tax Demand, Penalty Totaling 55.2 Million Rupees",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "Adani Power Gets ₹17 Crore GST Demand Order From Ranchi Office",
            1,
            "regulator",
            "bad",
            False,
        ),
        ("Tata Steel Gets Certified Order on Neelachal Merger", 1, "deal", "neutral", False),
        # a demand, penalty or ban dropped, quashed or set aside is good news
        (
            "RBL Bank gets relief as Delhi tax department drops ₹164 crore GST demand",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "R R Kabel Receives Orders Setting Aside GST Penalties Totaling ₹34,12,542",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "UltraTech Cement's Rs 42.12-cr GST demand quashed, faces interest and penalty",
            1,
            "regulator",
            "neutral",
            False,
        ),
        ("SEBI imposes ₹2 crore penalty on Adani Enterprises", 1, "regulator", "bad", False),
        # a drug regulator's findings are bad news, an official action serious; a clean
        # inspection is good news, and one observation neither
        (
            "USFDA issues 7 observations to NATCO Pharma's Hyderabad facility",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "Aurobindo Pharma's US subsidiary gets US FDA's Official Action Indicated"
            " classification",
            1,
            "regulator",
            "bad",
            True,
        ),
        ("Zydus subsidiary receives USFDA CRL for saroglitazar NDA", 1, "regulator", "bad", False),
        (
            "Zydus Lifesciences' Ahmedabad plant clears USFDA inspection with zero observations",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "Rubicon Research gets VAI status from USFDA for Satara manufacturing facility",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "NATCO Pharma receives FDA Establishment Inspection Report for Visakhapatnam plant",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "IOL Chemicals Completes USFDA Inspection at Barnala Facility with One Observation",
            1,
            "regulator",
            "neutral",
            False,
        ),
        ("BHEL locks ₹100–150 Crore Order for Odisha Power Project", 1, "order", "good", False),
        # a notice to proceed or a letter of award or acceptance is an order too
        ("BHEL receives LNTP for 1,320 MW IB Thermal project in Odisha", 1, "order", "good", False),
        ("BHEL gets notice to proceed for Sipat project", 1, "order", "good", False),
        (
            "KEC International receives letter of award worth ₹1,200 crore",
            1,
            "order",
            "good",
            False,
        ),
        ("Larsen & Toubro bags Letter of Acceptance from NHAI", 1, "order", "good", False),
        # money raised or lent against security is no win
        (
            "Bajaj Finance Allots ₹1,120 Crore Secured NCDs via Private Placement",
            1,
            "fundraise",
            "neutral",
            False,
        ),
        (
            "IRFC secures ₹8,000 crore loan agreements with NTPC Mining and Sinnar Thermal Power",
            1,
            "other",
            "neutral",
            False,
        ),
        (
            "Cholamandalam Investment and Finance secures ₹5,000 crore through QIP",
            1,
            "fundraise",
            "good",
            False,
        ),
        (
            "Bharat Forge-led consortium wins L1 bid for India's indigenous AMCA fighter jet"
            " programme",
            1,
            "order",
            "good",
            False,
        ),
        (
            "SBI Life Receives Rectification Order Reducing FY 2023-2024 Tax Demand to Rs. 129.42"
            " Crore",
            1,
            "regulator",
            "good",
            False,
        ),
        # shares that dive, growth short of guidance, higher costs, a rating watch
        (
            "Cupid shares dive 28% after F&O inclusion; market cap shrinks ₹14,246 crore",
            1,
            "fo",
            "bad",
            True,
        ),
        ("A deep dive into HDFC Bank's Q3 results", 1, "results", "neutral", False),
        (
            "Vishal Mega Mart Reports Same Store Sales Growth At 7-8%, Below 10% Guidance",
            1,
            "results",
            "bad",
            False,
        ),
        (
            "HDFC Bank faces growth strategy reset, higher costs and provisioning pressure in Q3",
            1,
            "results",
            "bad",
            False,
        ),
        (
            "CRISIL Places YES Bank Bond Ratings on Watch Positive; CD Rating Reaffirmed",
            1,
            "rating",
            "good",
            False,
        ),
        # a court's stay of a penalty, a tax demand cut; not the market's demand, nor a customer's
        # relief from the company
        (
            "Bombay High Court Stays Rs 9,292 Cr Penalty Proceedings Against IIFL Finance",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "SBI Life's Tax Demand Cut 76% to ₹129 Crore After Rectification",
            1,
            "regulator",
            "good",
            False,
        ),
        ("Maruti shares drop as demand slows", 1, "price", "bad", False),
        (
            "PNB failed to deduct LIC premiums despite sufficient funds, woman gets Rs 70,000"
            " relief",
            1,
            "other",
            "bad",
            False,
        ),
        # a customer's win against the company, the company told to pay, a theft, a share far
        # below its high: bad news, not serious
        (
            "7 Years For ₹760: Mumbai Man Wins Consumer Case Against Paytm; Awarded ₹15,000",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Consumer Commission Orders IndiGo To Pay Rs 60,583 For Denying Boarding",
            1,
            "court",
            "bad",
            False,
        ),
        (
            "Navi Mumbai Bank Of Baroda Locker Burglary Case: NCDRC Upholds ₹70 Lakh Compensation"
            " For 7 Customers",
            1,
            "court",
            "bad",
            False,
        ),
        # a tax demand faced is bad news, one dropped or eased good news or mixed
        (
            "Zomato parent Eternal receives Rs 45.5 crore GST demand notices",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "RBL Bank gets relief as Delhi tax department drops Rs 164 crore GST demand",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "UltraTech Cement gets relief in Rs 42.12-cr GST demand, faces Rs 1.92 cr interest and"
            " Rs 1.41 cr penalty",
            1,
            "regulator",
            "neutral",
            False,
        ),
        (
            "Ola Electric ordered to refund ₹1.51 lakh over undelivered scooter",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Bank of Baroda to pay Rs 73.5 lakh to 14 customers over Navi Mumbai bank heist; strong"
            " room was 'just an ordinary room'",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Tata Elxsi shareholders take a Rs 44,000-crore hit, shares down 66% from record high",
            1,
            "price",
            "bad",
            False,
        ),
        ("Ola launches anti-theft alarm for its scooters", 1, "other", "neutral", False),
        # a slip after a rally or a high is a slip; a record low, worried investors and a battered
        # stock are bad news
        ("Groww Shares Slip a Day After Hitting Record High", 1, "price", "bad", False),
        ("Data Patterns Shares Slip After Sharp December Rally", 1, "price", "bad", False),
        ("HAL Stock Drops as Growth Outlook Worries Investors", 1, "price", "bad", False),
        ("Record sales, battered stock: What drove TMPV's 32% slide", 1, "price", "bad", False),
        ("Jio Financial shares hit record low", 1, "price", "bad", False),
        # a broker's call to buy or sell
        ("Buy Dixon Technologies; target of Rs 14,900: Motilal Oswal", 1, "rating", "good", False),
        (
            "Motilal Oswal recommends buying IIFL Finance with a target price of Rs 610",
            1,
            "rating",
            "good",
            False,
        ),
        ("Brokerage sets Buy on IndusInd Bank: Know target price", 1, "rating", "good", False),
        (
            "Can IndiGo Challenge Ryanair? Emkay Gives Indian Carrier Its Highest Target Price Yet",
            1,
            "rating",
            "good",
            False,
        ),
        ("Coforge: Citi retains Sell rating with a target of Rs 1,950", 1, "rating", "bad", False),
        # and one it sticks to or starts with, or gives with no verb at all
        (
            "IIFL Finance Shares: Motilal Oswal Sticks To 'Buy' Despite Tax Overhang",
            1,
            "rating",
            "good",
            False,
        ),
        ("PL Capital initiates Accumulate ratings on Swiggy", 1, "rating", "good", False),
        ("TCS share price: Citi Sell rating, target ₹2,085", 1, "rating", "bad", False),
        (
            "Carlsberg shares get latest 'buy' call as Nirmal Bang initiates coverage",
            1,
            "rating",
            "good",
            False,
        ),
        ("Paytm gets 'sell' call from Macquarie", 1, "rating", "bad", False),
        ("Is HUL a Buy, Hold or Sell rating now?", 1, "rating", "neutral", False),
        ("Buy or sell: Dixon Technologies after the JV news?", 1, "deal", "neutral", False),
        # what lifts or boosts it, not a stake another lifts in it; a cut in rates, not in its
        # outlook
        (
            "Coal India Opens Road Route to Boost Power Plant Supplies",
            1,
            "other",
            "good",
            False,
        ),
        (
            "Sumitomo Mitsui Financial to boost stake in India's Yes Bank to at least 62%",
            1,
            "deal",
            "neutral",
            False,
        ),
        ("HDFC Bank shares rise on rate cut forecast", 1, "price", "good", False),
        ("RBI rate cut outlook boosts bank stocks", 1, "regulator", "good", False),
        # a mark its business crosses, not a low it hits
        (
            "Tata Motors PV annual sales cross 7 lakh units for the first time",
            1,
            "other",
            "good",
            False,
        ),
        (
            "Merry Christmas for Zomato-parent Eternal as daily order value tops Rs 500 crore",
            1,
            "other",
            "good",
            False,
        ),
        ("Cupid sales hit 3-year low", 1, "other", "bad", False),
        # the call in brackets
        ("Broker’s Call: Solar Industries (Add)", 1, "rating", "good", False),
        ("Broker's Call: Titan (Sell)", 1, "rating", "bad", False),
        ("Broker's Call: Titan (Hold)", 1, "rating", "neutral", False),
        # a clearance got, refused or taken back, and a regulator's move against it
        ("GAIL receives environment clearance for MP power plant", 1, "other", "good", False),
        ("Kotak Mahindra Bank's New Joint MDs Cleared by RBI", 1, "regulator", "good", False),
        ("Govt rejects clearance given to Vedanta's project", 1, "other", "bad", False),
        ("SEBI cancels registration of broker", 1, "regulator", "bad", False),
        (
            "Fssai moves against KRBL and DMart over unsafe rice samples",
            1,
            "regulator",
            "bad",
            False,
        ),
        # a deal called off, an app down, concerns flagged, the day's close, top picks; the move
        # before the news is not the news
        ("Dixon Technologies calls off proposed JV with HKC affiliate", 1, "deal", "bad", False),
        ("Dixon Technologies: HKC JV Cancels Display Module Dream?", 1, "deal", "bad", False),
        ("Dixon Tech shares end nearly 6% lower", 1, "other", "bad", False),
        ("Yes Bank shares close 4% higher as SMBC to acquire 62% stake", 1, "deal", "good", False),
        (
            "HCLTech to post back-to-back annual losses for 1st time in 25 yrs | HCLTech shares"
            " closed 0.79% higher on Wednesday",
            1,
            "other",
            "bad",
            False,
        ),
        ("Yes Bank slips after rally on SMFG stake reports", 1, "deal", "bad", False),
        (
            "YES Bank-SMBC deal: Why Nomura stays cautious, flags EPS dilution",
            1,
            "deal",
            "bad",
            False,
        ),
        (
            "Stay cautious on gold loan NBFCs; Indian Bank, South Indian Bank are better bets",
            1,
            "other",
            "good",
            False,
        ),
        (
            "Nomura names Infosys top IT pick, sees 33% upside as firm exits bad deals",
            1,
            "rating",
            "good",
            False,
        ),
        (
            "ICICI Bank App Down: Users Face Problems Accessing iMobile App",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "IndiGo To Operate Additional Flights From Srinagar Amid Weather Disruptions",
            1,
            "other",
            "neutral",
            False,
        ),
        ("IndiGo shares edge up amid weather disruption, tax order", 1, "regulator", "good", False),
        (
            "SBI resumes digital banking services after hours of outage",
            1,
            "other",
            "neutral",
            False,
        ),
        (
            "Axis Bank cyber attack: Are any services hit as virtual threat to banks in India"
            " resumes",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "BSE : Suspension of Trading in Debentures of Bank Of Baroda",
            1,
            "fundraise",
            "neutral",
            False,
        ),
        (
            "BSE: Suspension of trading in securities of XYZ Ltd for non-compliance",
            1,
            "other",
            "bad",
            True,
        ),
        # a share up from its low or recovering from losses is good news; one still down is not
        (
            "Cupid stock: Up 492% from 52-week low in 2026, where's the multibagger headed?",
            1,
            "price",
            "good",
            False,
        ),
        ("HDFC Bank shares recover from early losses", 1, "other", "good", False),
        (
            "Dr. Reddy's shares reverse early losses, gain after CEO exit; Nomura retains"
            " optimistic stance",
            1,
            "rating",
            "good",
            False,
        ),
        (
            "Stock markets trim most of sharp early losses amid buying in SBI",
            1,
            "other",
            "good",
            False,
        ),
        ("Dixon Tech pares losses to 5% after HKC JV ends", 1, "deal", "bad", False),
        # a tax tribunal's ruling for the company is good news; a figure up is good news, weak
        # growth or none bad news
        (
            "GSTAT allows ITC to Bharti Airtel for goods and services used at cell sites",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "ITAT Mumbai treats sales-tax and TUF subsidies as capital; directs MAT exclusion and"
            " grants multiple deductions in Grasim Industries' case; Revenue's appeal dismissed",
            1,
            "regulator",
            "good",
            False,
        ),
        ("Key facts: JSW Steel EBITDA up 36%; joins capacity plan", 1, "results", "good", False),
        (
            "Tata Consumer Products Shares Slide as Management Signals No Margin Expansion in Q3",
            1,
            "results",
            "bad",
            False,
        ),
        (  # not what it is held against
            "Tata Consumer Indicates No Q3 Margin Expansion Against 50-70 Bps Expansion Guidance",
            1,
            "results",
            "bad",
            False,
        ),
        (
            "Why Dr Reddy's CEO Erez Israeli Is Stepping Down in March 2027",
            1,
            "management",
            "bad",
            True,
        ),
        (
            "IT companies may see muted Q3 growth as seasonal softness weighs on TCS",
            1,
            "results",
            "bad",
            False,
        ),
        (
            "Airtel's 5G fixed wireless growth fades as fiber takes priority",
            1,
            "other",
            "bad",
            False,
        ),
        # a case against the company quashed is good news, a class action or graft bad news
        ("High Court quashes cheating FIR against Kotak Mahindra Bank", 1, "court", "good", False),
        (
            "Dutch fund to lead US class action against HDFC Bank over MSRDC payments",
            1,
            "court",
            "bad",
            False,
        ),
        ("Odisha: Two Nalco officers booked for graft", 1, "other", "bad", False),
        ("SC dismisses Vodafone Idea plea against AGR dues", 1, "court", "neutral", False),
        # a fire or a glitch is bad news, a blast furnace is not
        (
            "Maruti Suzuki sees production impact of up to 35,000 units in FY27 due to a fire at"
            " its supplier's facility",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "HDFC Bank merchant app, soundbox services hit by technical glitch; core banking"
            " unaffected",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Axis Bank detects cyber attack, 11th financial institution to be impacted",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Tata Steel Wins National Energy Conservation Award 2026 for Blast Furnace Innovation",
            1,
            "other",
            "good",
            False,
        ),
        # an airline's incidents and what the investigators found; its own repairs are not
        (
            "AAIB blames pilot inputs for IndiGo tail strike at Chennai; recommends changes to"
            " line checks",
            1,
            "other",
            "bad",
            False,
        ),
        ("AAIB finds IndiGo jet landed short at Srinagar airport", 1, "other", "bad", False),
        ("AAIB Flags IndiGo A321neo Training Gap After Tail Strikes", 1, "other", "bad", False),
        ("SpiceJet flight makes emergency landing after engine snag", 1, "other", "bad", False),
        ("Ryanair and IndiGo bring engine repairs in-house", 1, "other", "neutral", False),
        ("Air India grounds 3 Boeing planes after engine failure", 1, "other", "bad", False),
        # a numbered list of stocks is a roundup; a list of F&O entries is not
        ("Ashok Leyland, 16 Others Hit 52-Week Lows", 1, "roundup", "bad", False),
        (
            "December Curse? Why Bajaj Finserv, HDFC Life And Three Others Slip In This Month"
            " Since 2022",
            2,
            "roundup",
            "bad",
            False,
        ),
        (
            "Adani Power and Adani Enterprises among 5 Adani group stocks that surge upto 27% in"
            " 2026",
            1,
            "roundup",
            "good",
            False,
        ),
        (
            "Ola, Tata Motors, Meesho, 4 others to join NSE F&O list from January 27",
            1,
            "fo",
            "neutral",
            False,
        ),
        (
            "Kotak Bank: Hansraj, Kashyap Named Joint MDs from 2027",
            1,
            "management",
            "neutral",
            False,
        ),
        # its promoters buying its shares, not a buyer who becomes its promoter
        ("HFCL promoter group acquires 7 lakh shares", 1, "deal", "good", False),
        (
            "Edelweiss Financial Services Promoter Rashesh Shah Buys 375,000 Shares From Open"
            " Market",
            1,
            "other",
            "good",
            False,
        ),
        (
            "Reliance promoter entities buy ₹1,360 crore worth of shares from open market",
            1,
            "other",
            "good",
            False,
        ),
        (
            "Edelweiss Financial Services Sees Promoter Share Purchase From Open Market",
            1,
            "other",
            "good",
            False,
        ),
        (
            "HFCL Limited (NSE:HFCL) Promoter Group Entity Buys 4,00,000 Shares on 29 December",
            1,
            "other",
            "good",
            False,
        ),
        (
            "SMBC to become Yes Bank promoter by acquiring 62 pc stake; to infuse Rs 53,180 cr",
            1,
            "deal",
            "neutral",
            False,
        ),
        # its users' trouble, not their praise
        ("SBI customers flag app and digital transaction issues", 1, "other", "bad", False),
        (
            "ICICI Bank customers face difficulty in accessing digital banking channels",
            1,
            "other",
            "bad",
            False,
        ),
        ("Airtel users report smoother video calls on new network", 1, "other", "neutral", False),
        # a tax order that carries a demand, not the demand for a product; a demand dropped with
        # what it was made of
        (
            "Adani Power Receives Tax Order For Demand Of 169.9 Million Rupees",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "Cholamandalam Investment receives GST assessment orders totalling Rs. 13.45 crores",
            1,
            "regulator",
            "bad",
            False,
        ),
        ("Maruti sees demand of 2 million units in FY27", 1, "other", "neutral", False),
        (
            "HDFC Life GST Order Rs 254.87 Crore: What Investors Should Know",
            1,
            "regulator",
            "bad",
            False,
        ),
        # the sum first, a demand upheld or faced; not the demand for its products
        (
            "Muthoot Finance Receives ₹5.52 Crore GST Order, Says It Is Filing an Appeal",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "GST authority upholds ₹229 crore demand against ICICI Bank",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "Life Insurance Corporation Faces Over Rs 505 Crore Demand Over Alleged GST Short"
            " Payment",
            1,
            "regulator",
            "bad",
            False,
        ),
        ("Maruti raises demand outlook for FY27", 1, "other", "good", False),
        # a court's order to undo what it did, a consumer commission's ruling; an order for a
        # probe of it set aside
        (
            "Gujarat High Court orders Axis Bank to unfreeze ₹12 lakh account frozen over"
            " suspicious ₹1 transaction",
            1,
            "court",
            "bad",
            False,
        ),
        (
            "Swiggy customer paid Rs 720 for 3 full plates but received half portions; Delhi"
            " consumer commission holds",
            1,
            "court",
            "bad",
            False,
        ),
        (
            "Punjab and Haryana High Court Allows Petition, Quashes Cheating FIR Against Kotak"
            " Mahindra Bank and Sets Aside Magistrate's Order Directing Further Investigation",
            1,
            "court",
            "good",
            False,
        ),
        # a regulator's warning, a probe agency's questions (an employee's case, or an old one,
        # is not serious)
        (
            "Rs 227-Crore Port Land Deal Under Lens: SEBI Warns Aegis Logistics Over"
            " Non-Disclosure",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "CBI Questions NALCO AGM Jitendra Kumar Nahak Over Assets Case",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "ED questions former ICICI Bank Ceo Chanda Kochhar, Videocon chairman Venugopal Dhoot",
            1,
            "regulator",
            "bad",
            False,
        ),
        # what it is held against runs to the end of the clause, a sum's comma with it
        (
            "IIFL Finance stock: Why are brokerages bullish despite Rs 9,292-crore tax penalty"
            " risk",
            1,
            "regulator",
            "good",
            False,
        ),
        (
            "RBL Bank Says Tax Department Drops Tax Demand Of 1.64 Billion Rupees Including"
            " Interest And Penalty",
            1,
            "regulator",
            "good",
            False,
        ),
        # where the share stands, and a failure of its own
        (
            "Zee Entertainment stock down 3%, hits multiyear low on huge volume",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Explained - Why Hindustan Copper shares are up 11% on Thursday",
            1,
            "other",
            "good",
            False,
        ),
        (
            "The Primus: How DLF Failed To Provide The Road That It Showed In Their Brochure?",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "ICICI Bank app and net banking fail for many users on New Year's Eve",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "IndusInd Bank Held Liable for Failing to Reverse Unauthorised Credit Card"
            " Transactions",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Ex-Wipro employee failed UPSC 4 times, husband took over the household",
            1,
            "other",
            "neutral",
            False,
        ),
        # a word from the top on something else is not news of the management
        (
            "Indian Hotels CEO sees demand outpacing room supply in 2027",
            1,
            "other",
            "neutral",
            False,
        ),
        (
            "Public EV chargers need 12-13% utilisation to turn profitable: Tata Power CEO",
            1,
            "other",
            "neutral",
            False,
        ),
        (
            "Jaideep Hansraj and Paritosh Kashyap now joint MD of Kotak Mahindra Bank",
            1,
            "management",
            "neutral",
            False,
        ),
        (
            "IndiGo CEO Willie Walsh Faces IATA Investigation Over Alleged Workplace Relationship",
            1,
            "management",
            "bad",
            False,
        ),
        # a vote's result is not the company's results
        ("Yes Bank Postal Ballot Results December 2026", 1, "other", "neutral", False),
        ("Adani Power EGM Voting Results December 2026", 1, "other", "neutral", False),
        ("IDFC FIRST Bank Preferential Issue EGM Vote Result", 1, "fundraise", "neutral", False),
        (
            "TCS Q3 FY2027 Earnings Call Scheduled for January 12, 2027",
            1,
            "results",
            "neutral",
            False,
        ),
        # a strike by its staff or a plant shut is bad news, a strike called off or a plant
        # restarted good news
        (
            "IDBI Bank strike gets bigger as three major bank unions join Dec 3 protest"
            " against sale",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Indian Overseas Bank receives strike notice from unions for Dec 3",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Samsung India workers go on indefinite strike at Chennai plant",
            1,
            "other",
            "bad",
            False,
        ),
        ("IndiGo pilots' strike grounds flights", 1, "other", "bad", False),
        (
            "Bangladesh loses half its power supply from Adani's Godda plant as unit is shut down",
            1,
            "other",
            "bad",
            False,
        ),
        ("Vedanta shuts its Tuticorin copper smelter", 1, "other", "bad", False),
        ("Tata Steel to shut down Netherlands plant", 1, "other", "bad", False),
        ("Maruti Suzuki workers call off strike at Manesar", 1, "other", "good", False),
        ("Bank strike on December 3 called off after talks", 1, "other", "good", False),
        (
            "Nava Ltd resumes 60 MW power plant operations in Odisha after maintenance",
            1,
            "other",
            "good",
            False,
        ),
        (
            "Hindustan Organic Chemicals restarts Kochi Phenol, H2O2 plants",
            1,
            "other",
            "good",
            False,
        ),
        ("Production at Maruti's Manesar plant to resume from Monday", 1, "other", "good", False),
        # a leak it denies, or the claims of one it answers, is not bad news; a leak it has is
        (
            "Bank Of Baroda Denies Fresh Data Leak, Says Reports Refer To July Incident",
            1,
            "other",
            "neutral",
            False,
        ),
        (
            "Bank of Baroda rejects data leak claims, says no evidence of any fresh cyber incident",
            1,
            "other",
            "neutral",
            False,
        ),
        (
            "Bank Of Baroda Responds To 5TB Data Leak Claims, Says No Fresh Incident Detected",
            1,
            "other",
            "neutral",
            False,
        ),
        (
            "Star Health hit by data leak; hacker claims 31 million records",
            1,
            "other",
            "bad",
            False,
        ),
        # picked for a programme is good news, a protest at its project bad news
        (
            "Bharat Forge-led consortium selected for Advanced Medium Combat Aircraft project",
            1,
            "other",
            "good",
            False,
        ),
        ("India Confirms Bharat Forge Selection For AMCA", 1, "other", "good", False),
        ("Tata Advanced Systems, L&T shortlisted for AMCA programme", 1, "other", "good", False),
        (
            "Five Mizo women selected for IndiGo Airlines cabin crew positions",
            1,
            "other",
            "neutral",
            False,
        ),
        ("HAL not selected for AMCA programme", 1, "other", "neutral", False),
        (
            "AASU Intensifies Protest Against UltraTech Cement Project on Agricultural Land",
            1,
            "other",
            "bad",
            False,
        ),
        (
            "Chhaygaon Locals Launch Fierce Protest Against Proposed UltraTech Cement Unit",
            1,
            "other",
            "bad",
            False,
        ),
        # a registration a regulator cancels, whatever it was for
        (
            "PFRDA Cancels Paytm Payments Bank's Atal Pension Yojana Registration",
            1,
            "regulator",
            "bad",
            False,
        ),
        (
            "PFRDA Cancels Paytm Payments Bank Limited's APY Point of Presence Registration",
            1,
            "regulator",
            "bad",
            False,
        ),
        ("PFRDA allows NPS to invest in REITs", 1, "regulator", "neutral", False),
        ("DCGI approves Biocon's biosimilar", 1, "regulator", "good", False),
        # a plant or a line started is good news, not one it is yet to start or winds down
        (
            "Waaree Energies commissions 170 MW Unit 3 at Neemuch Solar Park",
            1,
            "other",
            "good",
            False,
        ),
        (
            "ExxonMobil's first lubricant plant in India has been commissioned",
            1,
            "other",
            "good",
            False,
        ),
        (
            "Nalco to commission India's first gallium recovery plant this month",
            1,
            "other",
            "good",
            False,
        ),
        ("Craftsman Automation inaugurates Kothavadi plant Phase II", 1, "other", "good", False),
        ("Dalmia Bharat Starts Commercial Production At Rewa Plant", 1, "other", "good", False),
        ("Ather Energy Starts Trial Production At New Factory", 1, "other", "good", False),
        ("Ather Konarc Production Begins At New Auric Factory", 1, "other", "good", False),
        (
            "IndiGo to commence international operations from Navi Mumbai on February 15",
            1,
            "other",
            "good",
            False,
        ),
        ("Adani Green yet to commission Khavda units", 1, "other", "neutral", False),
        ("Tata Steel begins winding down operations in UK", 1, "other", "neutral", False),
        (
            "Punjab National Bank Inaugurates 14 New Branches in North Karnataka",
            1,
            "other",
            "neutral",
            False,
        ),
        ("Commissioning of Vedanta's new smelter delayed by six months", 1, "other", "bad", False),
        # its rating outlook raised or lowered, however the headline puts it
        ("Moody's revises Prism's outlook to 'positive'", 1, "rating", "good", False),
        (
            "CareEdge Ratings changes outlook for Vodafone Idea to positive from stable",
            1,
            "rating",
            "good",
            False,
        ),
        (
            "Shriram Finance's rating outlook changed to stable from negative: Moody's",
            1,
            "rating",
            "good",
            False,
        ),
        ("S&P revises Tata Steel's outlook from 'stable' to 'negative'", 1, "other", "bad", False),
        ("Fitch revises outlook on Tata Motors to stable from positive", 1, "rating", "bad", False),
        (
            "Moody's affirms IndusInd Bank ratings, revises outlook to stable",
            1,
            "rating",
            "neutral",
            False,
        ),
        (
            "Infosys keeps FY27 outlook despite negative currency impact",
            1,
            "other",
            "neutral",
            False,
        ),
        # not a strike by its staff
        ("Yes Bank strikes deal with Sumitomo for stake", 1, "deal", "neutral", False),
        ("IDFC First Bank strikes partnership with Visa", 1, "deal", "neutral", False),
        ("Houthi drone strike damages Riyadh landmark", 1, "other", "neutral", False),
        (
            "SpiceJet in talks with investors, no shutdown plans: CMD Ajay Singh",
            1,
            "other",
            "neutral",
            False,
        ),
    ],
)
def test_rule_tags(title, named, event, direction, serious):
    t = news.rule_tags(title, named)
    assert (t["event"], t["direction"], t["serious"]) == (event, direction, serious)
    assert t["about"] == (event != "roundup")


@pytest.mark.parametrize(
    "title, serious",
    [
        # a fall in the share price counts from 10%, on the day
        (
            "Laurus Labs shares plunge 9%, Ather Energy falls 3% after NSE ASM action",
            False,
        ),
        ("Laurus Labs Shares Crash 10% Amid NSE's ASM Action", True),
        ("Cupid shares sink another 20%, a day after derivatives debut", True),
        ("Bajaj Auto Share Price Falling? Sales Up 60%, Margin Down", False),
        (
            "RR Kabel shares fall 38% in 3 months - Is cable stock a value buy now?",
            False,
        ),
        ("Cupid shares crash over 44% in two days, stock hits 5-month low after F&O debut", True),
        ("Why Jewellery Stocks Fall Up To 10% In Today's Trade", False),
        ("ICICI Bank card machines drop 91% in RBI data", False),
        ("Infosys H-1B approvals rise, but filings plunge 90%", False),
        ("Bank of India shares fall 10% in 10 days after cyber attack disclosure", False),
        ("Godrej Properties Share Price: Why It Fell, Profit Down 62%", False),
        ("Volume shocker: Kaynes tanks 10% on trades of 4 mn shares; hits 3-year low", True),
        ("Patanjali Foods Share Price Crashes 18% in Record Intraday Fall", True),
        ("Dixon Technologies (India) Ltd Slips 10%", True),
        # or told as a noun, of the share in its clause, not the one before the news
        (
            "Stock Crash: Cupid shares extend losses with another 30% fall after biggest drop on"
            " record",
            True,
        ),
        ("TCS, Infosys see over 90% drop in H-1B registrations", False),
        ("Tata Steel shares see 30% fall in profit", False),
        (
            "Patanjali Foods share price today jumps 8% after brutal 23% single-day fall, stock"
            " down 38% in month",
            False,
        ),
        ("Axis Bank detects cybersecurity incident, shares slip 1%", False),
        ("Tata Elxsi shares down 66% from record high; what's next?", False),
        # a forensic audit, not a figure of speech
        ("SEBI orders forensic audit of Gensol Engineering", True),
        ("Patanjali Foods: A Forensic Timeline of What Went Wrong", False),
        # a resignation or an arrest at the top, not below it
        ("Vedanta Aluminium shares fall 3% as CFO quits", True),
        ("Persistent Systems accepts resignation of senior admin executive", False),
        ("BHEL CMD steps down ahead of term", True),
        # at the top of a unit or a subsidiary, not of the company
        ("India's Vedanta group's aluminium and oil units' finance chiefs resign", False),
        ("HDFC Bank's subsidiary HDB Financial CEO resigns", False),
        ("Divi's Laboratories CEO of its subsidiary resigns", False),
        ("Vedanta Group CFOs at Aluminum and Oil and Gas Units Resign", False),
        ("CFO of Vedanta's aluminium unit quits", False),
        ("Vedanta CFO resigns", True),
        # one of several of a group's companies, or the one coming in
        ("Two Vedanta Group companies announce CFO resignations", False),
        (
            "Two CFO resignations in a single day at 2 Vedanta Group companies – Vedanta Aluminium "
            "Metal and Vedanta Oil & Gas",
            False,
        ),
        ("Vedanta Group sees 2 senior-level exits as CFOs of oil, aluminium arms quit", False),
        ("Two Vedanta Group CFOs resign in a day; Rahul Arora named interim CFO", False),
        ("Vedanta Group: CFOs of two demerged companies step down; what we know", False),
        (
            "Finance chiefs of Vedanta's aluminium and oil and gas units resign; Rahul Arora named "
            "interim CFO of Vedanta Aluminium",
            False,
        ),
        ("CFOs quit Vedanta group's aluminium and Oil & Gas arms", False),
        ("Infosys names new CFO after Nilanjan Roy resigns", True),  # the exit is told
        ("Paytm CFO and COO resign", True),
        ("Two independent directors resign from Byju's board", True),
        (
            "Accused Arrested, Air Gun Seized in Shooting of Zomato Delivery Executive",
            False,
        ),
        # frauds on customers, by hackers or by employees
        (
            "A 76-year-old man reported a Rs 2.91 lakh credit card fraud at Axis Bank",
            False,
        ),
        (
            "Bank of India reports Rs 5.22 crore fraud as hackers bypass security checks",
            False,
        ),
        (
            "Bank of India suspends digital banking services amid cyberattack attempts",
            False,
        ),
        ("CBI raids Nalco general manager's home in Angul", False),
        ("CBI probes two ex-BPCL officials for Rs 46L fraud", False),
        # a scam aimed at its users, not one of its own
        ("Rs. 399 Annual Recharge Scam: Jio, Airtel, Vi, BSNL Users Warned", False),
        ("Beware of fraud calls targeting Airtel and Jio subscribers", False),
        ("Airtel caught in Rs 500 crore scam, CBI registers case", True),
        ("ED Attaches 184 Crore In Haryana's IDFC FIRST Bank Fraud Case", True),
        # words that only look serious
        ("Bank of Baroda declares city BJP youth wing chief wilful defaulter", False),
        ("Probe by Coal India team underway into blast at Moonidih mine", False),
        ("ED analysing 120 shell companies in PNB fraud case: Govt", False),
        ("ICAI issues show-cause notices to PNB, Gitanjali Gems auditors", False),
        # the year's fall, not the day's
        ("HDFC Bank shares log first annual loss since 2013; stock ends 2026 down over 14%", False),
        # a fall in what it owes or who holds it, not in its share price
        ("Adani Group's net debt falls 10% to ₹2.2 lakh crore", False),
        ("FII holding in HDFC Bank falls 11% as foreign funds sell", False),
        ("Mutual fund inflows into Cupid drop 30%", False),
        ("Debt-laden Vodafone Idea shares crash 12%", True),
        ("Cupid shares crash 20% after promoter stake sale", True),
        ("Yes Bank's slippages fall 20% in Q3; NIM improves", False),
        ("Ola Electric's net loss falls 40%", False),
        # the share's fall, told after another's
        ("Cupid Q2 profit falls 30%, stock crashes 15%", True),
        ("Revenue misses estimates, Cupid stock falls 12%", True),
        ("Cupid shares extend losses and fall 12%", True),
        (
            "IIFL Finance Reports Tax Show-Cause Notice Over Rs 9,292 Crore Penalty",
            True,
        ),
    ],
)
def test_serious_news_is_rare(title, serious):
    assert news.rule_tags(title, 1)["serious"] is serious


@pytest.mark.parametrize(
    "title, direction",
    [
        # profit says more of a quarter than sales do
        ("Infosys Q3 results: Profit falls 7% YoY to ₹6,106 crore; revenue up 2%", "bad"),
        ("Zomato Q3 profit drops 57% to ₹59 crore; revenue up 64%", "bad"),
        ("Wipro Q3 net profit up 5%, IT services revenue down 1.2% QoQ", "good"),
        ("IndusInd Bank posts Rs 1,242 crore net profit on lower provisions", "good"),
        ("Profit falls on higher base", "bad"),
        # a margin squeezed is bad news, but not a fall in profit
        (
            "Whirlpool Q2 Results: Revenue Rises 14% To ₹1,873 Crore, EBITDA Margin Contracts "
            "To 2.1%",
            "neutral",
        ),  # fmt: skip
        ("HDFC Bank Q3: NIM contracts to 3.4%; GNPA rises to 1.4%", "bad"),
        ("Cupid Shares Fall 20% Despite 133% Profit Growth", "bad"),
        ("TCS Q3 net profit at ₹12,380 crore, up 12% YoY", "good"),
        ("TCS Q3 results: Profit at ₹12,380 crore, down 2% YoY", "bad"),
        # a loss narrowed or turned into a profit is good news, a loss that grows bad news
        ("Swiggy Q3 net loss narrows to ₹799 crore", "good"),
        ("Ola Electric narrows loss to ₹362 crore in Q2", "good"),
        (
            "Tata Steel Q3 results: Consolidated net profit at ₹500 crore vs loss of ₹1,200 "
            "crore a year ago",
            "good",
        ),  # fmt: skip
        ("Pine Labs swings to profit in Q3; labour code hit at ₹23 crore", "good"),
        ("Fusion Finance swings to Rs 86.5 crore profit", "good"),
        (
            "IndusInd Bank Q2 Results: Lender posts profit of Rs 1,176 crore vs Rs 445 crore loss "
            "a year ago",
            "good",
        ),  # fmt: skip
        ("Paytm posts first-ever quarterly profit in Q3", "good"),
        ("Meesho Q3 results: Net loss widens to ₹491 crore, revenue surges 31% YoY", "bad"),
        ("Swiggy Q2 ad spend rises to ₹1,298 crore, Instamart loss widens to ₹764 crore", "bad"),
        (
            "Ola Electric Q2 Results: Net Loss Narrows 13% To Rs 362 Cr, Revenue Falls 39%",
            "neutral",
        ),
        # a share's losses cut to a figure are still a fall; a profit to come is not one made
        ("Cupid narrows losses to 5% after 20% crash", "bad"),
        (
            "Public EV chargers need 12-13% utilisation to turn profitable: Tata Power CEO",
            "neutral",
        ),
        # and a fall in something bad is good news, a rise bad news
        ("SBI Q3 results: Net profit at record ₹19,000 crore; NPAs fall", "good"),
        ("Bank of Baroda's gross NPAs decline to 2.1%", "good"),
        ("DCB Bank's gross NPAs hit multi-year lows", "good"),
        ("Union Bank Reports Q2 Net Profit Of ₹5,500 Crore As Asset Quality Improves", "good"),
        ("Kotak Mahindra Bank's gross NPA ratio rises to 1.6% in Q3", "bad"),
        ("IndusInd Bank Q3: GNPA ratio worsens to 3.5%", "bad"),
    ],
)
def test_a_quarter_is_read_by_its_profit_and_loss(title, direction):
    assert news.rule_tags(title, 1)["direction"] == direction


@pytest.mark.parametrize(
    "title, direction",
    [
        ("Cupid Q2 profit jumps 133%, raises FY27 revenue guidance to ₹880 crore", "good"),
        ("Rubicon Research lifts FY27 operating margin guidance to 24%+", "good"),
        ("Adani Ports Q2 Results: Revenue, EBITDA guidance band raised by ₹1,000 crore", "good"),
        ("Bajaj Finance Q2 FY27 slides: 26% AUM growth, AI push, guidance raised", "good"),
        ("HCLTech Q3: Revenue guidance cut to 3-5%", "bad"),
        (
            "KEC International cuts FY27 revenue growth guidance to 8-10% as West Asia conflict "
            "hits business",
            "bad",
        ),  # fmt: skip
        # as much as its profit
        ("Infosys cuts FY27 guidance; Q2 net profit rises 6.2% to ₹7,828 crore", "neutral"),
        # not what it guides its costs to
        (
            "Hindustan Zinc Q2 FY27 Results: ₹6,412 Crore Profit Faces a New Test After Cost "
            "Guidance Cut",
            "neutral",
        ),  # fmt: skip
    ],
)
def test_a_company_s_guidance_counts_as_much_as_its_profit(title, direction):
    tags = news.rule_tags(title, 1)
    assert (tags["event"], tags["direction"]) == ("results", direction)


def test_what_makes_news_serious():
    assert news.serious_kinds("Dr Reddy's CEO Erez Israeli resigns") == {"exit"}
    assert news.serious_kinds("Cupid shares hit 28% lower circuit on F&O debut") == {"fall"}
    assert news.serious_kinds("ED attaches Rs 184 crore in IDFC First Bank fraud case") == {
        "probe",
        "fraud",
    }
    assert news.serious_kinds("SEBI order bars promoters of Gensol") == {"regulator"}
    assert news.serious_kinds("Tata Steel net profit jumps 20%") == set()
    # the fall told in another stock's part of the headline is not this one's
    title = "Dixon Tech calls off HKC JV; Cupid tanks 10%"
    assert news.serious_kinds(title) == {"fall"}
    assert news.serious_kinds(title, moves="Dixon Tech calls off HKC JV") == set()


def test_each_stock_takes_its_own_part_of_a_headline():
    names = {
        "GROWW": "Billionbrains Garage Ventures Ltd",
        "SBIN": "State Bank of India",
        "DIXON": "Dixon Technologies (India) Ltd",
        "INFY": "Infosys Ltd",
        "TCS": "Tata Consultancy Services Ltd",
    }
    match = news.Matcher(names)

    def tags(title, symbol):
        named = len(match.named(title))
        t = news.rule_tags(title, named, news.own_part(title, symbol, match))
        return t["direction"], t["serious"]

    # the fall is Cupid's (a stock the matcher does not know here), not Groww's
    assert tags("New F&O stocks: Groww hits new high; Cupid tanks 10%", "GROWW") == ("good", False)
    title = "SBI shares fall 2%; Dixon Tech crashes 12% after JV ends"
    assert tags(title, "SBIN") == ("bad", False)
    assert tags(title, "DIXON") == ("bad", True)
    # a part that names no stock still tells of the one named
    assert tags("Dixon Technologies calls off JV with HKC; shares crash 10%", "DIXON") == (
        "bad",
        True,
    )
    assert tags("Dixon Tech shares crash 10% - here's why", "DIXON") == ("bad", True)
    assert news.own_part("Infosys, TCS see H-1B approvals rise | FE", "TCS", match) == (
        "Infosys, TCS see H-1B approvals rise"
    )
    # the gains are in visas, told in another part of the headline
    title = "Amazon tops FY26 H-1B approvals; Google, Infosys, TCS post sharp gains"
    assert tags(title, "INFY") == ("neutral", False)
    assert tags(title, "TCS") == ("neutral", False)


def test_the_sum_a_headline_names():
    assert news.amount_crore("Bank of Maharashtra's Rs 92.54-crore fraud") == 92.54
    assert (
        news.amount_crore("₹7,459 crore market cap wiped out; ₹1.2 lakh crore in a week") == 1.2e5
    )
    assert news.amount_crore("Rs 2 billion debentures") == 200
    assert news.amount_crore("a $500 million deal") == 4250  # a dollar as 85 rupees
    assert news.amount_crore("Lodha Developers places debentures") == 0


_BANKS = {
    "AUBANK": "AU Small Finance Bank Ltd.",
    "BANKBARODA": "Bank of Baroda",
    "SBIN": "State Bank of India",
    "PNB": "Punjab National Bank",
    "YESBANK": "Yes Bank Ltd.",
    "INDUSINDBK": "IndusInd Bank Ltd.",
    "IDFCFIRSTB": "IDFC First Bank Ltd.",
    "MAHABANK": "Bank of Maharashtra",
    "VEDL": "Vedanta Ltd.",
    "INFY": "Infosys Ltd",
    "GENSOL": "Gensol Engineering Ltd",
    "EICHERMOT": "Eicher Motors Ltd.",
    "INDIANB": "Indian Bank",
}


@pytest.mark.parametrize(
    "symbol, title, serious",
    [
        # the stock going to court, or sending the notice: the other side's case
        ("AUBANK", "NCLT admits AU Small Finance Bank's insolvency plea against SLN Projects "
         "despite incorrect bank...", False),
        ("BANKBARODA", "NCLT admits insolvency plea against Go First filed by Bank of Baroda",
         False),
        ("BANKBARODA", "Bombay High Court Allows Writ Petition Challenging De-empanelment of "
         "Advocate by Bank of Baroda Without Following Principles of Natural Justice. Show-cause",
         False),
        # a bank defrauded, and the agencies after those who did it
        ("BANKBARODA", "ED Attaches 7 Mumbai Properties Worth ₹43.78 Crore in ₹255.74-Crore Bank "
         "of Baroda Fraud Probe", False),
        ("SBIN", "SBI classifies Reliance Communications loan account as fraud", False),
        ("IDFCFIRSTB", "ED Attaches 184 Crore In Haryana's IDFC FIRST Bank Fraud Case", False),
        ("MAHABANK", "Rs 92-cr Bank Of Maharashtra fraud: Police examine nearly 60k accounts; "
         "question 30", False),
        ("MAHABANK", "Bank of Maharashtra fraud suspect makes unusual custody requests", False),
        ("MAHABANK", "Pune police arrest couple in Bank of Maharashtra's Rs 92.54-crore fraud "
         "case", False),
        ("MAHABANK", "Pune couple held in Rs 92.54-cr Bank of Maharashtra fraud", False),
        ("MAHABANK", "Pune police uncover ₹92.54 crore scam at Bank of Maharashtra", False),
        ("MAHABANK", "Bank Of Maharashtra Fraud : Rs 92.5 Crore Routed Through 500 Accounts "
         "Across 57 Banks", False),
        # a borrower's default on a bank's loan
        ("INDIANB", "SecureKloud Technologies (NSE:SECURKLOUD): Has the Indian Bank Interest "
         "Default Been Fully Resolved?", False),
        ("SBIN", "Jet Airways defaults on payments to SBI-led consortium", False),
        # the stock's goods stolen or copied
        ("EICHERMOT", "Stolen Harley-Davidson, Royal Enfield Linked to Ebix Dispute Reappear "
         "Outside Noida Office After AI-Document Fraud Arrest", False),
        ("EICHERMOT", "Counterfeit Royal Enfield parts worth Rs 5 crore seized in fraud case",
         False),
        # the stock's own case, a fraud found inside a bank, or its people at the top
        ("VEDL", "Insolvency plea against Vedanta unit by lenders admitted", True),
        ("GENSOL", "Gensol Engineering files for insolvency", True),
        ("YESBANK", "Yes Bank defaults on its AT1 bonds", True),
        ("INFY", "SEBI show-cause notice to Infosys over insider trading", True),
        ("PNB", "PNB detects Rs 11,400 crore fraud at Mumbai branch", True),
        ("PNB", "Rs 11,400-crore fraud at PNB: CBI arrests 3", True),  # a fraud this big
        ("INDUSINDBK", "IndusInd Bank accounting fraud: SFIO begins probe", True),
        ("IDFCFIRSTB", "IDFC First Bank fraud: shares crash 16% after Rs 590 crore hit", True),
        ("YESBANK", "Yes Bank founder Rana Kapoor arrested in fraud case", True),
        ("GENSOL", "ED attaches properties in Gensol Engineering fraud probe", True),  # not a bank
    ],
)  # fmt: skip
def test_serious_news_that_is_another_side_s_case(symbol, title, serious):
    match = news.Matcher(_BANKS)
    banks = {s for s, n in _BANKS.items() if "Bank" in n}
    others = news.others_case(title, match.spans(symbol, title), symbol in banks)
    tags = news.rule_tags(
        title, len(match.named(title)), news.own_part(title, symbol, match), others
    )
    assert tags["serious"] is serious
    assert news.rule_tags(title)["serious"]  # serious by the words alone


def test_pages_that_are_not_news_and_other_languages():
    for title in [
        "Royal Enfield Bullet 350 price in Indore - December 2026 on road price of Bullet",
        "Second Hand 2026 Maruti Suzuki Baleno for sale at Rs. 5,99,000 in Delhi.",
        "NALCO Recruitment 2026: 51 Executive Posts, Apply From Dec 30",
        "Azad Engineering Trading Window to Close From January 1, 2027",
        "Federal Bank Allots 34,896 Equity Shares under ESOP Schemes",
        "Video | IIFL Finance's Nirmal Jain On Blackstone Partnership, Gold Loans And Show Cause",
        "Cupid shares crash 20% on F&O debut | Video",
        "Royal Enfield Bullet 350 Price in Jajpur Road",
        "Hero MotoCorp Xtreme 125R Colours (2026) - Colours & Images",
        "Ather Rizta Left Side View Image (2026)",
        "Royal Enfield Flying Flea C6: Hits and Misses #shorts #shortvideo",
        "#BankOfIndia#Sbi life insurance#CyberSecurity #CyberIncident",
        "Maruti Fronx Variants Explained: Prices, Features And The One You Should Buy",
        "Maruti Fronx Mileage Explained: Petrol, CNG Or Turbo, Which One Saves You More?",
        "Upcoming Maruti Fronx Facelift: Latest Spy Shots Reveal Key Design Details",
        "Maruti Samurai (YMC) 7-Seat Electric Car: Fresh Renders Out",
        "Royal Enfield Himalayan 450 Ownership Review After 1 Lakh Km: Owner Reveals What Failed",
        "SBI PO 2026 final results out; 1,501 candidates provisionally selected",
        "SBI PO 2026 Final Results Out: Download Selected Candidates List at sbi.bank.in",
        "Maruti Fronx Facelift Spotted Again",
        "2027 Maruti Suzuki Fronx Facelift CNG Spied - Top 5 Expected Changes",
        "New Royal Enfield Roadster Spotted Testing In India",
        "Honda Alpha vs Maruti e Vitara: All Specifications Compared",
        "Maruti Brezza vs Kia Syros turbo-petrol MT: Real-world mileage compared",
        "ITAT Chennai Allows Section 80P Deduction: Canara Bank Employees Co-operative Society",
        "Bajaj Finserv Large Cap Fund - Regular Plan - Growth",
        "Groww Large Cap Fund - Regular Plan - IDCW Payout",
        "Bank Holiday Today: Are SBI, HDFC Bank, ICICI Bank, and Other Banks Open On December 31",
        "Are SBI, HDFC and ICICI banks open or closed today on New Year's Eve, 31 December?",
        "Gold rate today Tanishq vs Malabar vs Kalyan Jewellers December 29, Tuesday",
        "Gold, silver prices today, 28 Dec, Monday: how much 22k gold costs at Kalyan Jewellers",
    ]:
        assert news.NOT_NEWS.search(title), title
    assert not news.NOT_NEWS.search("Titan shares rise as gold prices today hit a record high")
    assert not news.NOT_NEWS.search("Bajaj Finserv's fund arm files for two new schemes")
    assert not news.NOT_NEWS.search(
        "Maruti Victoris vs Grand Vitara: Did Arena's wider reach drive sales?"
    )
    assert not news.NOT_NEWS.search("Tata Motors share price in focus after JLR sales")
    assert not news.NOT_NEWS.search("Vedanta share price in red as metal stocks slide")
    assert not news.NOT_NEWS.search("Maruti raises car prices in India from January")
    assert not news.NOT_NEWS.search("Videocon Industries shares crash 20%")
    assert not news.english("Cupid Share Price: F&O में एंट्री के दिन ही 26% टूटा मल्टीबैगर शेयर")
    assert news.english("Cupid shares crash 26% on F&O debut; ₹21,689 crore m-cap wiped out")
    assert news.NOT_NEWS.search("SBI PO Final Result 2026 Out; 1,501 Candidates Selected")
    assert news.NOT_NEWS.search("BHEL Exam Date 2026 Out (Tentative) for 415 ET & ST Posts")
    assert news.NOT_NEWS.search("Coal India MT merit list 2026 released")
    assert news.NOT_NEWS.search("Ronald Paul King Obituary (2026) - Benton, ME")
    assert not news.NOT_NEWS.search("SBI Q3 results: net profit rises 20% to Rs 21,000 crore")
    assert news.skip_site("newsbreak.com") and news.skip_site("transfermarkt.com")
    assert news.skip_site("facebook.com") and news.skip_site("instagram.com")
    assert news.skip_site("unian.ua") and news.skip_site("monitor.co.ug")
    assert news.skip_site("cartrade.com") and news.skip_site("envantermedya.com")
    assert news.skip_site("cardekho.com")
    # a page's address or tag in place of a headline
    assert news.address("stock of the day buy dr reddys futures nomura 1730 dec 28")
    assert news.address("airtel-wifi-calling-indoor-drops")
    assert news.address("Maruti+suzuki+four+million+units+production")
    assert not news.address("Tata-Steel")
    assert not news.address("Cupid shares crash 20% on F&O debut")
    assert not news.address("₹ 1,000")
    assert not news.NOT_NEWS.search("Maruti Suzuki sales rise 12% in December on SUV demand")
    # the skipped sites' pages shared through a site that hides them (a link posted on X)
    for title in [
        "Suzlon Share (SUZLON): ₹24.70 of Debt in 2020, 19 Paise Now - FourWeekMBA",
        "Best Dubs of 2026 [Poppy Playtime, Indigo Park Comic Dub Compilation] - YouTube",
        "Electric Indigo Workshop (@WorkshopIndigo) on X",
        "Nithin Kamath (@Nithin0dha) / X",
        "What do you all think of Cupid after the fall? : r/IndianStreetBets",
        "Adrian Perera joins Union Bank Board | Daily FT - newspaper",  # Sri Lanka's
    ]:
        assert news.SKIPPED_PAGE.search(title), title
    for title in [
        "Avenue Supermarts Ltd opens 3 new stores at Madurai, Gadag and Udaipur | EquityBulls",
        "ICICI Bank, Zoho report cybersecurity incidents amid security concerns – Salar News",
        "Airtel gets Gurleen Pannu and Prajakta Koli to showcase YouTube Premium partnership",
        "Delhi HC Orders LinkedIn to Remove Posts Accusing Vodafone Idea of Corruption",
        "With 62%, SMBC to take Yes Bank reins | Financial Express Mumbai - newspaper",
    ]:
        assert not news.SKIPPED_PAGE.search(title), title
    m = news.Matcher({"SUZLON": "Suzlon Energy Ltd.", "DMART": "Avenue Supermarts Ltd."})
    shared = {"site": "t.co", "published": "2026-12-31T10:00:00Z"}
    title = "Suzlon Share (SUZLON): ₹24.70 of Debt in 2020, 19 Paise Now - FourWeekMBA"
    assert not news.kept({**shared, "title": title}, "SUZLON", m)
    title = "Avenue Supermarts Ltd opens 3 new stores at Madurai, Gadag and Udaipur | EquityBulls"
    assert news.kept({**shared, "title": title}, "DMART", m)
    # a forum's news stays, its members' own posts do not
    assert news.forum_post("Life with my Maruti XL6 MT: Road trip with parents", "team-bhp.com")
    assert news.forum_post("After 17 years, I bid goodbye to my Maruti Alto", "team-bhp.com")
    assert news.forum_post(
        "Royal Enfield Himalayan 440 vs 450: What's your choice?", "team-bhp.com"
    )
    assert not news.forum_post("Tata Motors PV sales cross 7 lakh units", "team-bhp.com")
    assert not news.forum_post("My biggest regret: Infosys founder", "livemint.com")


def test_quote_pages_are_not_news():
    assert news.QUOTE_PAGE.search("Cupid Share Price")
    assert news.QUOTE_PAGE.search("Cupid Ltd Share Price Today, Stock Price, Live NSE News")
    assert news.QUOTE_PAGE.search("HDFC Bank Share Price Live Updates: closes at 1,700")
    assert not news.QUOTE_PAGE.search("Cupid share price falls 20% after F&O debut")
    assert news.QUOTE_PAGE.search("DLF (NSEI:DLF) Stock Forecast & Analyst Predictions")
    # pages of figures written by machine
    for page in (
        "SYRMA SGS TECHNOLOGY LTD (SYRMA-BL.NS) Seasonal returns chart",
        "MAHINDRA & MAHINDRA LTD (M&M6.BO) Insider Ownership & Holdings - Yahoo Finance",
        "SBI Dom Gov 3-7 T (SBIGT3.SW) Forum & Discussion - Yahoo Finance",
        "Wipro Ltd Historical Data",
        "Bosch Ltd. Advanced Charts | 500530",
        "CUMMINS INDIA FUTURES Chart & Price — NSE:CUMMINSINDH2027",
        "Divi's Laboratories Limited Market Cap – NSE:DIVISLAB",
        "TMPV FUTURES (Mar 2027) Trade Ideas — NSE:TMPVH2027",
        "Apar Industries Trader Analysis | StockIQ",
        "Adani Power Stock Heatmap: Monthly & Yearly Returns",
        "Titan Company Share Price Today (NSE: TITAN): P/E & Financials",
        "SBI MSCI INDIA ETF Share Price Today NSE/BSE Charts",
        "FSN E-Commerce Ventures Stock: Price Action, Debt and Cash Readings",
        "Coforge Stock Analysis: Market Value, Balance Sheet and Liquidity",
        "Polycab India Ltd (POLYCAB) Financials: Income Statement, Balance Sheet and Cash Flow",
        "Sun Pharma news",
        "TD Power Systems Ltd. PCR Today - Live TD Power Systems Ltd. Put Call Ratio",
        "Technical Analysis of Groww Nifty PSU Bank ETF Exchange Traded Fund Units",
        "IDFC First Bank Dividend: Check Dividend History, Record, Ex-Dividend Date",
        "Life Insurance Corporation of India Capital Structure: Equity, Debt, and Shareholding",
        "Suzlon Energy Share Price Target 2027",
        "Larsen & Toubro Ltd (LTO.HA) income statement",
        "GROWW Options Chain — NSE:GROWW",
        "Infosys Limited (INFY) Options Chain - Yahoo Finance",
        "ICICI Bank Q3 26/27 Earnings Date and Estimates",
        "Read all Latest Updates on and about DMart Ready App Shopping",
        "Paras Defence and Space Technologies: Company Profile",
        "Vedanta Limited Stocks",
    ):
        assert news.QUOTE_PAGE.search(page), page
    assert not news.QUOTE_PAGE.search("Cupid shares: Multibagger stock hits 20% lower circuit")
    assert not news.QUOTE_PAGE.search("Cupid jumps on news of an export order")


def test_parse_deals_and_the_fo_list():
    deals = news.parse_deals(BULK, "bulk")
    assert deals[0] == {
        "date": "2026-12-30",
        "kind": "bulk",
        "symbol": "CUPID",
        "client": "SOME FUND LTD",
        "side": "sell",
        "shares": 500000,
        "price": 292.05,
        "value": 146025000.0,
    }
    assert news.parse_deals(BLOCK, "block")[0]["symbol"] == "DIVISLAB"
    assert news.parse_fo(FO) == {"NIFTY", "CUPID", "DIVISLAB"}
    with pytest.raises(ValueError):
        news.parse_deals(b"a,b\n1,2\n", "bulk")


def test_window_runs_from_a_day_before_the_last_run():
    now = datetime(2027, 1, 4, 14, 0, tzinfo=timezone.utc)  # a Monday
    assert news.window({}, now, None) == 7  # the first run looks back a week
    assert news.window({"run_at": "2027-01-01T14:00:00Z"}, now, None) == 5
    assert news.window({"run_at": "2027-01-04T13:00:00Z"}, now, None) == 2
    assert news.window({"run_at": "2026-12-01T13:00:00Z"}, now, None) == 7
    assert news.window({}, now, 3) == 3


def _item(key, title, at, serious=False, direction="bad", event="other"):
    return {"id": key, "t": title, "src": "Mint", "url": f"https://x/{key}", "at": at,
            "ev": event, "dir": direction, "serious": serious, "by": "rules"}  # fmt: skip


def test_the_reports_of_one_story_are_grouped():
    own = news.own_words(["Dixon Technologies", "Dixon Tech"], "DIXON")
    items = [
        _item("a", "Dixon Technologies shares fall 5% after firm terminates agreement with HKC",
              "2026-12-29T04:00:00Z", event="deal"),
        _item("b", "Dixon Tech shares crash 14% after JV termination with China's HKC",
              "2026-12-29T09:00:00Z", serious=True, event="price"),
        _item("c", "Dixon Technologies shares hit 10% lower circuit after HKC JV termination",
              "2026-12-30T05:00:00Z", serious=True, event="deal"),
        _item("d", "Dixon Technologies wins Rs 500 crore order from Motorola",
              "2026-12-30T06:00:00Z", direction="good", event="order"),
        _item("e", "Dixon Tech: HKC JV termination weighs again", "2027-01-03T06:00:00Z"),
    ]  # fmt: skip
    groups = news.stories(items[::-1], own)
    assert [[x["id"] for x in g] for g in groups] == [["a", "b", "c"], ["d"], ["e"]]
    # every later report of a move the story told of joins it, whatever its words
    late = _item("f", "Why did this midcap lose so much today?", "2026-12-29T12:00:00Z",
                 serious=True, event="price")  # fmt: skip
    assert [len(g) for g in news.stories(items + [late], own)] == [4, 1, 1]
    story = news.story_entry(groups[0], new={"b", "c"})
    assert story["id"] == "b" and story["n"] == 3 and story["last"] == "2026-12-30T05:00:00Z"
    assert (story["serious"], story["dir"], story["ev"], story["fresh"]) == (
        True,
        "bad",
        "deal",
        True,
    )
    # its serious news went out the day before: not again
    assert news.story_entry(groups[0], new={"c"})["fresh"] is False
    order = news.story_entry(groups[1], new=set())
    assert (order["n"], order["dir"], order["serious"], order["fresh"]) == (
        1,
        "good",
        False,
        False,
    )


def test_a_story_shows_the_headline_that_tells_it_best():
    own = news.own_words(["IndiGo", "InterGlobe Aviation"], "INDIGO")
    items = [
        _item("a", "IndiGo Adds Daily Pune–Bhubaneswar Flights", "2026-12-29T07:53:00Z"),
        _item("b", "IndiGo Adds Daily Flights to Udaipur from Noida and Navi Mumbai",
              "2026-12-29T08:23:00Z"),
        _item("c", "IndiGo to start international flights from Navi Mumbai Airport on February 15",
              "2026-12-29T13:56:00Z"),
        _item("d", "IndiGo to begin international flights at Navi Mumbai airport on February 15",
              "2026-12-29T14:53:00Z"),
        _item("e", "IndiGo to start overseas flights from Navi Mumbai from February 15",
              "2026-12-29T15:27:00Z"),
    ]  # fmt: skip
    groups = news.stories(items, own)
    assert [[x["id"] for x in g] for g in groups] == [["a", "b", "c", "d", "e"]]
    story = news.story_entry(groups[0])
    assert (story["id"], story["n"], story["last"]) == ("c", 5, "2026-12-29T15:27:00Z")
    # a story of one or two shows its first
    assert news.story_entry(groups[0][:2])["id"] == "a"


def test_the_week_counts_stories_and_shows_each_once():
    rows = [
        {"symbol": "DIXON", "id": k, "title": t, "source": "Mint", "link": "https://x/" + k,
         "published": at, "first_seen": at, "event": "price", "direction": "bad",
         "serious": "1" if serious else "0", "about": "1", "tagger": "rules"}
        for k, t, at, serious in [
            ("a", "Dixon Tech shares crash 14% after JV termination with HKC", "2026-12-29T09:00:00Z", True),
            ("b", "Dixon Technologies shares hit lower circuit after HKC JV termination", "2026-12-29T10:00:00Z", True),
            ("c", "Dixon Technologies shares slip 2% as market falls", "2026-12-30T10:00:00Z", False),
        ]
    ]  # fmt: skip
    week = news.build_latest(rows, [], {"DIXON": "Dixon Technologies (India) Ltd."}, {},
                             datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc), new={"b"})  # fmt: skip
    dixon = week["stocks"]["DIXON"]
    assert dixon["count"] == 3 and dixon["stories"] == 2
    assert dixon["counts"] == {"good": 0, "bad": 2, "serious": 1}
    assert [(x["id"], x["n"], x["fresh"]) for x in dixon["items"]] == [
        ("c", 1, False),
        ("a", 2, False),
    ]


def test_a_follow_up_of_serious_news_is_shown_but_not_sent_again():
    rows = [
        {"symbol": "DRREDDY", "id": k, "title": t, "source": "Mint", "link": "https://x/" + k,
         "published": at, "first_seen": at, "event": ev, "direction": "bad", "serious": "1",
         "about": "1", "tagger": "rules"}
        for k, t, at, ev in [
            ("a", "Dr Reddy's CEO Erez Israeli resigns", "2026-12-24T16:00:00Z", "management"),
            ("b", "Dr Reddy's chief executive quits; Nomura sees 30% upside",
             "2026-12-28T05:00:00Z", "rating"),
            ("c", "Dr Reddy's shares crash 12% on USFDA warning letter",
             "2026-12-29T05:00:00Z", "regulator"),
            ("d", "Dr Reddy's shares hit lower circuit again", "2026-12-30T05:00:00Z", "price"),
        ]
    ]  # fmt: skip
    names = {"DRREDDY": "Dr. Reddy's Laboratories Ltd."}
    then = datetime(2026, 12, 24, 18, 0, tzinfo=timezone.utc)
    first = news.build_latest(rows[:1], [], names, {}, then, new={"a"})
    assert first["stocks"]["DRREDDY"]["items"][0]["fresh"]
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    week = news.build_latest(rows, [], names, {}, now, new={"b", "c", "d"})
    items = {x["id"]: x for x in week["stocks"]["DRREDDY"]["items"]}
    assert set(items) == {"a", "b", "c", "d"}
    # the CEO's exit told again: a follow-up; a new kind of news and a new fall go out
    assert {k: (x["fresh"], x.get("follow_up", False)) for k, x in items.items()} == {
        "a": (False, False),
        "b": (False, True),
        "c": (True, False),
        "d": (True, False),
    }


def test_old_serious_news_seen_for_the_first_time_is_shown_but_not_sent():
    rows = [
        {"symbol": "CUPID", "id": k, "title": t, "source": "Mint", "link": "https://x/" + k,
         "published": at, "first_seen": "2026-12-31T13:45:00Z", "event": "price",
         "direction": "bad", "serious": "1", "about": "1", "tagger": "rules"}
        for k, t, at in [
            ("old", "Cupid shares hit 20% lower circuit after weak Q3", "2026-12-26T06:00:00Z"),
            ("new", "Cupid promoter's pledged shares invoked by lender", "2026-12-30T06:00:00Z"),
        ]
    ]  # fmt: skip
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    week = news.build_latest(rows, [], {"CUPID": "Cupid Ltd."}, {}, now, new={"old", "new"})
    items = {x["id"]: x for x in week["stocks"]["CUPID"]["items"]}
    assert items["old"]["serious"] and not items["old"]["fresh"]  # five days old: not news now
    assert items["new"]["fresh"] and week["stocks"]["CUPID"]["counts"]["serious"] == 2


def _week_entry(keys, **extra):
    items = [{"id": k, "t": k, "serious": k.endswith("bad"), "n": 1} for k in keys]
    return {"items": items, "deals": [{"date": "2026-12-30"}], "count": len(items),
            "stories": len(items), "roundups": 0, "counts": {}, **extra}  # fmt: skip


def test_the_short_week_keeps_holdings_and_serious_news(tmp_path):
    week = {
        "run_at": "2026-12-31T13:45:00Z",
        "week_from": "2026-12-24",
        "stocks": {
            "HELD": _week_entry(["h0", "h1", "h2", "h3", "h4", "h-bad"], held_by=["ml"]),
            "OTHER": _week_entry(["o1", "o-bad", "o2"]),
        },
    }
    news.write_week(tmp_path, week)
    short = json.loads((tmp_path / "latest.json").read_text())["stocks"]
    assert [x["id"] for x in short["HELD"]["items"]] == ["h0", "h1", "h2", "h-bad"]
    assert [x["id"] for x in short["OTHER"]["items"]] == ["o-bad"] and short["OTHER"]["deals"] == 1
    page = json.loads((tmp_path / "stocks" / "OTHER.json").read_text())
    assert len(page["items"]) == 3 and page["deals"] == [{"date": "2026-12-30"}]


def _sources(feeds, nse_files):
    """Stand-ins for Google (by the stock's first term) and NSE (by file)."""
    calls = []

    def google(url):
        calls.append(url)
        for term, body in feeds.items():
            if term.replace(" ", "+").replace("&", "%26") in url:
                return body
        return _feed([])

    def nse(url):
        return nse_files.get(url.rsplit("/", 1)[-1])

    return google, nse, calls


def test_collect_writes_the_week_and_never_repeats_a_headline(tmp_path):
    wide = _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    feeds = {
        "Cupid+Ltd": _feed(
            [
                ("Cupid Ltd Drops 37.83% Over Two Sessions After F&O Debut", "Mint",
                 "livemint.com", "Thu, 31 Dec 2026 06:01:15 GMT"),
                ("Cupid Ltd climbs Wednesday, outperforms competitors", "MarketWatch",
                 "marketwatch.com", "Wed, 30 Dec 2026 11:00:00 GMT"),
                ("Cupid Ltd Share Price: F&O में एंट्री के दिन ही 26% टूटा मल्टीबैगर शेयर", "Asianet",
                 "asianetnews.com", "Wed, 30 Dec 2026 12:00:00 GMT"),
                ("Cupid Share Price", "Upstox", "upstox.com", "Wed, 30 Dec 2026 16:09:48 GMT"),
                ("Valentine's Day gifts: cupid's arrows", "Blog", "blog.example",
                 "Wed, 30 Dec 2026 10:00:00 GMT"),
                ("Stocks to watch: Cupid Ltd, Trent, L&T", "ET", "economictimes.com",
                 "Thu, 31 Dec 2026 02:00:00 GMT"),
            ]
        ),
        "Larsen": _feed(
            [("L&T bags a mega order from NHAI", "BS", "business-standard.com",
              "Wed, 30 Dec 2026 09:00:00 GMT")]
        ),
    }  # fmt: skip
    google, nse, calls = _sources(
        feeds, {"bulk.csv": BULK, "block.csv": BLOCK, "fo_mktlots.csv": FO}
    )
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)

    # holdings are searched first, then the rest
    assert "Cupid" in calls[0] and "Larsen" in calls[1]
    assert latest["searched_days"] == 7 and latest["run_at"] == "2026-12-31T13:45:00Z"
    cupid = latest["stocks"]["CUPID"]
    assert [it["t"] for it in cupid["items"]] == [
        "Cupid Ltd Drops 37.83% Over Two Sessions After F&O Debut"
    ]
    assert cupid["items"][0]["serious"] and cupid["counts"] == {
        "good": 0,
        "bad": 1,
        "serious": 1,
    }
    assert cupid["roundups"] == 1 and cupid["held_by"] == ["momentum", "ml"]
    assert cupid["deals"][0]["client"] == "SOME FUND LTD" and cupid["fo"] is True
    assert latest["stocks"]["LT"]["items"][0]["ev"] == "order"
    assert latest["stocks"]["TRENT"]["count"] == 0 and latest["stocks"]["TRENT"]["fo"] is False
    assert latest["stocks"]["DIVISLAB"]["deals"][0]["kind"] == "block"
    assert len(latest["new"]) == 3  # the Cupid headline, its roundup and the L&T order
    assert latest["sources"]["bulk"] == "ok" and latest["tagger"] == "rules"
    # the file every page loads is short: counts for all, stories only for holdings and serious news
    on_disk = json.loads((wide / "news" / "latest.json").read_text())
    assert on_disk["stocks"]["CUPID"]["items"][0]["id"] == cupid["items"][0]["id"]
    assert on_disk["stocks"]["CUPID"]["deals"] == 1 and on_disk["stocks"]["LT"]["count"] == 1
    assert on_disk["run_at"] == "2026-12-31T13:45:00Z" and on_disk["added"] == 3
    page = json.loads((wide / "news" / "stocks" / "LT.json").read_text())
    assert page["symbol"] == "LT" and page["items"][0]["ev"] == "order"
    assert page["items"][0]["n"] == 1 and page["run_at"] == "2026-12-31T13:45:00Z"
    assert (
        json.loads((wide / "news" / "stocks" / "CUPID.json").read_text())["deals"][0]["side"]
        == "sell"
    )
    (wide / "news" / "stocks" / "GONE.json").write_text("{}")  # a stock no longer shown
    with open(wide / "news" / "archive" / "2026-12.csv", newline="") as f:
        archive = list(csv.DictReader(f))
    assert len(archive) == 3 and {r["first_seen"] for r in archive} == {"2026-12-31T13:45:00Z"}

    # the next day: the same headlines are not new, a stock that joins F&O is
    fo2 = FO + b"TRENT LIMITED                       ,TRENT     ,100        ,100\n"
    google, nse, _ = _sources(feeds, {"bulk.csv": BULK, "block.csv": BLOCK, "fo_mktlots.csv": fo2})
    later = now + timedelta(days=1)
    latest = news.collect(tmp_path, now=later, google=google, nse=nse, use_claude=False)
    assert latest["searched_days"] == 3
    assert len(latest["new"]) == 1
    trent = latest["stocks"]["TRENT"]
    assert trent["items"][0]["ev"] == "fo" and trent["fo_since"] == "2027-01-01"
    assert len(latest["stocks"]["CUPID"]["deals"]) == 1  # the same deal is kept once
    with open(wide / "news" / "archive" / "2027-01.csv", newline="") as f:
        assert [r["symbol"] for r in csv.DictReader(f)] == ["TRENT"]
    assert not (wide / "news" / "stocks" / "GONE.json").exists()
    with open(wide / "news" / "archive" / "2026-12.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 3  # never rewritten

    # a week on, the old headlines are out of latest.json but still in the archive
    latest = news.collect(tmp_path, now=now + timedelta(days=9), google=lambda u: _feed([]),
                          nse=lambda u: None, use_claude=False)  # fmt: skip
    assert latest["stocks"]["CUPID"]["count"] == 0 and latest["new"] == []
    assert latest["sources"]["bulk"] == "failed" and latest["sources"]["fo"] == "failed"
    assert latest["stocks"]["TRENT"]["fo"] is True  # the F&O list is kept when NSE fails


def test_collect_gives_the_cars_company_the_headlines_that_call_it_tata_motors(tmp_path):
    wide = _wide(tmp_path)
    _write(wide / "ranking.csv", [{"symbol": "TMCV"}, {"symbol": "TMPV"}], ["symbol"])
    _write(wide / "stocks" / "names.csv", [
        {"symbol": "TMCV", "name": "Tata Motors Ltd."},
        {"symbol": "TMPV", "name": "Tata Motors Passenger Vehicles Ltd."},
    ], ["symbol", "name"])  # fmt: skip
    sales = ("Tata Motors PV annual sales cross 7 lakh units for the first time", "Mint",
             "livemint.com", "Thu, 31 Dec 2026 08:00:00 GMT")  # fmt: skip
    feeds = {
        "TMCV": _feed([
            ("Tata Motors to launch 1st 3-row Safari EV in 2027", "ET", "economictimes.com",
             "Wed, 30 Dec 2026 09:00:00 GMT"),
            ("Tata Motors, Suryoday SFB sign commercial vehicle finance MoU", "BS",
             "business-standard.com", "Wed, 30 Dec 2026 10:00:00 GMT"),
            sales,
        ]),
        "TMPV": _feed([sales]),
    }  # fmt: skip
    google, nse, _ = _sources(feeds, {})
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
    items = {s: sorted(it["t"] for it in latest["stocks"][s]["items"]) for s in ("TMCV", "TMPV")}
    assert items == {
        "TMCV": ["Tata Motors, Suryoday SFB sign commercial vehicle finance MoU"],
        "TMPV": ["Tata Motors PV annual sales cross 7 lakh units for the first time",
                 "Tata Motors to launch 1st 3-row Safari EV in 2027"],
    }  # fmt: skip
    assert len(latest["new"]) == 3  # the sales headline once, though both searches found it


def test_collect_stops_on_time_and_reports_what_failed(tmp_path):
    _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    latest = news.collect(
        tmp_path, now=now, google=lambda u: None, nse=lambda u: None, use_claude=False
    )
    g = latest["sources"]["google_news"]
    assert g["searched"] == 0 and sorted(g["failed"]) == [
        "CUPID",
        "DIVISLAB",
        "LT",
        "TRENT",
    ]
    latest = news.collect(tmp_path, now=now, google=lambda u: _feed([]), nse=lambda u: None,
                          use_claude=False, max_minutes=1e-9)  # fmt: skip
    assert latest["sources"]["google_news"]["not_reached"]


def _stocks(wide, n):
    symbols = [f"STOCK{i}" for i in range(n)]
    _write(wide / "ranking.csv", [{"symbol": s} for s in symbols], ["symbol"])
    named = [{"symbol": s, "name": f"Stock {s[-1]} Ltd."} for s in symbols]
    _write(wide / "stocks" / "names.csv", named, ["symbol", "name"])
    return symbols


def test_collect_stops_asking_google_once_it_stops_answering(tmp_path):
    wide = tmp_path / "wide"
    symbols = _stocks(wide, 9)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    asked = []
    answers = iter([_feed([])] + [None] * 20)  # one answer, then none
    latest = news.collect(tmp_path, now=now, google=lambda u: asked.append(u) or next(answers),
                          nse=lambda u: None, use_claude=False)  # fmt: skip
    g = latest["sources"]["google_news"]
    # five without an answer, a wait, one more without: stop
    assert len(asked) == 2 + news.GIVE_UP and g["stopped"] and g["paused"] == 1
    assert g["searched"] == 1 and g["failed"] == symbols[1:7] and g["not_reached"] == symbols[7:]
    assert g["behind"] == dict.fromkeys(symbols[1:])  # never searched before
    assert news.problems(latest)[:2] == [
        "Google News did not answer for 6 stocks: " + ", ".join(symbols[1:7]),
        "Google News stopped answering before 2 stocks; the next run searches them, and those "
        "it did not answer for, back to their last search",
    ]
    assert "NSE's announcement files could not be read" in news.problems(latest)
    assert news.status(latest) == 0  # one search answered: the step did its work
    latest = news.collect(tmp_path, now=now, google=lambda u: None, nse=lambda u: None,
                          use_claude=False)  # fmt: skip
    assert news.status(latest) == 1  # nothing answered at all
    google, nse, _ = _sources({}, {"PR301226.zip": _pr_zip(AN_LINES)})
    latest = news.collect(tmp_path, now=now, google=lambda u: None, nse=nse, use_claude=False)
    assert news.status(latest) == 0  # Google down, NSE's files read
    assert not list((wide / "news").rglob("*.tmp"))  # every file written whole


def test_google_answering_every_search_with_nothing_is_no_answer(tmp_path):
    wide = tmp_path / "wide"
    symbols = _stocks(wide, news.EMPTY_RUN + 5)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    latest = news.collect(tmp_path, now=now, google=lambda u: _feed([]), nse=lambda u: None,
                          use_claude=False)  # fmt: skip
    g = latest["sources"]["google_news"]
    assert g["empty"] and g["searched"] == 0 and g["failed"] == symbols
    assert news.problems(latest)[0].startswith("Google News answered every search without")
    assert news.status(latest) == 1
    # one headline anywhere is a real answer
    one = _feed([("Stock 0 Ltd. wins an order", "BS", "business-standard.com",
                  "Wed, 30 Dec 2026 09:00:00 GMT")])  # fmt: skip

    def google(url):
        return one if "Stock+0" in url else _feed([])

    latest = news.collect(tmp_path, now=now, google=google, nse=lambda u: None, use_claude=False)
    g = latest["sources"]["google_news"]
    assert not g["empty"] and g["searched"] == len(symbols) and not g["failed"]


def test_collect_asks_google_again_after_a_wait(tmp_path):
    wide = tmp_path / "wide"
    _stocks(wide, 7)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    asked = []
    answers = iter([None] * news.GIVE_UP + [_feed([])] * 20)  # none, then answers again
    latest = news.collect(tmp_path, now=now, google=lambda u: asked.append(u) or next(answers),
                          nse=lambda u: None, use_claude=False)  # fmt: skip
    g = latest["sources"]["google_news"]
    # the five it did not answer are asked again at the end
    assert len(asked) == 7 + news.GIVE_UP and g["searched"] == 7 and not g["stopped"]
    assert g["failed"] == [] and g["not_reached"] == [] and g["behind"] == {}
    assert news.problems(latest)[0] == (
        "Google News stopped answering for a while, and answered again after a wait"
    )


def test_the_stocks_a_short_run_left_out_go_first_after_the_holdings_and_books(tmp_path):
    wide = tmp_path / "wide"
    symbols = _stocks(wide, 6)  # ranked STOCK0 to STOCK5
    _write(wide / "paper" / "holdings.csv", [{"symbol": "STOCK4"}], ["symbol"])
    _write(wide / "book.csv", [{"symbol": "STOCK5"}], ["symbol"])
    assert news.in_order(wide, symbols) == ["STOCK4", "STOCK5", "STOCK0", "STOCK1", "STOCK2",
                                            "STOCK3"]  # fmt: skip
    # the last run reached STOCK0 and STOCK1 (and the holding and the book) only
    since = {"STOCK0": "2026-12-31T00:00:00Z", "STOCK1": "2026-12-31T00:00:00Z",
             "STOCK2": "2026-12-30T00:00:00Z", "STOCK3": None,
             "STOCK4": "2026-12-31T00:00:00Z", "STOCK5": "2026-12-31T00:00:00Z"}  # fmt: skip
    assert news.in_order(wide, symbols, since) == ["STOCK4", "STOCK5", "STOCK3", "STOCK2",
                                                   "STOCK0", "STOCK1"]  # fmt: skip


def test_google_s_requests_to_slow_down_are_counted_and_reported(monkeypatch):
    g = news.Google(gap=1)
    answers = iter([SimpleNamespace(status_code=429, headers={"Retry-After": "1"}, content=b"")] * 2
                   + [SimpleNamespace(status_code=200, headers={}, content=b"<rss/>")])  # fmt: skip
    g.session = SimpleNamespace(get=lambda url, timeout: next(answers))
    monkeypatch.setattr(news.time, "sleep", lambda seconds: None)
    assert g.get("u") == b"<rss/>" and g.slowed == 2 and g.gap == 4
    latest = {"sources": {"google_news": {"not_reached": ["A", "B"], "slowed": 12}}}
    assert news.problems(latest) == [
        "Out of time before 2 stocks, Google News having asked 12 times to slow down; the next "
        "run searches them first, back to their last search"
    ]


def test_each_stock_is_searched_back_to_its_last_answered_search(tmp_path):
    import re
    from urllib.parse import parse_qs, urlparse

    wide = tmp_path / "wide"
    symbols = _stocks(wide, 3)
    reach = {}

    def google(url, missing=()):
        q = parse_qs(urlparse(url).query)["q"][0]
        symbol = next(s for s in symbols if f"Stock {s[-1]}" in q)
        reach[symbol] = int(re.search(r"when:(\d+)d", q)[1])
        return None if symbol in missing else _feed([])

    def run(day, missing=()):
        reach.clear()
        now = datetime(2026, 12, day, 13, 45, tzinfo=timezone.utc)
        return news.collect(tmp_path, now=now, google=lambda u: google(u, missing),
                            nse=lambda u: None, use_claude=False)  # fmt: skip

    latest = run(21, missing={"STOCK1"})  # a first run: a week back
    assert reach == dict.fromkeys(symbols, 7) and latest["sources"]["google_news"]["failed"] == [
        "STOCK1"
    ]
    run(23, missing={"STOCK1"})  # two days on: four days back, but STOCK1 a week
    assert reach == {"STOCK0": 4, "STOCK1": 7, "STOCK2": 4}
    run(24)
    assert reach == {"STOCK0": 3, "STOCK1": 7, "STOCK2": 3}
    run(25)
    assert reach == dict.fromkeys(symbols, 3)
    # a run written before "behind": the stocks it missed count as never searched
    run(28, missing={"STOCK2"})
    path = wide / "news" / "latest.json"
    latest = json.loads(path.read_text())
    assert latest["sources"]["google_news"]["behind"] == {"STOCK2": "2026-12-25T13:45:00Z"}
    del latest["sources"]["google_news"]["behind"]
    path.write_text(json.dumps(latest))
    run(29)
    assert reach == {"STOCK0": 3, "STOCK1": 3, "STOCK2": 7}


def test_a_full_search_is_read_again_a_day_at_a_time(tmp_path, monkeypatch):
    _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    when = "Wed, 30 Dec 2026 09:00:00 GMT"
    full = {
        "Larsen": _feed([(f"L&T wins order {i}", "BS", "business-standard.com", when)
                         for i in range(news.FULL)]),
        "Trent": _feed([(f"Trent Ltd opens store {i}", "BS", "business-standard.com", when)
                        for i in range(news.FULL)]),
    }  # fmt: skip

    def sources(answer_by_day=True):
        asked = []

        def google(url):
            q = parse_qs(urlparse(url).query)["q"][0]
            asked.append(q)
            term = next((t for t in full if t in q), None)
            if term is None:
                return _feed([])
            if "after:" not in q:
                return full[term]
            if not answer_by_day:
                return None
            day = q.split("after:")[1][:10]
            name = {"Larsen": "L&T", "Trent": "Trent Ltd"}[term]
            return _feed([(f"{name} news of the day {day[-2:]}", "Mint", "livemint.com", when)])

        return google, asked

    google, asked = sources()
    latest = news.collect(tmp_path, now=now, days=2, google=google, nse=lambda u: None,
                          use_claude=False)  # fmt: skip
    g = latest["sources"]["google_news"]
    assert g["full"] == ["LT", "TRENT"] and g["by_day"] == ["LT", "TRENT"]
    by_day = ["after:" + q.split("after:")[1] for q in asked if "after:" in q and "Larsen" in q]
    assert by_day == [  # newest first; Google's days run from 8:00 UTC
        "after:2026-12-31 before:2027-01-01",
        "after:2026-12-30 before:2026-12-31",
        "after:2026-12-29 before:2026-12-30",
    ]
    assert latest["stocks"]["LT"]["count"] >= 1
    # California's summer day starts at 7:00 UTC
    summer = news.day_urls(["L&T"], 2, datetime(2027, 7, 1, 7, 30, tzinfo=timezone.utc))
    assert "after%3A2027-07-01" in summer[0] and "after%3A2027-06-28" in summer[-1]
    with open(tmp_path / "wide" / "news" / "archive" / "2026-12.csv", newline="") as f:
        titles = {r["title"] for r in csv.DictReader(f)}
    assert {"L&T news of the day 31", "L&T news of the day 29"} <= titles
    assert len(titles) == 2 * news.FULL + 6

    # once a search by day goes unanswered, no more of them
    other = tmp_path / "again"
    _wide(other)
    google, asked = sources(answer_by_day=False)
    latest = news.collect(other, now=now, days=2, google=google, nse=lambda u: None,
                          use_claude=False)  # fmt: skip
    assert latest["sources"]["google_news"]["by_day"] == []
    assert len([q for q in asked if "after:" in q]) == 1
    assert latest["sources"]["google_news"]["searched"] == 4  # the stocks' own searches stand

    # and a run spends at most BY_DAY_MAX searches on them
    monkeypatch.setattr(news, "BY_DAY_MAX", 4)
    other = tmp_path / "third"
    _wide(other)
    google, asked = sources()
    latest = news.collect(other, now=now, days=2, google=google, nse=lambda u: None,
                          use_claude=False)  # fmt: skip
    assert latest["sources"]["google_news"]["by_day"] == ["LT"]


def test_google_tries_less_once_a_search_went_unanswered(monkeypatch):
    g = news.Google(gap=0)
    calls = []
    answer = SimpleNamespace(status_code=503, headers={}, content=b"<rss/>")
    g.session = SimpleNamespace(get=lambda url, timeout: calls.append(url) or answer)
    monkeypatch.setattr(news.time, "sleep", lambda seconds: None)
    assert g.get("u1") is None and len(calls) == 5 and g.failing == 1
    assert g.get("u2") is None and len(calls) == 7 and g.failing == 2  # twice only
    answer.status_code = 200
    assert g.get("u3") == b"<rss/>" and g.failing == 0
    assert g.get("u4") == b"<rss/>" and len(calls) == 9


class _Stream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class _Claude:
    """Answers each request with tags made by ``answer(lines)``."""

    def __init__(self, answer, stop="end_turn"):
        self.answer, self.stop, self.requests = answer, stop, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream))

    def stream(self, **kw):
        self.requests.append(kw)
        lines = kw["messages"][0]["content"].split("\n")
        text = json.dumps({"tags": self.answer(lines)})
        block = SimpleNamespace(type="text", text=text)
        return _Stream(SimpleNamespace(stop_reason=self.stop, content=[block], model=kw["model"]))


def test_claude_tags_replace_the_rules_and_a_refusal_keeps_them(tmp_path):
    _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    feeds = {
        "Larsen": _feed(
            [("L&T shares slip 1% in a weak market", "BS", "business-standard.com",
              "Wed, 30 Dec 2026 09:00:00 GMT")]
        )
    }  # fmt: skip
    google, nse, _ = _sources(feeds, {})

    def answer(lines):
        return [
            {
                "id": i,
                "about": True,
                "event": "price",
                "direction": "neutral",
                "serious": False,
            }
            for i, _ in enumerate(lines)
        ]

    claude = _Claude(answer)
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=True,
                          claude_client=claude)  # fmt: skip
    req = claude.requests[0]
    assert req["model"] == news.CLAUDE_MODEL == "claude-opus-5-6"
    assert req["output_config"]["effort"] == "low"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert "L&T shares slip" in req["messages"][0]["content"]
    item = latest["stocks"]["LT"]["items"][0]
    assert (item["dir"], item["by"]) == ("neutral", "claude-opus-5-6")
    assert latest["tagger"] == "claude-opus-5-6" and latest["claude"]["tagged"] == 1

    # a refusal: the rules' tags stay and the problem is noted
    other = tmp_path / "again"
    _wide(other)
    claude = _Claude(answer, stop="refusal")
    latest = news.collect(other, now=now, google=google, nse=nse, use_claude=True,
                          claude_client=claude)  # fmt: skip
    item = latest["stocks"]["LT"]["items"][0]
    assert (item["dir"], item["by"]) == ("bad", "rules")
    assert latest["tagger"] == "rules" and "refusal" in latest["claude"]["problems"][0]

    # an answer no one foresaw stops only Claude's tags: the run goes on with the rules'
    other = tmp_path / "once more"
    _wide(other)
    claude = _Claude(lambda lines: ["not a tag"])
    latest = news.collect(other, now=now, google=google, nse=nse, use_claude=True,
                          claude_client=claude)  # fmt: skip
    assert latest["stocks"]["LT"]["items"][0]["by"] == "rules" and latest["tagger"] == "rules"
    assert latest["claude"]["problems"][0].startswith("Claude's tags stopped: AttributeError")


def _news_file(wide, run_at, serious=True, new=True, held=("momentum",), story=True):
    item = {
        "id": "abc123",
        "t": "Cupid shares hit 20% lower circuit",
        "src": "Mint",
        "url": "https://news.google.com/rss/articles/x",
        "at": "2026-12-31T06:00:00Z",
        "ev": "price",
        "dir": "bad",
        "serious": serious,
        "by": "rules",
    }
    if story:
        item.update({"n": 3, "last": "2026-12-31T09:00:00Z", "fresh": serious and new})
    entry = {"items": [item], "counts": {}, "roundups": 0, "deals": [], "count": 3}
    if held:
        entry["held_by"] = list(held)
    body = {
        "run_at": run_at,
        "new": ["abc123"] if new else [],
        "tagger": "rules",
        "stocks": {"CUPID": entry},
    }
    (wide / "news").mkdir(parents=True, exist_ok=True)
    (wide / "news" / "latest.json").write_text(json.dumps(body))


def test_news_alert_names_new_serious_headlines_on_holdings_once(tmp_path):
    wide = tmp_path / "wide"
    wide.mkdir()
    now = datetime(2026, 12, 31, 14, 0, tzinfo=timezone.utc)
    _news_file(wide, "2026-12-31T13:45:00Z", held=("momentum", "ml"))
    data = alerts.read_live(tmp_path)
    m = alerts.news_message(data, "https://x.github.io/r/", now=now)
    assert m.startswith("News: serious headlines on paper holdings")
    assert "CUPID (momentum and ML paper accounts): Cupid shares hit 20% lower circuit" in m
    assert "(Mint, 31 Dec 2026, 3 reports)" in m and m.endswith(
        "https://x.github.io/r/#paper/CUPID"
    )
    # not again from an old file, nor for a headline seen before, a mild one or a stock not held
    assert alerts.news_message(data, now=now + timedelta(hours=7)) is None
    for kw in ({"new": False}, {"serious": False}, {"held": ()}):
        _news_file(wide, "2026-12-31T13:45:00Z", **kw)
        assert alerts.news_message(alerts.read_live(tmp_path), now=now) is None
    # a file of single headlines (no stories) still works
    _news_file(wide, "2026-12-31T13:45:00Z", story=False)
    assert "(Mint, 31 Dec 2026)" in alerts.news_message(alerts.read_live(tmp_path), now=now)
    # a broken news file does not stop the other alerts
    (wide / "news" / "latest.json").write_text("{not json")
    assert alerts.read_live(tmp_path)["news"] == {}


AN_LINES = [
    "Cupid Limited CUPID : Resignation CUPID : Cupid Limited has informed the Exchange "
    "regarding Resignation of Mr A B as Chief Financial Officer of the company w.e.f. "
    "December 30, 2026.",
    "Cupid Limited CUPID : Trading Window CUPID : Cupid Limited has informed the Exchange "
    "regarding the Trading Window closure pursuant to SEBI (Prohibition of Insider Trading) "
    "Regulations, 2015",
    "Larsen & Toubro Limited LT : Resignation of Independent director Larsen & Toubro Limited has "
    "informed the Exchange about Resignation of Mr X as Independent Director",
    "Some Other Company Limited OTHERCO : Defaults on Payment of Interest/Principal OTHERCO : "
    "Some Other Company Limited has informed the Exchange about a default on payment of "
    "interest on NCDs",
    "  details of the default are enclosed",
    "Trent Limited TRENT : Disclosure under Regulation 30 TRENT : Trent Limited has informed the "
    "Exchange that the Income Tax Department has conducted a search",
    " at the offices of the company on December 29, 2026.",
    "SBI Gold ETF SBIGOLD : Declaration of NAV SBIGOLD : SBI Funds Management Limited has "
    "informed the Exchange that the Net Asset Value (per unit) of SBI-ETF Gold is Rs 120.5",
    "Divi's Laboratories Limited DIVISLAB : Resignation DIVISLAB : Divi's Laboratories Limited has "
    "informed the Exchange regarding resignation of the Chief Executive Officer of its subsidiary",
    "Larsen & Toubro Limited LT : Bagging/Receiving of orders/contracts LT : Larsen & Toubro "
    "Limited has informed the Exchange about receipt of a significant order from NHAI for a "
    "highway project of Rs 2,500 crore",
    "LARSEN & TOUBRO LIMITED LT : Bagging/Receiving of orders/contracts  (Sub-para 4-Para B) "
    "LARSEN & TOUBRO LIMITED has informed the Exchange about Bagging/Receiving of orders/contracts",
]


def _pr_zip(lines, day="30122026", when=(2026, 12, 30, 16, 38, 12)):
    """NSE's PR zip of a day, with its announcement file."""
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(zipfile.ZipInfo(f"pr{day}.csv", date_time=when), "MKT,SERIES\n")
        text = "COMPANY NAME    SYMBOL    : ANNOUNCEMENTS\n" + "\n".join(lines) + "\n"
        z.writestr(zipfile.ZipInfo(f"an{day}.txt", date_time=when), text.replace("\n", "\r\n"))
    return buf.getvalue()


def test_nse_announcements_are_read_for_the_stocks_shown():
    from nifty_strategy.wide import filings

    text, written = filings.announcement_file(_pr_zip(AN_LINES))
    assert written == datetime(2026, 12, 30, 11, 8, 12, tzinfo=timezone.utc)
    recs = filings.records(text, {"CUPID", "LT", "TRENT", "DIVISLAB"})
    assert [r["symbol"] for r in recs] == ["CUPID", "CUPID", "LT", "TRENT", "DIVISLAB", "LT", "LT"]
    # a line that goes on with the one before is part of it; a fund's line starts its own
    assert recs[3]["text"].endswith("conducted a search at the offices of the company on "
                                    "December 29, 2026.")  # fmt: skip
    # not an independent director, nor the head of a subsidiary
    assert [filings.kinds(r["text"]) for r in recs] == [
        ["top executive leaves"], [], [], ["raid"], [], [], []
    ]  # fmt: skip
    # of the rest, an order is worth reading; a trading window, or a copy of a filing, is not
    assert [filings.notable(r) for r in recs] == [None, None, None, None, None, "order", None]
    assert filings.title(recs[0]) == (
        "Resignation of Mr A B as Chief Financial Officer of the company w.e.f. December 30, 2026"
    )
    assert filings.title(recs[3]).startswith("Income Tax Department has conducted a search at")
    # the subject comes first when the summary leaves it out
    rec = {"symbol": "X", "company": "X LIMITED", "text": "Fraud/Default/Arrest-XBRL X LIMITED has "
           "informed the Exchange regarding Disclosure in relation to Default"}  # fmt: skip
    assert filings.title(rec) == "Fraud/Default/Arrest: Disclosure in relation to Default"
    # NSE's files drop curly apostrophes, leaving "L&T s"
    text = (
        "Press Release LT : Larsen & Toubro Limited has informed the Exchange regarding a press "
        'release dated December 26, 2026, titled "L&T s Vyoma.AI unveils LTN Compute with NVIDIA"'
    )
    rec = {"symbol": "LT", "company": "Larsen & Toubro Limited", "text": text}
    assert filings.title(rec) == "L&T's Vyoma.AI unveils LTN Compute with NVIDIA"
    rec["text"] = "Press Release LT : Media Release on the subject L&T wins a metro order"
    assert filings.title(rec, with_subject=False) == "L&T wins a metro order"
    assert filings.pr_url(datetime(2026, 12, 30).date()).endswith("/pr/PR301226.zip")


@pytest.mark.parametrize(
    "text, kinds",
    [
        ("Resignation of Mr P as Managing Director and Chief Executive Officer",
         ["top executive leaves"]),
        ("Resignation of Mr P as Chief Executive Officer due to superannuation", []),
        ("Resignation of M/s ABC & Co. as Statutory Auditors of the Company", ["auditor leaves"]),
        ("Resignation of the Secretarial Auditor of the Company", []),
        ("Intimation of delay in payment of interest on Non-Convertible Debentures", ["default"]),
        ("Credit rating downgraded by CRISIL from AA to A+", ["rating cut"]),
        ("Credit rating upgraded by CARE", []),
        ("Receipt of Warning Letter from the US FDA for its Unit-II facility",
         ["us drug regulator"]),
        ("US FDA has closed the warning letter issued to the facility", []),
        ("SEBI passed an interim order against the company and its promoters", ["regulator"]),
    ],
)  # fmt: skip
def test_which_announcements_report_bad_news(text, kinds):
    from nifty_strategy.wide import filings

    assert filings.kinds(text) == kinds


@pytest.mark.parametrize(
    "text, event",
    [
        ('Press Release X : X Limited has informed the Exchange regarding a press release dated '
         'December 25, 2026, titled "X-Led Consortium Selected for AMCA, India\'s First Fighter"',
         "other"),
        ("Bagging/Receiving of orders/contracts X : X Limited has informed the Exchange about "
         "receipt of export order for Supply of Defence Products of INR 3400 Crores.", "order"),
        ("Bagging/Receiving of orders/contracts  (Sub-para 4-Para B) X LIMITED has informed the "
         "Exchange about Bagging/Receiving of orders/contracts  (Sub-para 4-Para B)", None),
        ("Bagging/Receiving of orders/contracts X : X Limited has informed the Exchange about "
         "Bagging/Receiving of orders/contracts", None),
        ("Sale or disposal-XBRL X LIMITED has informed the Exchange regarding Sale or disposal of "
         "unit(s)/division(s)/subsidiary", None),
        ("Allotment of Securities X : X Limited has informed the Exchange regarding Allotment of "
         "17341040 Equity Shares pursuant to Qualified Institution Placement", "fundraise"),
        ("Allotment of Securities X : X Limited has informed the Exchange regarding Allotment of "
         "5000 Non-Convertible Debentures of Rs 1 lakh each on private placement basis", None),
        ("Allotment of Securities X : X Limited has informed the Exchange regarding Allotment of "
         "65384615 securities pursuant to Scheme of Arrangement/Amalgamation", "deal"),
        ("Change in Management X : X Limited has informed the Exchange regarding appointment of Mr "
         "Y as Chief Executive Officer and Managing Director w.e.f. January 1, 2027", "management"),
        ("Appointment X : X Limited has informed the Exchange regarding Appointment of Mr Z as "
         "Company Secretary & Compliance Officer of the company w.e.f. December 28, 2026", None),
        ("Outcome of Board Meeting X : X Limited has informed the Exchange regarding Board meeting "
         "held on January 20, 2027 that approved the Financial Results for the quarter ended "
         "December 31, 2026", "results"),
        ("Issue of Securities X : Outcome of the Finance Committee Meeting held on 25th December "
         "2026", None),
        ("Trading Window X : X Limited has informed the Exchange regarding the Trading Window "
         "closure pursuant to SEBI (Prohibition of Insider Trading) Regulations, 2015", None),
    ],
)  # fmt: skip
def test_which_other_announcements_are_shown(text, event):
    from nifty_strategy.wide import filings

    assert filings.notable({"symbol": "X", "company": "X Limited", "text": text}) == event


def test_an_announcement_file_in_another_form_is_left_out_and_reported(tmp_path):
    from nifty_strategy.wide import filings

    _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    rows = ['"CUPID","Cupid Limited","Resignation","Cupid Limited has informed the Exchange '
            'regarding Resignation of Mr A B as Chief Financial Officer"'] * 30  # fmt: skip
    files = {
        "PR291226.zip": _pr_zip(AN_LINES, "29122026", (2026, 12, 29, 16, 38, 12)),
        "PR301226.zip": _pr_zip(rows),
    }
    google, nse, _ = _sources({}, files)
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
    f = latest["sources"]["filings"]
    assert f["status"] == "ok" and f["read"] == ["2026-12-29"] and f["changed"] == ["2026-12-30"]
    assert "announcement files of 2026-12-30 are not in the form they had" in "".join(
        news.problems(latest)
    )
    assert filings.in_form(filings.announcement_file(_pr_zip(AN_LINES))[0])
    assert not filings.in_form(b"COMPANY NAME    SYMBOL    : ANNOUNCEMENTS\r\n")


def test_collect_adds_the_bad_news_in_nse_filings(tmp_path):
    wide = _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    google, nse, _ = _sources({}, {"PR301226.zip": _pr_zip(AN_LINES), "fo_mktlots.csv": FO})
    asked = []
    latest = news.collect(tmp_path, now=now, google=google, use_claude=False,
                          nse=lambda u: asked.append(u) or nse(u))  # fmt: skip
    # the weekdays of the week searched, holidays too; a day without a file is passed over
    assert [u.rsplit("/", 1)[-1] for u in asked if "/pr/" in u] == [
        "PR251226.zip", "PR281226.zip", "PR291226.zip", "PR301226.zip", "PR311226.zip"
    ]  # fmt: skip
    f = latest["sources"]["filings"]
    assert f["status"] == "ok" and f["read"] == ["2026-12-30"] and len(f["missing"]) == 4
    cupid = latest["stocks"]["CUPID"]["items"][0]
    assert cupid["src"] == "NSE filing" and cupid["ev"] == "filing" and cupid["serious"]
    assert cupid["kinds"] == "top executive leaves" and cupid["at"] == "2026-12-30T11:08:12Z"
    assert cupid["url"] == "https://www.nseindia.com/get-quotes/equity?symbol=CUPID"
    assert latest["stocks"]["TRENT"]["items"][0]["kinds"] == "raid"
    lt = latest["stocks"]["LT"]["items"]
    assert [(x["ev"], x["serious"], x["src"]) for x in lt] == [("order", False, "NSE filing")]
    assert (
        lt[0]["t"]
        == "Receipt of a significant order from NHAI for a highway project of Rs 2,500 crore"
    )
    assert latest["stocks"]["DIVISLAB"]["count"] == 0
    m = alerts.news_message(alerts.read_live(tmp_path), now=now)
    assert "CUPID (momentum and ML paper accounts): Resignation of Mr A B as Chief Financial " in m
    assert "(NSE filing, 30 Dec 2026)" in m and "TRENT" not in m  # not held
    assert "LT (" not in m  # an order is shown, not sent
    with open(wide / "news" / "archive" / "2026-12.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["kinds"] for r in rows} == {"top executive leaves", "raid", ""}

    # the next day the filing is not new, and the headlines on the same exit are a follow-up
    later = now + timedelta(days=1)
    feeds = {"Cupid+Ltd": _feed([("Cupid Ltd CFO A B resigns", "Mint", "livemint.com",
                                  "Fri, 01 Jan 2027 05:00:00 GMT")])}  # fmt: skip
    google, nse, _ = _sources(feeds, {"PR301226.zip": _pr_zip(AN_LINES), "fo_mktlots.csv": FO})
    latest = news.collect(tmp_path, now=later, google=google, nse=nse, use_claude=False)
    items = latest["stocks"]["CUPID"]["items"]
    assert [it["src"] for it in items] == ["Mint", "NSE filing"]
    assert items[0]["serious"] and items[0].get("follow_up") and not items[0]["fresh"]
    assert alerts.news_message(alerts.read_live(tmp_path), now=later) is None


def test_an_f_and_o_list_cut_short_is_not_used(tmp_path):
    wide = _wide(tmp_path)
    rows = [{"symbol": f"S{i}", "since": "2026-01-01"} for i in range(60)] + [
        {"symbol": "CUPID", "since": "2026-12-30"}
    ]
    _write(wide / "news" / "fo.csv", rows, ["symbol", "since"])
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    # a file that stops after its first lines: 59 of 61 names gone at once
    google, nse, _ = _sources({}, {"fo_mktlots.csv": FO})
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
    assert latest["sources"]["fo"] == "failed" and latest["new"] == []
    with open(wide / "news" / "fo.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 61  # kept as it was
    assert "NSE's F&O list could not be read" in news.problems(latest)
    # a few names gone is NSE's own change
    assert not news.cut_short({f"S{i}" for i in range(52)}, [f"S{i}" for i in range(60)])
    assert news.cut_short({f"S{i}" for i in range(40)}, [f"S{i}" for i in range(60)])


def test_a_broken_nse_file_leaves_the_rest_of_the_run(tmp_path):
    wide = _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    feeds = {
        "Larsen": _feed(
            [("L&T bags a mega order from NHAI", "BS", "business-standard.com",
              "Wed, 30 Dec 2026 09:00:00 GMT")]
        )
    }  # fmt: skip
    page = b'<html><body class="x>' + b"a" * 200_000 + b"</body></html>"  # a quote left open
    google, nse, _ = _sources(feeds, {"bulk.csv": page, "block.csv": BLOCK, "fo_mktlots.csv": page})
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
    s = latest["sources"]
    assert (s["bulk"], s["block"], s["fo"]) == ("failed", "ok", "failed")
    assert latest["stocks"]["LT"]["items"][0]["ev"] == "order"
    assert latest["stocks"]["DIVISLAB"]["deals"][0]["kind"] == "block"

    # an F&O file on disk without its columns is taken as none and written anew
    (wide / "news" / "fo.csv").write_text("a,b\n1,2\n")
    google, nse, _ = _sources(feeds, {"fo_mktlots.csv": FO})
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
    assert latest["sources"]["fo"] == "ok" and latest["stocks"]["CUPID"]["fo"] is True
    assert not [i for i in latest["stocks"]["CUPID"]["items"] if i["ev"] == "fo"]
    # trouble no one foresaw in one NSE source stops only that source
    google, nse, _ = _sources(feeds, {"bulk.csv": BULK, "fo_mktlots.csv": FO})

    def broken(*a, **k):
        raise RuntimeError("no one foresaw this")

    for name in ("read_deals", "fo_news"):
        with pytest.MonkeyPatch.context() as m:
            m.setattr(news, name, broken)
            latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
        assert latest["stocks"]["LT"]["count"] == 1
        key = "bulk" if name == "read_deals" else "fo"
        assert latest["sources"][key] == "failed"


def test_claude_starts_no_request_once_the_run_is_out_of_time():
    claude = _Claude(lambda lines: [])
    items = [{"symbol": "LT", "title": "L&T bags an order", "source": "BS"}] * 3
    tagged, problems = news.claude_tags(items, {"LT": "Larsen & Toubro"}, claude, deadline=0.0)
    assert tagged == 0 and claude.requests == []
    assert problems == ["out of time: rule tags kept for 3 headlines"]


def test_a_fall_of_ten_percent_at_nse_s_close_is_serious_news(tmp_path):
    wide = _wide(tmp_path)
    days = ["2026-12-18", "2026-12-21", "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30",
            "2026-12-31"]  # fmt: skip
    closes = {
        "CUPID": [100, 80, 80, 80, 80, 70, 69],  # 21 Dec is more than a week ago; 30 Dec counts
        "LT": [100, 100, 100, 100, 0, 91, 91],  # 9% is not 10%, and 0 is not a price
        "TFCILTD": [100, 100, 100, 100, 100, 80, 64],  # the same fall two days running
        "TRENT": [100, 100, 100, 100, "", 100, 88],  # 29 Dec without a trade
        "DIVISLAB": [100, 100, 100, 100, "", "", 85],  # from its last close, on 28 Dec
        "OTHER": [100, 100, 100, 100, 100, 100, 50],  # not a stock shown
    }
    rows = [{"date": d, **{s: c[i] for s, c in closes.items()}} for i, d in enumerate(days)]
    _write(wide / "stocks" / "prices.csv", rows, ["date", *closes])
    with open(wide / "stocks" / "names.csv", "a", encoding="utf-8") as f:
        f.write("TFCILTD,Tourism Finance Corporation of India Ltd.\n")
    _write(wide / "ranking.csv", [{"symbol": s} for s in ("DIVISLAB", "CUPID", "LT", "TRENT",
                                                          "TFCILTD")], ["symbol"])  # fmt: skip
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    feeds = {"Cupid+Ltd": _feed([("Cupid shares crash 12% on F&O debut", "Mint", "livemint.com",
                                  "Wed, 30 Dec 2026 05:00:00 GMT")])}  # fmt: skip
    google, nse, _ = _sources(feeds, {})
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
    assert latest["sources"]["prices"] == "ok"
    falls = {s: e["items"][0] for s, e in latest["stocks"].items() if e["items"]}
    assert {s: (x["t"], x["src"], x["at"], x["ev"], x["serious"]) for s, x in falls.items()
            if s in ("TRENT", "DIVISLAB")} == {
        "TRENT": ("Shares fell 12.0% at the close", "NSE prices", "2026-12-31T10:00:00Z",
                  "price", True),
        "DIVISLAB": ("Shares fell 15.0% at the close", "NSE prices", "2026-12-31T10:00:00Z",
                     "price", True),
    }  # fmt: skip
    tfci = latest["stocks"]["TFCILTD"]["items"]
    assert [(x["t"], x["at"][:10]) for x in tfci] == [
        ("Shares fell 20.0% at the close", "2026-12-31"),
        ("Shares fell 20.0% at the close", "2026-12-30"),
    ]
    # the day's headline and NSE's close tell one story, sent once
    cupid = latest["stocks"]["CUPID"]
    assert cupid["stories"] == 1 and falls["CUPID"]["n"] == 2 and falls["CUPID"]["fresh"]
    m = alerts.news_message(alerts.read_live(tmp_path), now=now)
    assert m.count("• ") == 1 and "Cupid shares crash 12% on F&O debut (Mint, 30 Dec 2026" in m
    # the next run finds nothing new
    later = now + timedelta(hours=2)
    latest = news.collect(tmp_path, now=later, google=google, nse=nse, use_claude=False)
    assert latest["new"] == []
    assert alerts.news_message(alerts.read_live(tmp_path), now=later) is None
    (wide / "stocks" / "prices.csv").unlink()
    latest = news.collect(tmp_path, now=later, google=google, nse=nse, use_claude=False)
    assert latest["sources"]["prices"] == "failed"
    assert "The stocks' closing prices (wide/stocks/prices.csv) could not be read" in (
        news.problems(latest)
    )


def test_the_week_is_shown_by_today_s_rules_while_the_archive_is_kept(tmp_path):
    wide = _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    line = {"first_seen": "2026-12-30T13:45:00Z", "published": "2026-12-30T09:00:00Z",
            "symbol": "LT", "source": "BS", "site": "business-standard.com", "link": "",
            "about": "1", "tagger": "rules", "kinds": ""}  # fmt: skip
    old = [  # as an older version tagged them
        {**line, "id": "a1", "title": "CEO of L&T's realty unit resigns", "event": "management",
         "direction": "bad", "serious": "1"},  # the unit's CEO, not L&T's
        {**line, "id": "a2", "title": "L&T Finance shares jump 5%", "event": "price",
         "direction": "good", "serious": "0"},  # another company of the same name
    ]  # fmt: skip
    _write(wide / "news" / "archive" / "2026-12.csv", old, news.ARCHIVE_COLS)
    latest = news.collect(tmp_path, now=now, google=lambda u: _feed([]), nse=lambda u: None,
                          use_claude=False)  # fmt: skip
    items = latest["stocks"]["LT"]["items"]
    assert [(i["t"], i["dir"], i["serious"]) for i in items] == [
        ("CEO of L&T's realty unit resigns", "bad", False)
    ]
    with open(wide / "news" / "archive" / "2026-12.csv", newline="") as f:
        assert [r["serious"] for r in csv.DictReader(f)] == ["1", "0"]  # kept as first tagged


def test_a_headline_by_a_shared_name_is_kept_when_it_shows_the_indian_company(tmp_path):
    wide = _wide(tmp_path)
    _write(wide / "ranking.csv", [{"symbol": "SBIN"}, {"symbol": "AXISBANK"}], ["symbol"])
    _write(wide / "stocks" / "names.csv",
           [{"symbol": "SBIN", "name": "State Bank of India"},
            {"symbol": "AXISBANK", "name": "Axis Bank Ltd."}], ["symbol", "name"])  # fmt: skip
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    old = {c: "" for c in news.ARCHIVE_COLS} | {
        "first_seen": "2026-12-30T13:45:00Z", "published": "2026-12-30T09:00:00Z",
        "symbol": "SBIN", "source": "WSFA", "site": "wsfa.com", "about": "1", "serious": "0",
        "tagger": "rules", "id": "a1",
        "title": "Selma turns over homicide case to SBI"}  # fmt: skip
    _write(wide / "news" / "archive" / "2026-12.csv", [old], news.ARCHIVE_COLS)
    day = "Wed, 30 Dec 2026 10:00:00 GMT"
    google, nse, _ = _sources(
        {
            "State+Bank+of+India": _feed(
                [
                    (
                        "Buncombe County DA calls for SBI probe of city leaders",
                        "WLOS",
                        "wlos.com",
                        day,
                    ),
                    ("SBI raises Rs 7,500 crore via infra bonds", "Paper", "smallpaper.com", day),
                    ("SBI, Axis Bank among lenders hit by app outage", "Ex", "example.com", day),
                    ("SBI hikes lending rates by 10 bps", "Paper", "smallpaper.com", day),
                ]
            ),  # fmt: skip
            "Axis+Bank": _feed(
                [("Axis Bank Q3 profit rises to ₹7,000 crore", "Paper", "smallpaper.com", day)]
            ),
        },
        {},
    )
    latest = news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
    assert {i["t"] for i in latest["stocks"]["SBIN"]["items"]} == {
        "SBI raises Rs 7,500 crore via infra bonds",
        "SBI, Axis Bank among lenders hit by app outage",  # with another stock's own name
        "SBI hikes lending rates by 10 bps",  # from a site of Indian news
    }
    with open(wide / "news" / "archive" / "2026-12.csv", newline="") as f:
        titles = [r["title"] for r in csv.DictReader(f)]
    assert "Selma turns over homicide case to SBI" in titles  # kept as first seen
    assert not any("Buncombe" in t for t in titles)


def test_an_archive_of_older_columns_is_rewritten_before_new_lines_go_in(tmp_path):
    folder = tmp_path / "archive"
    old = [c for c in news.ARCHIVE_COLS if c != "kinds"]
    _write(folder / "2026-12.csv", [{c: "a" for c in old}], old)
    news.append_csv(folder, [{"id": "b", "kinds": "raid", "first_seen": "2026-12-31"}],
                    news.ARCHIVE_COLS, lambda r: "2026-12")  # fmt: skip
    with open(folder / "2026-12.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == news.ARCHIVE_COLS
    assert rows[0]["kinds"] == "" and rows[0]["id"] == "a" and rows[1]["kinds"] == "raid"


def test_the_record_keeps_to_whole_lines(tmp_path, caplog):
    folder, cols = tmp_path / "archive", ["id", "title", "kinds"]
    path = folder / "2026-12.csv"
    _write(path, [{"id": "a", "title": "L&T bags an order, again", "kinds": ""}], cols)
    with open(path, "a", newline="", encoding="utf-8") as f:
        f.write('b,"Cupid falls 20%, then')  # a line cut short by a run stopped as it wrote
    news.append_csv(folder, [{"id": "c", "title": "Trent, Zudio gain", "kinds": ""}], cols,
                    lambda r: "2026-12")  # fmt: skip
    assert [(r["id"], r["title"]) for r in news.read_csvs(folder, ["2026-12"])] == [
        ("a", "L&T bags an order, again"),
        ("c", "Trent, Zudio gain"),
    ]
    with open(path, "a", newline="", encoding="utf-8") as f:
        f.write("d,a line short of a column\r\n")  # left out, not read into the next one
    news.append_csv(folder, [{"id": "e", "title": "HAL, BEL rise", "kinds": "order"}], cols,
                    lambda r: "2026-12")  # fmt: skip
    assert [r["id"] for r in news.read_csvs(folder, ["2026-12"])] == ["a", "c", "e"]
    assert "broken lines left out: 1" in caplog.text

    # a file is written whole or not at all
    was = path.read_bytes()

    def half(self, rows):
        self.writerow(rows[0])
        raise OSError("No space left on device")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(csv.DictWriter, "writerows", half)
        with pytest.raises(OSError):
            news.append_csv(folder, [{"id": "f"}, {"id": "g"}], cols, lambda r: "2026-12")
        with pytest.raises(OSError):
            news._write_csv(path, [{"id": "f"}, {"id": "g"}], cols)
    assert path.read_bytes() == was and not list(folder.glob("*.tmp"))


def test_a_run_that_fails_midway_leaves_the_files_as_they_were(tmp_path):
    wide = _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    order = ("L&T bags a mega order from NHAI", "BS", "business-standard.com",
             "Wed, 30 Dec 2026 09:00:00 GMT")  # fmt: skip
    google, nse, _ = _sources(
        {"Larsen": _feed([order])}, {"bulk.csv": BULK, "block.csv": BLOCK, "fo_mktlots.csv": FO}
    )
    news.collect(tmp_path, now=now, google=google, nse=nse, use_claude=False)
    folder = wide / "news"
    files = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    # the next day a stock joins F&O and a deal and a headline come in, but the run fails
    fo = FO + b"TRENT LIMITED                       ,TRENT     ,100        ,100\n"
    bulk = BULK + b"31-DEC-2026,LT,Larsen & Toubro Ltd,A FUND,BUY,90000,3900.00,-\n"
    bonds = ("Larsen & Toubro to raise Rs 2,000 crore through bonds", "BS",
             "business-standard.com", "Thu, 31 Dec 2026 09:00:00 GMT")  # fmt: skip
    google, nse, _ = _sources(
        {"Larsen": _feed([bonds, order])},
        {"bulk.csv": bulk, "block.csv": BLOCK, "fo_mktlots.csv": fo},
    )
    later = now + timedelta(days=1)

    def broken(*a, **k):
        raise RuntimeError("no one foresaw this")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(news, "build_latest", broken)
        with pytest.raises(RuntimeError):
            news.collect(tmp_path, now=later, google=google, nse=nse, use_claude=False)
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == files

    # so the next run finds all of it anew
    latest = news.collect(tmp_path, now=later, google=google, nse=nse, use_claude=False)
    assert len(latest["new"]) == 2 and latest["stocks"]["TRENT"]["items"][0]["ev"] == "fo"
    assert [d["client"] for d in latest["stocks"]["LT"]["deals"]] == ["A FUND"]
    assert latest["stocks"]["LT"]["count"] == 2


def test_a_failed_news_step_is_reported():
    m = alerts.failure_message("0", "success", "success", None, datetime(2026, 12, 31).date(),
                               news="failure")  # fmt: skip
    assert "The news step failed" in m
