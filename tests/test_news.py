"""Tests for the daily news step (no network: Google, NSE and Claude are replaced)."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from xml.sax.saxutils import escape

import pytest

from nifty_strategy import alerts
from nifty_strategy.wide import news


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
    q = news.search_query(["Larsen & Toubro", "L&T"], 2)
    assert q == '("Larsen & Toubro" OR "L&T") when:2d'
    assert "%26" in news.search_url(["L&T"], 3) and "when%3A3d" in news.search_url(["L&T"], 3)


def test_matcher_keeps_other_companies_out():
    m = news.Matcher({s: "" for s in ("SBIN", "LT", "HAL", "ITC", "TMCV", "M&M")} | {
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
    assert not m.names("M&M", "Hackettstown tests M&M’S Ball Drop for New Year’s Eve")
    assert m.names("M&M", "M&M's Q3 profit rises 20%")
    assert m.named("SBI, L&T and HAL lead the gains") == {"SBIN", "LT", "HAL"}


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


@pytest.mark.parametrize(
    "title, named, event, direction, serious",
    [
        ("Cupid Ltd Drops 37.83% Over Two Sessions After F&O Debut", 1, "fo", "bad", True),
        ("Cupid shares hit 20% lower circuit for second day", 1, "price", "bad", True),
        ("HAL bags Rs 10,000 crore order from defence ministry", 1, "order", "good", False),
        ("Infosys Q3 results: net profit rises 12%, beats estimates", 1, "results", "good", False),
        ("Vedanta Q3 profit falls 30%", 1, "results", "bad", False),  # profit, not the price
        ("ED raids premises of Cupid promoters", 1, "regulator", "bad", True),
        ("Ed Sheeran concert boosts Cupid sales", 1, "other", "neutral", False),
        ("Glenmark gets USFDA warning letter for Goa plant", 1, "regulator", "bad", True),
        ("Dr Reddy's CFO resigns", 1, "management", "bad", True),
        ("Promoter releases pledge on 5% stake in Cupid", 1, "pledge", "good", False),
        ("Jefferies upgrades Trent to buy; target price Rs 6,500", 1, "rating", "good", False),
        ("Stocks to watch today: Cupid, TFCI, HAL, BEL", 4, "roundup", "neutral", False),
        ("Sensex, Nifty fall; HDFC Bank, ICICI Bank drag", 2, "roundup", "bad", False),
    ],
)
def test_rule_tags(title, named, event, direction, serious):
    t = news.rule_tags(title, named)
    assert (t["event"], t["direction"], t["serious"]) == (event, direction, serious)
    assert t["about"] == (event != "roundup")


def test_quote_pages_are_not_news():
    assert news.QUOTE_PAGE.search("Cupid Share Price")
    assert news.QUOTE_PAGE.search("Cupid Ltd Share Price Today, Stock Price, Live NSE News")
    assert news.QUOTE_PAGE.search("HDFC Bank Share Price Live Updates: closes at 1,700")
    assert not news.QUOTE_PAGE.search("Cupid share price falls 20% after F&O debut")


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
                ("Cupid Ltd Drops 37.83% Over Two Sessions After F&O Debut", "Multibagg AI",
                 "multibagg.ai", "Thu, 31 Dec 2026 06:01:15 GMT"),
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
    assert cupid["items"][0]["serious"] and cupid["counts"] == {"good": 0, "bad": 1, "serious": 1}
    assert cupid["roundups"] == 1 and cupid["held_by"] == ["momentum", "ml"]
    assert cupid["deals"][0]["client"] == "SOME FUND LTD" and cupid["fo"] is True
    assert latest["stocks"]["LT"]["items"][0]["ev"] == "order"
    assert latest["stocks"]["TRENT"]["count"] == 0 and latest["stocks"]["TRENT"]["fo"] is False
    assert latest["stocks"]["DIVISLAB"]["deals"][0]["kind"] == "block"
    assert len(latest["new"]) == 3  # the Cupid headline, its roundup and the L&T order
    assert latest["sources"]["bulk"] == "ok" and latest["tagger"] == "rules"
    on_disk = json.loads((wide / "news" / "latest.json").read_text())
    assert on_disk["stocks"]["CUPID"]["items"][0]["id"] == cupid["items"][0]["id"]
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
    with open(wide / "news" / "archive" / "2026-12.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 3  # never rewritten

    # a week on, the old headlines are out of latest.json but still in the archive
    latest = news.collect(tmp_path, now=now + timedelta(days=9), google=lambda u: _feed([]),
                          nse=lambda u: None, use_claude=False)  # fmt: skip
    assert latest["stocks"]["CUPID"]["count"] == 0 and latest["new"] == []
    assert latest["sources"]["bulk"] == "failed" and latest["sources"]["fo"] == "failed"
    assert latest["stocks"]["TRENT"]["fo"] is True  # the F&O list is kept when NSE fails


def test_collect_stops_on_time_and_reports_what_failed(tmp_path):
    _wide(tmp_path)
    now = datetime(2026, 12, 31, 13, 45, tzinfo=timezone.utc)
    latest = news.collect(
        tmp_path, now=now, google=lambda u: None, nse=lambda u: None, use_claude=False
    )
    g = latest["sources"]["google_news"]
    assert g["searched"] == 0 and sorted(g["failed"]) == ["CUPID", "DIVISLAB", "LT", "TRENT"]
    latest = news.collect(tmp_path, now=now, google=lambda u: _feed([]), nse=lambda u: None,
                          use_claude=False, max_minutes=1e-9)  # fmt: skip
    assert latest["sources"]["google_news"]["not_reached"]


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
            {"id": i, "about": True, "event": "price", "direction": "neutral", "serious": False}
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


def _news_file(wide, run_at, serious=True, new=True, held=("momentum",)):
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
    entry = {"items": [item], "counts": {}, "roundups": 0, "deals": [], "count": 1}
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
    assert "(Mint, 31 Dec 2026)" in m and m.endswith("https://x.github.io/r/#paper/CUPID")
    # not again from an old file, nor for a headline seen before, a mild one or a stock not held
    assert alerts.news_message(data, now=now + timedelta(hours=7)) is None
    for kw in ({"new": False}, {"serious": False}, {"held": ()}):
        _news_file(wide, "2026-12-31T13:45:00Z", **kw)
        assert alerts.news_message(alerts.read_live(tmp_path), now=now) is None
    # a broken news file does not stop the other alerts
    (wide / "news" / "latest.json").write_text("{not json")
    assert alerts.read_live(tmp_path)["news"] == {}


def test_a_failed_news_step_is_reported():
    m = alerts.failure_message("0", "success", "success", None, datetime(2026, 12, 31).date(),
                               news="failure")  # fmt: skip
    assert "The news step failed" in m
