"""Tests for the daily run's alerts (no network: the senders are replaced)."""

from __future__ import annotations

import csv
import io
import json
import urllib.error
from datetime import date

import pytest

from nifty_strategy import alerts


def _write(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


ORDER_COLS = ["decided", "symbol", "side", "shares", "price", "value", "reason"]
TRADE_COLS = ["date", "symbol", "side", "shares", "price", "value", "cost", "reason"]
ACCOUNT_COLS = [
    "date",
    "value",
    "cash",
    "invested",
    "stocks",
    "growth",
    "drawdown",
    "equal_weight",
]


def _live(tmp_path, last="2026-12-31", account=None, orders=(), trades=(), paper=None):
    """A daily run's output folder with the files the alerts read."""
    wide = tmp_path / "wide"
    status = {
        "data_last_day": last,
        "book_decided_on": "2026-11-30",
        "universe": "the 200 most traded stocks",
        "sells_if_month_ended_today": ["RRKABEL"],
        "buys_if_month_ended_today": ["RATNAVEER"],
        "paper": {
            "starts_on": "2026-12-15",
            "first_day": "2026-12-15",
            "last_day": last,
            "capital": 1_000_000.0,
            "value": 1_023_456.0,
            "cash": 12_345.0,
            "return": 0.023456,
            "max_drawdown": -0.031,
        }
        | (paper or {}),
    }
    wide.mkdir(parents=True)
    (wide / "status.json").write_text(json.dumps(status))
    _write(
        wide / "leaderboard.csv",
        [{"strategy": "momentum", "since_2021_max_drawdown": "-0.359"}],
        ["strategy", "since_2021_max_drawdown"],
    )
    _write(wide / "paper" / "orders.csv", list(orders), ORDER_COLS)
    _write(wide / "paper" / "trades.csv", list(trades), TRADE_COLS)
    _write(wide / "paper" / "account.csv", list(account or []), ACCOUNT_COLS)
    return tmp_path


def _acc(day, value, drawdown, ew=None):
    return {
        "date": day,
        "value": value,
        "cash": 12345.0,
        "invested": value - 12345.0,
        "stocks": 30,
        "growth": value / 1e6,
        "drawdown": drawdown,
        "equal_weight": ew if ew is not None else "",
    }


def test_rupees_and_days_read_the_indian_way():
    assert alerts.inr(1234567.8) == "₹12,34,568"
    assert alerts.inr(1_000_000) == "₹10,00,000"
    assert alerts.inr(999) == "₹999"
    assert alerts.inr(-5432.1, paise=True) == "-₹5,432.10"
    assert alerts.inr(-0.001) == "₹0"
    assert alerts.day("2026-12-04") == "4 Dec 2026"
    assert alerts.day("2026-12-18", weekday=True) == "Fri 18 Dec 2026"
    assert alerts.last_weekday_of_month(date(2027, 1, 5)) == date(2027, 1, 29)
    assert alerts.shares(1) == "1 share" and alerts.shares("20") == "20 shares"


def test_orders_message_groups_sells_buys_and_resizes(tmp_path):
    orders = [
        {"decided": "2026-12-31", "symbol": "RRKABEL", "side": "sell", "shares": 20, "price": 1600,
         "value": 32000, "reason": "left the book: no longer among the 200 most traded stocks"},
        {"decided": "2026-12-31", "symbol": "HFCL", "side": "sell", "shares": 12, "price": 180,
         "value": 2160, "reason": "back to an equal share"},
        {"decided": "2026-12-31", "symbol": "RATNAVEER", "side": "buy", "shares": 210, "price": 158,
         "value": 33180, "reason": "joins the book (rank 7)"},
        {"decided": "2026-12-31", "symbol": "VEDL", "side": "buy", "shares": 1, "price": 240,
         "value": 240, "reason": "back to an equal share"},
    ]  # fmt: skip
    data = alerts.read_live(_live(tmp_path, orders=orders))
    text = alerts.orders_message(data, "https://x.github.io/r/")
    assert text.startswith("Momentum: month-end orders for the next open")
    assert "• RRKABEL 20 shares (left the book: no longer among the 200 most traded stocks)" in text
    assert "• RATNAVEER 210 shares, about ₹33,180 (rank 7)" in text
    assert "• Sell: HFCL 12" in text and "• Buy: VEDL 1" in text
    assert text.endswith("Dashboard: https://x.github.io/r/#paper")
    stale = alerts.read_live(_live(tmp_path / "old", last="2027-01-01", orders=orders))
    assert alerts.orders_message(stale) is None  # made on an earlier day: already sent


def test_first_orders_and_fills(tmp_path):
    start = [
        {"decided": "2026-12-14", "symbol": "STLTECH", "side": "buy", "shares": 59, "price": 555.7,
         "value": 32786.3, "reason": "starting book (rank 1 on 30 Nov 2026)"},
    ]  # fmt: skip
    data = alerts.read_live(
        _live(
            tmp_path, last="2026-12-14", orders=start, paper={"first_day": None, "last_day": None}
        )
    )
    text = alerts.orders_message(data)
    assert text.startswith("Momentum: the paper account's first orders")
    assert "starts with ₹10,00,000 at the open of 15 Dec 2026" in text
    assert "• STLTECH 59 shares, about ₹32,786 (rank 1 on 30 Nov 2026)" in text
    trades = [
        {"date": "2026-12-15", "symbol": "STLTECH", "side": "buy", "shares": 59, "price": 556.0,
         "value": 32804.0, "cost": 98.41, "reason": "starting book (rank 1 on 30 Nov 2026)"},
        {"date": "2026-12-15", "symbol": "BSE", "side": "buy", "shares": 7, "price": 4100.0,
         "value": 28700.0, "cost": 86.1,
         "reason": "starting book; cut from 8 shares, not enough cash"},
    ]  # fmt: skip
    data = alerts.read_live(_live(tmp_path / "b", last="2026-12-15", trades=trades))
    text = alerts.fills_message(data)
    assert text.startswith("Momentum: the paper account bought its first book")
    assert "bought shares of 2 stocks for ₹61,504 (costs ₹185)" in text
    assert "Bought: STLTECH 59 at ₹556.00, BSE 7 at ₹4,100.00" in text
    assert "Cut for lack of cash: BSE." in text
    assert "At the close: ₹10,23,456 (+2.3% since 15 Dec 2026), ₹12,345 in cash." in text


def test_fall_message_once_per_step(tmp_path):
    rows = [_acc("2027-03-01", 1_100_000, 0.0), _acc("2027-03-02", 985_000, -0.1045)]
    data = alerts.read_live(_live(tmp_path, last="2027-03-02", account=rows))
    text = alerts.fall_message(data)
    assert text.startswith("Momentum: the paper account is 10% below its high")
    assert "10.4% below its high of ₹11,00,000 (1 Mar 2027)" in text
    assert "worst fall since 2021 was 35.9%" in text
    rows.append(_acc("2027-03-03", 960_000, -0.1273))  # deeper, but still the same step
    assert alerts.fall_message(alerts.read_live(_live(tmp_path / "b", "2027-03-03", rows))) is None
    rows.append(_acc("2027-03-04", 930_000, -0.1545))  # the next step
    text = alerts.fall_message(alerts.read_live(_live(tmp_path / "c", "2027-03-04", rows)))
    assert text.startswith("Momentum: the paper account is 15% below its high")


def test_week_message_on_fridays(tmp_path):
    rows = [
        _acc("2027-01-12", 1_005_000, 0.0, ew=1_002_000),
        _acc("2027-01-15", 1_010_000, 0.0, ew=1_004_000),
        _acc("2027-01-18", 1_000_000, -0.0099, ew=1_001_000),
        _acc("2027-01-22", 1_030_000, 0.0, ew=1_010_000),
    ]
    data = alerts.read_live(_live(tmp_path, last="2027-01-22", account=rows))
    text = alerts.week_message(data, "https://x.github.io/r/")
    assert text.startswith("Momentum: week to Fri 22 Jan 2027")
    assert (
        "Paper account ₹10,30,000: +2.0% this week, +3.0% since it started on 15 Dec 2026." in text
    )
    assert "same terms: +0.6% this week, +1.0% since then." in text
    assert "Next review: the close of Fri 29 Jan 2027." in text
    assert "If the month ended today: sell RRKABEL; buy RATNAVEER." in text
    thursday = alerts.read_live(_live(tmp_path / "b", last="2027-01-21", account=rows[:3]))
    assert alerts.week_message(thursday) is None


def test_failure_message():
    today = date(2026, 12, 15)
    assert alerts.failure_message("0", "success", "success", None, today) is None
    assert alerts.failure_message("4", "success", "success", None, today) is None  # a warning
    text = alerts.failure_message("3", "failure", "failure", "https://run", today)
    assert text.startswith("Daily run: something failed (15 Dec 2026)")
    assert "nifty_strategy/universe.py" in text and "paper account were not updated" in text
    assert text.endswith("Details: https://run")
    assert "exit code 1" in alerts.failure_message("1", "success", "failure", None, today)
    assert "stopped before it finished" in alerts.failure_message("", "", "cancelled", None, today)
    assert "A step of the daily run failed" in alerts.failure_message(
        "", "", "failure", None, today
    )


def _args(**kw):
    base = dict(
        lab_code="0", wide="success", job="success", run_url=None, dashboard=None, previous_day=None
    )
    return type("Args", (), base | kw)()


def test_day_messages_go_out_once_and_only_after_a_good_run(tmp_path):
    trades = [
        {"date": "2027-01-01", "symbol": "A", "side": "buy", "shares": 1, "price": 10,
         "value": 10, "cost": 0.03, "reason": "joins the book (rank 1)"},
    ]  # fmt: skip
    data = alerts.read_live(_live(tmp_path, last="2027-01-01", trades=trades))
    kinds = set(alerts.KINDS)
    assert [k for k, _ in alerts.build(_args(), data, kinds)] == ["fills"]
    assert alerts.build(_args(previous_day="2027-01-01"), data, kinds) == []  # a rerun
    failed = alerts.build(_args(wide="failure", job="failure"), data, kinds)
    assert [k for k, _ in failed] == ["failure"]  # the files are the last good day's
    assert alerts.build(_args(), data, {"failure"}) == []


def test_chunks_split_long_messages_at_line_ends():
    text = "\n".join(["x" * 100] * 100)
    parts = alerts._chunks(text, limit=1000)
    assert all(len(p) <= 1000 for p in parts) and "\n".join(parts) == text
    assert alerts._chunks("y" * 2500, limit=1000) == ["y" * 1000, "y" * 1000, "y" * 500]


class _Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_telegram_sends_json_and_never_shows_the_token(monkeypatch):
    sent = []

    def fake_open(req, timeout):
        sent.append((req.full_url, json.loads(req.data)))
        return _Reply(b'{"ok": true}')

    monkeypatch.setattr(alerts.urllib.request, "urlopen", fake_open)
    alerts.send_telegram("123:SECRET", "42", "hello")
    url, body = sent[0]
    assert url == "https://api.telegram.org/bot123:SECRET/sendMessage"
    assert body == {"chat_id": "42", "text": "hello", "link_preview_options": {"is_disabled": True}}

    def refuse(req, timeout):
        raise urllib.error.HTTPError(
            req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"description":"bad token"}')
        )

    monkeypatch.setattr(alerts.urllib.request, "urlopen", refuse)
    with pytest.raises(RuntimeError) as e:
        alerts.send_telegram("123:SECRET", "42", "hello")
    assert "SECRET" not in str(e.value) and "401" in str(e.value)


def test_main_sends_by_each_channel_and_reports_failures(tmp_path, monkeypatch, capsys):
    for k in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "ALERT_EMAIL_TO",
        "SMTP_USER",
        "SMTP_PASSWORD",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("ALERTS", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    live = _live(tmp_path / "live", last="2026-12-15")
    assert alerts.main(["--live", str(live), "--job", "failure"]) == 0  # printed only
    assert "Daily run: something failed" in capsys.readouterr().out
    assert "no channel set up" in summary.read_text()
    assert alerts.main(["--live", str(live), "--test"]) == 1  # a test needs a channel

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:T")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "7")
    got = []
    monkeypatch.setattr(alerts, "send_telegram", lambda token, chat, text: got.append(text))
    assert alerts.main(["--live", str(live), "--test"]) == 0
    assert got[0].startswith("Test alert from the daily run") and "came by Telegram" in got[0]

    def broken(token, chat, text):
        raise RuntimeError("Telegram refused the message (HTTP 400): chat not found")

    monkeypatch.setattr(alerts, "send_telegram", broken)
    assert alerts.main(["--live", str(live), "--job", "failure"]) == 1
    assert "::error::Alert not sent. Telegram: Telegram refused" in capsys.readouterr().out


def _gold_live(tmp_path, last, orders=(), trades=(), account=(), paper=None, day=None):
    """The momentum files plus the half-gold book's (wide/gold)."""
    _live(tmp_path, last=last)
    gold = tmp_path / "wide" / "gold"
    gold.mkdir(parents=True)
    status = {
        "data_last_day": day or last,
        "gold": "GOLDBEES",
        "paper": {
            "starts_on": "2026-12-18",
            "first_day": "2026-12-18",
            "last_day": last,
            "capital": 1_000_000.0,
            "value": 1_012_000.0,
            "cash": 9_870.0,
            "return": 0.012,
        }
        | (paper or {}),
    }
    (gold / "status.json").write_text(json.dumps(status))
    _write(gold / "paper" / "orders.csv", list(orders), ORDER_COLS)
    _write(gold / "paper" / "trades.csv", list(trades), TRADE_COLS)
    _write(gold / "paper" / "account.csv", list(account), [*ACCOUNT_COLS[:-1], "momentum"])
    return tmp_path


def test_gold_orders_fills_and_week(tmp_path):
    orders = [
        {"decided": "2026-12-31", "symbol": "RRKABEL", "side": "sell", "shares": 10,
         "price": 1600, "value": 16000, "reason": "left the book: rank 70, below the top 60"},
        {"decided": "2026-12-31", "symbol": "RATNAVEER", "side": "buy", "shares": 105,
         "price": 158, "value": 16590, "reason": "joins the book (rank 7)"},
        {"decided": "2026-12-31", "symbol": "GOLDBEES", "side": "sell", "shares": 120,
         "price": 104.5, "value": 12540, "reason": "back to 50% of the account, at the close"},
    ]  # fmt: skip
    data = alerts.read_live(_gold_live(tmp_path, "2026-12-31", orders=orders))
    text = alerts.gold_orders_message(data, "https://x.github.io/r/")
    assert text.startswith("Momentum + gold: month-end orders")
    assert (
        "Gold, at the close of the next trading day: sell GOLDBEES 120 shares, about ₹12,540 "
        "(back to 50% of the account)." in text
    )
    assert "• Sell: RRKABEL 10" in text and "• Buy: RATNAVEER 105" in text
    assert "fills its rest the morning after" in text
    assert text.endswith("Dashboard: https://x.github.io/r/#gold")
    behind = alerts.read_live(_gold_live(tmp_path / "b", "2026-12-31", orders, day="2026-12-30"))
    assert alerts.gold_orders_message(behind) is None  # the gold files did not reach this day

    trades = [
        {"date": "2027-01-01", "symbol": "RATNAVEER", "side": "buy", "shares": 60, "price": 160.0,
         "value": 9600.0, "cost": 28.8,
         "reason": "joins the book (rank 7); 45 more shares at the next open, after the GOLDBEES sale"},
        {"date": "2027-01-01", "symbol": "GOLDBEES", "side": "sell", "shares": 120, "price": 105.0,
         "value": 12600.0, "cost": 37.8, "reason": "back to 50% of the account, at the close"},
    ]  # fmt: skip
    data = alerts.read_live(_gold_live(tmp_path / "c", "2027-01-01", trades=trades))
    text = alerts.gold_fills_message(data)
    assert text.startswith("Momentum + gold: paper trades today")
    assert "Bought at the open: RATNAVEER 60 at ₹160.00" in text
    assert "Sold at the close: GOLDBEES 120 shares at ₹105.00 (₹12,600)." in text
    assert "The rest of RATNAVEER is bought at the next open, from the gold sale." in text
    assert "₹10,12,000 (+1.2% since 18 Dec 2026), ₹9,870 in cash; costs today ₹67." in text

    rows = [
        _acc("2027-01-15", 1_010_000, 0.0, ew=1_004_000),
        _acc("2027-01-22", 1_030_000, 0.0, ew=1_010_000),
    ]
    gold_rows = [
        {**_acc("2027-01-15", 1_005_000, 0.0), "momentum": 1_010_000},
        {**_acc("2027-01-22", 1_015_050, 0.0), "momentum": 1_030_000},
    ]
    for r in gold_rows:
        r.pop("equal_weight")
    live = _gold_live(tmp_path / "d", "2027-01-22", account=gold_rows)
    _write(live / "wide" / "paper" / "account.csv", rows, ACCOUNT_COLS)
    text = alerts.week_message(alerts.read_live(live))
    assert (
        "Momentum + gold paper account ₹10,15,050: +1.0% this week, +1.5% since it started on "
        "18 Dec 2026 (momentum alone, same days: +3.0%)." in text
    )
