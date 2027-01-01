"""Alerts from the daily run, by Telegram and email.

    python -m nifty_strategy.alerts --live live [--previous-day D] [--lab-code N]
        [--wide success|failure|skipped] [--job success|failure|cancelled]
        [--run-url URL] [--dashboard URL] [--test] [--dry-run]

What it sends, about the momentum book and its paper account (wide/paper),
and the machine-learned ranking's paper account (wide/ml/paper):

* orders: the paper accounts' orders for the next open, on the evening a
  month-end review is decided;
* fills: the trades the paper accounts made at the day's open;
* fall: the paper account has fallen 10%, 15%, 20%, ... below its high
  (once per step, each time it gets there);
* week: on Fridays, the week against equal weight (and the machine-learned
  ranking's week), and in a month's last week what the review would trade if
  the month ended that day;
* news: serious headlines about a stock a paper account holds, the first
  time the daily news step finds them (wide/news; the accounts do not trade
  on news);
* failure: a part of the daily run failed, with a link to the run.

Messages about a trading day go out only when the momentum results moved to
a new day (``--previous-day`` is the day published before this run), so a
rerun does not repeat them. A headline is new only once, so the news alert
does not repeat either.

Channels: Telegram when TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set;
email when ALERT_EMAIL_TO, SMTP_USER and SMTP_PASSWORD are set (SMTP_HOST,
default smtp.gmail.com, and SMTP_PORT, default 465). ALERTS picks the kinds,
for example "orders,fills,failure" (default: all). Every message is also
printed and, on GitHub, added to the run's summary page. Only Python's
standard library is used, so alerts work even if the requirements failed to
install.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import smtplib
import ssl
import sys
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

KINDS = ("orders", "fills", "fall", "week", "news", "failure")
IST = timezone(timedelta(hours=5, minutes=30))
FALL_STEPS = 0.10, 0.05  # the first step, then every 5% further
TELEGRAM_LIMIT = 4000  # characters per message (Telegram allows 4096)
NEWS_FRESH_HOURS = 6  # the news step's file is this run's if it is younger than this
NEWS_MAX = 10  # headlines in one news alert


# --------------------------------------------------------------------------
# Numbers and dates in words
# --------------------------------------------------------------------------


def inr(x: float, paise: bool = False) -> str:
    """Rupees with Indian digit groups: 1234567.8 -> "₹12,34,568"."""
    rounded = round(abs(x), 2 if paise else 0)
    whole, _, frac = (f"{rounded:.2f}" if paise else f"{rounded:.0f}").partition(".")
    head, groups = whole[:-3], [whole[-3:]]
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    sign = "-" if x < 0 and rounded else ""
    return sign + "₹" + ",".join(groups) + (f".{frac}" if frac else "")


def shares(n) -> str:
    n = int(float(n))
    return f"{n} share" if n == 1 else f"{n} shares"


def pct(x: float, plus: bool = True) -> str:
    return f"{100 * x:+.1f}%" if plus else f"{100 * x:.1f}%"


def day(d: str | date, weekday: bool = False) -> str:
    """ "2026-12-04" -> "4 Dec 2026" (or "Fri 4 Dec 2026")."""
    d = date.fromisoformat(str(d)[:10])
    return (f"{d:%a} " if weekday else "") + f"{d.day} {d:%b %Y}"


def last_weekday_of_month(d: date) -> date:
    nxt = date(d.year + d.month // 12, d.month % 12 + 1, 1)
    end = nxt - timedelta(days=1)
    while end.weekday() >= 5:
        end -= timedelta(days=1)
    return end


# --------------------------------------------------------------------------
# The published files
# --------------------------------------------------------------------------


def _csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_live(live: Path) -> dict:
    """What the alerts need from the daily run's output folder."""
    live = Path(live)
    wide = live / "wide"
    status = (
        json.loads((wide / "status.json").read_text()) if (wide / "status.json").exists() else {}
    )
    board = {r["strategy"]: r for r in _csv(wide / "leaderboard.csv")}
    ml = wide / "ml"
    try:  # the news step's file; without it, the other alerts still go out
        news = json.loads((wide / "news" / "latest.json").read_text())
    except (OSError, ValueError):
        news = {}
    return {
        "news": news,
        "status": status,
        "board": board,
        "account": _csv(wide / "paper" / "account.csv"),
        "trades": _csv(wide / "paper" / "trades.csv"),
        "orders": _csv(wide / "paper" / "orders.csv"),
        "ml": {
            "status": (
                json.loads((ml / "status.json").read_text())
                if (ml / "status.json").exists()
                else {}
            ),
            "account": _csv(ml / "paper" / "account.csv"),
            "trades": _csv(ml / "paper" / "trades.csv"),
            "orders": _csv(ml / "paper" / "orders.csv"),
        },
    }


# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------


def _footer(dashboard: str | None, anchor: str = "") -> list[str]:
    return ["", f"Dashboard: {dashboard}{anchor}"] if dashboard else []


def _list(rows: list[dict], price: bool) -> str:
    return ", ".join(
        f"{r['symbol']} {int(float(r['shares']))}"
        + (f" at {inr(float(r['price']), paise=True)}" if price else "")
        for r in rows
    )


def _detail(reason: str) -> str:
    """ "joins the book (rank 7)" -> "rank 7"."""
    return reason.split("(", 1)[1].rstrip(")") if "(" in reason else reason


def orders_message(data: dict, dashboard: str | None = None) -> str | None:
    """The orders made at the last close, if they were made on the last day."""
    paper, orders = data["status"].get("paper") or {}, data["orders"]
    last = data["status"].get("data_last_day")
    if not orders or not paper or orders[0]["decided"] != last:
        return None
    start = not paper.get("last_day")
    sells = [o for o in orders if o["side"] == "sell"]
    buys = [o for o in orders if o["side"] == "buy"]
    out_ = [o for o in sells if o["reason"].startswith("left")]
    new = [o for o in buys if not o["reason"].startswith("back")]
    resize_sells = [o for o in sells if o not in out_]
    resize_buys = [o for o in buys if o not in new]
    if start:
        lines = [
            "Momentum: the paper account's first orders",
            "",
            f"The paper account starts with {inr(paper['capital'])} at the open of "
            f"{day(paper['starts_on'])}, buying the book decided on "
            f"{day(data['status'].get('book_decided_on', last))}, sized at the closing prices "
            f"of {day(last)}:",
        ]
    else:
        lines = [
            "Momentum: month-end orders for the next open",
            "",
            f"The book was reviewed at the close of {day(last)}. Orders for the paper account "
            f"({inr(paper['value'])}), sized at today's closing prices:",
        ]
    if out_:
        lines += ["", "Sell all"]
        lines += [f"• {o['symbol']} {shares(o['shares'])} ({o['reason']})" for o in out_]
    if new:
        lines += ["", "Buy" if start else "Buy new"]
        lines += [
            f"• {o['symbol']} {shares(o['shares'])}, about {inr(float(o['value']))} "
            f"({_detail(o['reason'])})"
            for o in new
        ]
    if resize_sells or resize_buys:
        lines += ["", "Back to an equal share"]
        if resize_sells:
            lines.append(f"• Sell: {_list(resize_sells, price=False)}")
        if resize_buys:
            lines.append(f"• Buy: {_list(resize_buys, price=False)}")
    lines += ["", "The paper account fills them at the open" + (", sells first." if sells else ".")]
    return "\n".join(lines + _footer(dashboard, "#paper"))


def fills_message(data: dict, dashboard: str | None = None) -> str | None:
    """The trades made at the last day's open."""
    last = data["status"].get("data_last_day")
    paper = data["status"].get("paper") or {}
    today = [t for t in data["trades"] if t["date"] == last]
    if not today or not paper:
        return None
    sells = [t for t in today if t["side"] == "sell"]
    buys = [t for t in today if t["side"] == "buy"]
    sold = sum(float(t["value"]) for t in sells)
    bought = sum(float(t["value"]) for t in buys)
    costs = sum(float(t["cost"]) for t in today)
    first = paper.get("first_day") == last
    title = (
        "Momentum: the paper account bought its first book"
        if first
        else "Momentum: paper trades at today's open"
    )
    parts = []
    if sells:
        parts.append(f"sold shares of {len(sells)} stocks for {inr(sold)}")
    if buys:
        parts.append(
            f"bought shares of {len(buys)} for {inr(bought)}"
            if sells
            else f"bought shares of {len(buys)} stocks for {inr(bought)}"
        )
    lines = [
        title,
        "",
        f"At the open of {day(last)} the paper account {' and '.join(parts)} (costs {inr(costs)}).",
    ]
    if sells:
        lines += ["", f"Sold: {_list(sells, price=True)}"]
    if buys:
        lines += ["", f"Bought: {_list(buys, price=True)}"]
    cut = [t["symbol"] for t in buys if "not enough cash" in t["reason"]]
    if cut:
        lines += ["", f"Cut for lack of cash: {', '.join(cut)}."]
    lines += [
        "",
        f"At the close: {inr(paper['value'])} ({pct(paper['return'])} since "
        f"{day(paper['first_day'])}), {inr(paper['cash'])} in cash.",
    ]
    return "\n".join(lines + _footer(dashboard, "#paper"))


def _fall_step(drawdown: float) -> int:
    first, step = FALL_STEPS
    fall = -drawdown
    return 0 if fall < first - 1e-12 else 1 + int((fall - first) / step + 1e-9)


def fall_message(data: dict, dashboard: str | None = None) -> str | None:
    """A message when the paper account's fall from its high reaches a new step."""
    acc = data["account"]
    if not acc or acc[-1]["date"] != data["status"].get("data_last_day"):
        return None
    now = float(acc[-1]["drawdown"])
    before = float(acc[-2]["drawdown"]) if len(acc) > 1 else 0.0
    step = _fall_step(now)
    if step <= _fall_step(before):
        return None
    first, size = FALL_STEPS
    level = first + (step - 1) * size
    paper = data["status"].get("paper") or {}
    capital = float(paper.get("capital", 0) or 0)
    peak = max(acc, key=lambda r: float(r["value"]))
    peak_value, peak_day = float(peak["value"]), peak["date"]
    if capital > peak_value:
        peak_value, peak_day = capital, paper.get("first_day") or peak_day
    lines = [
        f"Momentum: the paper account is {100 * level:.0f}% below its high",
        "",
        f"{inr(float(acc[-1]['value']))} at the close of {day(acc[-1]['date'])}, "
        f"{pct(-now, plus=False)} below its high of {inr(peak_value)} ({day(peak_day)}).",
    ]
    worst = data["board"].get("momentum", {}).get("since_2021_max_drawdown")
    if worst:
        lines += [
            "",
            "For scale: the backtest's worst fall since 2021 was "
            f"{pct(-float(worst), plus=False)}. The rule has no stop-loss; this is a heads-up, "
            "not an order.",
        ]
    return "\n".join(lines + _footer(dashboard, "#paper"))


def week_message(data: dict, dashboard: str | None = None) -> str | None:
    """A summary on the evening of a Friday's data."""
    status, acc = data["status"], data["account"]
    last = status.get("data_last_day")
    if not last or date.fromisoformat(last).weekday() != 4 or not acc or acc[-1]["date"] != last:
        return None
    paper = status.get("paper") or {}
    capital = float(paper.get("capital") or acc[0]["value"])
    monday = date.fromisoformat(last) - timedelta(days=4)
    before = [r for r in acc if date.fromisoformat(r["date"]) < monday]
    base = before[-1] if before else None
    now = acc[-1]

    def change(col: str) -> tuple[float, float] | None:
        if not now.get(col):
            return None
        v = float(now[col])
        start = float(base[col]) if base and base.get(col) else capital
        return v / start - 1, v / capital - 1

    lines = [f"Momentum: week to {day(last, weekday=True)}", ""]
    mine = change("value")
    started = day(paper.get("first_day") or acc[0]["date"])
    lines.append(
        f"Paper account {inr(float(now['value']))}: {pct(mine[0])} this week, "
        f"{pct(mine[1])} since it started on {started}."
    )
    ew = change("equal_weight")
    if ew:
        lines.append(
            f"Equal weight of {status.get('universe', 'the universe')}, same terms: "
            f"{pct(ew[0])} this week, {pct(ew[1])} since then."
        )
    lines.append(
        f"Cash {inr(float(now['cash']))}; worst fall so far "
        f"{pct(-min(float(r['drawdown']) for r in acc), plus=False)}."
    )
    if data.get("ml"):
        m = ml_week_line(data)
        if m:
            lines += ["", m]
    review = last_weekday_of_month(date.fromisoformat(last))
    if review.isoformat() == last:
        lines += [
            "",
            "Today's close was the month-end review: the orders came in a message of their own.",
        ]
    else:
        lines += ["", f"Next review: the close of {day(review, weekday=True)}."]
        if (review - date.fromisoformat(last)).days <= 7:
            sells = status.get("sells_if_month_ended_today") or []
            buys = status.get("buys_if_month_ended_today") or []
            lines.append(
                f"If the month ended today: sell {', '.join(sells) or 'nothing'}; "
                f"buy {', '.join(buys) or 'nothing'}."
            )
    return "\n".join(lines + _footer(dashboard))


def _ml(data: dict) -> tuple[dict, dict]:
    """The machine-learned ranking's status and its paper account's summary,
    when its files are as recent as the momentum book's."""
    m = data.get("ml") or {}
    st = m.get("status") or {}
    if not st or st.get("data_last_day") != data["status"].get("data_last_day"):
        return {}, {}
    return st, st.get("paper") or {}


def ml_orders_message(data: dict, dashboard: str | None = None) -> str | None:
    """The machine-learned ranking's paper orders made at the last close."""
    st, paper = _ml(data)
    orders = data["ml"]["orders"] if st else []
    last = st.get("data_last_day")
    if not orders or not paper or orders[0]["decided"] != last:
        return None
    start = not paper.get("last_day")
    if start:
        lines = [
            "ML ranking: the paper account's first orders",
            "",
            f"The machine-learned ranking's paper account starts with {inr(paper['capital'])} at "
            f"the open of {day(paper['starts_on'])}, sized at the closing prices of {day(last)}:",
        ]
    else:
        lines = [
            "ML ranking: month-end orders",
            "",
            f"Orders for the machine-learned ranking's paper account ({inr(paper['value'])}) at "
            "the next open, sized at today's closing prices:",
        ]
    sells = [o for o in orders if o["side"] == "sell"]
    buys = [o for o in orders if o["side"] == "buy"]
    if sells:
        lines.append(f"• Sell: {_list(sells, price=False)}")
    if buys:
        lines.append(f"• Buy: {_list(buys, price=False)}")
    return "\n".join(lines + _footer(dashboard, "#ml"))


def ml_fills_message(data: dict, dashboard: str | None = None) -> str | None:
    """The machine-learned ranking's paper trades at the last day's open."""
    st, paper = _ml(data)
    last = st.get("data_last_day")
    today = [t for t in data["ml"]["trades"] if t["date"] == last] if st else []
    if not today or not paper:
        return None
    first = paper.get("first_day") == last
    lines = [
        "ML ranking: the paper account's first trades"
        if first
        else "ML ranking: paper trades today",
        "",
    ]
    sells = [t for t in today if t["side"] == "sell"]
    buys = [t for t in today if t["side"] == "buy"]
    if sells:
        lines.append(f"Sold at the open: {_list(sells, price=True)}")
    if buys:
        lines.append(f"Bought at the open: {_list(buys, price=True)}")
    costs = sum(float(t["cost"]) for t in today)
    lines += [
        "",
        f"At the close: {inr(paper['value'])} ({pct(paper['return'])} since "
        f"{day(paper['first_day'])}), {inr(paper['cash'])} in cash; costs today {inr(costs)}.",
    ]
    return "\n".join(lines + _footer(dashboard, "#ml"))


def ml_week_line(data: dict) -> str | None:
    """One line on the machine-learned ranking's paper account for the Friday
    summary."""
    st, paper = _ml(data)
    acc = data["ml"]["account"] if st else []
    last = data["status"].get("data_last_day")
    if not acc or acc[-1]["date"] != last:
        return None
    capital = float(paper.get("capital") or acc[0]["value"])
    monday = date.fromisoformat(last) - timedelta(days=4)
    before = [r for r in acc if date.fromisoformat(r["date"]) < monday]
    start = float(before[-1]["value"]) if before else capital
    now = float(acc[-1]["value"])
    line = (
        f"ML ranking paper account {inr(now)}: {pct(now / start - 1)} this week, "
        f"{pct(now / capital - 1)} since it started on {day(paper.get('first_day') or acc[0]['date'])}"
    )
    if acc[-1].get("equal_weight"):
        line += f" (equal weight, same days: {pct(float(acc[-1]['equal_weight']) / capital - 1)})"
    return line + "."


def news_message(
    data: dict, dashboard: str | None = None, now: datetime | None = None
) -> str | None:
    """Serious news about the paper accounts' holdings that this run's news
    step found for the first time: one line a story, with how many reports
    told it."""
    news = data.get("news") or {}
    now = now or datetime.now(timezone.utc)
    try:
        run_at = datetime.fromisoformat(str(news.get("run_at", "")).replace("Z", "+00:00"))
    except ValueError:
        return None
    if now - run_at > timedelta(hours=NEWS_FRESH_HOURS):
        return None  # the news step did not run this time: its headlines went out before
    new = set(news.get("new") or [])
    found = []
    for symbol, entry in (news.get("stocks") or {}).items():
        accounts = entry.get("held_by") or []
        for item in entry.get("items") or []:
            # a story's serious news goes out once: on the day it first turns serious
            fresh = item["fresh"] if "fresh" in item else item.get("id") in new
            if accounts and item.get("serious") and fresh:
                found.append((symbol, accounts, item))
    if not found:
        return None
    found.sort(key=lambda x: x[2].get("at", ""), reverse=True)
    names = {"momentum": "momentum", "ml": "ML"}
    lines = ["News: serious headlines on paper holdings", ""]
    for symbol, accounts, item in found[:NEWS_MAX]:
        who = " and ".join(names.get(a, a) for a in accounts)
        when = day(item["at"][:10]) if item.get("at") else ""
        src = ", ".join(x for x in (item.get("src"), when) if x)
        n = int(item.get("n") or 1)
        if n > 1:
            src = ", ".join(x for x in (src, f"{n} reports") if x)
        lines.append(
            f"• {symbol} ({who} paper account{'s' if len(accounts) > 1 else ''}): "
            f"{item.get('t', '')}" + (f" ({src})" if src else "")
        )
        if item.get("url"):
            lines.append(f"  {item['url']}")
    if len(found) > NEWS_MAX:
        lines.append(f"• and {len(found) - NEWS_MAX} more on the dashboard")
    tagger = news.get("tagger") or "rules"
    lines += [
        "",
        ("Tagged by word rules" if tagger == "rules" else f"Tagged by Claude ({tagger})")
        + "; the paper accounts do not trade on news.",
    ]
    return "\n".join(lines + _footer(dashboard, f"#paper/{found[0][0]}"))


def failure_message(
    lab_code: str | None,
    wide: str | None,
    job: str | None,
    run_url: str | None,
    today: date,
    news: str | None = None,
) -> str | None:
    """What failed in the daily run, if anything did."""
    notes = []
    if lab_code not in (None, "", "0", "4"):
        if lab_code == "3":
            notes.append(
                "The NIFTY 50 list on NSE Indices no longer matches nifty_strategy/universe.py: "
                "add the change to CHANGES there."
            )
        else:
            notes.append(f"The NIFTY 50 lab failed (exit code {lab_code}).")
    if wide == "failure":
        notes.append(
            "The momentum run on NSE's files failed: its book, ranking and paper account "
            "were not updated."
        )
    if news == "failure":
        notes.append("The news step failed: the dashboard keeps the news it found last time.")
    if job == "cancelled":
        notes.append("The run was stopped before it finished (time limit or cancelled).")
    elif job == "failure" and not notes:
        notes.append("A step of the daily run failed.")
    if not notes:
        return None
    lines = [f"Daily run: something failed ({day(today)})", ""]
    lines += [f"• {n}" for n in notes]
    if run_url:
        lines += ["", f"Details: {run_url}"]
    return "\n".join(lines)


def test_message(data: dict, channels: list[str], dashboard: str | None = None) -> str:
    paper = data["status"].get("paper") or {}
    lines = [
        "Test alert from the daily run",
        "",
        f"Alerts work: this came by {' and '.join(channels) or 'no channel (printed only)'}.",
    ]
    if paper.get("last_day"):
        lines.append(
            f"Paper account on {day(paper['last_day'])}: {inr(paper['value'])} "
            f"({pct(paper['return'])} since {day(paper['first_day'])})."
        )
    elif paper:
        lines.append(
            f"The paper account starts with {inr(paper['capital'])} on {day(paper['starts_on'])}."
        )
    return "\n".join(lines + _footer(dashboard))


def build(args, data: dict, kinds: set[str]) -> list[tuple[str, str]]:
    """(kind, text) for every message due, in the order they should arrive."""
    out = []
    today = datetime.now(IST).date()
    if "failure" in kinds:
        m = failure_message(
            args.lab_code, args.wide, args.job, args.run_url, today, getattr(args, "news", None)
        )
        if m:
            out.append(("failure", m))
    last = data["status"].get("data_last_day")
    fresh = (
        bool(last)
        and args.wide in (None, "", "success")
        and (not args.previous_day or last > args.previous_day)
    )
    if fresh:
        for kind, make in (
            ("fills", fills_message),
            ("fills", ml_fills_message),
            ("orders", orders_message),
            ("orders", ml_orders_message),
            ("fall", fall_message),
            ("week", week_message),
        ):
            if kind in kinds:
                try:
                    m = make(data, args.dashboard)
                except (KeyError, ValueError, IndexError) as e:
                    print(f"could not write the {kind} message: {e!r}", file=sys.stderr)
                    continue
                if m:
                    out.append((kind, m))
    if "news" in kinds:  # whether or not the momentum results moved
        try:
            m = news_message(data, args.dashboard)
        except (KeyError, ValueError, TypeError, AttributeError) as e:
            print(f"could not write the news message: {e!r}", file=sys.stderr)
            m = None
        if m:
            out.append(("news", m))
    return out


# --------------------------------------------------------------------------
# Sending
# --------------------------------------------------------------------------


def _chunks(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Split a message at line ends into parts of at most ``limit`` characters."""
    parts, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(line[:limit])
            line = line[limit:]
        if cur and len(cur) + 1 + len(line) > limit:
            parts.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur.strip():
        parts.append(cur)
    return parts


def send_telegram(token: str, chat_id: str, text: str, timeout: float = 20) -> None:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for part in _chunks(text):
        body = json.dumps(
            {"chat_id": chat_id, "text": part, "link_preview_options": {"is_disabled": True}}
        ).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                reply = json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:  # the URL holds the token: never print it
            detail = e.read().decode(errors="replace")[:200]
            raise RuntimeError(f"Telegram refused the message (HTTP {e.code}): {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise RuntimeError(f"Telegram could not be reached: {e.__class__.__name__}") from None
        if not reply.get("ok"):
            raise RuntimeError(f"Telegram refused the message: {reply.get('description')}")


def send_email(cfg: dict, subject: str, text: str, timeout: float = 30) -> None:
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, cfg["user"], cfg["to"]
    msg.set_content(text)
    context = ssl.create_default_context()
    if int(cfg["port"]) == 465:
        with smtplib.SMTP_SSL(cfg["host"], 465, context=context, timeout=timeout) as s:
            s.login(cfg["user"], cfg["password"])
            s.send_message(msg)
    else:
        with smtplib.SMTP(cfg["host"], int(cfg["port"]), timeout=timeout) as s:
            s.starttls(context=context)
            s.login(cfg["user"], cfg["password"])
            s.send_message(msg)


def channels_from_env(env=os.environ) -> dict:
    out = {}
    if env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID"):
        out["Telegram"] = {"token": env["TELEGRAM_BOT_TOKEN"], "chat": env["TELEGRAM_CHAT_ID"]}
    if env.get("ALERT_EMAIL_TO") and env.get("SMTP_USER") and env.get("SMTP_PASSWORD"):
        out["email"] = {
            "to": env["ALERT_EMAIL_TO"],
            "user": env["SMTP_USER"],
            "password": env["SMTP_PASSWORD"],
            "host": env.get("SMTP_HOST") or "smtp.gmail.com",
            "port": env.get("SMTP_PORT") or "465",
        }
    return out


def deliver(messages: list[tuple[str, str]], channels: dict) -> list[str]:
    """Send every message by every channel; returns the errors."""
    errors = []
    for name, cfg in channels.items():
        for _, text in messages:
            try:
                if name == "Telegram":
                    send_telegram(cfg["token"], cfg["chat"], text)
                else:
                    subject, _, body = text.partition("\n")
                    send_email(cfg, subject, body.strip() or subject)
            except (RuntimeError, OSError, smtplib.SMTPException) as e:
                errors.append(f"{name}: {e}")
                break  # one report per channel
    return errors


def _summary_page(messages: list[tuple[str, str]], sent_by: list[str]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write("## Alerts\n\n")
        if not messages:
            f.write("Nothing to send today.\n")
        else:
            how = " and ".join(sent_by) if sent_by else "no channel set up, so only shown here"
            f.write(f"Sent by {how}.\n\n")
        for _, text in messages:
            title, _, body = text.partition("\n")
            f.write(f"### {title}\n\n" + "  \n".join(body.strip().split("\n")) + "\n\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Send the daily run's alerts.")
    ap.add_argument("--live", type=Path, default=Path("live"), help="the run's output folder")
    ap.add_argument("--previous-day", help="momentum data day published before this run")
    ap.add_argument("--lab-code", help="the NIFTY 50 lab's exit code")
    ap.add_argument("--wide", help="outcome of the momentum step (success, failure, skipped)")
    ap.add_argument("--job", help="status of the job so far (success, failure, cancelled)")
    ap.add_argument("--news", help="outcome of the news step (success, failure, skipped)")
    ap.add_argument("--run-url", help="link to the run")
    ap.add_argument("--dashboard", help="link to the dashboard")
    ap.add_argument("--test", action="store_true", help="send a test message")
    ap.add_argument("--dry-run", action="store_true", help="print, do not send")
    args = ap.parse_args(argv)
    if not args.dashboard and os.environ.get("GITHUB_REPOSITORY"):
        owner, _, repo = os.environ["GITHUB_REPOSITORY"].partition("/")
        args.dashboard = f"https://{owner.lower()}.github.io/{repo}/"
    wanted = os.environ.get("ALERTS", "").strip()
    kinds = {k.strip() for k in wanted.split(",") if k.strip()} if wanted else set(KINDS)
    unknown = kinds - set(KINDS)
    if unknown:
        print(f"ALERTS names unknown kinds {sorted(unknown)}; known: {', '.join(KINDS)}")
    try:
        data = read_live(args.live)
    except (OSError, ValueError) as e:  # a broken run may leave no files: still report it
        print(f"could not read {args.live}: {e!r}", file=sys.stderr)
        data = {
            "status": {},
            "board": {},
            "account": [],
            "trades": [],
            "orders": [],
            "ml": {},
            "news": {},
        }
    channels = {} if args.dry_run else channels_from_env()
    if args.test:
        messages = [("test", test_message(data, list(channels), args.dashboard))]
    else:
        messages = build(args, data, kinds)
    for _, text in messages:
        print(text, end="\n\n")
    if not messages:
        print("No alerts today.")
    if not channels and not args.dry_run:
        print("No alert channel is set up (see the README's Alerts section); printed only.")
        if args.test:
            print(
                "::error::No alert channel is set up: add the secrets TELEGRAM_BOT_TOKEN and "
                "TELEGRAM_CHAT_ID (or the email ones) under Settings > Secrets and variables > "
                "Actions."
            )
            return 1
    errors = deliver(messages, channels) if messages else []
    _summary_page(messages, [c for c in channels if not any(e.startswith(c) for e in errors)])
    for e in errors:
        print(f"::error::Alert not sent. {e}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
