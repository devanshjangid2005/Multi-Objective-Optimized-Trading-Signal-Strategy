"""Daily news counts and tone per stock from GDELT's DOC 2.0 API, 2017 onward.

python research/news_history.py PART PARTS OUT.csv [QUERIES.csv]

Reads QUERIES.csv (symbol, query; research/queries.csv by default) and fetches rows
PART, PART + PARTS, ...
For each search: the daily number of matching articles (with GDELT's total for the
day) and their average tone. GDELT asks for at most one request every 5 seconds, so
requests here start at least 10 seconds apart and back off on refusals.
"""

import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.gdeltproject.org/api/v2/doc/doc"
START, END = "20170101000000", "20261231000000"
GAP = 10.0
_last = [0.0]


def get(query, mode):
    params = {"query": query, "mode": mode, "startdatetime": START, "enddatetime": END, "format": "json"}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(1, 9):
        wait = _last[0] + GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "news-history-research/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r:
                text = r.read().decode("utf-8", "replace")
            data = json.loads(text) if text.strip() else {}
            series = data.get("timeline") or []
            return series[0]["data"] if series else []
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError) as e:
            print(f"  {mode} attempt {attempt}: {e}", flush=True)
            time.sleep(30 * attempt)
    return None


def main(part, parts, out, queries="research/queries.csv"):
    with open(queries, newline="") as fh:
        rows = list(csv.DictReader(fh))[part::parts]
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["symbol", "date", "articles", "all_articles", "tone"])
        for k, row in enumerate(rows, 1):
            vol = get(row["query"], "timelinevolraw")
            tone = get(row["query"], "timelinetone")
            if vol is None or tone is None:
                print(f"{k}/{len(rows)} {row['symbol']}: FAILED", flush=True)
                w.writerow([row["symbol"], "FAILED", "", "", ""])
                continue
            tones = {x["date"][:8]: x["value"] for x in tone}
            for x in vol:
                d = x["date"][:8]
                w.writerow([row["symbol"], d, x["value"], x.get("norm", ""), tones.get(d, "")])
            fh.flush()
            print(f"{k}/{len(rows)} {row['symbol']}: {sum(x['value'] for x in vol)} articles", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:5])
