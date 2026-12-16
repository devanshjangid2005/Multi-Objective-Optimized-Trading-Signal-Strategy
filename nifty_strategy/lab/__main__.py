"""Command line: ``python -m nifty_strategy.lab [--date YYYY-MM-DD] [--out DIR]``.

Downloads prices up to the date (default: today in India after 18:00 IST,
when the day's prices are final, else yesterday), scores every
member, backtests every strategy and writes today's ranking, the leaderboard
and charts to ``--out``. Exits with status 3 when NSE Indices' current list
differs from the index members in nifty_strategy/universe.py, and with status
4, writing nothing, when the prices end before the ranking already in
``--out`` (Yahoo sometimes leaves the last day empty for a few hours).

``--luck NAME[,NAME]`` runs the luck test (luck.py) for those strategies
instead and writes luck.json to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from .luck import luck_test
from .report import (
    check_members,
    company_names,
    leaderboard,
    official_list,
    ranking_table,
    run_all,
    write_outputs,
)
from .scores import ROOT, build_lab, live_config
from .strategies import STRATEGIES

log = logging.getLogger("nifty_strategy.lab")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nifty_strategy.lab",
                                     description="Rank the NIFTY 50 and run the strategy lab.")
    parser.add_argument("--date", help="last day to load (default: today in India after 18:00 "
                                       "IST, else yesterday)")
    parser.add_argument("--out", default=str(ROOT / "live"), help="output folder (default: live/)")
    parser.add_argument("--offline", action="store_true", help="use the saved price snapshot only")
    parser.add_argument("--refresh", action="store_true", help="download prices again")
    parser.add_argument("--strategies", help="comma-separated strategy names (default: all)")
    parser.add_argument("--list", action="store_true", help="list the strategies and exit")
    parser.add_argument("--no-check", action="store_true",
                        help="skip the check against NSE Indices' current list")
    parser.add_argument("--no-charts", action="store_true", help="skip the charts")
    parser.add_argument("--retries", type=int, default=3,
                        help="download attempts before giving up (default: 3)")
    parser.add_argument("--luck", help="comma-separated strategies to run the luck test on")
    parser.add_argument("--draws", type=int, default=200,
                        help="random twins per strategy in the luck test (default: 200)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("yfinance", "matplotlib", "nifty_strategy.ranking"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.list:
        for s in STRATEGIES.values():
            print(f"{s.name:24s} {s.title}{'  [tuned on 2017-2020]' if s.tuned else ''}")
        return 0
    names = args.strategies.split(",") if args.strategies else None
    lucky = args.luck.split(",") if args.luck else []
    unknown = [n for n in (names or []) + lucky if n not in STRATEGIES]
    if unknown:
        parser.error(f"unknown strategies: {', '.join(unknown)} (see --list)")

    cfg = live_config(args.date)
    for attempt in range(1, max(args.retries, 1) + 1):
        try:
            lab = build_lab(cfg, refresh=args.refresh, offline=args.offline)
            break
        except (RuntimeError, OSError, ValueError) as err:
            if args.offline or attempt >= args.retries:
                raise
            log.warning("Loading prices failed (%s); trying again in a minute", err)
            time.sleep(60)
    if lucky:
        return _luck(lab, lucky, args.draws, Path(args.out))
    published = _published_day(Path(args.out))
    if published is not None and published > lab.dates[-1]:
        log.error("Prices end on %s, before the ranking for %s already in %s; keeping it. Yahoo "
                  "has probably not filled in the last day yet.", lab.dates[-1].date(),
                  published.date(), args.out)
        return 4
    runs = run_all(lab, names)
    board = leaderboard(lab, runs)
    official = None if args.no_check else official_list()
    check = check_members(lab, official) if not args.no_check else {"status": "skipped"}
    table = ranking_table(lab, company_names(official))
    write_outputs(Path(args.out), lab, runs, board, table, check, charts=not args.no_charts)

    top = ", ".join(table["symbol"].head(10))
    log.info("Ranking for %s written to %s; model's top 10: %s", lab.dates[-1].date(), args.out,
             top)
    if check["status"] == "mismatch":
        log.error("NSE Indices' list differs from the lab's: in NSE's list only %s; in the lab's "
                  "only %s. Add the change to CHANGES in nifty_strategy/universe.py.",
                  check["in_nse_list_only"], check["in_lab_only"])
        return 3
    return 0


def _published_day(out: Path) -> pd.Timestamp | None:
    """The ranking date in ``out/status.json``, if there is one."""
    try:
        return pd.Timestamp(json.loads((out / "status.json").read_text())["ranking_date"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _luck(lab, names: list[str], draws: int, out: Path) -> int:
    """Print and save the luck test of each strategy."""
    results = {}
    for name in names:
        res = luck_test(lab, name, draws=draws)
        results[name] = {key: {"cagr": r["cagr"], "percentile": r["percentile"],
                               "twins_median": float(sorted(r["twins"])[len(r["twins"]) // 2]),
                               "draws": len(r["twins"])}
                         for key, r in res.items()}
        for key, r in results[name].items():
            print(f"{name:22s} {key:12s} CAGR {r['cagr']:7.1%}  random twins' median "
                  f"{r['twins_median']:7.1%}  beat {r['percentile']:5.0%} of {draws}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "luck.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
