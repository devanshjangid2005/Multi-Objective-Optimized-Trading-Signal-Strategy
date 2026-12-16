"""Momentum on the 200 most traded NSE stocks, alone and with gold (gold.py):
python -m nifty_strategy.wide [--out live] [--offline] [--luck]
[--size 300 --skip 200 --cost 0.005] [--capital 1000000]"""

from __future__ import annotations

import argparse
import logging
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import gold
from .paper import CAPITAL, momentum_ranks, run_paper
from .report import describe, leaderboard, write_outputs
from .strategy import COST, PERIODS, SIZE, backtest, liquid_universe, load, luck_test, strategies

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--end", help="last day (default: today in India)")
    ap.add_argument(
        "--out", type=Path, default=ROOT / "live", help="write to OUT/wide (default: live/)"
    )
    ap.add_argument("--offline", action="store_true", help="use the cached NSE files only")
    ap.add_argument(
        "--max-minutes",
        type=float,
        help="stop downloading after this long and fail; the next run continues",
    )
    ap.add_argument("--cost", type=float, default=COST, help="cost per side (default 0.003)")
    ap.add_argument("--size", type=int, default=SIZE, help="stocks in the universe (default 200)")
    ap.add_argument(
        "--skip",
        type=int,
        default=0,
        help="leave out the most traded stocks first (200 with --size 300: ranks 201-500)",
    )
    ap.add_argument(
        "--capital", type=float, default=CAPITAL, help="paper account (default 10 lakh rupees)"
    )
    ap.add_argument("--luck", action="store_true", help="run the random-twin luck test")
    ap.add_argument("--draws", type=int, default=1000, help="random twins (default 1000)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    end = (
        args.end or (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).date().isoformat()
    )

    w = load(ROOT, end=end, offline=args.offline, max_minutes=args.max_minutes)
    universe = liquid_universe(w, n=args.size, skip=args.skip)
    targets = strategies(w, universe)
    runs = {name: backtest(w, t, universe, args.cost) for name, t in targets.items()}
    board = leaderboard(runs, args.size, args.skip)
    for name, row in board.iterrows():
        print(
            f"{name:15s} "
            + "  ".join(f"{k} {100 * row[f'{k}_cagr']:5.1f}%" for k, _, _ in PERIODS[:3])
        )
    luck = None
    if args.luck:
        luck = luck_test(w, targets["momentum"], universe, args.cost, draws=args.draws)
        for k, v in luck.items():
            print(
                f"luck {k}: momentum {100 * v['cagr']:.1f}% beat {100 * v['beaten']:.2f}% "
                f"of {len(v['twins'])} random twins"
            )
    paper = run_paper(
        w,
        targets["momentum"],
        capital=args.capital,
        cost=args.cost,
        ranks=momentum_ranks(w, universe),
        universe=describe(args.size, args.skip),
    )
    yardstick = run_paper(
        w, targets["equal_weight"], capital=args.capital, cost=args.cost, whole=False, reserve=0.0
    )
    s = paper.summary
    if s["last_day"]:
        print(
            f"paper account: {s['value']:,.0f} rupees ({100 * s['return']:+.1f}%) on "
            f"{s['last_day']}, {len(paper.orders)} orders for the next open"
        )
    else:
        print(
            f"paper account: starts on {s['starts_on']} with {s['capital']:,.0f} rupees, "
            f"{len(paper.orders)} orders for its first open"
        )
    write_outputs(
        args.out,
        w,
        universe,
        targets,
        runs,
        luck,
        args.cost,
        args.size,
        args.skip,
        paper=paper,
        yardstick=yardstick,
    )
    try:  # the half-gold book; a failure here leaves the momentum files as written
        stocks = describe(args.size, args.skip)
        gold_runs = gold.backtests(w, targets["momentum"], universe, args.cost) | {
            "momentum": runs["momentum"],
            "equal_weight": runs["equal_weight"],
        }
        mix, alone = gold.paper_accounts(
            w,
            targets["momentum"],
            ranks=momentum_ranks(w, universe),
            capital=args.capital,
            cost=args.cost,
            universe=stocks,
        )
        gold.write_gold(args.out, w, targets["momentum"], gold_runs, mix, alone, args.cost, stocks)
        row = gold.leaderboard(gold_runs, stocks).loc["momentum_gold"]
        print(
            f"{'momentum_gold':15s} "
            + "  ".join(f"{k} {100 * row[f'{k}_cagr']:5.1f}%" for k, _, _ in PERIODS[:3])
            + f"  worst fall since 2011 {100 * row['full_max_drawdown']:.1f}%"
        )
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"::warning::The momentum + gold book was not updated: {e!r}")


if __name__ == "__main__":
    main()
