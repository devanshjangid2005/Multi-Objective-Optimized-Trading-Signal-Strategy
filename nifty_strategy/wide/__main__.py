"""Momentum on the 200 most traded NSE stocks, the machine-learned ranking
beside it and the files for the dashboard's stock pages:
python -m nifty_strategy.wide [--out live] [--offline] [--luck]
[--size 300 --skip 200 --cost 0.005] [--capital 1000000]"""

from __future__ import annotations

import argparse
import logging
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import ml
from .archive import wide_dir
from .paper import CAPITAL, momentum_ranks, run_paper
from .report import describe, leaderboard, write_outputs
from .stocks import write_stocks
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
    ranks = momentum_ranks(w, universe)
    paper = run_paper(
        w,
        targets["momentum"],
        capital=args.capital,
        cost=args.cost,
        ranks=ranks,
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
    histories = {"momentum": (ranks, targets["momentum"])}
    if not args.skip:
        try:
            published = ml.read_decisions(args.out / "wide" / "ml" / "decisions.csv")
            res = ml.run(
                w,
                universe,
                runs,
                args.capital,
                args.cost,
                describe(args.size, args.skip),
                published=published,
            )
            ml.write_ml(args.out, w, res, args.cost, describe(args.size, args.skip))
            histories["ml"] = (ml.ml_ranks(res["pred"], universe), res["book"])
            board = ml.leaderboard(res["runs"], describe(args.size, args.skip))
            row = board.loc["ml_ranking"]
            print(
                f"{'ml_ranking':15s} "
                + "  ".join(f"{k} {100 * row[f'{k}_cagr']:5.1f}%" for k, _, _ in ml.ML_PERIODS[:3])
            )
        except Exception as e:  # the momentum files above are written either way
            traceback.print_exc()
            print(f"::warning::The machine-learned ranking was not updated: {e}")
    try:
        write_stocks(args.out, w, histories, wide_dir(ROOT))
    except Exception as e:  # so are the strategies' files
        traceback.print_exc()
        print(f"::warning::The files for the stock pages were not updated: {e}")


if __name__ == "__main__":
    main()
