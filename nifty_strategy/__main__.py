"""Command line: ``python -m nifty_strategy [--refresh] [--retune]``."""

from __future__ import annotations

import argparse
import logging

from .config import Config
from .pipeline import run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m nifty_strategy",
                                     description="Run the full study and write results/.")
    parser.add_argument("--refresh", action="store_true", help="download a fresh price snapshot")
    parser.add_argument("--retune", action="store_true",
                        help="run NSGA-II again instead of loading results/nsga2.json")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # failures are logged by .data
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    run(Config(), refresh=args.refresh, retune=args.retune)


if __name__ == "__main__":
    main()
