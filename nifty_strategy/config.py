"""All settings in one place. A run is fully described by this object plus the
price snapshot it used (its SHA-256 is saved with the results)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .universe import symbols_between, to_ticker

# The research period. Yahoo's end date is exclusive.
STUDY_START, STUDY_END = "2015-01-01", "2024-06-27"

# Every stock that was in the NIFTY 50 at any time in the research period. Each
# day only the members in force that day are traded (see universe.py), so the
# backtest has no survivorship bias from using today's list.
TICKERS: tuple[str, ...] = tuple(to_ticker(s) for s in symbols_between(STUDY_START, STUDY_END))

# Yahoo symbols that have changed: Tata Motors' history now sits under TMPV.NS
# (October 2025 demerger), LTIMindtree's under LTM.NS, Bharti Infratel's under
# INDUSTOWER.NS (merger with Indus Towers) and Indiabulls Housing Finance's
# under SAMMAANCAP.NS (renamed Sammaan Capital). Yahoo serves no history for
# HDFC (merged into HDFC Bank in 2023), Cairn India (merged into Vedanta in
# 2017), IDFC (merged into IDFC First Bank) and Tata Motors DVR (cancelled in
# 2024); they are reported as failed and their member-days are counted.
ALIASES: tuple[tuple[str, str], ...] = (
    ("TATAMOTORS.NS", "TMPV.NS"), ("LTIM.NS", "LTM.NS"),
    ("INFRATEL.NS", "INDUSTOWER.NS"), ("IBULHSGFIN.NS", "SAMMAANCAP.NS"),
)

# Index series from Yahoo: the NIFTY 50 price index (no dividends) and India VIX.
MARKET_SYMBOLS: tuple[str, ...] = ("^NSEI", "^INDIAVIX")

# XGBoost's standard settings and a plain 0.5 threshold: the untuned baseline.
DEFAULT_PARAMS: dict = {
    "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0,
    "reg_alpha": 0.0, "reg_lambda": 1.0, "gamma": 0.0, "threshold": 0.5, "exit_gap": 0.0,
}

# A -2% stop-loss and +4% target, checked against each day's low and high.
# They cut returns in testing, so they are off by default; the pipeline still
# reports their effect on the baseline.
STOP_TARGET_VARIANT = (0.02, 0.04)


@dataclass(frozen=True)
class Config:
    # Price history (Yahoo's end date is exclusive).
    start: str = STUDY_START
    end: str = STUDY_END
    tickers: tuple[str, ...] = TICKERS
    aliases: tuple[tuple[str, str], ...] = ALIASES
    market_symbols: tuple[str, ...] = MARKET_SYMBOLS
    # Dividend adjustment. "yahoo": Yahoo's adjusted prices. "local": Yahoo's
    # unadjusted (split-adjusted) prices and dividends, adjusted in data.py
    # with the same factors. Yahoo's adjusted prices differ in about the
    # seventh significant digit from one download to the next, which is enough
    # to break exact ties (an unchanged close, an open at the previous close)
    # in some indicators; locally adjusted prices are the same on every
    # download. The study's snapshot uses Yahoo's; the lab adjusts locally.
    adjust: str = "yahoo"
    # Trade only the stocks in the index on each date (False: every ticker
    # with data, e.g. for synthetic test data).
    point_in_time: bool = True

    # Walk-forward: train on the previous 12 months, retrain every quarter.
    train_months: int = 12
    retrain_months: int = 3

    # Time-ordered split. NSGA-II only ever sees the validation period; the
    # test period is used once, at the end, for the chosen settings.
    validation_start: str = "2017-01-01"
    test_start: str = "2021-01-01"

    # Model: MinMaxScaler -> PCA (95% of variance) -> XGBoost, refit per window.
    pca_variance: float = 0.95
    n_estimators: int = 100
    seed: int = 42
    # XGBoost threads per model. One thread builds the same trees on any
    # machine; speed comes from scoring NSGA-II candidates in parallel
    # processes instead (``workers``; 0 = one per CPU core).
    n_jobs: int = 1
    workers: int = 0

    # Trading: decide after the close, buy at the next open, sell at the open
    # after that. Optional stop-loss / target, checked against the entry day's
    # low and high (0 = off).
    stop_loss: float = 0.0
    take_profit: float = 0.0
    # Indian delivery trades pay ~12 bp (buy) and ~10 bp (sell) in statutory
    # charges alone (STT, stamp duty, exchange, SEBI, DP, GST), so 15 bp per
    # side is a realistic floor before any slippage.
    cost_per_side: float = 0.0015

    # NSGA-II (DEAP): blend crossover, polynomial mutation, NSGA-II selection.
    population: int = 32
    generations: int = 15
    crossover_prob: float = 0.85
    mutation_prob: float = 0.15
    # The pick from the Pareto front is the highest Calmar ratio among the
    # profitable candidates that are at least this much invested on average.
    # Without a floor a setting that almost never buys wins, because a tiny
    # gain over a tiny drawdown is a huge ratio.
    min_exposure: float = 0.10
    # Rolling re-tuning: each test year is tuned on the quarters just before
    # it (16 = four years; the first year gets what exists).
    rolling_years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024)
    rolling_quarters: int = 16

    # Simple rules and the luck test used as yardsticks.
    sma_days: int = 200
    luck_draws: int = 1000

    # Paths, relative to the repository root.
    data_dir: str = "data"
    results_dir: str = "results"

    def yahoo_symbol(self, ticker: str) -> str:
        return dict(self.aliases).get(ticker, ticker)

    def to_dict(self) -> dict:
        return asdict(self)
