"""All settings in one place. A run is fully described by this object plus the
price snapshot it used (its SHA-256 is saved with the results)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

# NIFTY 50 tickers used by the first version of the notebook. This is the 2024
# index list, so the backtest still has survivorship bias (see README).
TICKERS: tuple[str, ...] = (
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "KOTAKBANK.NS", "SBIN.NS", "BHARTIARTL.NS", "HDFC.NS",
    "ITC.NS", "LT.NS", "AXISBANK.NS", "HCLTECH.NS", "TECHM.NS",
    "BAJFINANCE.NS", "MARUTI.NS", "ULTRACEMCO.NS", "TITAN.NS",
    "ONGC.NS", "BPCL.NS", "NTPC.NS", "JSWSTEEL.NS", "GRASIM.NS",
    "NESTLEIND.NS", "SUNPHARMA.NS", "BRITANNIA.NS", "WIPRO.NS", "SBILIFE.NS",
    "COALINDIA.NS", "DIVISLAB.NS", "M&M.NS", "TATAMOTORS.NS", "ADANIPORTS.NS",
    "HDFCLIFE.NS", "EICHERMOT.NS", "CIPLA.NS", "UPL.NS",
    "TATASTEEL.NS", "POWERGRID.NS", "VEDL.NS", "TATACONSUM.NS",
    "LTIM.NS", "HINDALCO.NS", "ADANIENT.NS",
)

# Yahoo symbols that changed since the first version: Tata Motors' history now
# sits under TMPV.NS (October 2025 demerger) and LTIMindtree's under LTM.NS.
# HDFC.NS was delisted in July 2023 after merging into HDFC Bank, and Yahoo no
# longer serves its history, so it is reported as failed.
ALIASES: tuple[tuple[str, str], ...] = (("TATAMOTORS.NS", "TMPV.NS"), ("LTIM.NS", "LTM.NS"))

# Default XGBoost settings (what the first version's backtest used).
DEFAULT_PARAMS: dict = {
    "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0,
    "reg_alpha": 0.0, "reg_lambda": 1.0, "gamma": 0.0, "threshold": 0.5, "exit_gap": 0.0,
}

# The first version's stop-loss and target. Done properly (checked against
# each day's low and high) they cut returns, so they are off by default; the
# pipeline still reports their effect.
ORIGINAL_STOP_TARGET = (0.02, 0.04)


@dataclass(frozen=True)
class Config:
    # Price history (Yahoo's end date is exclusive). Same window as before.
    start: str = "2015-01-01"
    end: str = "2024-06-27"
    tickers: tuple[str, ...] = TICKERS
    aliases: tuple[tuple[str, str], ...] = ALIASES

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
    n_jobs: int = -1

    # Trading: decide after the close, buy at the next open, sell at the open
    # after that. Optional stop-loss / target, checked against the entry day's
    # low and high (0 = off; the first version used 0.02 and 0.04).
    stop_loss: float = 0.0
    take_profit: float = 0.0
    # Indian delivery trades pay ~12 bp (buy) and ~10 bp (sell) in statutory
    # charges alone (STT, stamp duty, exchange, SEBI, DP, GST), so 15 bp per
    # side is a realistic floor before any slippage.
    cost_per_side: float = 0.0015

    # NSGA-II (DEAP), same operators as the first version, smaller budget.
    population: int = 32
    generations: int = 15
    crossover_prob: float = 0.85
    mutation_prob: float = 0.15

    # Paths, relative to the repository root.
    data_dir: str = "data"
    results_dir: str = "results"

    def yahoo_symbol(self, ticker: str) -> str:
        return dict(self.aliases).get(ticker, ticker)

    def to_dict(self) -> dict:
        return asdict(self)
