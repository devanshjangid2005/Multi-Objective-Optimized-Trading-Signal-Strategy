"""The whole study in one call, used by the notebook and the command line.

1. Corrected version of the first notebook's backtest: default XGBoost,
   retrained every quarter from mid-2016 to mid-2024.
2. NSGA-II tunes XGBoost and the threshold on 2017-2020 (validation) only.
3. The chosen settings are tested once on 2021 to mid-2024, which the
   tuning never saw, next to the default settings and the benchmark.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from .backtest import backtest, summarize
from .config import DEFAULT_PARAMS, ORIGINAL_STOP_TARGET, Config
from .data import load_prices
from .features import build_features
from .labels import make_labels
from .model import build_dataset, predict_windows, prepare_windows, window_table
from .tuning import run_nsga2, score

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "deap", "yfinance", "matplotlib"]


def versions() -> dict:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def git_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True,
                              capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_dataset(cfg: Config, root: Path = ROOT, refresh: bool = False):
    """Prices -> features + labels, joined into one modelling table."""
    prices, quality = load_prices(cfg, root, refresh=refresh)
    features, feat_info = build_features(prices)
    data = build_dataset(features, make_labels(prices))
    quality["warmup_rows_dropped"] = feat_info["warmup_rows_dropped"]
    log.info("Dataset: %d rows, %d stocks, %s to %s", len(data), data["ticker"].nunique(),
             data["date"].min().date(), data["date"].max().date())
    return data, quality


def evaluate(preds: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    daily = backtest(preds, cfg.cost_per_side, cfg.stop_loss, cfg.take_profit)
    return daily, summarize(daily, preds)


def run(cfg: Config | None = None, root: Path = ROOT, refresh: bool = False,
        retune: bool = False, make_charts: bool = True) -> dict:
    cfg = cfg or Config()
    data, quality = load_dataset(cfg, root, refresh)
    out = root / cfg.results_dir
    out.mkdir(parents=True, exist_ok=True)

    # Scaler + PCA fit once per quarter (training data only), shared below.
    windows = prepare_windows(data, cfg)
    val_windows = [w for w in windows if cfg.validation_start <= str(w.start.date()) < cfg.test_start]
    test_windows = [w for w in windows if str(w.start.date()) >= cfg.test_start]

    # 1. The first version's backtest, corrected (default settings, all quarters).
    base_preds = predict_windows(data, windows, cfg, DEFAULT_PARAMS)
    base_daily, baseline = evaluate(base_preds, cfg)
    stop_daily = backtest(base_preds, cfg.cost_per_side, *ORIGINAL_STOP_TARGET)
    with_stops = summarize(stop_daily, base_preds)
    baseline["with_original_stop_target"] = {
        k: with_stops[k] for k in ("strategy", "strategy_before_costs", "turnover_per_year",
                                   "cost_per_year", "early_exits_share")}

    # 2. NSGA-II on the validation period only (cached in results/nsga2.json).
    tuning_path = out / "nsga2.json"
    if tuning_path.exists() and not retune:
        tuning = json.loads(tuning_path.read_text())
        log.info("Loaded the saved NSGA-II search from %s/nsga2.json (use --retune to run it again)",
                 cfg.results_dir)
    else:
        tuning = run_nsga2(data, val_windows, cfg)
        tuning["default_on_validation"] = score(data, val_windows, cfg, DEFAULT_PARAMS)
        tuning_path.write_text(json.dumps(tuning, indent=1) + "\n")
    chosen = tuning["chosen"]["params"]

    # 3. One final test on data the tuning never saw.
    tuned_preds = predict_windows(data, test_windows, cfg, chosen)
    tuned_daily, tuned = evaluate(tuned_preds, cfg)
    default_test_preds = base_preds[base_preds["window"] >= pd.Timestamp(cfg.test_start)]
    default_daily, default_test = evaluate(default_test_preds, cfg)

    results = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": git_commit(root),
        "config": cfg.to_dict(),
        "data": {k: quality.get(k) for k in (
            "sha256", "downloaded_at_utc", "yfinance_version", "failed", "aliases",
            "late_listings", "rows", "first_date", "last_date", "large_moves")},
        "stocks_used": len(quality["tickers_with_data"]),
        "baseline_full_period": baseline,
        "baseline_windows": window_table(base_preds, windows).to_dict(orient="records"),
        "nsga2": {k: tuning[k] for k in ("chosen", "selection_rule", "evaluations", "population",
                                         "generations", "seconds", "validation_windows")},
        "default_on_validation": tuning.get("default_on_validation"),
        "test_tuned": tuned,
        "test_default": default_test,
        "test_windows_tuned": window_table(tuned_preds, test_windows).to_dict(orient="records"),
        "versions": versions(),
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=str) + "\n")

    if make_charts:
        import matplotlib.pyplot as plt

        from .plots import equity_chart, pareto_chart

        n = results["stocks_used"]
        figs = [
            equity_chart(
                {"Strategy after costs": base_daily["net"],
                 "Equal-weight buy and hold (no costs)": base_daily["benchmark"],
                 "Strategy before costs": base_daily["gross"]},
                "Corrected backtest of the original model, 2016 to 2024",
                f"Default XGBoost retrained every quarter on {n} NIFTY 50 stocks; buy at the next "
                f"open, sell at the open after; {cfg.cost_per_side * 1e4:g} bp per side",
                out / "equity_full_period.png"),
            equity_chart(
                {"NSGA-II tuned": tuned_daily["net"],
                 "Equal-weight buy and hold (no costs)": tuned_daily["benchmark"],
                 "Default settings": default_daily["net"]},
                "Final test on unseen data, 2021 to 2024",
                "Settings chosen by NSGA-II on 2017-2020 only, tested once; strategies after costs",
                out / "equity_test_period.png"),
            pareto_chart(tuning, tuning.get("default_on_validation"), out / "pareto_front.png"),
        ]
        for fig in figs:
            plt.close(fig)

    b, t = baseline, tuned
    log.info("Full period: strategy %.2fx (Sharpe %.2f, max DD %.1f%%) vs buy and hold %.2fx "
             "(Sharpe %.2f, max DD %.1f%%); accuracy %.3f vs always-up %.3f",
             b["strategy"]["final_multiple"], b["strategy"]["sharpe"], b["strategy"]["max_drawdown"] * 100,
             b["benchmark"]["final_multiple"], b["benchmark"]["sharpe"], b["benchmark"]["max_drawdown"] * 100,
             b["accuracy"], b["always_up_accuracy"])
    log.info("Test period: tuned %.2fx (Sharpe %.2f), default %.2fx (Sharpe %.2f), buy and hold %.2fx "
             "(Sharpe %.2f)", t["strategy"]["final_multiple"], t["strategy"]["sharpe"],
             default_test["strategy"]["final_multiple"], default_test["strategy"]["sharpe"],
             t["benchmark"]["final_multiple"], t["benchmark"]["sharpe"])
    return results
