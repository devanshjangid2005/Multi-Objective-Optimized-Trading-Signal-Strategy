"""The whole study in one call, used by the notebook and the command line.

Every step trades only the stocks that were in the NIFTY 50 on each date.

1. Baseline: XGBoost with standard settings, retrained every quarter from
   mid-2016 to mid-2024.
2. NSGA-II tunes XGBoost and the threshold on 2017-2020 (validation) only.
3. The chosen settings are tested once on 2021 to mid-2024, which the
   tuning never saw, next to the default settings and the benchmark.
4. Yardsticks on the same days: a 200-day trend rule per stock, the same
   rule on the whole market, and the NIFTY 50 index itself.
5. Luck test: the tuned strategy against random strategies that are
   invested as often and trade as often.
6. Rolling re-tuning: NSGA-II again before every year from 2020, each time on
   up to four years just before it, with that year as its unseen test.
7. Survivorship check: today's index list against the real members.
8. Weekly ranking: each week hold the stocks the model ranks highest, tuned
   by the same NSGA-II on 2017-2020 and tested once on 2021 to mid-2024.
9. Indian market data: the daily model and the weekly ranking with and
   without NSE delivery, open-interest and participant features (only when
   the NSE files have been downloaded with ``python -m nifty_strategy.nse``).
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

from .ablation import nse_comparison
from .backtest import backtest, summarize
from .config import DEFAULT_PARAMS, STOP_TARGET_VARIANT, Config
from .data import load_market, load_prices
from .features import build_features
from .labels import make_labels
from .luck import luck_test
from .model import build_dataset, predict_windows, prepare_windows, window_table
from .nse import build_nse_features
from .ranking import run_ranking_study, search_ranking
from .rules import compare, survivorship_check
from .tuning import predict_rolling, rolling_nsga2, run_nsga2, score
from .universe import coverage, member_mask

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "threadpoolctl", "deap", "yfinance",
            "requests", "matplotlib"]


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
    """Prices -> features + labels, joined into one modelling table.

    Features use each stock's whole price history (they only look backwards),
    then only the rows of stocks in the index on that date are kept when
    ``cfg.point_in_time`` is on. ``quality["prices"]`` keeps the cleaned prices
    for the yardsticks.
    """
    prices, quality = load_prices(cfg, root, refresh=refresh)
    features, feat_info = build_features(prices)
    data = build_dataset(features, make_labels(prices))
    quality["warmup_rows_dropped"] = feat_info["warmup_rows_dropped"]
    if cfg.point_in_time:
        data = data[member_mask(data["date"], data["ticker"])].reset_index(drop=True)
    quality["prices"] = prices
    log.info("Dataset: %d rows, %d stocks, %s to %s", len(data), data["ticker"].nunique(),
             data["date"].min().date(), data["date"].max().date())
    return data, quality


def evaluate(preds: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    daily = backtest(preds, cfg.cost_per_side, cfg.stop_loss, cfg.take_profit)
    return daily, summarize(daily, preds)


# Settings that change what an NSGA-II search finds or picks (the number of
# processes and threads does not).
SEARCH_SETTINGS = ("start", "end", "tickers", "aliases", "point_in_time", "train_months",
                   "retrain_months", "validation_start", "test_start", "pca_variance",
                   "n_estimators", "seed", "stop_loss", "take_profit", "cost_per_side",
                   "population", "generations", "crossover_prob", "mutation_prob",
                   "min_exposure")


def search_inputs(cfg: Config, quality: dict, extra: tuple[str, ...] = ()) -> dict:
    """The price snapshot and settings a saved search was made with."""
    settings = {k: v for k, v in cfg.to_dict().items() if k in SEARCH_SETTINGS + extra}
    return json.loads(json.dumps({"prices_sha256": quality.get("sha256"), "settings": settings}))


def _load_or_run(path: Path, retune: bool, run_search, what: str, inputs: dict,
                 allow_other_data: bool = False) -> dict:
    """A saved search from ``path``, or a new one (saved there) if missing.

    A saved search made with other data or settings is refused, not reused,
    unless ``allow_other_data``: then its chosen settings are used as they
    are, with a warning. That is for a fresh price download (Yahoo
    re-adjusts old prices after every dividend), e.g. in Colab.
    """
    if path.exists() and not retune:
        saved = json.loads(path.read_text())
        if saved.get("made_with") != inputs:
            if not allow_other_data:
                raise RuntimeError(f"{path} was made with other data or settings; "
                                   "run with --retune to search again")
            log.warning("%s was made with another price snapshot or settings; using its chosen "
                        "settings as they are", path.name)
        log.info("Loaded the saved %s from %s (use --retune to run it again)", what, path.name)
        return saved
    result = {**run_search(), "made_with": inputs}
    path.write_text(json.dumps(result, indent=1) + "\n")
    return result


def _without_series(d: dict) -> dict:
    return {k: v for k, v in d.items() if not isinstance(v, pd.Series)}


def run(cfg: Config | None = None, root: Path = ROOT, refresh: bool = False,
        retune: bool = False, make_charts: bool = True, allow_other_data: bool = False) -> dict:
    cfg = cfg or Config()
    data, quality = load_dataset(cfg, root, refresh)
    prices = quality.pop("prices")
    market = load_market(cfg, root, refresh=refresh)
    out = root / cfg.results_dir
    out.mkdir(parents=True, exist_ok=True)

    # Scaler + PCA fit once per quarter (training data only), shared below.
    windows = prepare_windows(data, cfg)
    val_windows = [w for w in windows if cfg.validation_start <= str(w.start.date()) < cfg.test_start]
    test_windows = [w for w in windows if str(w.start.date()) >= cfg.test_start]

    # Member-days of the traded period with no row (failed downloads, data gaps).
    if cfg.point_in_time:
        calendar = pd.DatetimeIndex(prices["date"].drop_duplicates().sort_values())
        traded = calendar[(calendar >= windows[0].start) & (calendar <= data["date"].max())]
        quality["membership"] = coverage(traded, data)

    # 1. Baseline: default settings, every quarter.
    base_preds = predict_windows(data, windows, cfg, DEFAULT_PARAMS)
    base_daily, baseline = evaluate(base_preds, cfg)
    stop_daily = backtest(base_preds, cfg.cost_per_side, *STOP_TARGET_VARIANT)
    with_stops = summarize(stop_daily, base_preds)
    baseline["with_stop_target"] = {
        k: with_stops[k] for k in ("strategy", "strategy_before_costs", "turnover_per_year",
                                   "cost_per_year", "early_exits_share")}

    # 2. NSGA-II on the validation period only (cached in results/nsga2.json).
    def search():
        result = run_nsga2(data, val_windows, cfg)
        result["default_on_validation"] = score(data, val_windows, cfg, DEFAULT_PARAMS)
        return result

    tuning = _load_or_run(out / "nsga2.json", retune, search, "NSGA-II search",
                          search_inputs(cfg, quality), allow_other_data)
    chosen = tuning["chosen"]["params"]

    # 3. One final test on data the tuning never saw.
    tuned_preds = predict_windows(data, test_windows, cfg, chosen)
    tuned_daily, tuned = evaluate(tuned_preds, cfg)
    default_test_preds = base_preds[base_preds["window"] >= pd.Timestamp(cfg.test_start)]
    default_daily, default_test = evaluate(default_test_preds, cfg)

    # 4. Yardsticks on the same days and member rows.
    rules_full = compare(prices, market, base_preds, cfg.cost_per_side, cfg.sma_days)
    rules_test = compare(prices, market, tuned_preds, cfg.cost_per_side, cfg.sma_days)

    # 5. Luck test of the tuned strategy on the test period.
    luck = [luck_test(tuned_preds, cfg.cost_per_side, cfg.luck_draws, cfg.seed, variant)
            for variant in ("common", "independent")]

    # 6. Rolling re-tuning (cached in results/nsga2_rolling.json). The search
    # whose validation quarters match one year's is reused, not repeated.
    rolling = _load_or_run(out / "nsga2_rolling.json", retune,
                           lambda: rolling_nsga2(data, windows, cfg, reuse=[tuning]),
                           "rolling NSGA-II searches",
                           search_inputs(cfg, quality, ("rolling_years", "rolling_quarters")),
                           allow_other_data)
    rolling_preds = predict_rolling(data, windows, cfg, rolling)
    rolling_daily, rolling_summary = evaluate(rolling_preds, cfg)
    first_rolling = rolling_preds["date"].min()
    rolling_default_preds = base_preds[base_preds["date"] >= first_rolling]
    rolling_default_daily, rolling_default = evaluate(rolling_default_preds, cfg)
    rules_rolling = compare(prices, market, rolling_preds, cfg.cost_per_side, cfg.sma_days)
    rolling_luck = luck_test(rolling_preds, cfg.cost_per_side, cfg.luck_draws, cfg.seed, "common")

    # 7. Survivorship check over the baseline's days (NIFTY 50 universe only).
    survivorship = survivorship_check(prices, base_daily.index) if cfg.point_in_time else None

    # 8. Weekly ranking (cached search in results/nsga2_ranking.json).
    ranking_search = _load_or_run(out / "nsga2_ranking.json", retune,
                                  lambda: search_ranking(prices, data, cfg),
                                  "ranking NSGA-II search", search_inputs(cfg, quality),
                                  allow_other_data)
    ranking = run_ranking_study(prices, data, cfg, tuning=ranking_search)
    ranking_curves = ranking.pop("curves")
    for key in ("holdings", "config"):
        ranking.pop(key)

    # 9. Indian market data from NSE, when it has been downloaded.
    nse_result = None
    try:
        feats, nse_metas = build_nse_features(cfg, root, calendar=prices["date"])
    except FileNotFoundError as err:
        log.warning("Skipping the NSE comparison: %s", err)
    else:
        nse_result = nse_comparison(data, prices, feats, cfg)
        nse_result["data"] = {kind: {k: meta.get(k) for k in ("sha256", "days_found", "days_missing",
                                                               "found_span")}
                              for kind, meta in nse_metas.items()}

    results = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": git_commit(root),
        "config": cfg.to_dict(),
        "data": {k: quality.get(k) for k in (
            "sha256", "downloaded_at_utc", "yfinance_version", "failed", "aliases",
            "late_listings", "rows", "first_date", "last_date", "large_moves")},
        "market_data_sha256": market.attrs.get("sha256"),
        "membership": quality.get("membership"),
        "stocks_used": int(data["ticker"].nunique()),
        "baseline_full_period": baseline,
        "baseline_windows": window_table(base_preds, windows).to_dict(orient="records"),
        "nsga2": {k: tuning[k] for k in ("chosen", "selection_rule", "evaluations", "population",
                                         "generations", "seconds", "validation_windows")},
        "default_on_validation": tuning.get("default_on_validation"),
        "test_tuned": tuned,
        "test_default": default_test,
        "test_windows_tuned": window_table(tuned_preds, test_windows).to_dict(orient="records"),
        "rules_full_period": {k: _without_series(v) for k, v in rules_full.items()},
        "rules_test_period": {k: _without_series(v) for k, v in rules_test.items()},
        "luck_test_tuned": [{k: v for k, v in t.items() if k != "random_final_multiples"}
                            for t in luck],
        "rolling": {
            "years": [{k: y[k] for k in ("year", "validation_windows", "test_windows", "chosen",
                                         "selection_rule", "evaluations", "seconds")}
                      for y in rolling["years"]],
            "tuned": rolling_summary,
            "default": rolling_default,
            "rules": {k: _without_series(v) for k, v in rules_rolling.items()},
            "luck_test": {k: v for k, v in rolling_luck.items() if k != "random_final_multiples"},
        },
        "survivorship": survivorship,
        "ranking": ranking,
        "nse_comparison": nse_result,
        "versions": versions(),
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    (out / "luck_test.json").write_text(json.dumps({"tuned_test_period": luck,
                                                    "rolling": rolling_luck}) + "\n")

    if make_charts:
        import matplotlib.pyplot as plt

        from .plots import equity_chart, luck_chart, pareto_chart

        n = results["stocks_used"]
        bp = cfg.cost_per_side * 1e4
        figs = [
            equity_chart(
                {"Strategy after costs": base_daily["net"],
                 "Equal-weight buy and hold (no costs)": base_daily["benchmark"],
                 "Strategy before costs": base_daily["gross"]},
                "Walk-forward backtest with default settings, 2016 to 2024",
                f"Default XGBoost retrained every quarter on the stocks in the NIFTY 50 each day "
                f"({n} in all); next-open trades, {bp:g} bp per side",
                out / "equity_full_period.png"),
            equity_chart(
                {"NSGA-II tuned": tuned_daily["net"],
                 "Equal-weight buy and hold (no costs)": tuned_daily["benchmark"],
                 "Default settings": default_daily["net"],
                 "Market trend rule (NIFTY above its 200-day average)":
                     rules_test["market_trend_rule"]["daily_net"]},
                "Final test on unseen data, 2021 to 2024",
                "Settings chosen by NSGA-II on 2017-2020 only, tested once; strategies after costs",
                out / "equity_test_period.png"),
            pareto_chart(tuning, tuning.get("default_on_validation"), out / "pareto_front.png",
                         cfg.min_exposure),
            equity_chart(
                {"NSGA-II re-tuned every year": rolling_daily["net"],
                 "Equal-weight buy and hold (no costs)": rolling_daily["benchmark"],
                 "Default settings": rolling_default_daily["net"],
                 "Market trend rule (NIFTY above its 200-day average)":
                     rules_rolling["market_trend_rule"]["daily_net"]},
                f"Re-tuned every year, tested on {first_rolling.year} to 2024",
                f"Each year's settings chosen by NSGA-II on up to {cfg.rolling_quarters} quarters "
                f"before it; strategies after {bp:g} bp per side",
                out / "equity_rolling.png"),
            luck_chart(luck, "Tuned strategy against random strategies, 2021 to 2024",
                       out / "luck_test.png"),
        ]
        if "tuned_test" in ranking_curves:
            chosen_rank = ranking["tuned"]["params"]
            figs.append(equity_chart(
                {"Weekly ranking, NSGA-II tuned": ranking_curves["tuned_test"]["net"],
                 "Equal weight of all members (no costs)": ranking_curves["tuned_test"]["benchmark"],
                 "Weekly top 10, default settings": ranking_curves["default_test"]["net"]},
                "Weekly ranking strategy on unseen data, 2021 to 2024",
                f"Each week hold the {chosen_rank['top_k']} stocks ranked highest (buffer "
                f"{chosen_rank['buffer']}); settings chosen by NSGA-II on 2017-2020; strategies "
                f"after {bp:g} bp per side",
                out / "equity_ranking.png"))
        for fig in figs:
            plt.close(fig)

    b, t = baseline, tuned
    log.info("Full period: strategy %.2fx (Sharpe %.2f, max DD %.1f%%) vs buy and hold %.2fx "
             "(Sharpe %.2f, max DD %.1f%%); accuracy %.3f vs always-up %.3f",
             b["strategy"]["final_multiple"], b["strategy"]["sharpe"], b["strategy"]["max_drawdown"] * 100,
             b["benchmark"]["final_multiple"], b["benchmark"]["sharpe"], b["benchmark"]["max_drawdown"] * 100,
             b["accuracy"], b["always_up_accuracy"])
    log.info("Test period: tuned %.2fx (Sharpe %.2f), default %.2fx (Sharpe %.2f), buy and hold %.2fx "
             "(Sharpe %.2f), market trend rule %.2fx, NIFTY 50 %.2fx; luck percentile %.0f (common), "
             "%.0f (independent)", t["strategy"]["final_multiple"], t["strategy"]["sharpe"],
             default_test["strategy"]["final_multiple"], default_test["strategy"]["sharpe"],
             t["benchmark"]["final_multiple"], t["benchmark"]["sharpe"],
             rules_test["market_trend_rule"]["strategy"]["final_multiple"],
             rules_test["nifty50_price_index"]["strategy"]["final_multiple"],
             luck[0]["percentile"], luck[1]["percentile"])
    log.info("Rolling %s to %s: re-tuned %.2fx, default %.2fx, buy and hold %.2fx, luck "
             "percentile %.0f", rolling_summary["strategy"]["first_day"],
             rolling_summary["strategy"]["last_day"], rolling_summary["strategy"]["final_multiple"],
             rolling_default["strategy"]["final_multiple"],
             rolling_summary["benchmark"]["final_multiple"], rolling_luck["percentile"])
    if ranking["tuned"]:
        rt, rb = ranking["tuned"]["test"]["strategy"], ranking["tuned"]["test"]["benchmark"]
        log.info("Weekly ranking, test period: tuned %.2fx (Sharpe %.2f, max DD %.1f%%) vs equal "
                 "weight %.2fx; default %.2fx", rt["final_multiple"], rt["sharpe"],
                 rt["max_drawdown"] * 100, rb["final_multiple"],
                 ranking["default"]["test"]["strategy"]["final_multiple"])
    if survivorship:
        log.info("Survivorship: the June 2024 list bought and held %.2fx, the real members %.2fx",
                 survivorship["june_2024_list"]["final_multiple"],
                 survivorship["point_in_time_members"]["final_multiple"])
    return results
