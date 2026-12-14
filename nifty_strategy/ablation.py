"""Does Indian market data help? The same models with and without NSE features.

The NSE features (nse.py: delivery share, stock-futures open interest,
put/call open interest, and FII and client positions in index derivatives)
are added to the 27 price features, and nothing else changes: the same rows,
the same walk-forward windows, the same default settings, no tuning. Any
difference in the results then comes from the extra data alone.

* Daily model (model.py): accuracy and AUC of next-day direction, and the
  after-cost backtest, with 27 price features against 27 + NSE features.
* Weekly ranking (ranking.py): rank IC and the after-cost book, with the 27
  ranked price features against 27 + the per-stock NSE features (the
  market-wide ones are the same for every stock on a date, so they cannot
  rank stocks).

Only rows with every NSE feature are used, in both arms, so the comparison
is like for like (it drops the days before a stock entered F&O trading).
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.metrics import roc_auc_score

from .backtest import backtest, summarize
from .config import DEFAULT_PARAMS, Config
from .features import FEATURES
from .model import predict_windows, prepare_windows
from .nse import NSE_FEATURES, NSE_STOCK_FEATURES, add_nse_features
from .ranking import run_ranking_study

log = logging.getLogger(__name__)


def _daily_report(preds: pd.DataFrame, cfg: Config) -> dict:
    daily = backtest(preds, cfg.cost_per_side)
    s = summarize(daily, preds)
    return {
        "rows": int(len(preds)),
        "accuracy": s["accuracy"],
        "always_up_accuracy": s["always_up_accuracy"],
        "auc": float(roc_auc_score(preds["label"], preds["prob_up"])),
        "strategy": s["strategy"],
        "strategy_before_costs": s["strategy_before_costs"],
        "benchmark": s["benchmark"],
        "turnover_per_year": s["turnover_per_year"],
    }


def nse_comparison(data: pd.DataFrame, prices: pd.DataFrame, feats: pd.DataFrame,
                   cfg: Config) -> dict:
    """Default settings with and without the NSE features, on the same rows.

    ``data`` is the modelling table (member rows), ``prices`` the cleaned
    prices and ``feats`` the output of nse.build_nse_features. Results are
    reported for the whole walk-forward and for the test period alone.
    """
    rows = add_nse_features(data, feats).dropna(subset=NSE_FEATURES).reset_index(drop=True)
    test_start = pd.Timestamp(cfg.test_start)
    out = {"rows_used": int(len(rows)), "rows_without_nse_data": int(len(data) - len(rows)),
           "features": {"nse": list(NSE_FEATURES), "nse_per_stock": list(NSE_STOCK_FEATURES)},
           "daily_model": {}, "weekly_ranking": {}}

    for name, features in (("price_features", FEATURES),
                           ("price_and_nse_features", [*FEATURES, *NSE_FEATURES])):
        windows = prepare_windows(rows, cfg, features=features)
        preds = predict_windows(rows, windows, cfg, DEFAULT_PARAMS)
        out["daily_model"][name] = {
            "pca_components": sorted({w.n_components for w in windows}),
            "full_period": _daily_report(preds, cfg),
            "test": _daily_report(preds[preds["window"] >= test_start], cfg),
        }

    for name, features in (("price_features", FEATURES),
                           ("price_and_nse_features", [*FEATURES, *NSE_STOCK_FEATURES])):
        study = run_ranking_study(prices, rows, cfg, features=features)
        out["weekly_ranking"][name] = {k: study["default"][k] for k in ("full_period", "test")
                                       if k in study["default"]}

    d, r = out["daily_model"], out["weekly_ranking"]
    log.info("NSE comparison, daily model, full period: AUC %.4f -> %.4f, after costs %.2fx -> %.2fx",
             d["price_features"]["full_period"]["auc"],
             d["price_and_nse_features"]["full_period"]["auc"],
             d["price_features"]["full_period"]["strategy"]["final_multiple"],
             d["price_and_nse_features"]["full_period"]["strategy"]["final_multiple"])
    log.info("NSE comparison, weekly ranking, full period: rank IC %.4f -> %.4f, after costs "
             "%.2fx -> %.2fx", r["price_features"]["full_period"]["rank_ic"],
             r["price_and_nse_features"]["full_period"]["rank_ic"],
             r["price_features"]["full_period"]["strategy"]["final_multiple"],
             r["price_and_nse_features"]["full_period"]["strategy"]["final_multiple"])
    return out
