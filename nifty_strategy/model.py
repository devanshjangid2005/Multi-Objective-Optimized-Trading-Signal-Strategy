"""Walk-forward model: MinMaxScaler -> PCA -> XGBoost, refit every quarter.

For each test quarter the scaler and PCA are fit on the previous 12 months
only, then XGBoost is fit on those transformed rows and predicts the quarter.
Rows are never shuffled, nothing is fit on the full history, and training rows
whose label is only known after the quarter starts are purged.

The scaler and PCA do not depend on XGBoost's settings, so each window's
transformed matrices are computed once (``prepare_windows``) and reused by
every NSGA-II candidate; only XGBoost is refit per candidate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from .config import Config
from .features import FEATURES

log = logging.getLogger(__name__)

XGB_KEYS = ("max_depth", "learning_rate", "subsample", "colsample_bytree",
            "reg_alpha", "reg_lambda", "gamma")


def build_dataset(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Join features to labels and keep rows whose label is known."""
    ds = features.merge(labels, on=["date", "ticker"], how="inner", validate="one_to_one")
    ds = ds[ds["label"].notna()]
    return ds.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)


@dataclass
class Window:
    start: pd.Timestamp          # first day of the test quarter
    X_train: np.ndarray          # scaled + PCA-transformed training rows
    y_train: np.ndarray
    X_test: np.ndarray
    test_rows: np.ndarray        # positions of the test rows in the dataset
    n_components: int
    last_train_label_end: pd.Timestamp


def window_starts(dates: pd.Series, cfg: Config, first: str | None = None,
                  last: str | None = None) -> list[pd.Timestamp]:
    """Quarter starts (Jan/Apr/Jul/Oct for a 3-month retrain) that have a full
    training window behind them, optionally limited to [first, last)."""
    earliest = dates.min() + pd.DateOffset(months=cfg.train_months)
    months = pd.date_range(earliest.normalize(), dates.max(), freq="MS")
    starts = [m for m in months if (m.month - 1) % cfg.retrain_months == 0]
    if first is not None:
        starts = [s for s in starts if s >= pd.Timestamp(first)]
    if last is not None:
        starts = [s for s in starts if s < pd.Timestamp(last)]
    return starts


def prepare_windows(data: pd.DataFrame, cfg: Config, first: str | None = None,
                    last: str | None = None, min_train: int = 500, min_test: int = 100,
                    features: list[str] | None = None) -> list[Window]:
    """Split ``data`` (sorted by date) into walk-forward windows and fit the
    scaler and PCA inside each training window. ``features`` defaults to the
    27 price features."""
    X = data[list(features or FEATURES)].to_numpy(dtype="float64")
    y = data["label"].to_numpy(dtype="int64")
    dates, label_end = data["date"], data["label_end"]
    last_ts = pd.Timestamp(last) if last is not None else None

    windows = []
    for start in window_starts(dates, cfg, first, last):
        end = start + pd.DateOffset(months=cfg.retrain_months)
        if last_ts is not None:
            end = min(end, last_ts)
        train = ((dates >= start - pd.DateOffset(months=cfg.train_months)) & (dates < start)
                 & (label_end < start)).to_numpy()
        test = ((dates >= start) & (dates < end)).to_numpy()
        if train.sum() < min_train or test.sum() < min_test:
            log.info("Window %s skipped: %d train rows, %d test rows",
                     start.date(), train.sum(), test.sum())
            continue
        prep = make_pipeline(MinMaxScaler(),
                             PCA(n_components=cfg.pca_variance, svd_solver="full"))
        X_train = prep.fit_transform(X[train])
        windows.append(Window(
            start=start, X_train=X_train, y_train=y[train], X_test=prep.transform(X[test]),
            test_rows=np.flatnonzero(test), n_components=int(prep[-1].n_components_),
            last_train_label_end=label_end[train].max()))
    if not windows:
        raise RuntimeError("no walk-forward window had enough data")
    return windows


def make_xgb(cfg: Config, params: dict):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=cfg.n_estimators, max_depth=int(params["max_depth"]),
        learning_rate=params["learning_rate"], subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"], reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"], gamma=params["gamma"], eval_metric="logloss",
        tree_method="hist", random_state=cfg.seed, n_jobs=cfg.n_jobs, verbosity=0)


def predict_windows(data: pd.DataFrame, windows: list[Window], cfg: Config,
                    params: dict) -> pd.DataFrame:
    """Fit XGBoost in every window and return out-of-sample predictions."""
    parts = []
    for w in windows:
        model = make_xgb(cfg, params).fit(w.X_train, w.y_train)
        rows = data.iloc[w.test_rows]
        part = rows[["date", "ticker", "fwd_ret", "entry_low", "entry_high", "label"]].copy()
        part["prob_up"] = model.predict_proba(w.X_test)[:, 1]
        part["window"] = w.start
        parts.append(part)
    preds = pd.concat(parts, ignore_index=True)
    preds["entry"] = float(params["threshold"])
    preds["exit"] = float(params["threshold"] - params.get("exit_gap", 0.0))
    preds["signal"] = make_signals(preds)
    return preds


def make_signals(preds: pd.DataFrame, entry: float | None = None,
                 exit_: float | None = None) -> pd.Series:
    """Long/flat signal per ticker with an entry and an exit level.

    Go long when the probability rises above ``entry``; once long, stay long
    until it falls below ``exit_``. With ``exit_ == entry`` this is a plain
    threshold rule. A gap between the two stops the position flipping every
    day on noise, which is what costs punish.

    The levels default to the per-row ``entry`` and ``exit`` columns, so
    predictions made with different settings (one per re-tuned year) can be
    chained. State carries across retraining windows and settings, as a real
    position would, but resets when a stock misses a trading day of the panel
    (it left the index, or has no data), because the backtest sells it then.
    """
    flat = preds.reset_index(drop=True)
    order = flat.sort_values(["ticker", "date"], kind="mergesort").index.to_numpy()
    prob = flat["prob_up"].to_numpy()[order]
    ticker = flat["ticker"].to_numpy()[order]
    n = len(order)
    enter = np.full(n, entry) if entry is not None else flat["entry"].to_numpy(float)[order]
    leave = np.full(n, exit_) if exit_ is not None else flat["exit"].to_numpy(float)[order]
    calendar = np.unique(flat["date"].to_numpy())
    pos = np.searchsorted(calendar, flat["date"].to_numpy()[order])
    out = np.zeros(n, dtype="int64")
    holding = 0
    for i in range(n):
        continues = i > 0 and ticker[i] == ticker[i - 1] and pos[i] == pos[i - 1] + 1
        if not continues:
            holding = 0
        holding = int(prob[i] >= leave[i]) if holding else int(prob[i] > enter[i])
        out[i] = holding
    signal = np.empty_like(out)
    signal[order] = out
    return pd.Series(signal, index=preds.index, name="signal")


def window_table(preds: pd.DataFrame, windows: list[Window]) -> pd.DataFrame:
    """Accuracy against always-up for each test quarter."""
    rows = []
    for w in windows:
        p = preds[preds["window"] == w.start]
        rows.append({
            "window": w.start.date().isoformat(),
            "train_rows": len(w.y_train),
            "test_rows": len(p),
            "pca_components": w.n_components,
            "accuracy": float((p["signal"] == p["label"]).mean()),
            "always_up": float(p["label"].mean()),
            "share_long": float(p["signal"].mean()),
        })
    return pd.DataFrame(rows)
