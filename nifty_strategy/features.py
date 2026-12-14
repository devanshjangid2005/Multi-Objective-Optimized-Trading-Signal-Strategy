"""Causal, scale-free technical features, computed one ticker at a time.

Rules every feature follows (tests/test_no_lookahead.py checks them):

* The value on day t uses only rows up to and including day t. Rolling
  windows and exponential averages only look backwards; nothing is centred,
  filtered or denoised over the whole series. (The first version's wavelet
  denoising ran over the whole history and turned every row into an average
  with up to 31 later rows. It has been removed.)
* Tickers never see each other's rows.
* Values are ratios or bounded oscillators rather than price levels, so one
  model can be trained across stocks priced at Rs 100 and Rs 10,000.

These are the first version's ``ta`` indicators, rewritten in pandas as
ratios. Raw levels such as SMA20 = 18,000 for one stock and 300 for another
let a pooled model learn price levels instead of patterns, and ``ta``'s ADX,
ATR and PSAR returned all-NaN for stocks listed after 2015, which silently
removed SBILIFE, HDFCLIFE and LTIM.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FEATURES: list[str] = [
    "ret_1", "ret_5", "ret_20", "ret_60", "vol_20",
    "rsi_14", "macd", "macd_hist", "atr_14", "adx_14", "di_diff", "cci_20",
    "stoch_k", "stoch_d",
    "dist_sma_20", "dist_sma_50", "dist_sma_100",
    "dist_ema_20", "dist_ema_50", "dist_ema_100",
    "bb_pctb", "bb_width", "mfi_14", "obv_flow_20", "volume_ratio_20",
    "gap", "range",
]


def _wilder(x: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing, an exponential average with alpha = 1/n."""
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def _mean_abs_dev(x: np.ndarray) -> float:
    return float(np.abs(x - x.mean()).mean())


def ticker_features(g: pd.DataFrame) -> pd.DataFrame:
    """Features for one ticker. ``g`` holds one ticker's rows sorted by date."""
    o, h, l, c, v = (g[k] for k in ("open", "high", "low", "close", "volume"))
    prev_c = c.shift(1)
    f = pd.DataFrame(index=g.index)

    for n in (1, 5, 20, 60):
        f[f"ret_{n}"] = c / c.shift(n) - 1
    f["vol_20"] = np.log(c / prev_c).rolling(20).std()

    delta = c.diff()
    gain = _wilder(delta.clip(lower=0), 14)
    loss = _wilder((-delta).clip(lower=0), 14)
    f["rsi_14"] = 100 - 100 / (1 + gain / loss)

    macd = _ema(c, 12) - _ema(c, 26)
    f["macd"] = macd / c
    f["macd_hist"] = (macd - _ema(macd, 9)) / c

    true_range = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    true_range[prev_c.isna()] = np.nan
    atr = _wilder(true_range, 14)
    f["atr_14"] = atr / c

    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0).where(up.notna())
    minus_dm = down.where((down > up) & (down > 0), 0.0).where(down.notna())
    plus_di = 100 * _wilder(plus_dm, 14) / atr
    minus_di = 100 * _wilder(minus_dm, 14) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    f["adx_14"] = _wilder(dx, 14)
    f["di_diff"] = (plus_di - minus_di) / 100

    typical = (h + l + c) / 3
    f["cci_20"] = (typical - typical.rolling(20).mean()) / (
        0.015 * typical.rolling(20).apply(_mean_abs_dev, raw=True))

    low_14, high_14 = l.rolling(14).min(), h.rolling(14).max()
    f["stoch_k"] = 100 * (c - low_14) / (high_14 - low_14)
    f["stoch_d"] = f["stoch_k"].rolling(3).mean()

    for n in (20, 50, 100):
        f[f"dist_sma_{n}"] = c / c.rolling(n).mean() - 1
        f[f"dist_ema_{n}"] = c / _ema(c, n) - 1

    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    f["bb_pctb"] = (c - (mid - 2 * sd)) / (4 * sd)
    f["bb_width"] = 4 * sd / mid

    money_flow = typical * v
    up_tp, down_tp = typical > typical.shift(1), typical < typical.shift(1)
    pos_flow = money_flow.where(up_tp, 0.0).rolling(14).sum()
    neg_flow = money_flow.where(down_tp, 0.0).rolling(14).sum()
    mfi = 100 - 100 / (1 + pos_flow / neg_flow)
    mfi[typical.shift(14).isna()] = np.nan  # first comparison needs a previous day
    f["mfi_14"] = mfi

    # 20-day change in on-balance volume, as a share of 20-day volume.
    signed_volume = np.sign(c.diff()) * v
    f["obv_flow_20"] = signed_volume.rolling(20).sum() / v.rolling(20).sum()
    f["volume_ratio_20"] = v / v.rolling(20).mean()

    f["gap"] = o / prev_c - 1
    f["range"] = (h - l) / c
    return f[FEATURES].replace([np.inf, -np.inf], np.nan)


def build_features(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute features for every ticker and drop warm-up rows.

    Returns ``date``, ``ticker`` and the feature columns, sorted by ticker and
    date, plus counts of rows lost to indicator warm-up.
    """
    out, dropped = [], {}
    for ticker, g in prices.groupby("ticker", sort=True):
        g = g.sort_values("date", kind="mergesort")
        f = ticker_features(g)
        f.insert(0, "ticker", ticker)
        f.insert(0, "date", g["date"])
        ok = f[FEATURES].notna().all(axis=1)
        dropped[ticker] = int((~ok).sum())
        out.append(f[ok])
    feats = pd.concat(out, ignore_index=True)
    log.info("Features: %d rows x %d columns, %d warm-up rows dropped",
             len(feats), len(FEATURES), sum(dropped.values()))
    return feats, {"warmup_rows_dropped": dropped}
