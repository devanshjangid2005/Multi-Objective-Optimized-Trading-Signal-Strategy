"""Synthetic OHLCV data for tests and offline smoke runs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_prices(n_tickers: int = 4, n_days: int = 800, start: str = "2018-01-01",
                     seed: int = 0, planted: float = 0.0) -> pd.DataFrame:
    """Random-walk OHLCV in the same long format as the real data.

    ``planted`` adds a known, tradeable edge: the move from day t's open to its
    close drifts by ``planted`` in the direction of day t-1's close-to-close
    return, so a decision taken at the close of t-1 can profit from it.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    frames = []
    for k in range(n_tickers):
        o, c = np.empty(n_days), np.empty(n_days)
        prev_close, prev_ret = 100.0 * (k + 1), 0.0
        for t in range(n_days):
            o[t] = prev_close * np.exp(rng.normal(0, 0.004))
            c[t] = o[t] * np.exp(planted * np.sign(prev_ret) + rng.normal(0, 0.012))
            prev_ret, prev_close = c[t] / prev_close - 1, c[t]
        high = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.004, n_days)))
        low = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.004, n_days)))
        volume = np.round(np.exp(rng.normal(13, 0.3, n_days)))
        frames.append(pd.DataFrame({"date": dates, "ticker": f"SYN{k}.NS", "open": o,
                                    "high": high, "low": low, "close": c, "volume": volume}))
    return pd.concat(frames, ignore_index=True)
