"""Is the strategy better than luck? A test against random strategies.

The random strategies trade the same member rows on the same days as the
strategy, with the same 1/N slots, costs and next-open timing as
``backtest()``. They are invested the same share of the time and switch on or
off as often as the strategy; only the timing is random. If the strategy's
result sits in the middle of the random results, its timing added nothing.

Two kinds of random strategy:

* ``common``: one random on/off switch for all stocks at once, like a strategy
  that times the whole market.
* ``independent``: every stock has its own random switch, which spreads the
  timing risk across stocks.

Each switch is a two-state Markov chain. With exposure p (share of the time
invested) and switch rate s (share of consecutive trading days on which the
position changes), the chance of switching off when invested is s / (2p) and
of switching on when in cash is s / (2(1 - p)). Started from that long-run
mix, a path is invested a share p of the time and switches at rate s on
average.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Panel:
    """Strategy rows as dates x tickers arrays."""
    dates: pd.DatetimeIndex
    ret: np.ndarray      # open-to-open return of a position, 0 where no row
    valid: np.ndarray    # the stock has a row (is a member with data) that day
    signal: np.ndarray   # the strategy's 0/1 signal, 0 where no row


def make_panel(preds: pd.DataFrame) -> Panel:
    wide_ret = preds.pivot(index="date", columns="ticker", values="fwd_ret").sort_index()
    wide_sig = (preds.pivot(index="date", columns="ticker", values="signal")
                .reindex(index=wide_ret.index, columns=wide_ret.columns))
    valid = wide_ret.notna().to_numpy()
    return Panel(dates=pd.DatetimeIndex(wide_ret.index),
                 ret=np.where(valid, wide_ret.to_numpy(), 0.0),
                 valid=valid,
                 signal=np.where(valid, wide_sig.fillna(0).to_numpy(), 0).astype(np.int8))


def net_returns(panel: Panel, signals: np.ndarray, cost_per_side: float) -> np.ndarray:
    """Daily book returns after costs for one or many signal paths.

    ``signals`` has shape (T, N) or (P, T, N). Follows ``backtest()`` without
    a stop-loss: a buy or sale costs ``cost_per_side`` of the slot, a stock
    that misses the next trading day is sold, and positions open on the last
    day are not sold.
    """
    s = np.asarray(signals)
    single = s.ndim == 2
    if single:
        s = s[None]
    held = (s * panel.valid[None]).astype(np.int8)
    prev = np.zeros_like(held)
    prev[:, 1:] = held[:, :-1]
    trades = np.abs(held - prev) * panel.valid[None]
    leaves = np.zeros_like(panel.valid)
    leaves[:-1] = ~panel.valid[1:]
    trades = trades + held * leaves[None]
    n = panel.valid.sum(axis=1)
    gross = (held * panel.ret[None]).sum(axis=2) / n
    net = gross - cost_per_side * trades.sum(axis=2) / n
    return net[0] if single else net


def path_stats(panel: Panel, signals: np.ndarray) -> tuple[float, float]:
    """Exposure and switch rate of a (T, N) signal path over valid rows."""
    held = signals * panel.valid
    exposure = held.sum() / panel.valid.sum()
    pairs = panel.valid[1:] & panel.valid[:-1]
    switches = (held[1:] != held[:-1]) & pairs
    return float(exposure), float(switches.sum() / max(pairs.sum(), 1))


def markov_paths(rng: np.random.Generator, shape: tuple[int, ...], exposure: float,
                 switch_rate: float) -> np.ndarray:
    """Random 0/1 paths along axis 1 of ``shape`` (paths, days, chains)."""
    p = min(max(exposure, 0.0), 1.0)
    if p in (0.0, 1.0):
        return np.full(shape, int(p), dtype=np.int8)
    off = min(switch_rate / (2 * p), 1.0)
    on = min(switch_rate / (2 * (1 - p)), 1.0)
    out = np.empty(shape, dtype=np.int8)
    state = rng.random((shape[0], shape[2])) < p
    for t in range(shape[1]):
        draw = rng.random((shape[0], shape[2]))
        state = np.where(state, draw >= off, draw < on)
        out[:, t, :] = state
    return out


def _years(dates: pd.DatetimeIndex) -> float:
    return (dates[-1] - dates[0]).days / 365.25


def luck_test(preds: pd.DataFrame, cost_per_side: float, draws: int = 1000, seed: int = 42,
              variant: str = "common", chunk: int = 100) -> dict:
    """Final multiple of the strategy against ``draws`` random strategies.

    ``percentile`` is the share of random strategies that ended below the
    strategy (ties count half): 50 means no better than luck.
    """
    if variant not in ("common", "independent"):
        raise ValueError("variant must be 'common' or 'independent'")
    panel = make_panel(preds)
    exposure, switch_rate = path_stats(panel, panel.signal)
    years = _years(panel.dates)
    strategy = float(np.prod(1 + net_returns(panel, panel.signal, cost_per_side)))

    rng = np.random.default_rng(seed)
    T, N = panel.valid.shape
    finals = []
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        chains = 1 if variant == "common" else N
        paths = markov_paths(rng, (size, T, chains), exposure, switch_rate)
        if variant == "common":
            paths = np.broadcast_to(paths, (size, T, N))
        finals.append(np.prod(1 + net_returns(panel, paths, cost_per_side), axis=1))
    finals = np.concatenate(finals)
    below = (finals < strategy).mean() + 0.5 * (finals == strategy).mean()
    q = np.quantile(finals, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "variant": variant,
        "draws": int(draws),
        "seed": int(seed),
        "first_day": str(panel.dates[0].date()),
        "last_day": str(panel.dates[-1].date()),
        "exposure": exposure,
        "switch_rate": switch_rate,
        "strategy_final_multiple": strategy,
        "strategy_cagr": strategy ** (1 / years) - 1,
        "random_final_multiple": dict(zip(("p5", "p25", "p50", "p75", "p95"),
                                          (float(x) for x in q), strict=True)),
        "random_cagr_median": float(q[2] ** (1 / years) - 1),
        "percentile": float(100 * below),
        "random_final_multiples": [round(float(x), 5) for x in finals],
    }
