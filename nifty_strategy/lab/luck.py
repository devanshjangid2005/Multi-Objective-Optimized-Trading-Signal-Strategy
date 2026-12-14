"""Luck test for lab strategies: the same trading with randomly chosen stocks.

A random twin trades on the strategy's decision dates, holds the same number
of stocks at the same weights and sells only when the strategy sells: each
stock the strategy holds is paired with a random member, and the pair lasts as
long as the strategy keeps that stock (a partner that leaves the index, or has
no price on a decision date, is swapped for another random member). The twin
therefore trades about as much and pays about the same costs; only the choice
of stocks is random. A strategy whose choices mean something beats most of its
twins; one in the middle of them did what random picks with the same trading
would have done.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import simulate_weights
from .report import PERIODS, period_stats
from .scores import Lab
from .strategies import STRATEGIES


def random_twin(targets: pd.DataFrame, universe: pd.DataFrame,
                rng: np.random.Generator) -> pd.DataFrame:
    """The strategy's target weights with every held stock replaced by its
    random partner (see the module docstring)."""
    cols = list(targets.columns)
    allowed = universe.reindex(index=targets.index, columns=cols).fillna(False).to_numpy(bool)
    values = targets.to_numpy(dtype="float64")
    out = np.zeros_like(values)
    partner: dict[int, int] = {}  # column held by the strategy -> twin's column
    for i in range(len(values)):
        held = np.flatnonzero(values[i] > 0)
        ok = allowed[i]
        sold = set()
        for real in [r for r in partner if values[i, r] <= 0]:
            sold.add(partner.pop(real))  # the strategy sold it, so the twin sells the partner
        taken = set(partner.values())
        for real in sorted(partner):
            if not ok[partner[real]]:  # the partner left the index: swap it
                sold.add(partner[real])
                taken.discard(partner[real])
                partner[real] = _draw(ok, taken, sold, rng)
                taken.add(partner[real])
        for real in held:
            if real not in partner:
                partner[real] = _draw(ok, taken, sold, rng)
                taken.add(partner[real])
        for real in held:
            out[i, partner[real]] = values[i, real]
    return pd.DataFrame(out, index=targets.index, columns=cols)


def _draw(ok: np.ndarray, taken: set[int], sold: set[int], rng: np.random.Generator) -> int:
    """A random allowed column not held by the twin, preferring one it did not
    just sell (the strategy never buys back what it sells on the same day)."""
    free = [j for j in np.flatnonzero(ok) if j not in taken]
    fresh = [j for j in free if j not in sold]
    if not free:
        raise ValueError("the strategy holds every allowed stock; nothing left to draw")
    return int(rng.choice(fresh or free))


def luck_test(lab: Lab, name: str, draws: int = 200, seed: int = 0) -> dict:
    """CAGR after costs of strategy ``name`` and of ``draws`` random twins over
    the report's periods: {period: {"cagr", "twins" (array), "percentile"}},
    the percentile being the share of twins the strategy beat (ties count
    half)."""
    s = STRATEGIES[name]
    targets = s.build(lab)
    targets = targets[targets.index >= lab.first_scored]

    def cagrs(t: pd.DataFrame) -> dict[str, float]:
        daily = simulate_weights(t, lab.market, lab.cfg.cost_per_side, drift=s.drift,
                                 members=lab.members)
        return {key: period_stats(daily, first)["cagr"] for key, first, _, _ in PERIODS}

    real = cagrs(targets)
    rng = np.random.default_rng(seed)
    twins = [cagrs(random_twin(targets, lab.universe, rng)) for _ in range(draws)]
    out = {}
    for key, *_ in PERIODS:
        values = np.array([t[key] for t in twins])
        beat = (values < real[key]).mean() + 0.5 * (values == real[key]).mean()
        out[key] = {"cagr": real[key], "twins": values, "percentile": float(beat)}
    return out
