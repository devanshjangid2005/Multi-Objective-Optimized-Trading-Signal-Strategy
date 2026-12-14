"""NSGA-II tuning (DEAP) of XGBoost and the signal threshold.

What changed from the first version:

* Objectives are about money, not classification: maximise CAGR after costs
  and minimise the worst drawdown of the backtest on the validation period.
  (Accuracy + F1 rewarded predicting "up" every day.)
* Each candidate is scored with the same purged walk-forward as the final
  test, on the validation period only. (Shuffled 3-fold CV let the model
  train on days after the ones it was scored on.)
* The entry threshold and an exit gap are tuned too, since they control how
  often the strategy trades and therefore what it pays in costs.
* The chosen candidate is the one actually used for the final test. (The
  tuned ``final_model`` was never used by the first version's backtest.)

Selection rule from the Pareto front: the highest Calmar ratio (CAGR divided
by the worst drawdown) among candidates that made money on validation; if
none did, the one that lost least.
"""

from __future__ import annotations

import logging
import random
import time

import numpy as np
import pandas as pd
from deap import algorithms, base, creator, tools

from .backtest import backtest, performance
from .config import Config
from .model import Window, predict_windows

log = logging.getLogger(__name__)

# name, lower bound, upper bound, integer? (XGBoost ranges as in the first version)
GENES: list[tuple[str, float, float, bool]] = [
    ("max_depth", 2, 8, True),
    ("learning_rate", 0.005, 0.2, False),
    ("subsample", 0.3, 1.0, False),
    ("colsample_bytree", 0.3, 1.0, False),
    ("reg_alpha", 0.0, 2.0, False),
    ("reg_lambda", 0.0, 5.0, False),
    ("gamma", 0.0, 3.0, False),
    ("threshold", 0.45, 0.65, False),   # go long above this probability
    ("exit_gap", 0.0, 0.15, False),     # stay long until it drops this far below
]
LOW = [g[1] for g in GENES]
UP = [g[2] for g in GENES]


def to_params(ind) -> dict:
    return {name: int(round(v)) if is_int else round(float(v), 6)
            for (name, _, _, is_int), v in zip(GENES, ind, strict=True)}


def clamp(ind):
    for i, (_, lo, hi, is_int) in enumerate(GENES):
        ind[i] = min(max(ind[i], lo), hi)
        if is_int:
            ind[i] = int(round(ind[i]))
    return ind


def score(data: pd.DataFrame, windows: list[Window], cfg: Config, params: dict) -> dict:
    """Backtest one parameter set on the given windows."""
    preds = predict_windows(data, windows, cfg, params)
    daily = backtest(preds, cfg.cost_per_side, cfg.stop_loss, cfg.take_profit)
    perf = performance(daily["net"])
    return {"cagr": perf["cagr"], "max_drawdown": perf["max_drawdown"],
            "sharpe": perf["sharpe"], "exposure": float(daily["exposure"].mean())}


def _toolbox() -> base.Toolbox:
    if not hasattr(creator, "FitnessCagrDrawdown"):
        # Both maximised: CAGR up, drawdown (a negative number) towards zero.
        creator.create("FitnessCagrDrawdown", base.Fitness, weights=(1.0, 1.0))
    if not hasattr(creator, "Candidate"):
        creator.create("Candidate", list, fitness=creator.FitnessCagrDrawdown)

    tb = base.Toolbox()
    makers = [(lambda lo=lo, hi=hi: random.randint(int(lo), int(hi))) if is_int
              else (lambda lo=lo, hi=hi: random.uniform(lo, hi)) for _, lo, hi, is_int in GENES]
    tb.register("individual", tools.initCycle, creator.Candidate, makers, n=1)
    tb.register("population", tools.initRepeat, list, tb.individual)

    def mate(a, b):
        tools.cxBlend(a, b, alpha=0.5)
        return clamp(a), clamp(b)

    def mutate(ind):
        tools.mutPolynomialBounded(ind, eta=10, low=LOW, up=UP, indpb=0.2)
        return (clamp(ind),)

    tb.register("mate", mate)
    tb.register("mutate", mutate)
    tb.register("select", tools.selNSGA2)
    return tb


def run_nsga2(data: pd.DataFrame, windows: list[Window], cfg: Config) -> dict:
    """Run NSGA-II on ``windows`` (the validation period) and pick one candidate."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    tb = _toolbox()
    cache: dict[tuple, dict] = {}
    t0 = time.time()

    def evaluate(population):
        for ind in population:
            if ind.fitness.valid:
                continue
            params = to_params(ind)
            key = tuple(params.values())
            if key not in cache:
                cache[key] = {"params": params, **score(data, windows, cfg, params)}
            res = cache[key]
            ind.fitness.values = (res["cagr"], res["max_drawdown"])

    pop = tb.population(n=cfg.population)
    evaluate(pop)
    pop = tb.select(pop, len(pop))
    for gen in range(1, cfg.generations + 1):
        offspring = algorithms.varOr(pop, tb, lambda_=cfg.population,
                                     cxpb=cfg.crossover_prob, mutpb=cfg.mutation_prob)
        evaluate(offspring)
        pop = tb.select(pop + offspring, cfg.population)
        best = max(ind.fitness.values[0] for ind in pop)
        log.info("NSGA-II generation %d/%d: %d candidates scored, best validation CAGR %.1f%% (%.0fs)",
                 gen, cfg.generations, len(cache), best * 100, time.time() - t0)

    front = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
    pareto = {tuple(to_params(ind).values()): cache[tuple(to_params(ind).values())] for ind in front}
    pareto = sorted(pareto.values(), key=lambda r: r["max_drawdown"])
    winners = [r for r in pareto if r["cagr"] > 0]
    if winners:
        chosen = max(winners, key=lambda r: r["cagr"] / max(abs(r["max_drawdown"]), 1e-9))
        rule = "highest validation Calmar ratio among profitable Pareto candidates"
    else:
        chosen = max(pareto, key=lambda r: r["cagr"])
        rule = "no candidate made money on validation; picked the smallest loss"
    log.info("Chosen: %s (validation CAGR %.1f%%, max drawdown %.1f%%)",
             chosen["params"], chosen["cagr"] * 100, chosen["max_drawdown"] * 100)
    return {
        "chosen": chosen,
        "selection_rule": rule,
        "pareto_front": pareto,
        "all_candidates": list(cache.values()),
        "evaluations": len(cache),
        "population": cfg.population,
        "generations": cfg.generations,
        "seconds": round(time.time() - t0, 1),
        "validation_windows": [w.start.date().isoformat() for w in windows],
    }
