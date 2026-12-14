"""NSGA-II tuning (DEAP) of XGBoost and the signal threshold.

* Objectives are about money, not classification: maximise CAGR after costs
  and minimise the worst drawdown of the backtest on the validation period.
  (Accuracy-style objectives reward predicting "up" every day.)
* Each candidate is scored with the same purged walk-forward as the final
  test, on the validation period only. Shuffled cross-validation would let
  the model train on days after the ones it is scored on.
* The entry threshold and an exit gap are tuned too, since they control how
  often the strategy trades and therefore what it pays in costs.
* The chosen candidate is the one used for the final test.

Selection rule from the Pareto front: the highest Calmar ratio (CAGR divided
by the worst drawdown) among candidates that made money on validation and
were at least ``cfg.min_exposure`` invested on average; if none made money,
the one that lost least. (The front always reaches down to settings that
almost never buy, and their tiny gain over a tiny drawdown would otherwise
win the ratio.)

``nsga2()`` is generic: any strategy can pass its own genes and scoring
function. Candidates of a generation are scored in parallel processes, each
fitting XGBoost on one thread, so the search gives the same answer whatever
the number of workers. Rolling re-tuning (``rolling_nsga2``) repeats the
search before every test year on the quarters just before it.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import random
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
from deap import algorithms, base, creator, tools

from .backtest import backtest, performance
from .config import Config
from .model import Window, make_signals, predict_windows

log = logging.getLogger(__name__)

Gene = tuple[str, float, float, bool]  # name, lower bound, upper bound, integer?

GENES: list[Gene] = [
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


def to_params(ind, genes: list[Gene] = GENES) -> dict:
    return {name: int(round(v)) if is_int else round(float(v), 6)
            for (name, _, _, is_int), v in zip(genes, ind, strict=True)}


def clamp(ind, genes: list[Gene] = GENES):
    for i, (_, lo, hi, is_int) in enumerate(genes):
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


def calmar_choice(pareto: list[dict], min_exposure: float = 0.0) -> tuple[dict, str]:
    """Highest CAGR / |max drawdown| among profitable points with an average
    exposure of at least ``min_exposure``, else the smallest loss.

    A point without an ``exposure`` (a strategy that is always invested)
    counts as fully invested. If no point reaches the floor, all are used.
    """
    active = [r for r in pareto if r.get("exposure", 1.0) >= min_exposure] or pareto
    floor = f" invested at least {min_exposure:.0%} on average" if min_exposure > 0 else ""
    winners = [r for r in active if r["cagr"] > 0]
    if winners:
        return (max(winners, key=lambda r: r["cagr"] / max(abs(r["max_drawdown"]), 1e-9)),
                f"highest validation Calmar ratio among profitable Pareto candidates{floor}")
    return (max(active, key=lambda r: r["cagr"]),
            "no candidate made money on validation; picked the smallest loss")


def _toolbox(genes: list[Gene]) -> base.Toolbox:
    if not hasattr(creator, "FitnessCagrDrawdown"):
        # Both maximised: CAGR up, drawdown (a negative number) towards zero.
        creator.create("FitnessCagrDrawdown", base.Fitness, weights=(1.0, 1.0))
    if not hasattr(creator, "Candidate"):
        creator.create("Candidate", list, fitness=creator.FitnessCagrDrawdown)
    low, up = [g[1] for g in genes], [g[2] for g in genes]

    tb = base.Toolbox()
    makers = [(lambda lo=lo, hi=hi: random.randint(int(lo), int(hi))) if is_int
              else (lambda lo=lo, hi=hi: random.uniform(lo, hi)) for _, lo, hi, is_int in genes]
    tb.register("individual", tools.initCycle, creator.Candidate, makers, n=1)
    tb.register("population", tools.initRepeat, list, tb.individual)

    def mate(a, b):
        tools.cxBlend(a, b, alpha=0.5)
        return clamp(a, genes), clamp(b, genes)

    def mutate(ind):
        tools.mutPolynomialBounded(ind, eta=10, low=low, up=up, indpb=0.2)
        return (clamp(ind, genes),)

    tb.register("mate", mate)
    tb.register("mutate", mutate)
    tb.register("select", tools.selNSGA2)
    return tb


# Worker processes are forked after this is set, so they inherit the scoring
# function (closures cannot be sent to a process pool).
_EVALUATE: Callable[[dict], dict] | None = None


def _evaluate_in_worker(params: dict) -> dict:
    return _EVALUATE(params)


def worker_count(cfg: Config) -> int:
    return cfg.workers if cfg.workers > 0 else (os.cpu_count() or 1)


def _one_thread() -> None:
    """Start-up of a worker process: OpenMP and BLAS on one thread. A forked
    process hangs if it uses an OpenMP thread pool created by its parent
    (XGBoost uses all cores in parts of its data handling even with
    n_jobs=1), and one thread per process is the point of the pool."""
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def _pool(workers: int) -> ProcessPoolExecutor | None:
    if workers <= 1 or "fork" not in mp.get_all_start_methods():
        return None  # one process (also where fork is unavailable, e.g. Windows)
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                               initializer=_one_thread)


def nsga2(genes: list[Gene], evaluate: Callable[[dict], dict], cfg: Config,
          objectives: tuple[str, str] = ("cagr", "max_drawdown"),
          choose: Callable[[list[dict]], tuple[dict, str]] = calmar_choice,
          label: str = "NSGA-II") -> dict:
    """Run NSGA-II over ``genes`` and pick one candidate from the Pareto front.

    ``evaluate(params) -> dict`` must return both ``objectives`` (both are
    maximised, so a drawdown is passed as a negative number) and should fit
    any model on one thread when ``cfg.workers`` is not 1. Results are cached
    by parameter set, and the search is seeded with ``cfg.seed``.
    """
    global _EVALUATE
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    tb = _toolbox(genes)
    cache: dict[tuple, dict] = {}
    t0 = time.time()
    _EVALUATE = evaluate
    pool = _pool(worker_count(cfg))

    def score_population(population):
        todo = {}
        for ind in population:
            params = to_params(ind, genes)
            key = tuple(params.values())
            if key not in cache:
                todo[key] = params
        jobs = list(todo.items())
        if pool is None:
            results = [evaluate(params) for _, params in jobs]
        else:
            results = list(pool.map(_evaluate_in_worker, [params for _, params in jobs]))
        for (key, params), res in zip(jobs, results, strict=True):
            cache[key] = {"params": params, **res}
        for ind in population:
            res = cache[tuple(to_params(ind, genes).values())]
            ind.fitness.values = tuple(res[k] for k in objectives)

    try:
        pop = tb.population(n=cfg.population)
        score_population(pop)
        pop = tb.select(pop, len(pop))
        for gen in range(1, cfg.generations + 1):
            offspring = algorithms.varOr(pop, tb, lambda_=cfg.population,
                                         cxpb=cfg.crossover_prob, mutpb=cfg.mutation_prob)
            score_population(offspring)
            pop = tb.select(pop + offspring, cfg.population)
            best = max(ind.fitness.values[0] for ind in pop)
            log.info("%s generation %d/%d: %d candidates scored, best %s %.4f (%.0fs)",
                     label, gen, cfg.generations, len(cache), objectives[0], best,
                     time.time() - t0)
    finally:
        if pool is not None:
            pool.shutdown()
        _EVALUATE = None

    front = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
    pareto = {tuple(to_params(ind, genes).values()): cache[tuple(to_params(ind, genes).values())]
              for ind in front}
    pareto = sorted(pareto.values(), key=lambda r: r[objectives[1]])
    chosen, rule = choose(pareto)
    log.info("%s chose %s (%s %.4f, %s %.4f)", label, chosen["params"], objectives[0],
             chosen[objectives[0]], objectives[1], chosen[objectives[1]])
    return {
        "chosen": chosen,
        "selection_rule": rule,
        "pareto_front": pareto,
        "all_candidates": list(cache.values()),
        "evaluations": len(cache),
        "population": cfg.population,
        "generations": cfg.generations,
        "seconds": round(time.time() - t0, 1),
    }


def run_nsga2(data: pd.DataFrame, windows: list[Window], cfg: Config) -> dict:
    """Run NSGA-II on ``windows`` (the validation period) and pick one candidate."""
    single = replace(cfg, n_jobs=1)

    def evaluate(params: dict) -> dict:
        return score(data, windows, single, params)

    result = nsga2(GENES, evaluate, cfg,
                   choose=partial(calmar_choice, min_exposure=cfg.min_exposure))
    result["validation_windows"] = [w.start.date().isoformat() for w in windows]
    return result


def rolling_nsga2(data: pd.DataFrame, windows: list[Window], cfg: Config,
                  reuse: list[dict] | None = None) -> dict:
    """Re-tune before every year of ``cfg.rolling_years`` on up to
    ``cfg.rolling_quarters`` quarters just before it (fewer for a year near the
    start of the data), then keep the chosen settings for that year's quarters
    only.

    ``reuse`` takes finished searches (``run_nsga2`` results); one whose
    validation quarters match a year's is used instead of searching again.
    """
    years = []
    for year in cfg.rolling_years:
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        test = [w for w in windows if start <= w.start < end]
        before = [w for w in windows if w.start < start][-cfg.rolling_quarters:]
        if not test or not before:
            continue
        quarters = [w.start.date().isoformat() for w in before]
        result = next((r for r in reuse or [] if r.get("validation_windows") == quarters), None)
        if result is None:
            log.info("Rolling NSGA-II for %d: tuning on %s to %s", year, quarters[0], quarters[-1])
            result = run_nsga2(data, before, cfg)
        else:
            log.info("Rolling NSGA-II for %d: reusing the search on %s to %s",
                     year, quarters[0], quarters[-1])
        years.append({"year": year,
                      "test_windows": [w.start.date().isoformat() for w in test],
                      **{k: result[k] for k in ("validation_windows", "chosen", "selection_rule",
                                                "pareto_front", "evaluations", "population",
                                                "generations", "seconds")}})
    return {"lookback_quarters": cfg.rolling_quarters, "years": years}


def predict_rolling(data: pd.DataFrame, windows: list[Window], cfg: Config,
                    rolling: dict) -> pd.DataFrame:
    """Out-of-sample predictions with each year's own settings, chained so that
    positions carry over from one year to the next."""
    by_start = {w.start.date().isoformat(): w for w in windows}
    parts = []
    for y in rolling["years"]:
        part = predict_windows(data, [by_start[s] for s in y["test_windows"]], cfg,
                               y["chosen"]["params"])
        part["tuned_for_year"] = y["year"]
        parts.append(part)
    preds = pd.concat(parts, ignore_index=True)
    preds["signal"] = make_signals(preds)
    return preds
