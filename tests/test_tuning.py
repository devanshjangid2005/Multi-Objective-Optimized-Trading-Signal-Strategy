"""NSGA-II: bounds, Pareto front, parallel scoring and rolling re-tuning."""

from dataclasses import replace

import pytest

from conftest import FAST
from nifty_strategy.config import DEFAULT_PARAMS
from nifty_strategy.model import prepare_windows
from nifty_strategy.tuning import (GENES, calmar_choice, nsga2, predict_rolling, rolling_nsga2,
                                    run_nsga2)


# Python warns that forking a process with threads can deadlock. The threads
# here belong to OpenBLAS (which handles fork) and XGBoost's OpenMP pool, which
# the workers never use because they start with one thread (tuning._one_thread).
forks = pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")


@pytest.fixture(scope="module")
def windows(dataset):
    return prepare_windows(dataset, FAST, min_train=100, min_test=20)


def test_nsga2_returns_a_front_and_a_choice_within_bounds(dataset, windows):
    result = run_nsga2(dataset, windows[:3], FAST)
    assert result["pareto_front"]
    chosen = result["chosen"]["params"]
    for name, low, high, is_int in GENES:
        assert low <= chosen[name] <= high
        if is_int:
            assert isinstance(chosen[name], int)
    # No point on the front may be beaten on both objectives by another candidate.
    for p in result["pareto_front"]:
        assert not any(c["cagr"] > p["cagr"] and c["max_drawdown"] > p["max_drawdown"]
                       for c in result["pareto_front"])


def test_choice_skips_settings_that_almost_never_buy():
    front = [
        {"cagr": 0.0005, "max_drawdown": -0.0001, "exposure": 0.001},  # Calmar 5, barely trades
        {"cagr": 0.02, "max_drawdown": -0.03, "exposure": 0.12},       # Calmar 0.67
        {"cagr": 0.13, "max_drawdown": -0.39, "exposure": 0.98},       # Calmar 0.33
        {"cagr": -0.01, "max_drawdown": -0.02, "exposure": 0.50},
    ]
    assert calmar_choice(front)[0] is front[0]
    chosen, rule = calmar_choice(front, min_exposure=0.10)
    assert chosen is front[1] and "at least 10%" in rule
    # Strategies that are always invested report no exposure.
    assert calmar_choice([{"cagr": 0.1, "max_drawdown": -0.2}], 0.10)[0]["cagr"] == 0.1
    losers = [{"cagr": -0.01, "max_drawdown": -0.1, "exposure": 0.0},
              {"cagr": -0.03, "max_drawdown": -0.2, "exposure": 0.5}]
    chosen, rule = calmar_choice(losers, min_exposure=0.10)
    assert chosen is losers[1] and "smallest loss" in rule


@forks
def test_parallel_scoring_gives_exactly_the_same_search(dataset, windows):
    one = run_nsga2(dataset, windows[:2], FAST)
    two = run_nsga2(dataset, windows[:2], replace(FAST, workers=2))
    for key in ("chosen", "pareto_front", "all_candidates", "evaluations"):
        assert one[key] == two[key]


@forks
def test_nsga2_takes_any_genes_and_scoring_function():
    genes = [("x", 0.0, 1.0, False), ("k", 1, 5, True)]

    def evaluate(p):  # a closure, scored in worker processes
        return {"gain": p["x"] * p["k"], "risk": -p["x"] ** 2 * p["k"]}

    res = nsga2(genes, evaluate, replace(FAST, population=8, generations=3, workers=2),
                objectives=("gain", "risk"), choose=lambda front: (front[0], "least risk"))
    assert res["evaluations"] == len(res["all_candidates"]) > 8
    for c in res["all_candidates"]:
        assert 0.0 <= c["params"]["x"] <= 1.0 and c["params"]["k"] in range(1, 6)
        assert c["gain"] == pytest.approx(c["params"]["x"] * c["params"]["k"])
    assert res["chosen"] == res["pareto_front"][0] and res["selection_rule"] == "least risk"


def test_rolling_retuning_uses_only_the_quarters_before_each_year(dataset, windows):
    cfg = replace(FAST, rolling_years=(2020, 2021), rolling_quarters=2)
    saved = {"validation_windows": ["2020-07-01", "2020-10-01"],
             "chosen": {"params": dict(DEFAULT_PARAMS, threshold=0.6, exit_gap=0.1)},
             "selection_rule": "saved", "pareto_front": [], "evaluations": 0,
             "population": 0, "generations": 0, "seconds": 0}
    rolling = rolling_nsga2(dataset, windows, cfg, reuse=[saved])
    y2020, y2021 = rolling["years"]
    assert y2020["validation_windows"] == ["2019-07-01", "2019-10-01"]
    assert y2020["test_windows"] == ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01"]
    assert y2020["evaluations"] > 0
    assert y2021["selection_rule"] == "saved"  # same quarters: the saved search is reused
    assert y2021["test_windows"] == ["2021-01-01", "2021-04-01"]

    preds = predict_rolling(dataset, windows, cfg, rolling)
    assert preds["date"].min() >= windows[2].start
    later = preds[preds["tuned_for_year"] == 2021]
    assert (later["entry"] == 0.6).all() and ((later["exit"] - 0.5).abs() < 1e-12).all()
    assert later["date"].min() >= windows[6].start
    params_2020 = y2020["chosen"]["params"]
    assert (preds.loc[preds["tuned_for_year"] == 2020, "entry"] == params_2020["threshold"]).all()
