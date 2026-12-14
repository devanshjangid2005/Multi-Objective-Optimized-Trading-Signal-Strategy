"""NSGA-II smoke test: runs, respects its bounds, and returns a Pareto front."""

from conftest import FAST
from nifty_strategy.model import prepare_windows
from nifty_strategy.tuning import GENES, run_nsga2


def test_nsga2_returns_a_front_and_a_choice_within_bounds(dataset):
    windows = prepare_windows(dataset, FAST, min_train=100, min_test=20)[:3]
    result = run_nsga2(dataset, windows, FAST)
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
