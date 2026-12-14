"""End-to-end run of the pipeline on synthetic data in a temporary folder."""

import json
from dataclasses import replace

import pytest

from conftest import FAST
from nifty_strategy import pipeline
from nifty_strategy.data import market_paths, snapshot_paths, write_snapshot
from nifty_strategy.synthetic import synthetic_prices


def test_pipeline_runs_end_to_end_and_reuses_saved_searches(tmp_path, monkeypatch):
    raw = synthetic_prices(n_tickers=3, n_days=900, seed=1)
    cfg = replace(FAST, tickers=tuple(sorted(raw["ticker"].unique())), start="2018-01-01",
                  end="2021-06-15", market_symbols=("^NSEI",), validation_start="2019-07-01",
                  test_start="2020-07-01", rolling_years=(2020, 2021), rolling_quarters=2,
                  sma_days=20, luck_draws=50)
    write_snapshot(raw, {"requested": list(cfg.tickers)}, *snapshot_paths(cfg, tmp_path))
    index = raw.groupby("date")[["open", "high", "low", "close", "volume"]].mean().reset_index()
    write_snapshot(index.assign(ticker="^NSEI"), {"requested": ["^NSEI"]},
                   *market_paths(cfg, tmp_path))

    results = pipeline.run(cfg, root=tmp_path)
    out = tmp_path / cfg.results_dir
    for name in ("metrics.json", "nsga2.json", "nsga2_rolling.json", "nsga2_ranking.json",
                 "luck_test.json", "equity_full_period.png", "equity_rolling.png", "luck_test.png",
                 "equity_ranking.png"):
        assert (out / name).exists(), name
    metrics = json.loads((out / "metrics.json").read_text())
    assert [y["year"] for y in metrics["rolling"]["years"]] == [2020, 2021]
    assert [t["variant"] for t in metrics["luck_test_tuned"]] == ["common", "independent"]
    assert set(metrics["rules_test_period"]) == {"stock_trend_rule", "market_trend_rule",
                                                 "nifty50_price_index"}
    assert metrics["ranking"]["tuned"]["params"] == metrics["ranking"]["nsga2"]["chosen"]["params"]
    assert metrics["nse_comparison"] is None  # no NSE files in this folder

    # A second run loads the saved searches instead of searching again.
    def no_search(*args, **kwargs):
        pytest.fail("the saved search was not reused")

    monkeypatch.setattr(pipeline, "run_nsga2", no_search)
    monkeypatch.setattr(pipeline, "rolling_nsga2", no_search)
    monkeypatch.setattr(pipeline, "search_ranking", no_search)
    again = pipeline.run(cfg, root=tmp_path, make_charts=False)
    assert again["test_tuned"] == results["test_tuned"]
    assert again["rolling"]["tuned"] == results["rolling"]["tuned"]
    assert again["ranking"]["tuned"] == results["ranking"]["tuned"]
    # ...but not one made with other settings.
    with pytest.raises(RuntimeError, match="--retune"):
        pipeline.run(replace(cfg, n_estimators=10), root=tmp_path, make_charts=False)
    # Unless asked to use the saved settings anyway (a fresh download in Colab).
    other = pipeline.run(replace(cfg, n_estimators=10), root=tmp_path, make_charts=False,
                         allow_other_data=True)
    assert other["nsga2"]["chosen"] == results["nsga2"]["chosen"]
