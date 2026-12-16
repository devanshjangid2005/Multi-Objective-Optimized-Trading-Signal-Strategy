"""The strategy lab: engine, scores, strategies, reports and the live data fixes."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nifty_strategy.config import DEFAULT_PARAMS, Config
from nifty_strategy.data import _frame_for, adjust_for_dividends, fix_prices, snapshot_paths
from nifty_strategy.lab import (
    STRATEGIES,
    buffered_top,
    growth_at_opens,
    latest_book,
    live_config,
    luck_test,
    make_lab,
    random_twin,
    simulate_weights,
)
from nifty_strategy.lab.report import (
    NIFTY,
    check_members,
    daily_readme,
    leaderboard,
    ranking_table,
    run_all,
    write_outputs,
)
from nifty_strategy.lab.scores import _walk_forward, add_percentiles, factor_scores, last_final_day
from nifty_strategy.ranking import DEFAULT_RANKING_PARAMS, Market, build_market, simulate
from nifty_strategy.synthetic import synthetic_prices


def tiny_market() -> Market:
    dates = pd.bdate_range("2024-01-01", periods=5)
    opens = np.array([[100, 50], [100, 50], [110, 50], [110, 45], [121, 45]], dtype=float)
    return Market(dates=dates, tickers=pd.Index(["A.NS", "B.NS"]), opens=opens,
                  returns=opens[1:] / opens[:-1] - 1, rebalance_dates=dates[:0])


def test_the_engine_trades_at_the_next_open_lets_weights_drift_and_pays_costs():
    market = tiny_market()
    targets = pd.DataFrame({"A.NS": [0.5], "B.NS": [0.5]}, index=market.dates[:1])
    daily = simulate_weights(targets, market, cost_per_side=0.0015)
    assert list(daily.index) == list(market.dates[1:4])  # bought at the open of day 1
    assert daily["turnover"].tolist() == [1.0, 0.0, 0.0]
    # Half in A (+10%, 0, +10%) and half in B (0, -10%, 0), after 15 bp on the purchase.
    growth = (1 + daily["net"]).prod()
    assert growth == pytest.approx(0.9985 * (0.5 * 1.1 * 1.1 + 0.5 * 0.9))
    assert daily["gross"].iloc[1] == pytest.approx(-0.10 * 0.5 / 1.05)  # B drifted below half

    switch = pd.DataFrame({"A.NS": [0.5, 1.0], "B.NS": [0.5, 0.0]}, index=market.dates[[0, 2]])
    daily = simulate_weights(switch, market, cost_per_side=0.0015)
    assert daily["turnover"].iloc[2] == pytest.approx(2 * 0.45)  # sell B's 45%, buy A up to 100%
    assert daily["net"].iloc[2] == pytest.approx((1 - 0.0015 * 0.9) * 1.1 - 1)

    hold = pd.DataFrame({"A.NS": [0.5, 0.5], "B.NS": [0.5, 0.5]}, index=market.dates[[0, 2]])
    drifted = simulate_weights(hold, market, cost_per_side=0.0015, drift=True)
    assert drifted["turnover"].iloc[2] == 0.0  # both names kept, so nothing is traded
    assert simulate_weights(hold, market, 0.0015)["turnover"].iloc[2] == pytest.approx(0.1)


def test_growth_is_the_value_at_each_open_starting_from_one():
    market = tiny_market()
    targets = pd.DataFrame({"A.NS": [1.0], "B.NS": [0.0]}, index=market.dates[:1])
    daily = simulate_weights(targets, market, cost_per_side=0.0)
    growth = growth_at_opens(daily[["net"]], market.dates)
    assert list(growth.index) == list(market.dates[1:])  # bought at the open of day 1
    assert growth["net"].tolist() == pytest.approx([1.0, 1.1, 1.1, 1.21])  # A's opens / 100
    with pytest.raises(ValueError, match="before its last day"):
        growth_at_opens(daily[["net"]], market.dates[:-1])


def test_the_engine_refuses_leverage_shorts_and_non_members():
    market = tiny_market()
    day0 = market.dates[:1]
    with pytest.raises(ValueError, match="more than 1"):
        simulate_weights(pd.DataFrame({"A.NS": [0.7], "B.NS": [0.7]}, index=day0), market, 0.0)
    with pytest.raises(ValueError, match="negative"):
        simulate_weights(pd.DataFrame({"A.NS": [-0.5]}, index=day0), market, 0.0)
    members = pd.DataFrame(True, index=market.dates, columns=market.tickers)
    members.loc[market.dates[0], "B.NS"] = False
    with pytest.raises(ValueError, match="B.NS is not an index member"):
        simulate_weights(pd.DataFrame({"A.NS": [0.5], "B.NS": [0.5]}, index=day0), market, 0.0,
                         members=members)


def test_new_names_are_scaled_to_the_cash_left_when_weights_drift():
    market = tiny_market()
    targets = pd.DataFrame({"A.NS": [0.5, 0.5], "B.NS": [0.0, 0.5]}, index=market.dates[[0, 2]])
    daily = simulate_weights(targets, market, 0.0, drift=True)
    # A grew to 0.55 / 1.05 of the book and is kept; B gets only the cash left.
    assert daily["exposure"].iloc[2] == pytest.approx(1.0)
    assert daily["turnover"].iloc[2] == pytest.approx(1 - 0.55 / 1.05)
    assert daily["holdings"].iloc[2] == 2
    assert latest_book(targets).to_dict() == {"A.NS": 0.5, "B.NS": 0.5}


def test_the_engine_reproduces_the_weekly_ranking_book():
    prices = synthetic_prices(n_tickers=8, n_days=300, seed=5)
    market = build_market(prices)
    rng = np.random.default_rng(0)
    rows = [{"date": d, "ticker": t, "prob": rng.random()}
            for d in market.rebalance_dates for t in market.tickers]
    preds = pd.DataFrame(rows)
    expected, _ = simulate(preds, market, top_k=3, buffer=2, cost_per_side=0.0015)

    score = preds.pivot(index="date", columns="ticker", values="prob").reindex(
        index=market.dates, columns=market.tickers)
    targets = buffered_top(score, score.notna(), market.rebalance_dates, 3, 2)
    got = simulate_weights(targets, market, 0.0015)
    common = expected.index.intersection(got.index)
    assert len(common) == len(expected) > 200
    np.testing.assert_allclose(got.loc[common, "net"], expected.loc[common, "net"], atol=1e-12)
    np.testing.assert_allclose(got.loc[common, "turnover"], expected.loc[common, "turnover"],
                               atol=1e-12)


def test_factor_scores_use_only_past_prices():
    prices = synthetic_prices(n_tickers=2, n_days=400, seed=7)
    cutoff = prices["date"].sort_values().unique()[300]
    changed = prices.copy()
    later = changed["date"] > cutoff
    changed.loc[later, ["open", "high", "low", "close"]] *= 1.5
    a, b = factor_scores(prices), factor_scores(changed)
    cols = ["momentum", "trend", "volatility", "week_return"]
    early = a["date"] <= cutoff
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])

    one = prices[prices["ticker"] == prices["ticker"].iloc[0]].sort_values("date")
    c = one["close"].to_numpy()
    scores = a[a["ticker"] == one["ticker"].iloc[0]].sort_values("date")
    assert scores["momentum"].iloc[300] == pytest.approx(c[300 - 21] / c[300 - 252] - 1)
    assert scores["week_return"].iloc[300] == pytest.approx(c[300] / c[295] - 1)


def test_live_config_reaches_today_and_keeps_the_research_settings():
    cfg = live_config("2026-12-14")
    assert cfg.end == "2026-12-15" and cfg.start == Config().start
    assert len(cfg.tickers) == 84 and set(Config().tickers) < set(cfg.tickers)
    assert cfg.adjust == "local" and Config().adjust == "yahoo"
    assert {k: v for k, v in cfg.to_dict().items() if k not in ("end", "tickers", "adjust")} == \
        {k: v for k, v in Config().to_dict().items() if k not in ("end", "tickers", "adjust")}
    assert snapshot_paths(cfg, Path("."))[0].name.endswith("_local.csv.gz")
    assert not snapshot_paths(Config(), Path("."))[0].name.endswith("_local.csv.gz")


def test_a_run_before_the_days_prices_are_final_stops_at_the_day_before():
    # 12:17 IST on a Wednesday is mid-session: Tuesday is the last finished day
    assert last_final_day("2026-12-16 12:17") == pd.Timestamp("2026-12-15")
    assert last_final_day("2026-12-16 17:59") == pd.Timestamp("2026-12-15")
    assert last_final_day("2026-12-16 18:00") == pd.Timestamp("2026-12-16")
    assert last_final_day("2026-12-16 19:10") == pd.Timestamp("2026-12-16")
    assert last_final_day("2026-12-17 00:30") == pd.Timestamp("2026-12-16")
    # without a date, the lab asks for prices up to that day only (Yahoo's end is exclusive)
    day = last_final_day()
    assert live_config().end == (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def test_local_dividend_adjustment_uses_yahoos_factors_and_keeps_exact_ties():
    days = pd.bdate_range("2024-01-01", periods=6)
    raw = pd.DataFrame({"open": [100.0, 101.0, 101.0, 99.0, 98.0, 98.0],
                        "high": [102.0, 102.0, 101.5, 100.0, 99.0, 98.5],
                        "low": [99.0, 100.0, 100.5, 98.0, 97.0, 97.5],
                        "close": [101.0, 101.0, 100.0, 98.0, 98.0, 98.0],
                        "volume": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
                        "dividends": [0.0, 0.0, 2.0, 0.0, 0.0, 0.98]}, index=days)
    adj = adjust_for_dividends(raw)
    after_first, after_second = 1 - 2.0 / 101.0, 1 - 0.98 / 98.0
    factor = [after_first * after_second] * 2 + [after_second] * 3 + [1.0]
    for col in ("open", "high", "low", "close"):
        np.testing.assert_allclose(adj[col], raw[col] * factor, rtol=1e-15)
    assert (adj["volume"] == raw["volume"]).all()
    # An unchanged close stays exactly unchanged, so ties survive the adjustment.
    close = adj["close"].to_numpy()
    assert close[0] == close[1] and close[3] == close[4]


def test_a_local_download_frame_reports_its_gap_to_yahoos_adjusted_close():
    days = pd.bdate_range("2024-01-01", periods=3)
    cols = pd.MultiIndex.from_product([["X.NS"], ["Open", "High", "Low", "Close", "Adj Close",
                                                  "Volume", "Dividends", "Stock Splits"]])
    raw = pd.DataFrame([[10, 11, 9, 10, 9.0000005, 5, 0, 0], [10, 11, 9, 10, 9.0, 5, 0, 0],
                        [9, 9.5, 8.5, 9, 9.0, 5, 1.0, 0]], index=days, columns=cols, dtype=float)
    df = _frame_for(raw, "X.NS", "local")
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert df["close"].tolist() == pytest.approx([9.0, 9.0, 9.0], rel=1e-15)
    assert df.attrs["adj_close_gap"] == pytest.approx(0.5e-6 / 9.0000005, rel=1e-3)
    assert _frame_for(raw, "X.NS", "yahoo")["close"].tolist() == [10.0, 10.0, 9.0]


def test_price_fixes_apply_only_while_the_jump_is_in_the_data():
    raw = pd.DataFrame({"date": pd.to_datetime(["2025-10-13", "2025-10-14"] * 2),
                        "ticker": ["TATAMOTORS.NS"] * 2 + ["TRENT.NS"] * 2,
                        "open": [679.0, 400.0, 10.0, 10.0], "high": [679.4, 421.55, 10.0, 10.0],
                        "low": [658.1, 376.3, 10.0, 10.0], "close": [660.75, 395.45, 10.0, 10.0],
                        "volume": [100.0, 200.0, 5.0, 5.0]})
    fixed, applied = fix_prices(raw)
    assert [a["ticker"] for a in applied] == ["TATAMOTORS.NS"]
    assert fixed.loc[0, "close"] == pytest.approx(400.0)
    assert fixed.loc[0, "volume"] == 100.0  # a spin-off leaves the share count alone
    already = raw.copy()
    already.loc[0, ["open", "high", "low", "close"]] *= 400.0 / 660.75  # adjusted upstream
    _, applied = fix_prices(already)
    assert applied == []


# --------------------------------------------------------------------------
# A small lab on synthetic data
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def lab():
    prices = synthetic_prices(n_tickers=12, n_days=1200, start="2020-06-01", seed=11)
    index = prices.groupby("date")[["open", "high", "low", "close"]].mean().reset_index()
    index["symbol"] = "^NSEI"
    cfg = Config(n_estimators=10, point_in_time=False)
    return make_lab(prices, index, cfg, dict(DEFAULT_RANKING_PARAMS, top_k=3, buffer=2),
                    dict(DEFAULT_PARAMS), min_train=300, seeds=2)


def test_every_strategy_runs_and_respects_the_rules(lab):
    runs = run_all(lab)
    assert set(runs) == set(STRATEGIES)
    for name, run in runs.items():
        t = run["targets"]
        assert (t.to_numpy() >= 0).all() and (t.sum(axis=1) <= 1 + 1e-9).all(), name
        assert t.index.min() >= lab.first_scored, name
        assert run["daily"]["net"].notna().all(), name
    held = (runs["model_ranking"]["targets"] > 0).sum(axis=1)
    assert held.max() == 3


def test_week_and_month_ends_count_the_last_day_when_it_closes_the_period(lab):
    dates = pd.Series(lab.dates, index=lab.dates)
    week_last = set(dates.groupby(lab.dates.to_period("W-SUN")).max())
    month_last = set(dates.groupby(lab.dates.to_period("M")).max())
    assert set(lab.week_ends()) <= week_last and set(lab.month_ends()) <= month_last
    last = lab.dates[-1]
    assert (last in lab.week_ends()) == (last.day_of_week == 4)
    assert (last in lab.month_ends()) == (last + pd.offsets.BMonthEnd(0) == last)
    shortened = pd.DatetimeIndex([d for d in lab.dates if d <= pd.Timestamp("2022-06-24")])
    assert shortened[-1].day_of_week == 4  # a run made after a Friday close decides that week
    market = Market(dates=shortened, tickers=lab.market.tickers,
                    opens=lab.market.opens[:len(shortened)],
                    returns=lab.market.returns[:len(shortened) - 1],
                    rebalance_dates=lab.market.rebalance_dates)
    assert dataclasses.replace(lab, market=market).week_ends()[-1] == shortened[-1]


def test_the_reports_cover_every_strategy_and_the_index(lab, tmp_path):
    runs = run_all(lab, ["equal_weight", "model_ranking", "daily_signal"])
    board = leaderboard(lab, runs)
    assert set(board["strategy"]) == {"equal_weight", "model_ranking", "daily_signal", NIFTY}
    for _period, b in board.groupby("period"):
        assert b["cagr"].is_monotonic_decreasing
    table = ranking_table(lab)
    assert len(table) == 12 and table["model_rank"].tolist() == sorted(table["model_rank"])
    assert check_members(lab, None) == {"status": "unavailable"}
    status = write_outputs(tmp_path, lab, runs, board, table, {"status": "skipped"})
    assert (tmp_path / "rankings" / f"{lab.dates[-1]:%Y-%m-%d}.csv").exists()
    assert (tmp_path / "charts" / "leaderboard.png").exists()
    equity = pd.read_csv(tmp_path / "equity.csv", index_col="date", parse_dates=True)
    assert set(equity.columns) == {"equal_weight", "model_ranking", "daily_signal", NIFTY}
    growth = (1 + runs["equal_weight"]["daily"]["net"]).prod()
    assert equity["equal_weight"].iloc[-1] == pytest.approx(growth, rel=1e-4)
    assert equity.index[-1] == lab.dates[-1] and (equity.iloc[0] == 1).all()
    assert status["ranking_date"] == str(lab.dates[-1].date())
    assert status["cost_per_side"] == lab.cfg.cost_per_side
    assert set(board["short"]) >= {"Equal weight", "NIFTY 50 index"}
    assert "| 1 |" in daily_readme(lab, table, board, status["books"], {"status": "ok"})


# --------------------------------------------------------------------------
# Seed averaging, new scores and the luck test
# --------------------------------------------------------------------------

def test_model_probabilities_are_averaged_over_seeds():
    rng = np.random.default_rng(3)
    window = dataclasses.make_dataclass("W", ["X_train", "y_train", "X_test", "test_rows"])(
        rng.normal(size=(300, 4)), rng.integers(0, 2, 300), rng.normal(size=(20, 4)),
        np.arange(5, 25))
    cfg = Config(n_estimators=20)
    params = dict(DEFAULT_RANKING_PARAMS, subsample=0.7, colsample_bytree=0.7)
    single = [_walk_forward([window], 30, dataclasses.replace(cfg, seed=cfg.seed + k), params)
              for k in range(3)]
    averaged = _walk_forward([window], 30, cfg, params, seeds=3)
    np.testing.assert_allclose(averaged[5:25], np.mean([p[5:25] for p in single], axis=0))
    assert np.isnan(averaged[:5]).all() and np.isnan(averaged[25:]).all()
    assert not np.allclose(single[0][5:25], single[1][5:25])  # the seed matters on its own


def test_risk_adjusted_momentum_is_the_mean_z_score_of_return_over_volatility():
    day = pd.Timestamp("2024-01-31")
    scores = pd.DataFrame({"date": [day] * 3, "ticker": ["A.NS", "B.NS", "C.NS"],
                           "ret_6m": [0.10, 0.20, 0.30], "ret_12m": [0.2, 0.2, 0.8],
                           "volatility_1y": [0.1, 0.2, 0.2]})
    for col in ("rank_prob", "momentum", "trend", "volatility", "week_return"):
        scores[col] = [0.1, 0.2, 0.3]
    out = add_percentiles(scores)

    def z(x):
        x = np.asarray(x)
        return (x - x.mean()) / x.std(ddof=1)
    expected = (z([1.0, 1.0, 1.5]) + z([2.0, 1.0, 4.0])) / 2
    np.testing.assert_allclose(out["risk_adj_momentum"], expected)
    assert out["pct_risk_adj_momentum"].tolist() == [0.0, 0.5, 1.0] or \
        out.loc[out["risk_adj_momentum"].idxmax(), "pct_risk_adj_momentum"] == 1.0


def test_a_random_twin_holds_as_many_stocks_at_the_same_weights_and_trades_alike():
    dates = pd.bdate_range("2024-01-01", periods=6)
    cols = [f"S{i}.NS" for i in range(10)]
    universe = pd.DataFrame(True, index=dates, columns=cols)
    universe.loc[dates[3]:, "S9.NS"] = False  # leaves the index
    held = [["S0", "S1", "S2"], ["S0", "S1", "S2"], ["S0", "S1", "S3"], ["S4", "S1", "S3"],
            ["S4", "S1", "S3"], ["S5", "S6"]]
    weights = [[0.5, 0.3, 0.2]] * 5 + [[0.6, 0.4]]
    targets = pd.DataFrame(0.0, index=dates, columns=cols)
    for d, names, w in zip(dates, held, weights):
        targets.loc[d, [n + ".NS" for n in names]] = w
    for seed in range(20):
        twin = random_twin(targets, universe, np.random.default_rng(seed))
        assert twin.index.equals(targets.index)
        for d in dates:
            got, want = twin.loc[d], targets.loc[d]
            assert sorted(got[got > 0]) == sorted(want[want > 0])
            assert universe.loc[d, got[got > 0].index].all()
        sold_real = ((targets.shift() > 0) & (targets == 0)).sum(axis=1)
        sold_twin = ((twin.shift() > 0) & (twin == 0)).sum(axis=1)
        forced = ((twin.shift() > 0) & ~universe).sum(axis=1)
        assert (sold_twin >= sold_real).all() and (sold_twin <= sold_real + forced).all()
    everyone = pd.DataFrame(0.1, index=dates[:3], columns=cols)
    assert random_twin(everyone, universe, np.random.default_rng(0)).equals(everyone)


def test_the_new_strategies_and_the_luck_test_run_on_the_lab(lab):
    assert lab.model_seeds == 2
    inv = STRATEGIES["inverse_volatility"].build(lab)
    np.testing.assert_allclose(inv.sum(axis=1), 1.0)
    vol = lab.wide("volatility_1y").loc[inv.index[-1]]
    w = inv.iloc[-1]
    np.testing.assert_allclose((w * vol).dropna(), (w * vol).dropna().iloc[0])
    res = luck_test(lab, "momentum", draws=5)
    assert set(res) == {"since_2021", "after_study", "full"}
    for r in res.values():
        assert len(r["twins"]) == 5 and 0.0 <= r["percentile"] <= 1.0


def test_52_week_high_and_residual_momentum_hold_the_ten_best_scores(lab):
    high = STRATEGIES["high_52w"].build(lab)
    day = high.index[-1]
    members = lab.universe.loc[day]
    members = members[members].index
    near = (lab.close / lab.close.rolling(252, min_periods=200).max()).loc[day, members]
    held = high.loc[day][high.loc[day] > 0].index
    assert len(held) == 10 and near[held].min() >= near.drop(held).max()

    resid = STRATEGIES["residual_momentum"].build(lab)
    day = resid.index[-1]
    t = lab.dates.get_loc(day)
    r = np.log(lab.close / lab.close.shift(1))
    market = r.where(lab.universe).mean(axis=1)
    expected = {}
    for ticker in members:
        beta, alpha = np.polyfit(market.iloc[t - 755:t + 1], r[ticker].iloc[t - 755:t + 1], 1)
        e = r[ticker].iloc[t - 251:t - 20] - alpha - beta * market.iloc[t - 251:t - 20]
        expected[ticker] = e.sum() / e.std(ddof=1)
    expected = pd.Series(expected)
    held = resid.loc[day][resid.loc[day] > 0].index
    assert len(held) == 10 and expected[held].min() >= expected.drop(held).max()
    np.testing.assert_allclose(resid.loc[day, held].sum(), 1.0)


def test_the_lab_never_replaces_a_later_ranking_with_an_earlier_one(lab, tmp_path, monkeypatch):
    from nifty_strategy.lab import __main__ as cli
    monkeypatch.setattr(cli, "build_lab", lambda *a, **k: lab)
    monkeypatch.setattr(cli, "live_config", lambda *a, **k: None)
    later = (lab.dates[-1] + pd.Timedelta(days=3)).date()
    (tmp_path / "status.json").write_text(json.dumps({"ranking_date": str(later)}))
    assert cli.main(["--out", str(tmp_path), "--no-check", "--no-charts"]) == 4
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]
    (tmp_path / "status.json").write_text(json.dumps({"ranking_date": str(lab.dates[-1].date())}))
    assert cli.main(["--out", str(tmp_path), "--no-check", "--no-charts",
                     "--strategies", "equal_weight"]) == 0
    assert json.loads((tmp_path / "status.json").read_text())["ranking_date"] == str(
        lab.dates[-1].date())
