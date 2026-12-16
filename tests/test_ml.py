"""The machine-learned ranking (nifty_strategy/wide/ml.py)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from nifty_strategy.wide import ml, strategy

SMALL = {"n_estimators": 30, "max_depth": 2, "learning_rate": 0.1, "min_child_weight": 1}


def _wide(n_days=820, n=40, seed=1, end=None) -> strategy.Wide:
    """``n`` stocks from 2019 with steady drifts: stock i drifts by
    0.003 * (i / (n - 1) - 0.5) a day, so the higher the number, the better
    its past and its next month. Traded value is unrelated to the drift."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n_days)
    rows = []
    for i in range(n):
        drift = 0.003 * (i / (n - 1) - 0.5)
        price = 100 * np.exp(np.cumsum(drift + 0.01 * rng.standard_normal(n_days)))
        value = 1e7 * (1 + (i * 7) % n)
        for k, d in enumerate(days):
            rows.append({"date": d, "symbol": f"S{i:02d}", "close": price[k],
                         "adj_close": price[k], "adj_open": price[k] * (1 + 0.002 * rng.standard_normal()),
                         "value": value, "isin": f"INE{i:03d}A01010"})  # fmt: skip
    df = pd.DataFrame(rows)
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    return strategy.from_panel(df)


def _universe(w, n=36):
    return strategy.liquid_universe(w, n=n, start="2020-01-31")


def test_labels_rank_next_month_from_open_to_open():
    w = _wide()
    u = _universe(w)
    y, known = ml.labels(w, u)
    assert y.iloc[-1].isna().all() and pd.isna(known.iloc[-1])  # the last outcome is not known
    d0, d1 = u.index[3], u.index[4]
    a = w.dates[w.dates.get_loc(d0) + 1]
    b = w.dates[w.dates.get_loc(d1) + 1]
    assert known.iloc[3] == b  # the open after the next decision
    members = u.columns[u.iloc[3].to_numpy()]
    opens = pd.DataFrame(w.market.opens, index=w.dates, columns=w.tickers)[members]
    ret = opens.loc[b] / opens.loc[a] - 1
    assert y.loc[d0, members].to_numpy() == pytest.approx(ret.rank(pct=True).to_numpy())
    assert y.loc[d0].drop(members).isna().all()


def test_predictions_use_only_the_past():
    w = _wide()
    u = _universe(w)
    full, info = ml.predictions(w, u, first_year=2021, seeds=1, model=SMALL)
    assert info["trained_on"].startswith("2022-01")
    cut = "2021-06-15"
    w2 = _wide(end=cut)
    part, _ = ml.predictions(w2, _universe(w2), first_year=2021, seeds=1, model=SMALL)
    assert part.index[0] == pd.Timestamp("2021-01-29") and part.index[-1] == pd.Timestamp(
        "2021-05-31"
    )
    pd.testing.assert_frame_equal(part, full.loc[part.index, part.columns])
    # no prediction before the first January model, and only for members
    assert full.index[0] == pd.Timestamp("2021-01-29")
    assert not (full.notna() & ~u.loc[full.index]).any().any()


def test_the_model_finds_a_planted_pattern():
    w = _wide()
    u = _universe(w)
    pred, info = ml.predictions(w, u, first_year=2021, seeds=2, model=SMALL)
    book = ml.ml_book(pred, u, top=8, keep=12)
    held = book.loc[book.index >= "2021-03-31"]
    drift = pd.Series({f"S{i:02d}": i for i in range(40)})
    mean_held = (held > 0).mul(drift.reindex(held.columns)).sum(axis=1) / (held > 0).sum(axis=1)
    mean_all = u.loc[held.index].mul(drift.reindex(u.columns)).sum(axis=1) / u.loc[held.index].sum(
        axis=1
    )
    assert (mean_held > mean_all + 5).all()  # it holds the stocks that keep rising
    assert set(info["importance"]) == set(ml.FEATURES)
    assert sum(info["importance"].values()) == pytest.approx(1, abs=1e-3)


def test_ml_files_and_status(tmp_path):
    w = _wide()
    u = _universe(w)
    t = strategy.strategies(w, u)
    runs = {k: strategy.backtest(w, t[k], u) for k in ("momentum", "equal_weight")}
    res = ml.run(w, u, runs, start="2022-02-01", first_year=2021, seeds=1, model=SMALL)
    status = ml.write_ml(tmp_path, w, res, stocks="the 36 most traded stocks")
    out = tmp_path / "wide" / "ml"
    for f in ("leaderboard.csv", "equity.csv", "book.csv", "ranking.csv", "status.json",
              "README.md", "paper/account.csv", "paper/trades.csv", "paper/orders.csv"):  # fmt: skip
        assert (out / f).exists(), f
    assert json.loads((out / "status.json").read_text())["test"]["passed"] is False
    board = pd.read_csv(out / "leaderboard.csv", index_col=0)
    assert list(board.index) == list(ml.NAMES)
    eq = pd.read_csv(out / "equity.csv", index_col=0)
    assert eq.iloc[0].tolist() == [1.0, 1.0, 1.0]  # all three from the first model's first trade
    book = pd.read_csv(out / "book.csv", index_col=0)
    assert book["weight"].sum() == pytest.approx(1, abs=1e-5) and len(book) == strategy.TOP
    rank = pd.read_csv(out / "ranking.csv", index_col=0)
    assert set(rank.loc[rank["in_book"]].index) == set(book.index)
    assert status["paper"]["starts_on"] == "2022-02-01" and status["paper"]["last_day"]
    acc = pd.read_csv(out / "paper" / "account.csv", index_col=0)
    assert "equal_weight" in acc.columns
    assert "paper trial" in (out / "README.md").read_text()


def test_published_decisions_never_change(tmp_path):
    w = _wide()
    u = _universe(w)
    t = strategy.strategies(w, u)
    runs = {k: strategy.backtest(w, t[k], u) for k in ("momentum", "equal_weight")}
    first = ml.run(w, u, runs, start="2021-08-02", first_year=2021, seeds=1, model=SMALL)
    ml.write_ml(tmp_path, w, first)
    published = ml.read_decisions(tmp_path / "wide" / "ml" / "decisions.csv")
    when = published["book"].index
    assert when[0] == pd.Timestamp("2021-07-30")  # the starting book's decision
    assert (published["book"] > 0).sum(axis=1).eq(strategy.TOP).all()
    # a model that comes out differently (another seed) leaves the published decisions alone
    other = {"model": SMALL | {"subsample": 0.5}, "seeds": 1, "first_year": 2021}
    moved = ml.run(w, u, runs, start="2021-08-02", **other)
    kept = ml.run(w, u, runs, start="2021-08-02", published=published, **other)
    assert not moved["book"].loc[when].equals(first["book"].loc[when])
    pd.testing.assert_frame_equal(kept["book"].loc[when], first["book"].loc[when])
    pd.testing.assert_frame_equal(kept["paper"].trades, first["paper"].trades)
    early = kept["book"].index[kept["book"].index < when[0]]
    pd.testing.assert_frame_equal(kept["book"].loc[early], moved["book"].loc[early])


def test_decisions_file_reads_back_exactly(tmp_path):
    w = _wide()
    u = _universe(w)
    t = strategy.strategies(w, u)
    runs = {k: strategy.backtest(w, t[k], u) for k in ("momentum", "equal_weight")}
    res = ml.run(w, u, runs, start="2021-08-02", first_year=2021, seeds=1, model=SMALL)
    ml.write_ml(tmp_path, w, res)
    path = tmp_path / "wide" / "ml" / "decisions.csv"
    text = path.read_text()
    published = ml.read_decisions(path)
    assert published["scores"].notna().sum(axis=1).eq(36).all()  # members only
    again = ml.run(
        w, u, runs, start="2021-08-02", published=published, first_year=2021, seeds=1, model=SMALL
    )
    ml.write_ml(tmp_path, w, again)
    assert path.read_text() == text
