"""Tests for the wide-universe momentum package (synthetic data, no network)."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from nifty_strategy.wide import actions, archive, panel, paper, stocks, strategy
from nifty_strategy.wide.report import leaderboard, preview, write_outputs


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def test_urls_switch_format_in_july_2024():
    assert archive.bhav_url(pd.Timestamp("2017-09-07")).endswith(
        "/content/historical/EQUITIES/2017/SEP/cm07SEP2017bhav.csv.zip"
    )
    assert archive.bhav_url(pd.Timestamp("2024-10-28")).endswith(
        "/content/cm/BhavCopy_NSE_CM_0_0_0_20241028_F_0000.csv.zip"
    )
    assert archive.report_url(pd.Timestamp("2017-09-07")).endswith("/pr/PR070917.zip")


def test_parse_old_bhavcopy_keeps_equity_series():
    text = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,"
        "TOTALTRADES,ISIN,\n"
        "RELIANCE,EQ,823,832.5,815,818.1,816.6,1645.4,7408536,6093238362.2,07-SEP-2017,1,INE002A01018,\n"
        "RELIANCE,BL,820,820,820,820,820,1645.4,10,8200,07-SEP-2017,1,INE002A01018,\n"
        "XYZ,BE,10,11,9,10.5,10.5,10,100,1050,07-SEP-2017,3,INE999X01011,\n"
    )
    df = panel.parse_bhavcopy(_zip("cm07SEP2017bhav.csv", text), pd.Timestamp("2017-09-07"))
    assert list(df["raw_symbol"]) == ["RELIANCE", "XYZ"]
    r = df.iloc[0]
    assert (r["open"], r["close"], r["prevclose"], r["value"]) == (
        823.0,
        818.1,
        1645.4,
        6093238362.2,
    )
    assert r["isin"] == "INE002A01018" and r["date"] == pd.Timestamp("2017-09-07")
    with pytest.raises(ValueError):
        panel.parse_bhavcopy(_zip("x.csv", text), pd.Timestamp("2017-09-08"))


def test_parse_udiff_bhavcopy():
    text = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,"
        "FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,"
        "LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,"
        "TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4\n"
        "2024-10-28,2024-10-28,CM,NSE,STK,2885,INE002A01018,RELIANCE,EQ,,,,,RELIANCE IND,"
        "1337.00,1353.00,1322.10,1334.35,1335.00,2655.70,,1334.35,,,10824350,14479733719.25,"
        "368817,F1,1,,,,,\n"
    )
    df = panel.parse_bhavcopy(_zip("BhavCopy.csv", text), pd.Timestamp("2024-10-28"))
    assert len(df) == 1 and df["close"].iat[0] == 1334.35 and df["prevclose"].iat[0] == 2655.70


def test_update_archive_marks_old_404s_only(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(url, *a, **k):
        calls.append(url)
        if "symbolchange" in url:
            return 200, b"NAME OF THE COMPANY,OLD SYMBOL,NEW SYMBOL,EFFECTIVE DATE\n"
        if "BhavCopy" in url or "bhav.csv.zip" in url:
            return 404, None
        return 404, None

    monkeypatch.setattr(archive, "fetch", fake_fetch)
    out = archive.update_archive(tmp_path, "2026-12-01", "2026-12-14", workers=1)
    assert out["fetched"]["ok"] == 0
    missing = sorted(p.stem for p in (tmp_path / "bhav").glob("*.missing"))
    assert "2026-12-01" in missing and "2026-12-14" not in missing  # recent days are retried
    assert (tmp_path / "symbolchange.csv").exists()
    assert not any((tmp_path / name).exists() for name in archive.NAME_LISTS)  # no names, no stop
    calls.clear()
    archive.update_archive(tmp_path, "2026-12-01", "2026-12-14", workers=1)
    assert not any("2026/DEC/cm01DEC" in c or "20261201" in c for c in calls)


def test_update_archive_gives_up_when_nse_refuses_and_stops_on_time(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "fetch", lambda url, *a, **k: (403, None))
    with pytest.raises(RuntimeError, match="refused the first 5 downloads"):
        archive.update_archive(tmp_path, "2026-01-01", "2026-06-30", workers=1, give_up_after=5)
    assert not list((tmp_path / "bhav").glob("*"))  # nothing marked missing

    def fake_fetch(url, *a, **k):
        if "symbolchange" in url:
            return 200, b"NAME OF THE COMPANY,OLD SYMBOL,NEW SYMBOL,EFFECTIVE DATE\n"
        return 404, None

    monkeypatch.setattr(archive, "fetch", fake_fetch)
    with pytest.raises(RuntimeError, match="files were not tried"):
        archive.update_archive(tmp_path, "2026-01-01", "2026-06-30", workers=1, max_minutes=0)
    done = len(list((tmp_path / "bhav").glob("*.missing")))
    assert 1 <= done < 100  # stopped early, with the first files kept
    out = archive.update_archive(tmp_path, "2026-01-01", "2026-06-30", workers=1)
    assert out["fetched"]["missing"] > 100  # the next run carries on


# --------------------------------------------------------------------------
# Corporate-action lists
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "purpose,kind,value",
    [
        ("BONUS 1:1", "bonus", 0.5),
        ("BONUS 1:2", "bonus", 2 / 3),
        ("FVSPLT FRM RS 10 TO RE 1", "split", 0.1),
        ("FV SPLIT RS.2/- TO RE.1/-", "split", 0.5),
        ("CONSOLIDATION RE1 TO RS10", "consol", 10.0),
    ],
)
def test_share_events(purpose, kind, value):
    bc = pd.DataFrame(
        {
            "series": ["EQ"],
            "symbol": ["A"],
            "ex_date": [pd.Timestamp("2020-01-02")],
            "purpose": [purpose],
            "published": [pd.Timestamp("2019-12-25")],
        }
    )
    ev = actions.events_from_lists(bc)
    row = ev[ev["kind"] == kind]
    assert len(row) == 1 and row["factor"].iat[0] == pytest.approx(value)


def test_bonus_with_split_gives_both_and_bonus_debentures_none():
    bc = pd.DataFrame(
        {
            "series": ["EQ", "EQ"],
            "symbol": ["A", "B"],
            "ex_date": [pd.Timestamp("2020-01-02")] * 2,
            "purpose": ["BON 1:1/SPLIT RS.10TORS.2", "SCH OF AGMT-BONUS DEB 6:1"],
            "published": [pd.Timestamp("2019-12-25")] * 2,
        }
    )
    ev = actions.events_from_lists(bc)
    a = ev[ev["symbol"] == "A"].set_index("kind")["factor"]
    assert a["bonus"] == pytest.approx(0.5) and a["split"] == pytest.approx(0.2)
    assert "bonus" not in set(ev.loc[ev["symbol"] == "B", "kind"])


@pytest.mark.parametrize(
    "purpose,amount,pct",
    [
        ("AGM/DIV-RS 2.50 PER SHARE", 2.5, False),
        ("DIV-FIN RE.0.8+SPL RE.0.2", 1.0, False),
        ("AGM/DIV-RS.6/- PER SHARE/SPL DIV-RS.4/-", 10.0, False),
        ("INT DIV-RE.0.75 PER SHARE (FV RS 2)", 0.75, False),
        ("FV SPL-RS10TORE1/DIV-1.50", 1.5, False),
        ("AGM/DIV-2.50/BONUS 1:10", 2.5, False),
        ("INTERIM DIVIDEND", np.nan, False),
        ("DIV-25%", np.nan, True),
    ],
)
def test_dividend_amounts(purpose, amount, pct):
    got, is_pct = actions.dividend_amount(purpose)
    assert is_pct == pct
    assert (np.isnan(got) and np.isnan(amount)) or got == pytest.approx(amount)


def test_parse_bc_handles_commas_and_both_date_styles():
    text = (
        "# report of 2017-09-06\n"
        "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
        "EQ,ABC,Abc, Ltd,09/09/2017, , ,07/09/2017, , ,BONUS 1:1\n"
        "EQ,XYZ,Xyz Ltd,2025-11-12,,,2025-11-12,,,DIV - RS 2 PER SH\n"
    )
    rows = actions.parse_bc(text, pd.Timestamp("2017-09-06"))
    assert [r["symbol"] for r in rows] == ["ABC", "XYZ"]
    assert rows[0]["EX_DT"] == "07/09/2017" and rows[1]["EX_DT"] == "2025-11-12"


def test_postponed_dividend_counts_once():
    ev = pd.DataFrame(
        {
            "symbol": ["A", "A", "A"],
            "kind": ["dividend"] * 3,
            "ex_date": pd.to_datetime(["2020-04-17", "2020-05-29", "2020-08-27"]),
            "published": pd.to_datetime(["2020-04-08", "2020-05-20", "2020-08-19"]),
            "amount": [349.0, 349.0, 349.0],
            "factor": np.nan,
            "ratio": np.nan,
            "price": np.nan,
            "purpose": ["x", "y", "z"],
        }
    )
    out = actions.collapse(ev)  # moved by six weeks; a quarter later is a new dividend
    assert list(out["ex_date"].dt.strftime("%m-%d")) == ["05-29", "08-27"]


def test_dividends_on_one_day_add_up_and_their_copies_count_once():
    lines = [  # (series, listed as, purpose, published)
        ("EQ", "TWO", "AGM/DIV - RS 65 PER SH", "2021-04-14"),  # before the interim was declared
        ("EQ", "TWO", "AGM/DIV - RS 65 PER SH", "2021-04-21"),
        ("EQ", "TWO", "INTDIV - RS 25 PER SH", "2021-04-21"),
        ("BE", "TWO", "AGM/DIV - RS 65 PER SH", "2021-04-21"),
        ("BE", "TWO", "INTDIV - RS 25 PER SH", "2021-04-21"),
        ("EQ", "WORD", "AGM/DIV-RS 1.90/-", "2021-04-21"),  # one amount worded twice
        ("EQ", "WORD", "AGM/DIV-RS 1.90 PER SH", "2021-04-21"),
        ("BE", "TYPO", "AGM/DIV 4+INT DIV 4.50", "2021-04-21"),  # the series disagree
        ("EQ", "TYPO", "AGM/DIV4.40+INT DIV 4.50", "2021-04-21"),
        ("EQ", "OLDNAME", "AGM/DIVRE 0.05 PER SHARE", "2021-04-21"),  # listed under both names
        ("EQ", "NEWNAME", "AGM/DIV RE 0.50 PER SH", "2021-04-21"),
    ]
    bc = pd.DataFrame(lines, columns=["series", "symbol", "purpose", "published"])
    bc["published"] = pd.to_datetime(bc["published"])
    bc["ex_date"] = pd.Timestamp("2021-04-29")
    ev = actions.events_from_lists(bc)
    ev["symbol"] = ev["symbol"].replace({"OLDNAME": "NEWNAME"})
    out = actions.collapse(ev)
    latest = out.sort_values("published", kind="mergesort").groupby("symbol")["amount"].last()
    assert latest.to_dict() == pytest.approx(
        {"NEWNAME": 0.5, "TWO": 90.0, "TYPO": 8.9, "WORD": 1.9}
    )
    assert sorted(out.loc[out["symbol"] == "TWO", "amount"]) == [65.0, 90.0]


def test_the_dividend_kept_for_a_day_does_not_depend_on_other_rows():
    flat = [(100.0, 100.0)] * 4 + [(93.0, 93.0)] * 3
    p = _panel({f"S{i:02d}": flat for i in range(12)})
    day = pd.bdate_range("2020-01-01", periods=7)[4]
    rows = [{"symbol": "S00", "ex_date": day, "kind": "dividend", "amount": a} for a in (5.0, 2.0)]
    rows += [  # other stocks, one dividend each, on the same day and listed in the same week
        {"symbol": f"S{i:02d}", "ex_date": day, "kind": "dividend", "amount": float(i)}
        for i in range(1, 12)
    ]
    ev = _events(rows)
    first = None
    for seed in range(6):
        adj, _ = actions.adjust(p, ev.sample(frac=1.0, random_state=seed))
        close = adj.pivot(index="date", columns="symbol", values="adj_close")
        assert close["S00"].iat[0] == pytest.approx(100.0 * (1 - 7.0 / 100.0))
        if first is None:
            first = close
        pd.testing.assert_frame_equal(close, first, check_exact=True)


# --------------------------------------------------------------------------
# Adjustment
# --------------------------------------------------------------------------


def _panel(
    paths: dict[str, list[tuple[float, float]]], start="2020-01-01", gaps=None
) -> pd.DataFrame:
    """paths: symbol -> [(open, close), ...] on consecutive business days."""
    rows = []
    for sym, oc in paths.items():
        days = pd.bdate_range(start, periods=len(oc))
        if gaps and sym in gaps:
            days = days + pd.to_timedelta(
                [0] * gaps[sym][0] + [gaps[sym][1]] * (len(oc) - gaps[sym][0]), unit="D"
            )
        prev = None
        for d, (o, c) in zip(days, oc):
            rows.append(
                {
                    "date": d,
                    "raw_symbol": sym,
                    "symbol": sym,
                    "series": "EQ",
                    "open": o,
                    "high": max(o, c),
                    "low": min(o, c),
                    "close": c,
                    "prevclose": prev if prev is not None else c,
                    "qty": 1.0,
                    "value": 1e8,
                    "isin": f"INE{sym:0>3}A01010",
                }
            )
            prev = c
    return pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)


def _events(rows):
    ev = pd.DataFrame(rows)
    for c in ("factor", "amount", "ratio", "price"):
        if c not in ev:
            ev[c] = np.nan
    ev["published"] = ev["ex_date"] - pd.Timedelta(days=7)
    ev["purpose"] = ev["kind"]
    return ev


def test_adjust_bonus_dividend_moved_split_and_unlisted_split():
    flat = [(100.0, 100.0)] * 4
    p = _panel(
        {
            "BON": flat + [(50.0, 50.0)] * 3,  # 1:1 bonus on day 5
            "DIV": flat + [(90.0, 90.0)] * 3,  # Rs 10 dividend on day 5
            "MOV": flat + [(20.0, 20.0)] * 3,  # split listed two days early
            "UNL": flat + [(20.0, 20.0)] * 3,  # 5:1 split nobody listed
            "CRA": flat + [(90.0, 80.0)] * 3,  # a real fall: no adjustment
        }
    )
    day = pd.bdate_range("2020-01-01", periods=7)
    ev = _events(
        [
            {"symbol": "BON", "ex_date": day[4], "kind": "bonus", "factor": 0.5},
            {"symbol": "DIV", "ex_date": day[4], "kind": "dividend", "amount": 10.0},
            {"symbol": "MOV", "ex_date": day[2], "kind": "split", "factor": 0.2},
        ]
    )
    adj, report = actions.adjust(p, ev)
    close = adj.pivot(index="date", columns="symbol", values="adj_close")
    assert close["BON"].round(6).nunique() == 1 and close["BON"].iat[0] == pytest.approx(50.0)
    assert close["DIV"].iat[0] == pytest.approx(90.0) and close["DIV"].iat[-1] == pytest.approx(
        90.0
    )
    assert close["MOV"].round(6).nunique() == 1
    assert report["share_events"]["moved"] and close["UNL"].round(6).nunique() == 1
    assert report["unlisted_gaps"]["count"] == 1
    assert close["CRA"].iat[0] == pytest.approx(100.0) and close["CRA"].iat[-1] == pytest.approx(
        80.0
    )


def test_adjust_demerger_uses_special_session_open_and_skips_suspensions():
    p = _panel(
        {
            "DEM": [(100.0, 100.0)] * 4 + [(60.0, 61.0)] * 2,
            "SUS": [(100.0, 100.0)] * 4 + [(25.0, 25.0)] * 2,
        },
        gaps={"SUS": (4, 40)},
    )  # SUS resumes 40 days later at a quarter of the price
    day = pd.bdate_range("2020-01-01", periods=6)
    ev = _events([{"symbol": "DEM", "ex_date": day[4], "kind": "demerger"}])
    adj, report = actions.adjust(p, ev)
    dem = adj[adj["symbol"] == "DEM"]["adj_close"].to_numpy()
    assert dem[3] == pytest.approx(60.0) and dem[4] == pytest.approx(61.0)
    sus = adj[adj["symbol"] == "SUS"]["adj_close"].to_numpy()
    assert sus[0] == pytest.approx(100.0) and sus[-1] == pytest.approx(25.0)
    assert report["demergers"][0][0] == "DEM"


# --------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------


def test_renames_follow_chains_by_date():
    sc = pd.DataFrame(
        {
            "old": ["A", "B"],
            "new": ["B", "C"],
            "effective": pd.to_datetime(["2015-01-01", "2020-01-01"]),
        }
    )
    df = pd.DataFrame(
        {
            "raw_symbol": ["A", "B", "C"],
            "date": pd.to_datetime(["2014-06-01", "2016-06-01", "2021-06-01"]),
        }
    )
    assert list(panel.apply_renames(df, sc)) == ["C", "C", "C"]


def test_isin_links_join_renames_missing_from_the_list():
    rows = []
    for sym, isin, days in [
        ("OLD", "INE123A01011", pd.bdate_range("2020-01-01", periods=5)),
        ("NEW", "INE123A01029", pd.bdate_range("2020-01-20", periods=5)),
        ("FAR", "INE777A01011", pd.bdate_range("2020-01-01", periods=5)),
        ("LATE", "INE777A01029", pd.bdate_range("2020-04-01", periods=5)),
    ]:
        rows += [{"symbol": sym, "isin": isin, "date": d} for d in days]
    links = panel.isin_links(pd.DataFrame(rows))
    assert links == {"OLD": "NEW"}


# --------------------------------------------------------------------------
# Universe and strategy
# --------------------------------------------------------------------------


def _wide(n_days=400, seed=0, listed_for=None) -> strategy.Wide:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n_days)
    rows = []
    for i in range(12):
        drift = 0.002 * (i - 6) / 6
        price = 100 * np.exp(np.cumsum(drift + 0.01 * rng.standard_normal(n_days)))
        isin = "INF000A01010" if i == 11 else f"INE{i:03d}A01010"  # stock 11 is an ETF
        for k, d in enumerate(days):
            if i == 10 and k > n_days - 100:  # stock 10 stops trading
                break
            rows.append(
                {
                    "date": d,
                    "symbol": f"S{i:02d}",
                    "close": price[k],
                    "adj_close": price[k],
                    "adj_open": price[k],
                    "value": 1e7 * (i + 1),
                    "isin": isin,
                }
            )
    if listed_for:  # the most traded stock of all, listed ``listed_for`` days before the end
        for k, d in enumerate(days[-listed_for:]):
            price = 50.0 + 0.1 * k
            rows.append(
                {
                    "date": d,
                    "symbol": "NEW",
                    "close": price,
                    "adj_close": price,
                    "adj_open": price,
                    "value": 1e9,
                    "isin": "INE999A01010",
                }
            )
    return strategy.from_panel(pd.DataFrame(rows))


def test_universe_ranks_by_traded_value_and_drops_etfs_and_delisted():
    w = _wide()
    u = strategy.liquid_universe(w, n=5, start="2019-12-31", history=200)
    first = u.iloc[0]
    assert set(first.index[first]) == {"S10", "S09", "S08", "S07", "S06"}
    assert not u["S11"].any()
    last = u.iloc[-1]
    assert not last["S10"] and last["S05"]
    skipped = strategy.liquid_universe(w, n=3, skip=2, start="2019-12-31", history=200).iloc[0]
    assert set(skipped.index[skipped]) == {"S08", "S07", "S06"}


def test_buffered_top_keeps_holdings_within_the_buffer():
    idx = pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31"])
    cols = list("ABCDE")
    u = pd.DataFrame(True, index=idx, columns=cols)
    s = pd.DataFrame(
        [[5, 4, 3, 2, 1], [3, 4, 5, 2, 1], [1, 2, 3, 4, 5]], index=idx, columns=cols, dtype=float
    )
    t = strategy.buffered_top(s, u, top=2, keep=3)
    held = [set(t.columns[t.loc[d] > 0]) for d in idx]
    assert held == [{"A", "B"}, {"A", "B"}, {"D", "E"}]
    assert np.allclose(t.sum(axis=1), 1.0)


def test_momentum_backtest_and_luck_run_end_to_end():
    w = _wide(n_days=500)
    u = strategy.liquid_universe(w, n=8, start="2020-01-31", history=250)
    targets = {
        "momentum": strategy.buffered_top(strategy.momentum_scores(w, u.index), u, 3, 5),
        "equal_weight": strategy.equal_weight(u),
    }
    runs = {k: strategy.backtest(w, t, u, 0.003) for k, t in targets.items()}
    board = leaderboard(runs)
    assert set(board.index) == {"momentum", "equal_weight"}
    assert board.loc["momentum", "turnover_per_year"] > 0
    held = targets["momentum"].iloc[-1]
    assert set(held.index[held > 0]) <= {"S05", "S06", "S07", "S08", "S09"}  # the rising ones
    luck = strategy.luck_test(w, targets["momentum"], u, draws=5, seed=1)
    assert all(0 <= v["beaten"] <= 1 and len(v["twins"]) == 5 for v in luck.values())
    table = preview(w, held)
    assert table["rank"].min() == 1 and table["in_book"].sum() == (held > 0).sum()
    gap = strategy.below_high(w, u.index)
    low = strategy.buffered_top(gap, u, 3, 3).iloc[-1]
    day = u.index[-1]
    members = gap.loc[day][u.loc[day]]
    assert set(low.index[low > 0]) == set(members.nlargest(3).index)
    assert (gap.loc[day].dropna() >= 0).all() and (gap.loc[day] == 0).any()  # some at a high


def test_the_ranking_leaves_out_a_stock_too_new_for_a_12_1_return():
    # 251 days of prices: enough for the universe (250), not for a return from 252 days back
    w = _wide(n_days=500, listed_for=251)
    day = w.dates[-1]
    assert strategy.liquid_universe(w, n=5, dates=[day], start=str(day.date())).loc[day, "NEW"]
    assert np.isnan(strategy.momentum_scores(w, [day]).loc[day, "NEW"])
    table = preview(w, pd.Series(dtype=float), size=5)
    assert "NEW" not in table.index and len(table) == 4
    assert list(table["rank"]) == [1, 2, 3, 4] and table["rank"].dtype.kind == "i"
    assert table["median_traded_value_cr"].notna().all()


def test_month_ends_skip_a_month_in_progress():
    days = pd.bdate_range("2026-10-01", "2026-12-14")
    assert list(strategy.month_ends(days).strftime("%Y-%m-%d")) == ["2026-10-30", "2026-11-30"]
    full = pd.bdate_range("2026-10-01", "2026-12-31")
    assert strategy.month_ends(full)[-1] == pd.Timestamp("2026-12-31")


def test_outputs_name_the_universe_the_cost_and_the_files_not_downloaded(tmp_path):
    w = _wide(n_days=500)
    w.report = {
        "share_events": {"applied": 1},
        "download": {"fetched": {"ok": 3, "missing": 0, "error": 1}, "not_downloaded": ["bhav x"]},
    }
    u = strategy.liquid_universe(w, n=4, skip=2, start="2020-01-31", history=250)
    targets = strategy.strategies(w, u)
    runs = {k: strategy.backtest(w, t, u, 0.005) for k, t in targets.items()}
    status = write_outputs(tmp_path, w, u, targets, runs, None, cost=0.005, size=4, skip=2)
    assert status["cost_per_side"] == 0.005
    assert status["periods"]["live"]["from"] == strategy.GO_LIVE
    assert (status["book_size"], status["keep_while_in_top"]) == (strategy.TOP, strategy.KEEP)
    assert status["universe"] == "stocks ranked 3-6 by traded value"
    assert status["download"]["not_downloaded"] == ["bhav x"]
    assert "download" not in status["adjustments"]
    equity = pd.read_csv(tmp_path / "wide" / "equity.csv", index_col="date", parse_dates=True)
    assert list(equity.columns) == list(targets)
    growth = (1 + runs["momentum"]["net"]).prod()
    assert equity["momentum"].iloc[-1] == pytest.approx(growth, rel=1e-4)
    assert equity.index[-1] == w.dates[-1]  # the value at the latest open
    ranking = pd.read_csv(tmp_path / "wide" / "ranking.csv")
    assert set(ranking["symbol"]) == {"S07", "S06", "S05", "S04"}
    text = (tmp_path / "wide" / "README.md").read_text()
    assert text.startswith("# NSE momentum: stocks ranked 3-6 by traded value")
    assert "Momentum: 30 best of stocks ranked 3-6 by traded value" in text


# --------------------------------------------------------------------------
# Paper account
# --------------------------------------------------------------------------


def _paper_wide(paths, events=None, start="2020-01-27") -> strategy.Wide:
    """A Wide frame built the way the daily run builds it: raw (open, close)
    paths, corporate actions through actions.adjust, then from_panel."""
    p = _panel(paths, start=start)
    if events:
        ev = _events(events)
    else:
        text, num, day = (pd.Series(dtype=t) for t in (object, float, "datetime64[ns]"))
        ev = pd.DataFrame(
            {"symbol": text, "ex_date": day, "kind": text, "factor": num, "amount": num}
            | {"ratio": num, "price": num, "published": day, "purpose": text}
        )
    adj, _ = actions.adjust(p, ev)
    return strategy.from_panel(adj)


def test_paper_account_trades_whole_shares_at_the_next_open():
    flat = lambda o, n: [(o, o)] * n  # noqa: E731
    w = _paper_wide(
        {
            "A": flat(100.0, 5) + flat(110.0, 5),  # opens 10% higher on Monday 3 Feb
            "B": flat(50.0, 10),
            "C": flat(300.0, 10),
        }
    )
    day = w.dates  # 27, 28, 29, 30, 31 Jan, 3, 4, 5, 6, 7 Feb 2020
    targets = pd.DataFrame(
        {"A": [0.5, 0.0], "B": [0.5, 0.5], "C": [0.0, 0.5]}, index=[day[0], day[4]]
    )
    ranks = pd.DataFrame(
        {"A": [1.0, np.nan], "B": [2.0, 2.0], "C": [3.0, 1.0]}, index=targets.index
    )
    p = paper.run_paper(
        w, targets, start=str(day[2].date()), capital=10_000, cost=0.01, reserve=0.0, ranks=ranks
    )
    t = p.trades
    first = t[t["date"] == day[2]]
    assert list(first["symbol"]) == ["A", "B"] and list(first["shares"]) == [50, 98]
    assert first["reason"].iloc[1].endswith("cut from 100 shares, not enough cash")
    assert first["reason"].iloc[0] == "starting book (rank 1 on 27 Jan 2020)"
    assert p.account.loc[day[2], "value"] == pytest.approx(9_901.0)
    # the review at the close of Friday 31 January (the month's last weekday) fills on
    # Monday: sells first, then buys in the order of the ranking
    review = t[t["date"] == day[5]]
    assert list(zip(review["side"], review["symbol"], review["shares"])) == [
        ("sell", "A", 50),
        ("buy", "C", 16),
        ("buy", "B", 1),
    ]
    assert review["price"].iloc[0] == pytest.approx(110.0)  # the opening price
    assert review["reason"].tolist() == [
        "left the book: no longer among the 200 most traded stocks",
        "joins the book (rank 1)",
        "back to an equal share",
    ]
    assert p.account.loc[day[5], "cash"] == pytest.approx(547.5)
    assert p.account.loc[day[5], "value"] == pytest.approx(10_297.5)
    assert p.summary["costs_paid"] == pytest.approx(t["cost"].sum())
    assert dict(p.holdings["shares"]) == {"B": 99, "C": 16}
    assert p.holdings.loc["B", "since"] == day[2] and p.orders.empty


def test_paper_orders_wait_for_the_next_open():
    w = _paper_wide({"A": [(100.0, 100.0)] * 5, "B": [(50.0, 50.0)] * 5})
    day = w.dates  # 27 to 31 Jan 2020
    targets = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=[day[0], day[4]])
    p = paper.run_paper(w, targets, start=str(day[1].date()), capital=1_000, cost=0.0, reserve=0.0)
    assert p.orders[["side", "symbol", "shares"]].values.tolist() == [
        ["sell", "A", 10],
        ["buy", "B", 20],
    ]
    assert (p.orders["decided"] == day[4]).all()
    assert p.summary["orders"] == {
        "decided_on": "2020-01-31",
        "count": 2,
        "sells": 1,
        "buys": 1,
        "fill": "the next open",
    }
    before = paper.run_paper(w, targets.iloc[:1], start="2020-02-03", capital=1_000, cost=0.0)
    assert before.account.empty and before.summary["last_day"] is None
    assert before.summary["orders"]["fill"] == "the first live day's open"
    assert before.orders["shares"].tolist() == [9]  # 1% kept in cash: 990 / 100


def test_paper_bonus_shares_and_dividends():
    w = _paper_wide(
        {
            "D": [(100.0, 100.0)] * 3 + [(200 / 3, 200 / 3)] * 2,  # 1:2 bonus on day 4
            "E": [(100.0, 100.0)] * 3 + [(90.0, 90.0)] * 2,  # Rs 10 dividend on day 4
        },
        [
            {
                "symbol": "D",
                "ex_date": pd.Timestamp("2020-01-30"),
                "kind": "bonus",
                "factor": 2 / 3,
            },
            {
                "symbol": "E",
                "ex_date": pd.Timestamp("2020-01-30"),
                "kind": "dividend",
                "amount": 10.0,
            },
        ],
    )
    day = w.dates
    targets = pd.DataFrame({"D": [0.3], "E": [0.7]}, index=[day[0]])
    p = paper.run_paper(w, targets, start=str(day[1].date()), capital=1_000, cost=0.0, reserve=0.0)
    ca = p.actions.set_index("symbol")
    assert (ca.loc["D", "shares_before"], ca.loc["D", "shares_after"]) == (3, 4)
    assert ca.loc["D", "cash"] == pytest.approx(0.5 * 200 / 3)  # half a new share, in cash
    assert ca.loc["D", "kind"] == "bonus or split"
    assert ca.loc["E", "cash"] == pytest.approx(70.0) and ca.loc["E", "kind"].startswith("dividend")
    assert p.account["value"].tolist() == pytest.approx([1_000.0] * 4)  # nothing lost on the way
    assert p.holdings.loc["D", "avg_price"] == pytest.approx(75.0)  # 300 rupees over 4 shares


def test_known_on_waits_for_the_next_month_after_a_holiday():
    days = pd.DatetimeIndex(["2020-01-29", "2020-01-30", "2020-02-03"])  # 31 Jan a holiday
    assert paper.known_on("2020-01-30", days) == pd.Timestamp("2020-02-03")
    assert paper.known_on("2020-01-30", days[:2]) is None
    assert paper.known_on("2020-01-31", days) == pd.Timestamp("2020-01-31")


def test_paper_files_and_status(tmp_path):
    w = _wide(n_days=500)
    u = strategy.liquid_universe(w, n=6, start="2020-01-31", history=250)
    targets = strategy.strategies(w, u)
    runs = {k: strategy.backtest(w, t, u) for k, t in targets.items()}
    start = str(w.dates[-40].date())
    mom = paper.run_paper(w, targets["momentum"], start=start, ranks=paper.momentum_ranks(w, u))
    ew = paper.run_paper(w, targets["equal_weight"], start=start, whole=False, reserve=0.0)
    status = write_outputs(tmp_path, w, u, targets, runs, None, paper=mom, yardstick=ew)
    folder = tmp_path / "wide" / "paper"
    names = {"account.csv", "holdings.csv", "trades.csv", "orders.csv", "corporate_actions.csv"}
    assert {f.name for f in folder.iterdir()} == names
    acc = pd.read_csv(folder / "account.csv", index_col="date", parse_dates=True)
    assert list(acc.columns) == [*paper.ACCOUNT_COLS, "equal_weight"]
    assert acc.index[0] == pd.Timestamp(start) and acc.index[-1] == w.dates[-1]
    assert status["paper"]["value"] == pytest.approx(acc["value"].iloc[-1], abs=0.01)
    assert status["paper"]["equal_weight"]["return"] == pytest.approx(ew.summary["return"])
    assert (acc["cash"] >= 0).all() and acc["stocks"].iloc[-1] > 0
    trades = pd.read_csv(folder / "trades.csv")
    assert trades["shares"].dtype == np.int64 and (trades["shares"] > 0).all()
    assert "## Paper account" in (tmp_path / "wide" / "README.md").read_text()


# --------------------------------------------------------------------------
# Stock pages
# --------------------------------------------------------------------------


def test_rank_history_joins_the_strategies_month_by_month():
    days = pd.DatetimeIndex(["2020-01-31", "2020-02-28", "2020-03-31"])
    ranks = pd.DataFrame({"A": [1.0, 2.0, np.nan], "B": [2.0, 1.0, 1.0], "C": np.nan}, index=days)
    book = pd.DataFrame({"A": [0.5, 0.5, 0.0], "B": [0.5, 0.5, 1.0], "C": 0.0}, index=days)
    other = ranks.iloc[1:].rename(columns={"A": "C", "C": "A"})  # starts a month later
    other_book = book.iloc[1:].rename(columns={"A": "C", "C": "A"})
    out = stocks.rank_history(
        {"momentum": (ranks, book), "ml": (other, other_book)}, ["A", "B", "C"], months=2
    )
    assert list(out.columns) == [
        "date",
        "symbol",
        "momentum_rank",
        "momentum_held",
        "ml_rank",
        "ml_held",
    ]
    assert set(out["date"]) == set(days[1:])  # the last two month ends of either
    a = out[out["symbol"] == "A"].set_index("date")
    assert a.loc[days[1], "momentum_rank"] == 2 and a.loc[days[1], "momentum_held"] == 1
    assert days[2] not in a.index  # neither ranks nor holds A in March
    c = out[out["symbol"] == "C"].set_index("date")
    assert pd.isna(c.loc[days[1], "momentum_rank"]) and c.loc[days[1], "ml_rank"] == 2
    assert out["momentum_rank"].dtype == "Int64"


def test_stock_files_cover_every_stock_the_dashboard_shows(tmp_path):
    w = _wide(n_days=500)
    u = strategy.liquid_universe(w, n=6, start="2020-01-31", history=250)
    targets = strategy.strategies(w, u)
    runs = {k: strategy.backtest(w, t, u) for k, t in targets.items()}
    ranks = paper.momentum_ranks(w, u)
    start = str(w.dates[-40].date())
    mom = paper.run_paper(w, targets["momentum"], start=start, ranks=ranks)
    ew = paper.run_paper(w, targets["equal_weight"], start=start, whole=False, reserve=0.0)
    write_outputs(tmp_path, w, u, targets, runs, None, paper=mom, yardstick=ew)
    (tmp_path / "wide" / "ml").mkdir()
    pd.DataFrame({"symbol": ["S01"], "weight": [1.0]}).to_csv(tmp_path / "wide" / "ml" / "book.csv")
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "EQUITY_L.csv").write_text(
        "SYMBOL,NAME OF COMPANY, SERIES\nS01,Stock One Limited,EQ\nS09,Stock Nine Limited,EQ\n"
    )
    (lists / "ind_niftytotalmarket_list.csv").write_bytes(
        "Company Name,Industry,Symbol\nStock Nine Ltd.,Capital Goods,S09\n".encode("utf-8-sig")
    )
    info = stocks.write_stocks(tmp_path, w, {"momentum": (ranks, targets["momentum"])}, lists)

    folder = tmp_path / "wide" / "stocks"
    prices = pd.read_csv(folder / "prices.csv", index_col="date", parse_dates=True)
    ranking = pd.read_csv(tmp_path / "wide" / "ranking.csv")["symbol"]
    assert set(ranking) | {"S01"} <= set(prices.columns)  # S01 only in the other book
    assert len(prices) == stocks.DAYS and prices.index[-1] == w.dates[-1]
    assert prices.index[0] == w.dates[-stocks.DAYS]  # the first day of the 12-1 look-back
    assert np.allclose(prices.iloc[-1], w.close[prices.columns].iloc[-1], rtol=1e-5)
    assert info["stocks"] == prices.shape[1]

    hist = pd.read_csv(folder / "ranks.csv", parse_dates=["date"])
    month_ends = u.index[-stocks.MONTHS :]
    assert sorted(hist["date"].unique()) == list(month_ends)
    row = hist[hist["symbol"] == ranking.iloc[0]].set_index("date").loc[month_ends[-1]]
    assert row["momentum_rank"] == ranks.loc[month_ends[-1], ranking.iloc[0]]
    assert row["momentum_held"] == int(targets["momentum"].loc[month_ends[-1], ranking.iloc[0]] > 0)

    names = pd.read_csv(folder / "names.csv", keep_default_na=False).set_index("symbol")
    assert (
        names.loc["S09", "name"] == "Stock Nine Ltd."
        and names.loc["S09", "industry"] == "Capital Goods"
    )
    assert names.loc["S01", "name"] == "Stock One Limited" and names.loc["S01", "industry"] == ""
    assert set(names.index) == set(prices.columns)
