"""NSE files: parsers, symbol mapping, cache, and causal, clipped features."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from nifty_strategy import nse
from nifty_strategy.nse import CLIP_BOUNDS, MAX_FFILL, NSE_FEATURES

# --------------------------------------------------------------------------
# Fixtures: small copies of the three file formats
# --------------------------------------------------------------------------

DELIVERY = """Security Wise Delivery Position - Compulsory Rolling Settlement
10,MTO,02012020,516009315,0001765
Trade Date <02-JAN-2020>,Settlement Type <N>
Record Type,Sr No,Name of Security,Quantity Traded,Deliverable Quantity(gross across client level),% of Deliverable Quantity to Traded Quantity
20,1,20MICRONS,EQ,25846,17500,67.71
20,2,RELIANCE,EQ,1000,400,40.00
20,3,RELIANCE,BE,500,500,100.00
20,4,M&M,EQ,2000,1500,75.00
20,5,BAJAJ-AUTO,EQ,300,150,50.00
20,6,SSLT,EQ,800,200,25.00
20,7,INDUSTOWER,EQ,100,10,10.00
20,8,INFRATEL,EQ,100,90,90.00
"""


def fo_zip(rows: list[str], name: str = "fo02JAN2020bhav.csv") -> bytes:
    header = ("INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
              "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, "\n".join([header, *rows]) + "\n")
    return buf.getvalue()


FO_ROWS = [
    "FUTIDX,NIFTY,30-Jan-2020,0,XX,1,1,1,1,1,100,1,9999999,0,02-JAN-2020,",
    "FUTSTK,RELIANCE,30-Jan-2020,0,XX,1,1,1,1,1,21000,1,53667500,0,02-JAN-2020,",
    "FUTSTK,RELIANCE,27-Feb-2020,0,XX,1,1,1,1,1,496,1,619500,0,02-JAN-2020,",
    "OPTSTK,RELIANCE,30-Jan-2020,1500,CE,1,1,1,1,1,10,1,1000,0,02-JAN-2020,",
    "OPTSTK,RELIANCE,30-Jan-2020,1600,CE,1,1,1,1,1,20,1,3000,0,02-JAN-2020,",
    "OPTSTK,RELIANCE,30-Jan-2020,1400,PE,1,1,1,1,1,5,1,2000,0,02-JAN-2020,",
    "OPTIDX,NIFTY,30-Jan-2020,12000,CE,1,1,1,1,1,9,1,8888888,0,02-JAN-2020,",
    "FUTSTK,LTI,30-Jan-2020,0,XX,1,1,1,1,1,7,1,7000,0,02-JAN-2020,",
    "FUTSTK,NOTNIFTY,30-Jan-2020,0,XX,1,1,1,1,1,7,1,5,0,02-JAN-2020,",
]

PARTICIPANTS = (
    '""Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Jan 02,2020"",'
    ",,,,,,,,,,,,,\r\n"
    'Client Type,Future Index Long,Future Index Short,Future Stock Long,"Future Stock Short\t",'
    "Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,"
    "Option Stock Call Long,Option Stock Put Long,Option Stock Call Short,Option Stock Put Short,"
    'Total Long Contracts\t,Total Short Contracts\r\n'
    "Client,123136,128358,735606,210830,320823,443499,438439,620983,164523,84536,139785,108300,"
    "1872123,1646695\r\n"
    "DII,44661,35658,17665,1099112,4317,65841,0,0,0,0,654,0,132484,1135424\r\n"
    "FII,64503,53261,972264,464745,169106,228210,48060,81411,8794,14076,9318,9084,1456953,665879\r\n"
    "Pro,14571,29594,134294,85142,135550,144663,143297,179819,47418,54613,70978,35841,531109,544671\r\n"
    "TOTAL,246871,246871,1859829,1859829,629796,882213,629796,882213,220735,153225,220735,153225,"
    "3992669,3992669\r\n"
)


# --------------------------------------------------------------------------
# Parsers and symbols
# --------------------------------------------------------------------------

def test_delivery_parser_keeps_eq_rows_of_tracked_stocks():
    d = nse.parse_delivery(DELIVERY.encode()).set_index("ticker")
    assert sorted(d.index) == ["BAJAJ-AUTO.NS", "INFRATEL.NS", "M&M.NS", "RELIANCE.NS", "VEDL.NS"]
    assert d.loc["RELIANCE.NS", "traded_qty"] == 1000  # the BE row is ignored
    assert d.loc["RELIANCE.NS", "deliverable_qty"] == 400
    assert d.loc["VEDL.NS", "traded_qty"] == 800  # SSLT is the old Vedanta symbol
    # INDUSTOWER and INFRATEL on the same day: the tracked name wins.
    assert d.loc["INFRATEL.NS", "deliverable_qty"] == 90
    assert nse.delivery_date(DELIVERY) == pd.Timestamp("2020-01-02")


def test_delivery_parser_rejects_a_file_without_records():
    with pytest.raises(ValueError):
        nse.parse_delivery("<html>Access denied</html>")


def test_fo_parser_sums_stock_open_interest_over_expiries_and_strikes():
    frame, stamp = nse.parse_day("fo", fo_zip(FO_ROWS))
    assert stamp == pd.Timestamp("2020-01-02")
    f = frame.set_index("ticker")
    assert sorted(f.index) == ["LTIM.NS", "RELIANCE.NS"]  # index rows and other stocks dropped
    r = f.loc["RELIANCE.NS"]
    assert r["fut_oi"] == 53667500 + 619500
    assert r["fut_contracts"] == 21000 + 496
    assert (r["call_oi"], r["put_oi"]) == (4000, 2000)
    assert (r["call_contracts"], r["put_contracts"]) == (30, 5)
    # A stock with futures but no options has NaN option OI, not zero.
    assert f.loc["LTIM.NS", "fut_oi"] == 7000
    assert np.isnan(f.loc["LTIM.NS", "call_oi"])


def test_fo_parser_rejects_bad_archives():
    with pytest.raises(ValueError):
        nse.parse_fo_bhavcopy(fo_zip(["FUTIDX,NIFTY,30-Jan-2020,0,XX,1,1,1,1,1,1,1,1,0,02-JAN-2020,"]))
    with pytest.raises(zipfile.BadZipFile):
        nse.parse_fo_bhavcopy(b"not a zip")


def test_participant_parser_handles_tabs_quotes_and_crlf():
    p = nse.parse_participant_oi(PARTICIPANTS.encode()).set_index("client_type")
    assert list(p.columns) == nse.PARTICIPANT_COLS[1:]
    assert list(p.index) == ["Client", "DII", "FII", "Pro", "TOTAL"]
    assert p.loc["FII", "fut_idx_long"] == 64503
    assert p.loc["FII", "fut_stk_short"] == 464745  # header cell had a stray tab
    assert p.loc["TOTAL", "total_long"] == 3992669
    bare_cr = nse.parse_participant_oi(PARTICIPANTS.replace("\r\n", "\r").encode())
    pd.testing.assert_frame_equal(bare_cr, p.reset_index())


def test_participant_parser_rejects_a_file_without_header():
    with pytest.raises(ValueError):
        nse.parse_participant_oi("Client,1,2,3\n")


def test_symbol_mapping():
    assert nse.map_symbol(" reliance ") == "RELIANCE"
    assert nse.map_symbol("SSLT") == "VEDL"
    assert nse.map_symbol("TATAGLOBAL") == "TATACONSUM"
    assert nse.map_symbol("SRTRANSFIN") == "SHRIRAMFIN"
    assert nse.map_symbol("SAMMAANCAP") == "IBULHSGFIN"
    assert nse.map_symbol("20MICRONS") is None
    assert all(nse.map_symbol(a) in nse.NSE_SYMBOLS for a in nse.SYMBOL_ALIASES)
    assert len(set(nse.NSE_SYMBOLS)) == len(nse.NSE_SYMBOLS)
    assert nse.to_ticker("M&M") == "M&M.NS"


def test_urls():
    day = pd.Timestamp("2020-01-02")
    assert nse.url_for("delivery", day).endswith("/archives/equities/mto/MTO_02012020.DAT")
    assert nse.url_for("fo", day).endswith("/DERIVATIVES/2020/JAN/fo02JAN2020bhav.csv.zip")
    assert nse.url_for("participants", day).endswith("/nsccl/fao_participant_oi_02012020.csv")


# --------------------------------------------------------------------------
# Cache and snapshot (network replaced by fixtures)
# --------------------------------------------------------------------------

def test_download_is_resumable_and_records_missing_days(tmp_path, monkeypatch):
    days = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
    calls = []

    def fake_fetch(url, attempts=6, timeout=30.0):
        calls.append(url)
        if "03012020" in url or "03JAN2020" in url:
            return 404, None
        if "MTO_" in url:
            return 200, DELIVERY.encode()
        if "bhav" in url:
            return 200, fo_zip(FO_ROWS)
        return 200, PARTICIPANTS.encode()

    monkeypatch.setattr(nse, "fetch", fake_fetch)
    first = nse.download(days, tmp_path)
    assert first["fetched"] == {"ok": 3, "missing": 3, "error": 0}
    assert nse.download(days, tmp_path)["fetched"] == {"ok": 0, "missing": 0, "error": 0}
    assert len(calls) == 6

    csv_path, meta_path = tmp_path / "fo.csv.gz", tmp_path / "fo.meta.json"
    meta = nse.build_snapshot(days, tmp_path, "fo", csv_path, meta_path)
    assert (meta["days_found"], meta["days_missing"]) == (1, 1)
    assert meta["missing"] == ["2020-01-03"]
    frame, _ = nse.read_nse_snapshot(csv_path, meta_path)
    assert set(frame["ticker"]) == {"RELIANCE.NS", "LTIM.NS"}
    assert (frame["date"] == pd.Timestamp("2020-01-02")).all()


def test_a_file_dated_another_day_is_recorded_as_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(nse, "fetch", lambda url, **_: (200, DELIVERY.encode()))
    assert nse.fetch_day("delivery", pd.Timestamp("2020-01-03"), tmp_path) == "missing"
    assert (tmp_path / "days" / "delivery" / "2020-01-03.missing").exists()


def test_snapshot_hash_is_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(nse, "fetch", lambda url, **_: (200, PARTICIPANTS.encode()))
    days = pd.DatetimeIndex(["2020-01-02"])
    nse.download(days, tmp_path, kinds=("participants",))
    csv_path, meta_path = tmp_path / "p.csv.gz", tmp_path / "p.meta.json"
    nse.build_snapshot(days, tmp_path, "participants", csv_path, meta_path)
    meta = meta_path.read_text().replace('"sha256": "', '"sha256": "0')
    meta_path.write_text(meta)
    with pytest.raises(RuntimeError):
        nse.read_nse_snapshot(csv_path, meta_path)


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def toy_inputs(n_days: int = 120, tickers=("AAA.NS", "BBB.NS"), seed: int = 0):
    """Random NSE-like inputs on business days."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2020-01-01", periods=n_days)
    deliv, fo, part = [], [], []
    for k, t in enumerate(tickers):
        traded = np.exp(rng.normal(13 + k, 0.4, n_days))
        deliv.append(pd.DataFrame({"date": cal, "ticker": t, "traded_qty": traded,
                                   "deliverable_qty": traded * rng.uniform(0.2, 0.8, n_days)}))
        oi = 1e6 * np.exp(np.cumsum(rng.normal(0, 0.05, n_days)))
        fo.append(pd.DataFrame({"date": cal, "ticker": t, "fut_oi": oi, "fut_contracts": 100.0,
                                "call_oi": oi * rng.uniform(0.1, 0.3, n_days),
                                "put_oi": oi * rng.uniform(0.05, 0.3, n_days),
                                "call_contracts": 10.0, "put_contracts": 10.0}))
    for client in ("Client", "DII", "FII", "Pro", "TOTAL"):
        cols = {c: rng.uniform(1e4, 1e5, n_days) for c in nse.PARTICIPANT_COLS[1:]}
        part.append(pd.DataFrame({"date": cal, "client_type": client, **cols}))
    return (pd.concat(deliv, ignore_index=True), pd.concat(fo, ignore_index=True),
            pd.concat(part, ignore_index=True), cal)


def features_of(delivery, fo, participants, cal):
    return nse.nse_features(delivery, fo, participants, cal)


def up_to(frame: pd.DataFrame, cutoff) -> pd.DataFrame:
    return frame[frame["date"] <= cutoff].reset_index(drop=True)


@pytest.mark.parametrize("cut", [25, 60, 100])
def test_features_are_unchanged_when_later_rows_are_removed(cut):
    delivery, fo, part, cal = toy_inputs()
    cutoff = cal[cut]
    full = features_of(delivery, fo, part, cal)
    short = features_of(up_to(delivery, cutoff), up_to(fo, cutoff), up_to(part, cutoff),
                        cal[cal <= cutoff])
    pd.testing.assert_frame_equal(up_to(full, cutoff), short)


def test_features_are_unchanged_when_later_values_change():
    delivery, fo, part, cal = toy_inputs()
    cutoff = cal[70]
    shocked = [f.copy() for f in (delivery, fo, part)]
    for f in shocked:
        later = f["date"] > cutoff
        num = f.columns.drop(["date", "ticker", "client_type"], errors="ignore")
        f.loc[later, num] = f.loc[later, num] * 7.3
    a = features_of(delivery, fo, part, cal)
    b = features_of(*shocked, cal)
    pd.testing.assert_frame_equal(up_to(a, cutoff), up_to(b, cutoff))
    assert not a.equals(b)


def test_one_stock_never_affects_another():
    delivery, fo, part, cal = toy_inputs()
    other_d, other_f = delivery.copy(), fo.copy()
    other_d.loc[other_d["ticker"] == "BBB.NS", "deliverable_qty"] *= 0.1
    other_f.loc[other_f["ticker"] == "BBB.NS", ["fut_oi", "put_oi"]] *= 9
    a = features_of(delivery, fo, part, cal)
    b = features_of(other_d, other_f, part, cal)
    only_a = lambda f: f[f["ticker"] == "AAA.NS"].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(only_a(a), only_a(b))


def test_missing_days_are_carried_forward_a_few_days_then_nan():
    delivery, fo, part, cal = toy_inputs()
    gap = cal[50:56]  # six trading days with no delivery file
    delivery = delivery[~delivery["date"].isin(gap)]
    f = features_of(delivery, fo, part, cal)
    share = f[f["ticker"] == "AAA.NS"].set_index("date")["nse_delivery_share"]
    last = share[cal[49]]
    assert (share[gap[:MAX_FFILL]] == last).all()
    assert share[gap[MAX_FFILL:]].isna().all()
    assert share[cal[56]] != last and np.isfinite(share[cal[56]])


def test_market_features_are_shared_by_all_stocks_and_match_the_formulas():
    delivery, fo, part, cal = toy_inputs()
    f = features_of(delivery, fo, part, cal)
    day = cal[40]
    rows = f[f["date"] == day]
    assert len(rows) == 2
    for name in nse.NSE_MARKET_FEATURES:
        assert rows[name].nunique() == 1
    fii = part[(part["date"] == day) & (part["client_type"] == "FII")].iloc[0]
    share = fii["fut_idx_long"] / (fii["fut_idx_long"] + fii["fut_idx_short"])
    assert rows["nse_fii_fut_long_share"].iloc[0] == pytest.approx(share)
    net = ((fii["opt_idx_call_long"] - fii["opt_idx_call_short"])
           - (fii["opt_idx_put_long"] - fii["opt_idx_put_short"]))
    total = fii[["opt_idx_call_long", "opt_idx_call_short", "opt_idx_put_long",
                 "opt_idx_put_short"]].sum()
    assert rows["nse_fii_opt_position"].iloc[0] == pytest.approx(net / total)


def test_outliers_are_clipped_to_fixed_bounds():
    delivery, fo, part, cal = toy_inputs()
    split = (fo["ticker"] == "AAA.NS") & (fo["date"] >= cal[60])
    fo.loc[split, ["fut_oi", "call_oi", "put_oi"]] *= 10  # a 1:10 split
    delivery.loc[delivery.index[5], "deliverable_qty"] = delivery["traded_qty"].iloc[5] * 2
    f = features_of(delivery, fo, part, cal)
    for name in NSE_FEATURES:
        lo, hi = CLIP_BOUNDS[name]
        values = f[name].dropna()
        assert values.between(lo, hi).all(), name
    aaa = f[f["ticker"] == "AAA.NS"].set_index("date")
    assert aaa.loc[cal[60], "nse_fut_oi_chg_5"] == CLIP_BOUNDS["nse_fut_oi_chg_5"][1]
    assert aaa.loc[cal[5], "nse_delivery_share"] == 1.0


def test_merge_onto_a_modelling_table():
    delivery, fo, part, cal = toy_inputs()
    feats = features_of(delivery, fo, part, cal)
    data = pd.DataFrame({
        "date": [cal[30], cal[30], cal[31], cal[31], pd.Timestamp("2030-01-01")],
        "ticker": ["BBB.NS", "AAA.NS", "AAA.NS", "ZZZ.NS", "AAA.NS"],
        "label": [1.0, 0.0, 1.0, 0.0, 1.0],
    })
    merged = nse.add_nse_features(data, feats)
    pd.testing.assert_frame_equal(merged[data.columns], data)
    assert merged[NSE_FEATURES].iloc[:3].notna().all().all()
    assert merged[NSE_FEATURES].iloc[3:].isna().all().all()  # unknown stock, unknown date
    expected = feats[(feats["date"] == cal[31]) & (feats["ticker"] == "AAA.NS")][NSE_FEATURES]
    np.testing.assert_array_equal(merged[NSE_FEATURES].iloc[2].to_numpy(dtype=float),
                                  expected.iloc[0].to_numpy(dtype=float))
    with pytest.raises(ValueError):
        nse.add_nse_features(merged, feats)
