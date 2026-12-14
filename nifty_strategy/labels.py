"""Labels and trade outcomes that match an order you could actually place.

Timeline for a row dated t (one ticker):

    close of t       decide, using features built from rows up to t
    open of t+1      buy (entry)
    during t+1       stop-loss / target may be hit (checked with t+1's low/high)
    open of t+2      sell (exit) if still holding

The first version labelled close(t) -> close(t+1). That trade is impossible:
when the close of t is known the market is shut, so the earliest fill is the
next open.
"""

from __future__ import annotations

import pandas as pd


def make_labels(prices: pd.DataFrame) -> pd.DataFrame:
    """Per row: fwd_ret (open t+1 -> open t+2), the entry day's low and high
    relative to the entry price, the label (fwd_ret > 0), and label_end, the
    first date on which the label is known (used to purge training rows)."""
    p = prices.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    nxt = p.groupby("ticker", sort=False).shift(-1)
    nxt2 = p.groupby("ticker", sort=False).shift(-2)
    entry = nxt["open"]
    fwd_ret = nxt2["open"] / entry - 1
    out = pd.DataFrame({
        "date": p["date"],
        "ticker": p["ticker"],
        "label_end": nxt2["date"],
        "fwd_ret": fwd_ret,
        "entry_low": nxt["low"] / entry - 1,
        "entry_high": nxt["high"] / entry - 1,
    })
    out["label"] = (fwd_ret > 0).astype("float64").where(fwd_ret.notna())
    return out
