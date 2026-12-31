# NSE momentum: the 200 most traded stocks

Data up to 2026-12-31. Book decided at the close of 2026-12-31; it trades at the next open and is reviewed at each month end. Rule: top 30 by 12-1 month return among the 200 most traded stocks, kept while in the top 60. Costs: 0.30% a side.

| Strategy | 2021 to today | July 2024 to today | July 2011 to today | live, from 15 December 2026 | Turnover a year |
|---|---:|---:|---:|---:|---:|
| Momentum: 30 best of the 200 most traded stocks (12-1 months) | 22.8% | 4.0% | 17.3% | -3.3% total | 3.8x |
| The 30 furthest below their 52-week high, of the 200 most traded stocks | 9.5% | -3.6% | -3.3% | -6.9% total | 7.2x |
| Equal weight of the 200 most traded stocks (yardstick) | 17.4% | 1.7% | 11.1% | -4.0% total | 1.6x |

Yearly rates (CAGR) after costs; periods shorter than a year show the total return. The live column starts on 2026-12-15, after the rule was written down.

## The book (30 stocks, equal weight)

ACUTAAS, ADANIENSOL, AEGISLOG, APARINDS, APOLLO, ATHERENERG, AZAD, BSE, CHENNPETRO, CUPID, DIVISLAB, GLAND, GVT&D, HFCL, LAURUSLABS, LENSKART, MAHABANK, MCX, MTARTECH, NAVINFLUOR, NYKAA, PARAS, POWERINDIA, RATNAVEER, SONACOMS, STLTECH, SYRMA, TDPOWERSYS, TFCILTD, WELCORP

If the month ended on 2026-12-31: sell nothing; buy nothing.

Full ranking: `ranking.csv`; numbers behind the table: `leaderboard.csv`.

## Paper account

₹10,00,000 from the open of 2026-12-15, trading this book in whole shares at real opening prices, 0.30% a side, with 1% kept in cash. Files in `paper/`.

On 2026-12-31: ₹9,61,759 (-3.8%), 30 stocks and ₹16,768 in cash; worst fall -4.9%. Equal weight on the same terms: -3.7%.

Orders made at the close of 2026-12-31 for the next open: 17 sells and 9 buys (`paper/orders.csv`).
