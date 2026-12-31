# Machine-learned ranking of the 200 most traded stocks (paper trial)

Data up to 2026-12-31. Book decided at the close of 2026-12-31. Rule: at each month end, rank the 200 most traded stocks by a gradient-boosted tree model's prediction of next month's return rank, from 14 technical measures; hold the best 30 at equal weight, keeping a holding while it ranks in the top 60; trade at the next open. Costs: 0.30% a side.

| Strategy | 2021 to today | July 2024 to today | February 2014 to today | live, from 28 December 2026 | Worst fall since 2014 |
|---|---:|---:|---:|---:|---:|
| Machine-learned ranking: 30 best predictions of the 200 most traded stocks | 17.1% | 2.8% | 17.6% | -0.9% total | -33.8% |
| Momentum: 30 best of the 200 most traded stocks (12-1 months) | 22.8% | 4.0% | 21.1% | -3.9% total | -48.7% |
| Equal weight of the 200 most traded stocks (yardstick) | 17.4% | 1.7% | 15.1% | -1.6% total | -53.0% |

Yearly rates (CAGR) after costs; periods shorter than a year show the total return.

It did not pass the bar set before its test on 2026-12-17 (beat equal weight after costs from its first year, from 2021 and from July 2024, with a higher Sharpe ratio; beat 99.72% of 2,000 random twins from 2021; hold up on the next 300 stocks): in the test (an average of five seeds) it made 18.1% a year from 2021 against equal weight's 18.2%, and beat 87.9% of its random twins. It runs as a paper trial.

Latest model: trained on 2026-01-30 from 34,791 stock-months. What it draws on (share of the gain from its splits):

* Volatility, 252 days: 14%
* Distance below the 52-week high: 8%
* Volatility, 20 days: 8%
* Return from 12 to 1 month ago: 8%
* Largest daily return, past month: 7%
* Skewness of daily returns, 3 months: 6%
* RSI, 14 days: 6%
* Close over its 200-day average: 6%
* Illiquidity (Amihud), 3 months: 6%
* Return over 6 months: 6%
* Return over 3 months: 6%
* Return over 1 month: 6%
* Traded value, past month over past year: 6%
* Close over its 50-day average: 6%

## Paper account

₹10,00,000 from 2026-12-28, in whole shares at real opening prices, 0.30% a side, 1% kept in cash. Files in `paper/`; `account.csv` has equal weight on the same terms beside it.

On 2026-12-31: ₹9,84,928 (-1.5%), worst fall -1.5%. Equal weight: -1.2%.

Orders made at the close of 2026-12-31 for the next open: 18 sells and 9 buys (`paper/orders.csv`).
