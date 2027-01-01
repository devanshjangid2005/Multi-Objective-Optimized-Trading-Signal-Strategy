# Multi-Objective Optimized Trading Signal Strategy (NIFTY 50)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/blob/main/strategy.ipynb)
[![Daily run](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/actions/workflows/daily.yml/badge.svg)](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/actions/workflows/daily.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Trading signals for the stocks of the NIFTY 50, built from technical indicators and an XGBoost
classifier that is retrained every quarter. **NSGA-II**, a multi-objective genetic algorithm,
tunes the model and its trading rules for two goals at once: **more return after costs** and **a
smaller worst drawdown**. Two strategies are tested: daily long/flat signals per stock, and a
weekly ranking that holds the stocks the model likes best.

The study is built so that its results can be trusted. Each day only the stocks **in the index on
that day** can be traded, no step sees the future, trades happen at the next day's open and pay
realistic Indian costs, and the tuning never sees the test years. Every result is then held
against buy and hold, two **200-day trend rules**, the **NIFTY 50 index** and **1,000 random
strategies**, and a last experiment adds **NSE market data** (delivery, open interest, FII
positions) to see whether it helps.

On top of the study runs a **[daily ranking and strategy lab](#daily-ranking-and-strategy-lab)**:
after every trading day a scheduled job scores all 50 members, backtests sixteen strategies up to
that day and publishes the results on the [`daily` branch](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/tree/daily).
The same job runs the one rule that passed every test in this project,
**[momentum on the 200 most traded NSE stocks](#momentum-on-the-200-most-traded-nse-stocks)**,
on NSE's own daily files for every listed stock since 2010, with a
**[₹10 lakh paper account](#paper-account)** that trades its book in whole shares at real opening
prices. Beside it runs a **[machine-learned ranking](#machine-learned-ranking-paper-trial)** of
the same stocks, as a paper trial with a paper account of its own. The
**[dashboard](https://devanshjangid2005.github.io/Multi-Objective-Optimized-Trading-Signal-Strategy/)** shows it
all on one page: today's momentum book and month-end trades, the paper accounts, the rankings, the
live record and the lab's leaderboard. **[Alerts](#alerts)** by Telegram or email bring the
month-end orders, the paper account's trades and anything that goes wrong.

## Results at a glance

Unseen test period, January 2021 to June 2024, after costs:

| Strategy | Growth of 1 | CAGR | Sharpe | Worst drawdown |
|---|---|---|---|---|
| Daily signals, tuned by NSGA-II on 2017-2020 | 1.85x | 19.4% | 1.46 | -14.6% |
| Daily signals, standard XGBoost settings | 1.01x | 0.2% | 0.06 | -18.7% |
| Weekly ranking, tuned by NSGA-II (6 stocks) | 2.18x | 25.2% | 1.29 | -23.4% |
| Market trend rule: all members while the NIFTY 50 is above its 200-day average | 1.80x | 18.5% | 1.35 | -19.0% |
| NIFTY 50 price index | 1.68x | 16.1% | 1.06 | -17.9% |
| Equal-weight buy and hold of the index members (no costs) | 2.17x | 25.0% | 1.60 | -16.6% |

![Final test on unseen data](results/equity_test_period.png)

* **Tuning matters.** NSGA-II took the daily strategy from 1.01x to 1.85x, mostly by trading about
  75 times less (1.4 times its capital a year instead of 108).
* **It did not beat the simple yardsticks.** The tuned strategy finished level with a plain
  200-day rule on the index (1.85x against 1.80x) and behind buy and hold. Against 1,000 random
  strategies that were invested as often and switched as often, it beat only 42%: its timing added
  nothing.
* **Re-tuning every year did not help**: 1.65x from 2020 to mid-2024, against 2.26x for the market
  trend rule and 2.69x for buy and hold.
* **Ranking stocks works better than predicting their direction, but not well enough.** The
  weekly ranking matched equal weight (2.18x against 2.17x) with a deeper drawdown. Before costs
  it made 2.91x, so the ranks hold some information, but trading cost about 8% a year.
* **The tuned results are fragile.** Yahoo's adjusted prices change in about the seventh
  significant digit from one download to the next. That flips exact ties in a few indicators (an
  unchanged close, an open at the previous close), and the models amplify it: on two
  downloads the weekly ranking made 1.76x and 2.13x over this test period and the daily signals
  1.84x and 1.80x, while buy and hold and the trend rules moved by 0.01x at most. The random seed
  alone does as much: on one download, ten seeds gave the weekly ranking anywhere from 1.67x to
  2.34x. The table above is one draw from that range.
* **NSE data did not help** either strategy.
* **Survivorship bias is bigger than any edge found.** Buying and holding today's index list from
  2016 would have made 5.30x by 2024; the stocks really in the index made 3.50x.

**Bottom line:** daily technical indicators did not predict these large, heavily traded stocks
well enough to pay for trading them. What the project shows is a research pipeline that would
catch an edge if there were one, and that does not invent one when there is not.

**One idea did work**, on a wider set of stocks: each month, hold the 30 of the 200 most traded
NSE stocks with the best return over the past year, leaving out the last month. From 2021 it made
24.0% a year after costs against 18.4% for holding all 200, beat 99.8% of random portfolios that
traded the same way, and did better still on the next 300 stocks, which played no part in
choosing it. It is also riskier: it fell 36% at worst since 2021, against 24%, and lagged in 2022
and 2025. See [its section](#momentum-on-the-200-most-traded-nse-stocks); its live record starts
on 15 December 2026.

**A second strategy is on trial.** Nine more strategies for the same 200 stocks were tested next,
from technical indicators to NSE's delivery figures, and none passed its bar. The closest, a
gradient-boosted tree model that ranks the stocks by
14 technical measures and is retrained every year, beat equal weight from 2014 with a third smaller
worst fall, but was level with it from 2021 and could not rule out luck. It runs as a
[paper trial](#machine-learned-ranking-paper-trial) from 28 December 2026.

## How it works

```mermaid
flowchart LR
    U["NIFTY 50 members<br/>on each date"] --> A["Yahoo Finance<br/>daily prices, 73 stocks"]
    A --> B["27 indicators per stock<br/>(past data only)"]
    A --> C["Label: buy next open,<br/>sell the open after"]
    B --> D["Every quarter: MinMaxScaler, PCA, XGBoost<br/>fit on the previous 12 months"]
    C --> D
    D --> E["Signal: enter above p,<br/>exit below p minus gap"]
    E --> F["Backtest: 0.15% per side,<br/>vs buy and hold, trend rules,<br/>the index and random strategies"]
    G["NSGA-II on 2017-2020:<br/>max CAGR, min drawdown"] -.->|tunes| D
    G -.->|tunes| E
    F -.->|scores| G
```

1. **Universe.** Every stock that was in the NIFTY 50 at any time from 2015 to June 2024 (77
   symbols). The members on each date are rebuilt from the June 2024 list and the 19 dated index
   changes announced by NSE Indices; only those members are traded that day.
2. **Data.** Daily prices from Yahoo Finance, split- and dividend-adjusted. Yahoo has no history
   for four former members (HDFC, Cairn India, IDFC and Tata Motors DVR), so 97.9% of member-days
   have prices; four renamed symbols are mapped automatically.
3. **Features.** RSI, MACD, ADX, CCI, stochastics, Bollinger %B and width, ATR, MFI, on-balance
   volume, distances to moving averages, returns, volatility, volume ratio, gap and range, written
   as ratios so one model can learn across stocks priced at Rs 100 and Rs 10,000. Each day's
   value uses only data up to that day.
4. **Labels.** Decide after the close of day *t*, buy at the open of *t+1*, sell at the open of
   *t+2*. The label is 1 when that trade made money.
5. **Walk-forward model.** Every quarter the scaler, PCA (95% of variance) and XGBoost are fit on
   the previous 12 months only, and training rows whose outcome was not yet known are purged.
6. **Signals.** Go long when the predicted probability rises above an entry level and stay long
   until it falls below an exit level. Each member gets an equal slot of capital, in cash when flat.
7. **Backtest.** 0.15% per buy and per sale (Indian delivery trades pay about 0.12% on the buy side
   and 0.10% on the sell side in taxes and fees alone). Returns are never clipped, and an optional
   stop-loss/target is checked against each day's actual low and high.

## The stocks in the index on each day

Testing today's index list on past years keeps only the companies that did well enough to still
be in the index. The study instead trades, on each date, only the stocks that were members then.
Over July 2016 to June 2024, the difference for simple buy and hold is:

| Equal-weight buy and hold, Jul 2016 to Jun 2024 | Growth of 1 | CAGR | Sharpe | Worst drawdown |
|---|---|---|---|---|
| June 2024 index list on every day (hindsight) | 5.30x | 23.2% | 1.28 | -37.7% |
| Stocks really in the index on each day | 3.50x | 17.0% | 0.98 | -39.0% |

Hindsight adds about 6 percentage points a year, more than any strategy here gains or loses
against buy and hold.

## Baseline: standard XGBoost settings

With XGBoost's standard settings and a 0.5 threshold, the model is right 50.5% of the time, the
same as always predicting "up", and beats that in 16 of 32 quarters. Before costs it made 2.29x
over July 2016 to June 2024, but it traded its whole book 107 times a year and costs took 16% a
year: **0.64x after costs**, against **3.50x** for buy and hold. A -2% stop-loss with a +4% target,
checked against each day's real low and high, made it worse (0.22x), so it is available but off by
default.

![Walk-forward backtest with default settings](results/equity_full_period.png)

## Multi-objective tuning with NSGA-II

NSGA-II (DEAP; 32 candidates for 15 generations) searches nine settings: XGBoost's `max_depth`,
`learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda` and `gamma`, plus the
entry level and the gap down to the exit level. Every candidate retrains the model each quarter and
is scored by a walk-forward backtest with costs on **2017-2020 only**, against two objectives:
maximise CAGR after costs and minimise the worst drawdown. Candidates are scored in parallel
processes, and the search is seeded, so it gives the same answer however many processes run it.

![NSGA-II Pareto front](results/pareto_front.png)

The Pareto front runs from "always invested" (13% a year, -39% drawdown on 2017-2020, which
includes the 2020 crash) down to "never invested". The pick is the best ratio of return to
drawdown (Calmar ratio) among profitable settings that are at least 10% invested on average;
without that floor, a setting that almost never buys would win the ratio with a tiny gain over a
tiny drawdown. The chosen setting is a cautious one (`max_depth` 2, `learning_rate` 0.005, entry at
0.522, exit at 0.489): 12% invested on average over 2017-2020, but 82% over 2021-2024, as the
model turned more bullish in a rising market.

## Is it better than luck?

The tuned strategy is compared with 1,000 random strategies that trade the same stocks on the same
days with the same costs, are invested the same share of the time and switch as often; only the
timing is random. With one random switch for all stocks it beats 42% of them, and with a random
switch per stock 25%. A strategy with real timing skill would sit near the right edge.

![Luck test](results/luck_test.png)

## Re-tuning every year

A single search on 2017-2020 may simply fit those years. Here NSGA-II runs again before every year
from 2020, on up to 16 quarters just before it, and that year is traded with its own pick.

| Jan 2020 to Jun 2024, after costs | Growth of 1 | CAGR | Sharpe | Worst drawdown |
|---|---|---|---|---|
| NSGA-II re-tuned every year | 1.65x | 11.8% | 0.94 | -23.0% |
| Standard XGBoost settings | 0.89x | -2.6% | -0.19 | -26.7% |
| Stock trend rule: each stock above its 200-day average | 2.02x | 16.9% | 1.50 | -14.2% |
| Market trend rule: NIFTY 50 above its 200-day average | 2.26x | 19.9% | 1.44 | -19.0% |
| NIFTY 50 price index | 1.94x | 16.0% | 0.85 | -37.8% |
| Equal-weight buy and hold (no costs) | 2.69x | 24.7% | 1.24 | -37.4% |

Almost all of the gap comes from 2020. That year's pick, tuned on mid-2016 to 2019, was partly
invested going into the March 2020 crash and then sat in cash through the rebound (0.86x for the
year against 1.24x for buy and hold), and it started 2021 in cash too. From 2022 on the picks were
77% to 100% invested and finished each year within half a percent of buy and hold: no worse, but
nothing added. Against random strategies it beats 31%.

![Re-tuned every year](results/equity_rolling.png)

## Weekly ranking strategy

The daily model asks whether a stock will rise tomorrow, which mostly means predicting the market.
The ranking strategy asks which stocks will **beat the others** over the next week:

* **label:** 1 when a stock's open-to-open return over the next five trading days beats the
  average of the index members;
* **features:** the same 27 indicators, each as a percentile rank among that day's members;
* **portfolio:** after the last close of each week, hold the `top_k` best-ranked stocks in equal
  weight from the next open; a stock already held stays while it ranks within `top_k + buffer`,
  which cuts trading;
* **tuning:** NSGA-II tunes the XGBoost settings plus `top_k` and `buffer` on 2017-2020 with the
  same objectives, and the pick (6 stocks, buffer 12) is tested once on 2021 to mid-2024.

| Jan 2021 to Jun 2024 | Growth of 1 | CAGR | Sharpe | Worst drawdown | Turnover per year |
|---|---|---|---|---|---|
| Weekly ranking, NSGA-II tuned, after costs | 2.18x | 25.2% | 1.29 | -23.4% | 55x |
| Same, before costs | 2.91x | 36.0% | 1.73 | -19.3% | |
| Weekly top 10, standard settings, after costs | 1.76x | 17.7% | 1.07 | -21.2% | 80x |
| Equal weight of all members, weekly (no costs) | 2.17x | 25.0% | 1.60 | -16.5% | |

The ranks carry a little information (rank correlation with next week's relative returns of about
0.02), enough to beat equal weight before costs, but a six-stock book traded weekly pays most of it
back in costs and is riskier than holding all fifty.

![Weekly ranking strategy](results/equity_ranking.png)

## Indian market data from NSE

Three end-of-day files from the NSE archives for every trading day, published after the close and
so usable for the next day's trade, are turned into ten features:

* **delivery** (security-wise delivery position): the share of traded shares taken for delivery,
  and its ratio to the 20-day average;
* **F&O bhavcopy:** the change in stock-futures open interest over 5 and 20 days, and the put/call
  open-interest ratio and its 5-day change;
* **participant-wise open interest:** FII and client net positions in index futures, and FII
  positions in index options (the same for every stock on a date).

FII and DII flows in the cash market are not in NSE's archives, so FII positions in derivatives
stand in for them. Everything else is held fixed: the same rows, the same windows and standard
settings, with and without the NSE features.

| Standard settings, same rows | AUC or rank IC | After costs, Jul 2016 to Jun 2024 | After costs, 2021 to Jun 2024 |
|---|---|---|---|
| Daily model, 27 price features | 0.507 | 0.62x | 1.01x |
| Daily model, price + NSE features | 0.508 | 0.75x | 0.99x |
| Weekly ranking, 27 price features | 0.016 | 1.88x | 1.66x |
| Weekly ranking, price + NSE features | 0.010 | 1.14x | 1.34x |

The daily model's AUC barely moved, and the ranking got worse. (Dropping the 1.1% of rows without
NSE data also moves the ranking's own result from 2.11x to 1.88x, a reminder of how noisy these
numbers are.)

## Daily ranking and strategy lab

Every weekday at 7:10 PM IST a GitHub Actions job ([`.github/workflows/daily.yml`](.github/workflows/daily.yml))
downloads prices up to that day's close and:

1. **Ranks the 50 members.** Each stock gets the weekly ranking model's score (the settings NSGA-II
   chose on 2017-2020, refit every quarter) and simple scores: 12-1 month momentum,
   volatility-adjusted momentum, distance above its 200-day average, low volatility and the past
   week's fall. A combined score averages the model, momentum, trend and low-volatility
   percentiles with equal weights.
2. **Backtests every strategy in the lab** up to that day with one engine: decisions at the close,
   trades at the next open, 0.15% per side, and only the stocks in the index on each day.
3. **Publishes** the ranking, what each strategy holds now, the leaderboard, its charts and every
   strategy's growth day by day (`equity.csv`) on the
   [`daily` branch](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/tree/daily). Every day's ranking is kept in `rankings/`, so a live record builds
   up from 14 December 2026.
4. **Runs momentum on the 200 most traded NSE stocks** from NSE's own files
   ([below](#momentum-on-the-200-most-traded-nse-stocks)) and its
   [paper account](#paper-account), and publishes them in `wide/` on the same branch.
5. **Updates the [dashboard](https://devanshjangid2005.github.io/Multi-Objective-Optimized-Trading-Signal-Strategy/)** ([below](#dashboard)) with the new files.
6. **Sends [alerts](#alerts)** by Telegram or email, once they are set up: the month-end orders,
   the paper account's trades, large falls, a Friday summary and any step that failed.

GitHub sometimes starts scheduled jobs late or skips them, so the job is also scheduled for
8:40 PM IST; that second run publishes nothing new and repeats no alerts when the first has already
covered the day. A run that starts before 6 PM IST stops at the previous day, so prices of a
session still in progress never reach the results.

Both models are averaged over 10 random seeds. With a single seed, the seed alone moved the weekly
model's result on 2021 to mid-2024 anywhere from 1.67x to 2.34x on the same data.

| Strategy | What it holds | Trades |
|---|---|---|
| Equal weight | Every member, equal weights | Monthly |
| Market trend rule | Every member while the NIFTY 50 is above its 200-day average, else cash | When the signal changes |
| Stock trend rule | Each member while it is above its own 200-day average | When a signal changes |
| Momentum top 10 | The 10 best 12-1 month returns | Monthly |
| Momentum with market filter | The momentum picks, only while the NIFTY 50 is above its 200-day average | Monthly, and when the signal changes |
| Low volatility top 10 | The 10 lowest 60-day volatilities | Monthly |
| Weekly reversal | The 10 biggest losers of the past week | Weekly |
| Model ranking (tuned) | The weekly ranking strategy above: top 6, kept while in the top 18 | Weekly |
| Daily model (tuned) | The daily signal strategy above | When a signal changes |
| Combined score top 10 | The 10 best combined scores, kept while in the top 20 | Weekly |
| Model top 15 (tuned) | The model's 15 best, kept while in the top 25 | Weekly |
| Equal weight minus the model's bottom 10 (tuned) | The model's best 40, kept while in the top 45 | Weekly |
| Risk-adjusted momentum top 10 | The 10 best average z-scores of 6- and 12-month return over one-year volatility | Monthly |
| Inverse volatility | Every member, weighted by 1 / one-year volatility | Monthly |
| 52-week-high momentum top 10 | The 10 members closest to their highest close of the past year | Monthly |
| Residual momentum top 10 | The 10 best 12-1 month returns after taking out each stock's link to the market | Monthly |

Leaderboard on 14 December 2026, CAGR after costs (the [daily branch](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/tree/daily) has the current
one, with Sharpe ratios, drawdowns, turnover and costs):

| Strategy | 2021 to today | July 2024 to today |
|---|---:|---:|
| Equal weight | 17.2% | 6.5% |
| Inverse volatility | 16.4% | 6.2% |
| Equal weight minus the model's bottom 10 (tuned) | 15.3% | 3.3% |
| Momentum top 10 | 15.2% | -1.5% |
| Low volatility top 10 | 12.3% | 6.8% |
| Residual momentum top 10 | 11.7% | -7.5% |
| Risk-adjusted momentum top 10 | 11.7% | 0.3% |
| Momentum with market filter | 11.6% | -3.0% |
| Market trend rule | 11.3% | 0.2% |
| NIFTY 50 price index (no dividends, no costs) | 11.0% | 3.3% |
| Combined score top 10 | 10.8% | -5.2% |
| Stock trend rule | 10.4% | -0.1% |
| Model ranking (tuned) | 10.2% | -4.4% |
| Daily model (tuned) | 9.4% | -0.7% |
| Weekly reversal | 8.3% | -3.9% |
| Model top 15 (tuned) | 7.0% | -6.6% |
| 52-week-high momentum top 10 | 4.1% | -4.0% |

![Leaderboard](results/lab_leaderboard.png)

* **Equal weight beats everything in the lab from 2021**, and from July 2024 only low volatility
  edges past it (6.8% against 6.5%).
* **July 2024 to today is out of sample for the first ten strategies**: their settings were fixed
  with data up to June 2024. Over these two and a half years both tuned models lost money (4.4%
  and 0.7% a year) while equal weight made 6.5% a year and the NIFTY 50 3.3%. The study's
  conclusion holds on new data: the models do not beat holding the index members.
* Given the same scores, the lab's engine gives exactly the study's weekly-ranking backtest
  (`tests/test_lab.py`). On 2021 to mid-2024 the lab's weekly ranking made 1.96x and its daily
  model 1.71x, against the study's 2.18x and 1.85x, a gap of the size that the random seed or
  tiny price differences alone produce (see [Results at a glance](#results-at-a-glance)).
* Differences of a few percent a year over two or three years are within the noise; the leaderboard
  ranks results, it does not prove that one strategy is better.

### Ideas tested in December 2026

Nine ideas were tested on 14 December 2026, each written down with its pass mark before it was
run. The first five would count as working only if, after costs, they beat equal weight both from
2021 and from July 2024, and beat 95% of 200 random twins in the luck test. A random twin (`nifty_strategy/lab/luck.py`) trades on
the same dates with the same number of stocks, the same weights and the same sales as the
strategy, but picks its stocks at random, so it pays about the same costs.

| Idea | 2021 to today | July 2024 to today | Beat random twins, from 2021 / from July 2024 |
|---|---:|---:|---:|
| 1. Model ranking, 10 seeds, top 6 | 10.2% | -4.4% | 74% / 32% |
| 2. Model top 15 | 7.0% | -6.6% | 10% / 2% |
| 3. Equal weight minus the model's bottom 10 | 15.3% | 3.3% | 39% / 6% |
| 4. Risk-adjusted momentum top 10 | 11.7% | 0.3% | 8% / 17% |
| 5. Inverse volatility | 16.4% | 6.2% | 0% / 19% |
| Equal weight, for reference | 17.2% | 6.5% | |
| Momentum top 10, for reference | 15.2% | -1.5% | 43% / 4% |
| Low volatility top 10, for reference | 12.3% | 6.8% | 16% / 71% |

None of the five works.

* **The model's picks show no skill out of sample.** Its top 6 beat 74% of their random twins
  from 2021 but only 32% from July 2024. Spreading the picks over 15 stocks, or dropping the 10 it
  likes least, did worse than random choices from July 2024. Most of its shortfall is trading: it
  turns over about 50 times its capital a year, which costs about 8% a year.
* **Inverse volatility** nearly matched equal weight with a slightly smaller drawdown, but random
  weights of the same sizes did better from 2021, when the more volatile members led.
* **Volatility-adjusted momentum** did better than plain momentum from July 2024 (0.3% against
  -1.5%) and worse from 2021 (11.7% against 15.2%); neither came near the luck-test bar.
* The low-volatility result from July 2024 was known when ideas 4 and 5 were chosen, so that
  period is not a clean test of them. Every idea stays in the daily job, so each one's record from
  15 December 2026 on will be.

**Four more ideas, with a higher bar.** Each idea tried raises the odds that one passes by luck,
so ideas 6 to 9 had to beat equal weight after costs from 2021 and from July 2024, beat 99.44% of
2,000 random twins from 2021 (the 95% level shared out over all nine ideas), and hold up on stocks
they were not chosen on.

| Idea | Stocks | 2021 to today | July 2024 to today | Beat random twins from 2021 |
|---|---|---:|---:|---:|
| 6. 52-week-high momentum top 10 | NIFTY 50 | 4.1% | -4.0% | 0% |
| 7. Residual momentum top 10 | NIFTY 50 | 11.7% | -7.5% | 8% |
| 8. The 30 furthest below their 52-week high | 200 most traded | 11.2% | -0.2% | not run |
| 9. Momentum: the 30 best 12-1 month returns, kept while in the top 60 | 200 most traded | 24.0% | 5.9% | 99.8% |
| Equal weight, for reference | NIFTY 50 | 17.2% | 6.5% | |
| Equal weight, for reference | 200 most traded | 18.4% | 3.6% | |

Ideas 6 to 8 fail (6 and 7 were tested against 200 twins, enough to show how far short they fall).
Idea 9 passes and has [its own section](#momentum-on-the-200-most-traded-nse-stocks). Ideas 6
and 7 are in the lab and idea 8 runs beside idea 9, so all four keep a live record. Ideas 10 to
14, technical strategies for the 200 most traded stocks, are in
[Machine-learned ranking](#machine-learned-ranking-paper-trial).

**Add a strategy** in `nifty_strategy/lab/strategies.py` (or in a notebook) and it joins the
leaderboard:

```python
from nifty_strategy.lab import equal_weight, strategy, top_n

@strategy("momentum_5", "Top 5 by 12-1 month momentum, monthly")
def momentum_5(lab):
    picks = top_n(lab.wide("momentum"), lab.universe, 5)   # True for the 5 best each day
    return equal_weight(picks).loc[lab.month_ends()]       # target weights on decision dates
```

A strategy returns target weights on the dates it trades; the engine holds and lets them drift in
between, and refuses any stock that was not in the index on the decision date. `lab.wide(name)`
gives any score as a dates x stocks table: `rank_prob`, `signal`, `momentum`, `trend`,
`volatility`, `volatility_1y`, `risk_adj_momentum`, `week_return`, `combined` and the percentiles
`pct_*`. `luck_test(lab, "momentum_5")` then compares the strategy with 200 random twins, as the
last section of `lab.ipynb` does.

**Keeping the index list current.** `universe.py` runs to today, with the changes of September
2024, March 2025, September 2025 and September 2026 from NSE Indices' press releases. The daily job
compares the list with NSE Indices' constituent file and fails, so GitHub emails the owner, when the
index changes; the new change then goes into `CHANGES` (announcements come about four weeks ahead).

**Corrections to Yahoo's prices.** Yahoo leaves two demergers in the price history (Tata Motors,
October 2025, and Hindustan Unilever, December 2025), which would read as one-day losses of 39% and
1.6%, and applies Trent's June 2026 share adjustment only back to January 2026, a false 33% drop.
`PRICE_FIXES` in `data.py` corrects these, using NSE's own prices; every member's move of more than
8% since July 2024 was checked against NSE's daily bhavcopy.

**Prices that repeat exactly.** The lab adjusts for dividends itself, from Yahoo's unadjusted
prices and dividend amounts, which come back identical on every download: each dividend multiplies
every earlier price by 1 minus the dividend over the previous close, the factor behind Yahoo's
adjusted close. The result matches Yahoo's adjusted close to within one part in a million, apart
from two dividends Yahoo's series leaves out (Ambuja Cements and GAIL, March 2015). Two downloads
give byte-identical files, so a day's ranking and leaderboard repeat exactly on any machine. The
study keeps Yahoo's adjusted prices, from the snapshot its results were computed on.

## Momentum on the 200 most traded NSE stocks

Nothing in the study or the lab beat holding the NIFTY 50 members. Momentum, buying the stocks that
have risen most over the past year, is the best documented pattern in stock returns, but 50 large
companies give it little to choose from: the lab's momentum top 10 made 15.2% a year from 2021
against 17.2% for equal weight. This part tests it on a wider set of stocks, built from NSE's own
files so that no stock that later failed is missing.

**Data.** NSE's daily bhavcopy for every listed stock from January 2010 to today (about 4,200
files), adjusted for bonuses, splits, consolidations, rights issues, dividends and demergers. The
adjustments come from the book-closure lists in NSE's daily reports, and each one is checked
against the stock's opening move on its ex-date (`nifty_strategy/wide/`). Stocks stay in the data
for as long as they traded: 91 of the 574 stocks that were ever among the 200 have since been
delisted, merged or suspended. For the NIFTY 50 stocks the adjusted prices agree with Yahoo's to
within 0.3% over twelve years (median).

**The 200 stocks**, chosen at each month end from data up to that close: the 200 with the highest
median daily traded value over the past six months, among ordinary shares (no ETFs) that traded on
at least 90% of those days, have a year of prices and closed at Rs 10 or more.

**The rule.** At each month end, rank the 200 by their return from twelve months to one month ago
and hold the best 30 at equal weight from the next open. A stock already held stays while it ranks
in the top 60, which cuts the trading. These are the textbook settings, not tuned ones; every
variant tried (20, 30 or 50 stocks, with or without the buffer) also beat equal weight from 2021.

| After costs, a year | 2021 to today | July 2024 to today | July 2011 to today | Worst fall since 2021 | Volatility since 2021 |
|---|---:|---:|---:|---:|---:|
| **Momentum: 30 of the 200 most traded** | **24.0%** | **5.9%** | **17.7%** | -35.9% | 27.4% |
| Equal weight of the 200 most traded | 18.4% | 3.6% | 11.5% | -24.0% | 19.3% |
| The 30 furthest below their 52-week high (idea 8) | 11.2% | -0.2% | -2.8% | -30.9% | 24.3% |
| **Momentum: 30 of the next 300 (ranks 201 to 500)** | **33.6%** | **13.5%** | **23.2%** | -35.3% | 28.1% |
| Equal weight of the next 300 | 21.8% | 2.3% | 12.5% | -28.9% | 21.1% |

Costs are 0.3% per side for the 200 and 0.5% for the smaller next 300. The momentum book trades
about 3.9 times its capital a year (purchases and sales together), which costs about 1.2% a year.

**Luck test.** Each period's result is compared with 2,000 random twins that hold as many stocks
at the same weights, trade on the same days and draw from the same stocks (`luck_test` in
`strategy.py`):

| Momentum beat this share of its random twins | 2021 to today | July 2024 to today | July 2011 to today |
|---|---:|---:|---:|
| 200 most traded | 99.8% | 78% | 100% |
| Next 300 | 100% | 99.8% | 100% |

Year by year (2026 to 14 December):

| | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Momentum | 38% | -8% | 59% | 9% | -7% | 78% | -15% | 3% | 33% | 56% | -9% | 46% | 46% | 0% | 18% |
| Equal weight | 38% | -9% | 49% | 0% | 3% | 48% | -14% | -7% | 19% | 40% | 1% | 41% | 21% | 7% | 6% |

What to make of it:

* **It beat its yardstick in 10 of 15 years**, by 5.6 points a year from 2021 and 6.2 from 2011,
  and by more on the 300 smaller stocks, which played no part in choosing the rule.
* **The price is risk.** It swings about 40% more than equal weight, fell 36% at worst since 2021
  against 24%, and trailed by 7 to 11 points in 2016, 2022 and 2025. Years like those are normal
  for momentum, which does worst when the market turns.
* **The recent evidence is thinner.** From July 2024, after this project's research period, it
  made 5.9% a year against 3.6%, ahead of only 78% of its random twins: better than the yardstick,
  but not enough on its own to rule out luck. From 2021 it cleared the 99.44% bar set for it
  (99.6% to 99.8% across runs of the test). The next 300 stocks give the strongest support.
* **NSE's own momentum index did worse.** The NIFTY200 Momentum 30 (30 of the NIFTY 200 by
  volatility-adjusted 6- and 12-month return, weighted by market value, reviewed every six months
  and tracked by several index funds) made 10.1% a year over the five years to November 2026,
  against 11.5% for the NIFTY 200, and -0.2% in 2026 to November (total returns, from NSE Indices'
  factsheets). Over the same five years this rule made 19.0% against 14.7% for its yardstick, and
  17.0% in 2026 to November. The difference lies in what it holds: equal weights, a monthly review
  and heavily traded smaller companies outside the NIFTY 200. Four stocks (Cupid, Laurus Labs, MTAR
  Technologies and Ather Energy) made about three quarters of its 2026 gain; their moves match
  Yahoo's prices.
* **Taxes are not in these numbers.** Most holdings are sold within a year, and short-term gains on
  Indian shares are taxed at 20%. Equal weights in heavily traded but smaller stocks also limit how
  much money the rule could run before its own orders moved prices.

**Every evening** the daily job brings the NSE files up to date (they are cached between runs),
picks the 200 again and publishes in `wide/` on the
[daily branch](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/tree/daily):
`book.csv` (the 30 stocks held since the last month end), `ranking.csv` (today's 200 by momentum,
with what the book would buy, keep and sell if the month ended today), `leaderboard.csv`,
`equity.csv` (the value of ₹1 in each strategy at every day's open), `status.json`, a short
`README.md` and the paper account in `paper/`. Beside them, `stocks/` holds what the dashboard's
stock pages draw on: the past year's adjusted closes of every stock the dashboard names
(`prices.csv`), their ranks at the last twelve month ends in momentum and in the machine-learned
ranking (`ranks.csv`), and their names and industries from NSE's list of listed shares and the
NIFTY Total Market list (`names.csv`). The book changes only at month ends, and its trades
happen at the next open. The rule was written down on 14 December 2026, so its record from 15
December 2026 on (the `live` columns) is the clean test.

## Paper account

The backtest holds exact equal weights and trades at the open it decides on. A real account buys
whole shares, keeps some cash and places its orders the evening before. The paper account
([`nifty_strategy/wide/paper.py`](nifty_strategy/wide/paper.py)) follows the momentum book that
way with ₹10,00,000 from the open of 15 December 2026, so its record shows what the rule earns in
practice:

* **Orders are made the evening of a review**, from that day's closing prices: each stock of the
  book gets an equal share of the account, less 1% kept in cash for costs and opening gaps, in
  whole shares. A stock that left the book is sold in full; one that stays is traded back to its
  equal share.
* **They fill at the next open**, sells first, at NSE's opening price and 0.3% per side, as orders
  placed for the next morning would. A buy the cash cannot cover is cut.
* **Corporate actions arrive as they would in a demat account:** bonus shares and splits change the
  number of shares, and dividends, rights and demergers are paid in cash on the ex-date.
* **Equal weight under the same rules** (the 200 stocks, with fractions of shares) runs beside it
  as the yardstick.

Every run replays the account from its first day, so it depends only on NSE's files and these
rules, and the daily branch's history keeps each day's state. Replayed over the past, the account
made 17.4% a year from July 2011 against the backtest's 17.7%, and 23.1% from 2021 against 24.0%:
whole shares, the cash reserve and orders sized at the previous close cost a few tenths of a point
a year. Its files in `wide/paper/`: `account.csv` (value, cash and fall from the peak at each
close, with the yardstick), `holdings.csv`, `trades.csv`, `orders.csv` (orders waiting for the
next open) and `corporate_actions.csv`.

## Machine-learned ranking (paper trial)

A second strategy for the same 200 stocks, built from technical indicators. Five ideas were tested
on 17 December 2026, each written down with its pass mark before it ran. To pass, an idea had to
beat equal weight of the 200 after costs from its first year, from 2021 and from July 2024, with a
higher Sharpe ratio; beat 99.72% of 2,000 random twins from 2021 (a stricter level than idea 9's,
as more ideas had been tried by then); and beat equal weight on the next 300 stocks, which played
no part in choosing them.

| After costs, a year, to 16 December 2026 | First year to today | 2021 to today | July 2024 to today | Next 300, first year to today |
|---|---:|---:|---:|---:|
| 10. Volume breakout: buy a new 52-week closing high on twice the usual traded value; sell below the 50-day average | 11.1% | 14.4% | 5.0% | 22.2% |
| 11. Pullback in an uptrend: buy a 2-day RSI below 5 above the 200-day average; sell above the 5-day average | -5.1% | -6.7% | -12.7% | -20.1% |
| 12. Smooth trend: weekly, the 30 with the steadiest 90-day climb (slope x R²), only while the market is above its 200-day average | 10.0% | 20.3% | 1.8% | 20.1% |
| 13. Unusual trading: the 30 whose traded value rose most against the past year | 11.5% | 19.3% | -2.4% | 11.4% |
| 14. Machine-learned ranking (first year 2014) | 17.6% | 18.1% | 5.6% | 32.5% |
| Equal weight, from July 2011 / from February 2014 | 11.4% / 15.5% | 18.2% | 3.1% | 12.5% / 17.2% |
| Momentum (idea 9), from July 2011 / from February 2014 | 17.5% / 21.4% | 23.6% | 5.2% | 23.1% / 26.2% |

The first year is July 2011, except for idea 14, which needs three years of data to learn from.
None of the five passed:

* **The two daily trading rules** (ideas 10 and 11) were the weakest. The pullback rule held a
  stock for four days on average and traded 74 times its capital a year, which costs about 22% a
  year at 0.3% a side; it lost money even on the smaller stocks. The breakout rule did well on the
  next 300 but trailed equal weight on the 200 since 2011.
* **Smooth trend and unusual trading** beat equal weight from 2021 but not from July 2024, and
  since 2011 they made no more than it, with a lower Sharpe ratio.
* **The machine-learned ranking came closest.** From 2014 it made more than equal weight with a
  higher Sharpe ratio (1.00 against 0.79) and a far smaller worst fall (34% against 53%), beat
  99.8% of its random twins, and did well on the next 300. But from 2021 it made 18.1% a year
  against equal weight's 18.2%, and beat only 87.9% of its random twins there.

**Four more ideas** were tested on the same terms on 17 December 2026, written down first as
before, with the luck level raised to 99.773% as 22 ideas had been tried by then. Idea 15 uses
NSE's daily delivery figures (the share of each day's traded shares taken for delivery rather than
squared off the same day). None passed, so no luck test was needed:

| After costs, a year, to 16 December 2026 | July 2011 to today | 2021 to today | July 2024 to today | Next 300, July 2011 to today |
|---|---:|---:|---:|---:|
| 15. Delivery buying: monthly, the 30 whose delivery share over 3 months rose most against the 9 months before, while up over 3 months | 11.9% | 15.6% | 1.0% | 17.8% |
| 16. Peer momentum: monthly, the 30 whose 10 most closely moving stocks of the 200 rose most over 6 months | 11.5% | 19.3% | -3.3% | 14.6% |
| 17. Overnight momentum: monthly, the 30 with the largest gains from each close to the next open over a year | 3.2% | 14.5% | -2.9% | 8.8% |
| 18. Gap and volume: buy a stock that opens 4% up and closes above its open on three times its usual traded value; hold 3 months | 2.4% | 4.7% | 3.4% | 5.8% |
| Equal weight | 11.4% | 18.2% | 3.1% | 12.5% |

Delivery buying and peer momentum made about what equal weight made since 2011 and fell behind it
from July 2024. Overnight momentum did worst: across the 200 the average day gains 0.17% from the
close to the open and gives back 0.15% from the open to the close, and the stocks with the largest
overnight gains are the ones that keep fading during the day. The gap rule found too few trades
among the 200 (620 in fifteen years) and sat two thirds in cash.

**How the ranking works** ([`nifty_strategy/wide/ml.py`](nifty_strategy/wide/ml.py)). At each
month end every one of the 200 is described by 14 technical measures, each ranked from 0 to 1
within the 200: its return over 1, 3, 6 and 12-1 months, its distance below the 52-week high, its
volatility over 20 and 252 days, its 14-day RSI, its close against its 50- and 200-day averages,
its traded value over the past month against the past year, its illiquidity (Amihud), its largest
daily return of the past month and the skewness of its daily returns. A gradient-boosted tree model
(XGBoost) learns from them each stock's rank by return over the next month. It is retrained every
January, at that month's end, on every earlier month whose outcome was known by then, so each
year's picks are out of sample. Its settings were fixed before the test and never tuned. The book
holds the 30 best predictions at equal weight, keeps a holding while it ranks in the top 60, and
trades at the next open.

**What it learned** is close to a blend of two known effects, calm stocks and momentum: it leans
most on a year's volatility (14% of the gain from the model's splits), then on the distance below
the 52-week high, a month's volatility, the 12-1 month return and the largest daily return (7 to
8% each), and on the other nine measures about equally. In the test it held about 8 of the
momentum book's 30 stocks on average.

**The result moves with chance in the model.** Tree models draw random samples while they learn,
and the test averaged five random seeds. Six different sets of five seeds gave 17.2% to 19.1% a
year from 2014, always ahead of equal weight, but 16.5% to 19.1% from 2021 and 2.4% to 5.6% from
July 2024, either side of it; the seeds of the test were among the luckiest for the recent years.
The trial therefore averages 25 seeds, which steadies the picks:

| After costs, to 16 December 2026 | February 2014 to today | 2021 to today | July 2024 to today | Worst fall since 2014 | Volatility since 2014 | Sharpe since 2014 |
|---|---:|---:|---:|---:|---:|---:|
| **Machine-learned ranking, 25 seeds** | **17.7%** | **17.3%** | **3.0%** | -33.8% | 18.0% | 1.00 |
| Momentum | 21.4% | 23.6% | 5.2% | -48.7% | 26.5% | 0.87 |
| Equal weight of the 200 most traded | 15.5% | 18.2% | 3.1% | -53.0% | 20.9% | 0.79 |

Year by year (2014 from February, 2026 to 16 December):

| | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Machine-learned ranking | 40% | 10% | -1% | 38% | 1% | 14% | 28% | 35% | 7% | 47% | 17% | 0% | 4% |
| Momentum | 59% | 11% | -8% | 77% | -14% | 4% | 32% | 55% | -7% | 44% | 45% | 0% | 18% |
| Equal weight | 58% | 1% | 3% | 49% | -13% | -8% | 19% | 39% | 2% | 40% | 21% | 7% | 5% |

What to make of it: a steadier ride than momentum or equal weight, with less return than
momentum, and no clear lead over equal weight in recent years. It also trades more than momentum
(8.7 times its capital a year, about 2.6% a year in costs). That is why it runs as a **paper
trial**, not as a strategy that passed: its record from 28 December 2026 on is the test.

**Every evening** the daily job retrains the models, ranks the 200 and publishes in `wide/ml/` on
the daily branch: `book.csv` (the 30 stocks held since the last month end, with each one's rank
and prediction), `ranking.csv` (today's 200 by prediction, with what the book would buy, keep and
sell if the month ended today), `leaderboard.csv`, `equity.csv`, `status.json` (with the latest
model's settings and what it draws on), a short `README.md`, and a ₹10 lakh paper account in
`paper/`, under the momentum account's rules, with equal weight on the same terms beside it.
Retraining from scratch could give slightly different predictions on another machine or with
another version of XGBoost, so the books and predictions behind the paper account's decisions are
kept once published (`decisions.csv`) and reused by every later run: a published decision never
changes.

## News on the stocks

Every weekday evening the daily job also gathers the news on the stocks the dashboard shows
([`nifty_strategy/wide/news.py`](nifty_strategy/wide/news.py)):

* **Google News**, one search per stock for its name and the short names headlines use (L&T, HUL,
  Zomato for Eternal), in Indian English news, keeping the headlines that name it. Other companies
  with similar names are kept apart: L&T Finance's headlines are not L&T's, nor SBI Life's the State
  Bank of India's, nor City Union Bank's Union Bank of India's, and headlines about other things of
  a stock's name (Northern Powergrid in Britain, the Vedanta Kalinga Lancers hockey team, the Tata
  Steel Chess tournament, the hotels of ITC Hotels, the country's oil companies for Indian Oil, the
  country's banks for Indian Bank, a bank's economists' reports on the economy, DLF's golf course)
  are left out. A headline that calls one of the two Tata Motors only "Tata Motors" is the cars
  company's (Tata Motors Passenger Vehicles) when it tells of cars and not of trucks or buses ("Tata
  Motors to launch 1st 3-row Safari EV"), and the trucks and buses company's (Tata Motors Ltd)
  otherwise. A name that is also a word (Cupid, Titan, Eternal) counts only in a headline about
  business. A headline that names a stock only by a short name other things share (SBI is also a
  bureau of investigation in Ukraine and in US states, ITC a US trade body, HUL and UPL football
  teams and leagues, Indigo a colour) counts when it shows that it means the Indian company: it
  comes from a site of Indian news (an .in address, or a site with two or more headlines placed in
  India in this month's and last month's record), has a word that places it in India (rupees, crore,
  the Sensex, an Indian city or state) or names another of the stocks by its own name. Left out too:
  quote and price pages, live blogs, videos and posts on social networks (shared through a link on X
  too), members' own posts on forums, car model and variant pages, spy shots and spec comparisons,
  pages' addresses or tags in place of headlines, job notices and exam results, obituaries, pages of
  prices and figures written by machine, mutual fund scheme pages, the banks' holiday lists, the
  day's gold prices at the jewellers, old pages under new dates, sites and newspapers abroad (where
  Union Bank or PNB is another bank) and headlines not in English;
* **NSE's company announcements** of each day (the `an` file in NSE's daily PR zip), read for
  the few that report bad news: a default on debt, insolvency proceedings against the company, a
  raid or search, a fraud or forensic audit, an order or show-cause notice from SEBI, the RBI or
  the NFRA, a US drug regulator's warning letter or import alert, a rating downgrade, late
  results, a promoter's pledge being invoked, or the managing director, chief executive, chief
  financial officer or statutory auditor leaving
  ([`filings.py`](nifty_strategy/wide/filings.py)). They count as serious news, and a story told
  both in the headlines and in a filing is sent once. In the filings of 2012 to 2026, a stock
  whose top executive left lagged five similar stocks by about 2% over the next month; the other
  kinds showed no clear difference. The notable others are shown beside the headlines but never
  sent: an order, a deal, results, a fund-raise, a dividend, a rating, a new managing director or
  chief executive, a press release. Routine filings (trading windows, debenture interest, the
  machine-readable copy of a filing) are left out, and so is any that says no more than its
  subject. So a stock's main events show even on a day Google News does not answer;
* **NSE's closing prices** (the adjusted closes in `wide/stocks/prices.csv`): a fall of 10% or
  more in a day is serious news even when no headline tells of it, and joins the headlines of
  that day's fall as one story;
* **NSE's bulk and block deals** of the day in those stocks (`bulk.csv` and `block.csv`);
* **NSE's list of stocks with futures and options** (`fo_mktlots.csv`), to catch a stock joining
  or leaving it.

Each headline is tagged with what happened (results, a customer's order (a letter of award or a
notice to proceed too), a deal, a broker's or a rating agency's call, a regulator or tax office, a
court, a change in management (not its chief's word on something else), a pledge, a fund-raise, a
dividend or split, F&O, a price move), which way it cuts (good, bad or neutral), and whether it is
**serious**: bad news of the kinds that have hit stocks hard, such as fraud, a default, a raid or a
regulator's order, a promoter's pledge, a top executive of the company (not of a unit or of another
company of its group) or the auditor leaving, a lower circuit or a fall of 10% or more in a day or
two in its share price (not in its debt, its costs, its bad loans, its loss or the funds' holding of
it). A fraud on a bank's customers, a scam aimed at a company's users ("Rs. 399 Annual Recharge
Scam: Jio, Airtel, Vi, BSNL Users Warned"), a cyber attack (or a threat or suspicious activity it
flags; not a breach or a leak it denies, nor the claims of one it answers), a glitch, a fire at a
plant, a plant shut down, a strike by its staff (not one called off), a protest at its project or a
case against an employee is bad news, not serious, and so is the other side's case: an insolvency
plea the company brings against a borrower, a notice it sends, its goods stolen or copied, a
borrower's default on a bank's loan, or a fraud on a bank by others and the police's and agencies'
work against them ("ED attaches properties in Bank of Baroda fraud probe"), unless the fraud is of
Rs 1,000 crore or more. A drug regulator's findings ("USFDA issues 7 observations") are bad news and
its official action ("OAI") serious; an inspection closed clean ("zero observations", "VAI status",
an inspection report) is good news. Headlines that list several stocks count as market roundups, and
in one that tells of two, each takes its tags from its own part: in "Groww hits new high; Cupid
tanks 10%" the fall is Cupid's. Where a headline gives the share's own move ("Yes Bank shares fall
7% after board approves SMBC deal"), its close ("shares end nearly 6% lower") or where it stands
("Zee Entertainment stock down 3%"), that is the way it cuts. A cut in rates or taxes is not one in
a company's outlook ("HDFC Bank shares rise on rate cut forecast"), and its profit and its guidance
for the year count for more than its sales: "Profit falls 7% YoY to ₹6,106 crore; revenue up 2%" is
bad news, and "Infosys cuts FY27 guidance; Q2 net profit rises 6.2%" neither way. A rating outlook
raised, or back to stable from negative ("changes outlook for Vodafone Idea to positive from
stable"), is good news, and one lowered, or down to stable from positive, bad news. What a headline
holds against itself does not count ("BofA cuts its target despite a strong growth outlook" is bad
news, and so is "No Q3 Margin Expansion Against 50-70 Bps Expansion Guidance"), nor does the move
before the news ("Yes Bank slips after rally", "Slip a Day After Hitting Record High"), a rise in
something bad ("GNPA rises to 1.4%"), a margin squeezed ("NIM contracts") or a loss that widens,
weak growth or none, growth that fades, growth short of guidance, a share far below its high, a
theft, a deal called off, an app or service down, an airline's incident ("AAIB finds IndiGo jet
landed short"), a failure of its own ("ICICI Bank app and net banking fail for many users") or its
users' trouble with its app ("SBI customers flag app and digital transaction issues"), a customer's
win against the company or a consumer commission's ruling, a tax demand or a tax order that carries
one, a regulator's warning ("SEBI Warns Aegis Logistics Over Non-Disclosure"), an approval or a
registration refused or taken back ("Govt rejects clearance given to Vedanta's project", "PFRDA
Cancels Paytm Payments Bank's Atal Pension Yojana Registration"), a case it lost ("SC dismisses
Vodafone Idea plea against AGR dues"), a rival's win over it or its lag behind one ("Jio Beats
Airtel on Network Latency", "Reliance Jio Loses Ground to Airtel"; the one ahead takes it as good
news) or the company told to pay or to undo what it did ("Gujarat High Court orders Axis Bank to
unfreeze ₹12 lakh account") is bad news ("RBI flags rising gold loan NPAs", "Sales Growth Below 10%
Guidance", "Consumer Commission Orders IndiGo To Pay Rs 60,583"; the one to be paid takes it as good
news) and a tax demand dropped or cut, a penalty set aside or stayed, a tax tribunal's ruling for
the company, a case against the company quashed or thrown out, its case upheld, its promoters buying
its shares ("HFCL promoter group acquires 7 lakh shares", "Promoter Rashesh Shah Buys 375,000
Shares"), a contract given to it or signed with it for its work ("Defence Ministry signs ₹440-crore
contract with BEL"), a share up from its low, what lifts or boosts it ("HAL's 2026 push lifts
indigenous aerospace manufacturing"; not a stake another lifts in it), a mark its business crosses
("Tata Motors PV annual sales cross 7 lakh units"), a plant commissioned or its production started
("Waaree Energies commissions 170 MW Unit 3", "Ather Energy Starts Trial Production At New
Factory"), its selection for a programme ("India Confirms Bharat Forge Selection For AMCA"), a fall
in something bad ("NPAs fall", "on lower provisions"), a loss narrowed or turned into a profit
("Swiggy Q3 net loss narrows"), an approval or a clearance from a regulator, a court or a government
or a broker's call to buy ("Buy Dixon Technologies; target of Rs 14,900", "Broker's Call: Solar
Industries (Add)", "Motilal Oswal Sticks To 'Buy'") good news ("tax department drops ₹164 crore GST
demand"), and an order another company won from or for the stock ("SPML Infra wins ₹532 crore order
from Power Grid"), an award another won from it ("School Wins Prestigious Wipro Earthian National
Award") or money another raised from it ("NDTV secures Rs 287 crore from Adani Enterprises") is not
the stock's. Its own board's or members' approvals and a count of the visas its staff got ("H-1B
approvals rise for Infosys and TCS") cut neither way. Word rules do the tagging. With an
`ANTHROPIC_API_KEY` repository secret, Claude (`claude-opus-5-6` at low effort, with Anthropic's
fallback models if it declines; up to 800 headlines a day) reads each day's new headlines instead,
and the word rules stay for the rest and for any it cannot tag.

A story is often told many times over: Cupid's fall on its first day of futures and options drew 31
reports in a day. The headlines that tell one story are grouped (they came within two days of each
other and share its telling words, or report the stock's move on the same day), so each story shows
once, by its first serious headline or else the one that tells it best (the one with most of the
story's words), with how many reports told it, and the counts of good, bad and serious news count
stories.

The dashboard shows each stock's week of stories, deals and F&O status on its page, and the paper
tab lists the holdings in the news, serious and bad news first. A story on a stock a paper account
holds is sent as an [alert](#alerts) on the day it turns serious, once; a later story that tells
the same kind of serious news again within the week (the chief executive's exit, with a broker's
view of it) shows on the page but is not sent again, while a new fall is, and serious news first
found more than four days after it came out is shown but not sent. Each source stands on its
own: when one does not answer, or sends a file that cannot be read, the others still run and the
news found before stays on the dashboard, which says so. NSE's files are read first and Google
News is searched in the rest of the run's 18 minutes, so a slow source cannot keep the step past
its time limit. A stock Google News does not answer for is asked again at the end of the search.
Five in a row without an answer are taken as a block: the search waits two and a half minutes,
tries once more and stops if there is still no answer, and a run whose every search comes back
without a single headline is taken as one Google News did not answer. Each stock is searched back
to a day before Google News last answered for it, so a run it refused leaves no gap in the record.
The holdings and the books are searched first, then the stocks searched longest ago, so that runs
cut short (when Google News asks to slow down, which the log counts) take turns at the end.
Google News gives at most 100 headlines a search, the most relevant first, so a busy stock whose
search comes back full is searched again a day at a time, holdings first, in the time left. An
F&O list that drops more than a fifth of its names at once is taken as a broken file, not as
stocks leaving F&O, and an announcement file in another form than NSE's have had is left out and
reported, not read as a quiet day. The job fails only when no source answers. Files are written at the end of
the run, each whole or not at all, so a run that fails midway leaves them as they were and the
next run finds its news again. On the daily branch,
`wide/news/latest.json` has the past week in short (each stock's counts and F&O status, its
serious stories and a holding's first stories), and `wide/news/stocks/SYMBOL.json` each stock's
week in full, which its page loads when it opens. Every headline also goes into a monthly file,
`wide/news/archive/YYYY-MM.csv`, with the time it was first seen and its tags, and a line once
written never changes: a record a later test can use without hindsight. The week the dashboard
shows is tagged anew each day by the rules as they are then, so a rule made better shows at once.
Bulk and block deals are kept the same way in `wide/news/deals/`.

**The strategies do not trade on news.** Most of what headlines say is in the price within a day
or two, and what research finds left after that is small and, for the broad sentiment of
headlines, gone after trading costs. The rules a news filter would need are being tested on past
years first, written down before each test, like every idea above.

To run it on your own results (after `python -m nifty_strategy.wide`):

```bash
python -m nifty_strategy.wide.news --out live            # about 10 minutes for 200 stocks
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m nifty_strategy.wide.news --out live --claude   # with Claude's tags
```

## Dashboard

The [dashboard](https://devanshjangid2005.github.io/Multi-Objective-Optimized-Trading-Signal-Strategy/) puts the daily branch on one page, refreshed after every
run. A bar at the top switches between four tabs, says whether NSE is open and when the next
numbers are due (and warns if the daily job has stopped), and sets the theme: light, dark or the
device's own.

* **Momentum, 200 most traded:** the return a year since 2021 as the headline, with ₹1's growth
  beside it; cards for the live record, July 2024 and July 2011 to today, and the worst fall, each
  against equal weight. Then the book with each stock's rank and 12-1 return today; a countdown to
  the next month-end review with the sales and buys the rule would make if the month ended today;
  the day's biggest gains and falls among the 200, with how many rose and fell and the book's
  average move against theirs; and the ranking of all 200, filtered to the book or to the stocks
  that would trade, with a search.
  The record, for any period since 2011: growth of ₹1, falls from the peak, each calendar year
  against equal weight, and a month-by-month heatmap.
* **Paper account:** its value, profit and lead over equal weight, a sparkline and where the money
  sits (stocks and cash); cards for equal weight on the same terms, cash, worst fall and costs paid;
  the orders waiting for the next open; its value at each close; a map of the holdings, sized by
  value and colored by gain or loss, with the full table below; the holdings in the news this week,
  serious and bad news first; every trade, searchable; and the corporate actions it received.
* **ML ranking:** the machine-learned ranking's return a year since 2014 as the headline, against
  equal weight, with cards for the live record, its worst fall against momentum's and the recent
  periods; the book and its month-end orders; today's ranking of the 200, with what the book would
  buy, keep and sell if the month ended today; what the latest model draws on; the record for any
  period since 2014 against equal weight and momentum; and its paper account's value at each close
  beside equal weight on the same terms, with every trade.
* **NIFTY 50 lab:** one row of filters (period and strategy) drives a headline card for the chosen
  strategy (return, worst fall, Sharpe ratio, turnover, costs and what it holds today), the
  leaderboard, a chart of each strategy's return against its worst fall, growth of ₹1 against equal
  weight and the index, and the day's ranking of the 50 members.

![The dashboard on 24 December 2026](results/dashboard.png)

**Every stock has a page.** A stock's name in any table or list, or its tile in the map of
holdings, opens a page on it beside the tab (over it, on a phone): the latest close and the day's
move; its rank today in momentum and in the machine-learned ranking, and what each paper account
holds of it; its price over the past month, three months, six months or year, with the latest
month, which the 12-1 return leaves out, shaded and the price a paper account paid marked; the
year's return, the 12-1 return, the fall from the year's high, the value traded a day, volatility
and the best and worst day; its rank at each of the last twelve month ends against the top 30 the
book buys from and the top 60 it keeps; its headlines of the past week, with each one's tags, its
bulk and block deals and whether it has futures and options; and the paper accounts' orders and
trades in it. The arrows, or the ← and → keys, step through the list it was opened from; each page
has its own link, such as `#momentum/STLTECH`, and the browser's Back button closes it. Where there
is room, the tables of the books, the rankings and the holdings also show each stock's past year as
a small line, and sort by it.

![A stock's page on the dashboard](results/stock-page.png)

**It follows the market.** Under the bar, a strip runs through the open tab's stocks (the momentum
book, the paper account's holdings, the ML book or the NIFTY 50), each with its latest close and
its move on the day, and each opens its page. It holds still under the pointer or a finger, and its
button stops it for good. The bar knows NSE's hours and its holidays for 2026 and 2027: it says
when the market opens or that it is open, and counts down to the next numbers, which the daily job
has out at about 7:30 PM IST when GitHub starts it on time. Once they are due, a page left open
looks for them every five minutes and offers to show them as soon as they are out.

**It works as an app.** Shared on WhatsApp, LinkedIn, X or Slack, the link unfolds into a card with
₹1's growth since 2011 under momentum and under equal weight. On a phone, the page installs as an
app: with the button beside the theme button in Chrome, Edge or Samsung Internet, or on an iPhone or
iPad with Share and then Add to Home Screen. The app has its own icon and opens full screen, and a
long press on the icon goes straight to the paper account, the ML ranking or the NIFTY 50 lab. A
service worker keeps a copy of the page and of the files it last loaded, so the app opens without a
connection too, with the numbers it last had, and the bar says so; while online, it always loads
the newest files first.

Every chart has a tooltip that follows the mouse, a finger or the arrow keys, and a button that
shows its numbers as a table; gains and losses always carry a sign or an arrow, not color alone.
The growth charts zoom into any stretch, such as the crash of March 2020: drag across the chart, or
along the strip under it (with a finger too), or press + and −. The strip shows where the stretch
lies in the whole period, and under it each line's change over the stretch. The chart of falls from
the peak zooms with the growth chart above it, and the day under the pointer on one is marked on
the other.
Each tab builds itself as it opens: the cards rise in turn, the headline figures count up to their
values, the lines draw themselves and the bars and heatmap cells grow in, and what is further down
does the same as it is scrolled to. On a device set to reduce motion, everything is there at once
and nothing moves.
It is one static page, [`dashboard/index.html`](dashboard/index.html), with no libraries: the
browser reads the CSV and JSON files of the daily branch and draws every chart and table from them,
at any screen size. Beside it in [`dashboard/`](dashboard) are the app's manifest, its icons, the
preview card and the service worker. [`.github/workflows/pages.yml`](.github/workflows/pages.yml)
publishes the folder with the daily branch's files on GitHub Pages after each daily run (all but
the news record's monthly files, which the page does not read). To see it on your own results:

```bash
python -m nifty_strategy.lab && python -m nifty_strategy.wide   # writes live/
cp -R dashboard/. live/ && python -m http.server -d live      # open http://localhost:8000
```

## Alerts

After each run the daily job sends ([`nifty_strategy/alerts.py`](nifty_strategy/alerts.py)):

| Alert | When |
|---|---|
| **Orders for the next open** | The evening of a month-end review: what the paper account sells, buys and resizes, in shares |
| **Trades at today's open** | The day the paper account trades, with the prices it got |
| **A fall** | The paper account is 10% below its high, then 15%, 20% and so on |
| **The week** | Fridays: the week and the start-to-date return against equal weight, and in a month's last week the trades the review would make |
| **Serious news** | A story on a stock a paper account holds, on the day it turns serious, once (see [News on the stocks](#news-on-the-stocks)) |
| **A failure** | Any step of the run failed, with a link to it |

The machine-learned ranking's paper orders and trades come in messages of their own, and the
Friday message has a line for it. Messages about a trading day are sent once, on the run that
reaches that day. To get them on
Telegram:

1. In Telegram, open **@BotFather**, send `/newbot` and pick a name and a username ending in `bot`.
   BotFather replies with the bot's token.
2. Open a chat with the new bot and press **Start** (a bot can only write to people who wrote to
   it first).
3. Open `https://api.telegram.org/bot<token>/getUpdates` in a browser and copy the number after
   `"chat":{"id":`. That is the chat id.
4. In this repository's **Settings > Secrets and variables > Actions**, add two repository secrets:
   `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
5. Run **Actions > Test the alerts > Run workflow**; a test message arrives within a minute.

For email instead (or as well), add the secrets `ALERT_EMAIL_TO`, `SMTP_USER` and `SMTP_PASSWORD`.
With Gmail, `SMTP_USER` is the address and `SMTP_PASSWORD` an
[app password](https://support.google.com/accounts/answer/185833); for another provider, set the
repository variables `SMTP_HOST` and `SMTP_PORT`. A repository variable `ALERTS` limits the kinds,
for example `orders,fills,failure`. Secrets never appear in the logs. The messages themselves also
appear on each run's summary page, which is public like the dashboard. To see today's messages
without sending them: `python -m nifty_strategy.alerts --live live --dry-run`.

## Safeguards

| Risk in backtests like this | How this project handles it | Checked by |
|---|---|---|
| Survivorship bias | Only the stocks in the index on each date are traded, from dated index changes | `tests/test_universe.py` |
| Features that peek at future prices | Every indicator looks backwards only, one stock at a time | `tests/test_no_lookahead.py`, `tests/test_nse.py` |
| Preprocessing fit on the whole dataset | Scaler, PCA and model are refit every quarter on the previous 12 months; unresolved labels are purged | `tests/test_no_lookahead.py`, `tests/test_ranking.py` |
| Trades that could not be placed | Signals are acted on at the next open, never at the close that produced them | `tests/test_labels.py`, `tests/test_rules.py` |
| Costs and stops that flatter results | 0.15% per buy and per sale; a stock that leaves the index or has no price is sold and pays for it; stops use the day's real low and high | `tests/test_backtest.py`, `tests/test_ranking.py` |
| Tuning on the test data | NSGA-II only sees the years before each test; its choice is tested once | `tests/test_tuning.py` |
| Results that are luck | Random strategies with the same exposure and switching rate | `tests/test_luck.py` |
| A pipeline that shows no edge only because it is broken | A planted, tradeable pattern in synthetic prices must be found | `tests/test_no_lookahead.py`, `tests/test_ranking.py` |
| Missing or renamed stocks dropped silently | Every failed, renamed or late-listed symbol is reported, with member-day coverage | `results/metrics.json`, notebook section 1 |
| Survivorship bias among the 200 most traded | Every listed stock from NSE's daily files, delisted ones included; the 200 are chosen each month from data up to that day | `tests/test_wide.py` |
| Bonuses, splits and dividends read as price moves | Adjusted from NSE's book-closure lists, each one checked against the ex-date's opening move | `tests/test_wide.py` |
| Returns a real account could not get | The paper account trades whole shares at NSE's opening prices, with orders sized the evening before and corporate actions as a demat account gets them | `tests/test_wide.py` |
| A model that learns from outcomes not yet known | The ranking model is retrained each January only on months whose next-month return was known by then; predictions on data cut short match those on the full data | `tests/test_ml.py` |
| A model that cannot find a real pattern | A planted pattern (stocks that keep rising) must end up in its book | `tests/test_ml.py` |
| A paper record rewritten by a retrained model | The paper account's published books are kept and reused | `tests/test_ml.py` |

## Run it

**Colab:** click the badge at the top. The notebook clones this repository, installs the
requirements and runs the whole study with the saved NSGA-II searches (a few minutes).

**Locally:**

```bash
pip install -r requirements.txt
python -m pytest                    # 654 tests, under a minute
python -m nifty_strategy            # downloads prices once, writes results/ (a few minutes)
python -m nifty_strategy.lab        # today's ranking and the lab's leaderboard in live/ (3 minutes)
python -m nifty_strategy.lab --luck model_ranking   # luck test for one strategy
python -m nifty_strategy.wide       # momentum on the 200 most traded NSE stocks, in live/wide/,
                                    # and the machine-learned ranking, in live/wide/ml/
python -m nifty_strategy.wide --luck                # with the luck test (a few minutes)
python -m nifty_strategy.wide --size 300 --skip 200 --cost 0.005 --luck   # the next 300 stocks
python -m nifty_strategy.nse        # optional: NSE files for the last section (~7,000 downloads)
python -m nifty_strategy --retune   # also re-runs the NSGA-II searches (about 25 minutes on 4 cores)
```

Prices are downloaded once into `data/` (not committed) and every later run reads that snapshot,
so results repeat exactly. The study uses Yahoo's adjusted prices, and a fresh download of those
moves the tuned models' results (see [Results at a glance](#results-at-a-glance)); the lab adjusts
prices itself, so its downloads repeat exactly. The NSE downloads resume where they stopped and record the days NSE
does not have. The first `nifty_strategy.wide` run fetches about 5,000 files from NSE's archive into
`data/nse_wide/` (about 30 minutes); later runs fetch only the new days.

## Project structure

```
strategy.ipynb            the study, step by step, with results
lab.ipynb                 the daily ranking and the strategy lab
nifty_strategy/
    config.py             every setting in one place
    universe.py           NIFTY 50 members on every date, 2015 to today
    data.py               price download, cleaning, cached snapshots with SHA-256
    features.py           27 indicators per stock, past data only
    labels.py             next-open trade outcomes
    model.py              walk-forward MinMaxScaler, PCA and XGBoost; entry/exit signals
    backtest.py           portfolio, costs, optional stop/target, metrics
    tuning.py             NSGA-II with DEAP, parallel scoring, yearly re-tuning
    rules.py              200-day trend rules, the NIFTY 50 index, survivorship check
    luck.py               random-strategy luck test
    ranking.py            weekly cross-sectional ranking strategy
    nse.py                NSE delivery, F&O and participant data and features
    ablation.py           models with and without the NSE features
    plots.py              charts
    pipeline.py           runs the whole study (python -m nifty_strategy)
    alerts.py             Telegram and email alerts from the daily run
    lab/
        scores.py         every member scored every day, point in time
        engine.py         backtest engine for target weights
        strategies.py     the lab's strategies and the helpers to write one
        report.py         leaderboard, charts and the daily files
        luck.py           luck test: the same trading with random stocks
        __main__.py       python -m nifty_strategy.lab
    wide/
        archive.py        NSE bhavcopies, book-closure lists, symbol changes and names, cached
        panel.py          every listed stock's daily prices, renamed symbols joined up
        actions.py        bonuses, splits, rights, dividends and demergers from NSE's lists
        strategy.py       the 200 most traded stocks, momentum, backtest and luck test
        paper.py          the paper account: whole shares, real opening prices
        ml.py             the machine-learned ranking: features, yearly models, book, files
        report.py         the files in wide/ on the daily branch
        stocks.py         the files behind the dashboard's stock pages
        news.py           the daily news: Google News, NSE's filings, deals and F&O list, tags
        filings.py        NSE's company announcements and the rules for bad news in them
        __main__.py       python -m nifty_strategy.wide
dashboard/                the dashboard: index.html, one static page drawn from the daily
                          files, with its app manifest, icons, preview card and service worker
tests/                    654 tests: look-ahead, labels, backtest, universe, rules, luck,
                          tuning, ranking, NSE parsing, the lab, the NSE momentum pipeline,
                          the paper accounts, the machine-learned ranking, the stock pages'
                          files, the alerts and an end-to-end run
results/                  metrics.json, the saved NSGA-II searches and the charts above
.github/workflows/        the weekday job that publishes the daily branch and sends the alerts,
                          the dashboard's deployment and a test of the alerts
LICENSE                   MIT
```

## Limitations

* **Four former members are missing.** Yahoo has no history for HDFC, Cairn India, IDFC and Tata
  Motors DVR, so 2.1% of member-days (mostly HDFC before its 2023 merger) have no price. Those
  slots are left out, not filled.
* **Costs are a flat 0.15% per side.** Bid-ask spread and slippage at the open are not modelled, so
  results for the high-turnover strategies are, if anything, flattering.
* **Short test periods.** 2021 to mid-2024 was mostly a rising market, and three and a half years
  is a short test; differences of a few percent between strategies are within the noise.
* **The NIFTY 50 index series is the price index.** It leaves out dividends (roughly 1 to 1.5% a
  year), while the stock prices, and so the strategies and buy and hold, include them.
* **FII and DII cash-market flows are not used**, because NSE's archives do not have them; FII
  positions in index derivatives stand in for them.
* **The daily job depends on Yahoo Finance.** If Yahoo blocks or delays the download, that day's
  run fails after three attempts and the next one catches up. Yahoo sometimes leaves the last
  day empty for a few hours; the lab then keeps the ranking it has already published.
* **Sharpe ratios use a zero risk-free rate.** Indian T-bills paid roughly 4 to 7% a year over this
  period, so every Sharpe ratio here would be lower measured against cash, and cash itself earns
  nothing in these backtests.
* **NSE's lists miss a few corporate actions.** The book-closure lists come from one daily report a
  week and cut long descriptions short, so the occasional event is missed. An opening move of more
  than 30% with no listed event is treated as an unlisted bonus or split, because NSE's price bands
  keep real opening moves within 20%. Some dividends of state-owned companies are missing, which
  understates those stocks' returns by about 1 to 1.5% a year.
* **The momentum run depends on NSE's archive.** A day's file that is late, or a download that
  fails, is fetched by the next evening's run. If NSE refuses the first 40 downloads, or the
  download runs past 70 minutes, the run stops, keeps what it fetched and the job reports the
  failure; the NIFTY 50 results are published either way.

## Data sources

* Prices: Yahoo Finance via `yfinance` (not redistributed; downloaded on first run).
* Index changes: NSE Indices press releases on NIFTY 50 changes, cross-checked with news reports
  and the NIFTY 50 article on Wikipedia, and NSE Indices' current constituent list (see
  `nifty_strategy/universe.py`).
* Price checks: NSE's daily bhavcopy (closing prices and special pre-open prices on demerger dates).
* NSE archives: security-wise delivery positions, F&O bhavcopies and participant-wise open
  interest; for the momentum section, the daily equity bhavcopy of every listed stock (2010 to
  today), the book-closure lists in NSE's daily reports and NSE's list of symbol changes.
* NSE Indices factsheets (November 2026): NIFTY200 Momentum 30 and NIFTY 200 returns.
* News: Google News search feeds (headlines, sources and links; the articles stay on their
  publishers' sites), the company announcements in NSE's daily PR zips, and NSE's daily bulk and
  block deals and F&O lot-size list.
