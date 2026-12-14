# Multi-Objective Optimized Trading Signal Strategy (NIFTY 50)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/blob/main/strategy.ipynb)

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
after every trading day a scheduled job scores all 50 members, backtests ten strategies up to that
day and publishes the results on the [`daily` branch](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/tree/daily).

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

Every weekday at 5 PM IST a GitHub Actions job ([`.github/workflows/daily.yml`](.github/workflows/daily.yml))
downloads prices up to that day's close and:

1. **Ranks the 50 members.** Each stock gets the weekly ranking model's score (the settings NSGA-II
   chose on 2017-2020, refit every quarter) and simple scores: 12-1 month momentum,
   volatility-adjusted momentum, distance above its 200-day average, low volatility and the past
   week's fall. A combined score averages the model, momentum, trend and low-volatility
   percentiles with equal weights.
2. **Backtests every strategy in the lab** up to that day with one engine: decisions at the close,
   trades at the next open, 0.15% per side, and only the stocks in the index on each day.
3. **Publishes** the ranking, what each strategy holds now, the leaderboard and its charts on the
   [`daily` branch](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/tree/daily). Every day's ranking is kept in `rankings/`, so a live record builds
   up from 14 December 2026.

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

Leaderboard on 14 December 2026, CAGR after costs (the [daily branch](https://github.com/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/tree/daily) has the current
one, with Sharpe ratios, drawdowns, turnover and costs):

| Strategy | 2021 to today | July 2024 to today |
|---|---:|---:|
| Equal weight | 17.2% | 6.5% |
| Inverse volatility | 16.4% | 6.2% |
| Equal weight minus the model's bottom 10 (tuned) | 15.3% | 3.3% |
| Momentum top 10 | 15.2% | -1.5% |
| Low volatility top 10 | 12.3% | 6.8% |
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

Five ideas were written down on 14 December 2026, before any of them was run. An idea would count
as working only if, after costs, it beat equal weight both from 2021 and from July 2024, and beat
95% of 200 random twins in the luck test. A random twin (`nifty_strategy/lab/luck.py`) trades on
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

## Run it

**Colab:** click the badge at the top. The notebook clones this repository, installs the
requirements and runs the whole study with the saved NSGA-II searches (a few minutes).

**Locally:**

```bash
pip install -r requirements.txt
python -m pytest                    # 102 tests, under a minute
python -m nifty_strategy            # downloads prices once, writes results/ (a few minutes)
python -m nifty_strategy.lab        # today's ranking and the lab's leaderboard in live/ (3 minutes)
python -m nifty_strategy.lab --luck model_ranking   # luck test for one strategy
python -m nifty_strategy.nse        # optional: NSE files for the last section (~7,000 downloads)
python -m nifty_strategy --retune   # also re-runs the NSGA-II searches (about 25 minutes on 4 cores)
```

Prices are downloaded once into `data/` (not committed) and every later run reads that snapshot,
so results repeat exactly. The study uses Yahoo's adjusted prices, and a fresh download of those
moves the tuned models' results (see [Results at a glance](#results-at-a-glance)); the lab adjusts
prices itself, so its downloads repeat exactly. The NSE download resumes where it stopped and records the few days NSE
does not have.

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
    lab/
        scores.py         every member scored every day, point in time
        engine.py         backtest engine for target weights
        strategies.py     the lab's strategies and the helpers to write one
        report.py         leaderboard, charts and the daily files
        luck.py           luck test: the same trading with random stocks
        __main__.py       python -m nifty_strategy.lab
tests/                    102 tests: look-ahead, labels, backtest, universe, rules, luck,
                          tuning, ranking, NSE parsing, the lab and an end-to-end run
results/                  metrics.json, the saved NSGA-II searches and the charts above
.github/workflows/        the weekday job that publishes the daily branch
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
  run fails after three attempts and the next one catches up.
* **Sharpe ratios use a zero risk-free rate.** Indian T-bills paid roughly 4 to 7% a year over this
  period, so every Sharpe ratio here would be lower measured against cash, and cash itself earns
  nothing in these backtests.

## Data sources

* Prices: Yahoo Finance via `yfinance` (not redistributed; downloaded on first run).
* Index changes: NSE Indices press releases on NIFTY 50 changes, cross-checked with news reports
  and the NIFTY 50 article on Wikipedia, and NSE Indices' current constituent list (see
  `nifty_strategy/universe.py`).
* Price checks: NSE's daily bhavcopy (closing prices and special pre-open prices on demerger dates).
* NSE archives: security-wise delivery positions, F&O bhavcopies and participant-wise open
  interest.
