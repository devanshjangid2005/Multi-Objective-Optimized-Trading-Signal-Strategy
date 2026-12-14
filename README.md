# Multi-Objective Optimized Trading Signal Strategy (NIFTY 50)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devanshjangid2005/Multi-Objective-Optimized-Trading-Signal-Strategy/blob/main/strategy.ipynb)

Daily long/flat trading signals for 44 NIFTY 50 stocks, built from technical indicators and an
XGBoost classifier that is retrained every quarter. **NSGA-II**, a multi-objective genetic
algorithm, tunes the model and its trading thresholds for two goals at once: **more return after
costs** and **a smaller worst drawdown**.

The project is built to give a result you can trust rather than a flattering one. No step sees the
future, trades happen at the next day's open and pay realistic Indian costs, the tuning never sees
the test years, and every number is compared with simply holding the same stocks.

## Results at a glance

| | Period | Strategy after costs | Equal-weight buy and hold |
|---|---|---|---|
| Original model, backtested correctly | Jul 2016 to Jun 2024 | **0.76x** (CAGR -3.4%, Sharpe -0.27) | **5.54x** (CAGR 23.9%, Sharpe 1.30) |
| NSGA-II tuned, on unseen data | Jan 2021 to Jun 2024 | **2.03x** (CAGR 22.6%, Sharpe 1.59) | **2.37x** (CAGR 28.2%, Sharpe 1.73) |

* The first version of this notebook reported **15.99x and a Sharpe ratio of 4.87**. Those numbers
  came from look-ahead bias and a few backtest bugs (listed [below](#what-changed-from-the-first-version)),
  not from the model.
* The model's accuracy is **50.2%**, slightly below the **51.0%** you get by always predicting "up".
  Before costs the strategy made 13.1% a year, but it traded 105 times its capital a year and
  costs took 15.7% a year.
* NSGA-II found settings that trade about 100 times less. On 2021-2024, which it never saw, the
  tuned strategy captured most of the market's gain with the same worst drawdown (-15.2%), and far
  outperformed the untuned model (0.94x). It did not beat buy and hold.

**Bottom line:** daily technical indicators did not predict next-day direction for these large,
heavily traded stocks. What the project does show is a leak-free pipeline with tests, realistic
costs, and multi-objective tuning judged on data it never saw.

![Corrected backtest of the original model](results/equity_full_period.png)

## How it works

```mermaid
flowchart LR
    A["Yahoo Finance<br/>daily prices, 44 stocks"] --> B["27 indicators per stock<br/>(past data only)"]
    A --> C["Label: buy next open,<br/>sell the open after"]
    B --> D["Every quarter: MinMaxScaler, PCA, XGBoost<br/>fit on the previous 12 months"]
    C --> D
    D --> E["Signal: enter above p,<br/>exit below p minus gap"]
    E --> F["Backtest: 0.15% per side,<br/>vs equal-weight buy and hold"]
    G["NSGA-II on 2017-2020:<br/>max CAGR, min drawdown"] -.->|tunes| D
    G -.->|tunes| E
    F -.->|scores| G
```

1. **Data.** Daily prices for the 45 stocks of the first version, 2015 to June 2024, split- and
   dividend-adjusted. `HDFC.NS` no longer exists on Yahoo after its 2023 merger with HDFC Bank, so
   44 stocks are used. Two symbols changed (`TATAMOTORS.NS` is now `TMPV.NS`, `LTIM.NS` is now
   `LTM.NS`) and are mapped automatically.
2. **Features.** RSI, MACD, ADX, CCI, stochastics, Bollinger %B and width, ATR, MFI, on-balance
   volume, distances to moving averages, returns, volatility, volume ratio, gap and range. They
   are written as ratios, so one model can learn across stocks priced at Rs 100 and Rs 20,000,
   and each day's value uses only data up to that day.
3. **Labels.** Decide after the close of day *t*, buy at the open of *t+1*, sell at the open of
   *t+2*. The label is 1 when that trade made money.
4. **Walk-forward model.** Every quarter, the scaler, PCA (95% of variance) and XGBoost are fit on
   the previous 12 months only, and training rows whose outcome was not yet known are purged.
5. **Signals.** Go long when the predicted probability rises above an entry level and stay long
   until it falls below an exit level. Each stock gets an equal slot of capital, in cash when flat.
6. **Backtest.** 0.15% per buy and per sale (Indian delivery trades pay about 0.12% on the buy side
   and 0.10% on the sell side in taxes and fees alone). Returns are never clipped.

## Multi-objective tuning with NSGA-II

NSGA-II (DEAP) searches nine settings: XGBoost's `max_depth`, `learning_rate`, `subsample`,
`colsample_bytree`, `reg_alpha`, `reg_lambda` and `gamma`, plus the entry level and the gap down to
the exit level. Every candidate is scored by a full walk-forward backtest with costs on **2017-2020
only**, against two objectives: maximise CAGR after costs and minimise the worst drawdown.

![NSGA-II Pareto front](results/pareto_front.png)

503 settings were scored (population 32, 15 generations); 31 form the Pareto front, from "always
invested" (22.8% a year, -37.8% drawdown) to "never invested". The chosen setting has the best
ratio of return to drawdown (Calmar ratio) among profitable ones: `max_depth` 2, `learning_rate`
0.005, entry at 0.530 and exit at 0.491. In practice it works like a slow on/off switch for the
whole market.

## Final test on unseen data (2021 to June 2024)

| After costs | Growth of 1 | CAGR | Sharpe (rf = 0) | Worst drawdown | Turnover per year |
|---|---|---|---|---|---|
| NSGA-II tuned | 2.03x | 22.6% | 1.59 | -15.2% | 1.1x |
| Default XGBoost settings | 0.94x | -1.6% | -0.14 | -21.5% | 106x |
| Equal-weight buy and hold (no costs) | 2.37x | 28.2% | 1.73 | -15.2% | none |

![Final test on unseen data](results/equity_test_period.png)

## What changed from the first version

| Problem in the first version | Fix | Checked by |
|---|---|---|
| Wavelet denoising ran over the whole dataset with a threshold of `sqrt(2n)` instead of `sqrt(2 ln n)`, so every row became an average with up to 31 later rows | Removed; every feature looks backwards only | `tests/test_no_lookahead.py` |
| Daily returns clipped at -2% and +4% to imitate a stop-loss and target | No clipping. A real -2% stop / +4% target, checked against each day's low and high, is available as an option; it cut returns to 0.25x, so it is off | `tests/test_backtest.py` |
| Backtest joined predictions to the wrong rows and compounded returns across stocks | One portfolio with an equal slot per stock, each prediction kept with its own date and stock | `tests/test_backtest.py` |
| Label from close to close, which cannot be traded | Buy at the next open, sell at the open after | `tests/test_labels.py` |
| Scaler and PCA fit on all data; shuffled cross-validation | Refit every quarter on past data only; time-ordered windows with purging | `tests/test_no_lookahead.py` |
| NSGA-II optimised accuracy and F1, which rewards always predicting "up", and its model was never used | NSGA-II optimises return and drawdown after costs, and its choice is the model that is tested | `tests/test_tuning.py` |
| Indicators kept as raw price levels; three stocks silently dropped by all-empty indicator columns | Indicators as ratios; every failed or renamed ticker is reported | `tests/test_no_lookahead.py` |
| 0.1% cost charged once per change | 0.15% per buy and per sale | `tests/test_backtest.py` |

The first version is still in the git history.

## Run it

**Colab:** click the badge at the top. The notebook clones this repository, installs the
requirements and runs everything (a few minutes, using the saved NSGA-II search).

**Locally:**

```bash
pip install -r requirements.txt
python -m pytest                    # 21 tests, a few seconds
python -m nifty_strategy            # downloads prices once, writes results/
python -m nifty_strategy --retune   # also re-runs NSGA-II (about 10 minutes on 4 cores)
```

Prices are downloaded once into `data/` (not committed) and every later run reads that file, so
results repeat exactly. A fresh download can move them slightly, because Yahoo re-adjusts old
prices after each dividend.

## Project structure

```
strategy.ipynb            the study, step by step, with results
nifty_strategy/
    config.py             every setting in one place
    data.py               download, cleaning, cached snapshot with SHA-256
    features.py           27 indicators per stock, past data only
    labels.py             next-open trade outcomes
    model.py              walk-forward MinMaxScaler, PCA and XGBoost; entry/exit signals
    backtest.py           portfolio, costs, optional stop/target, metrics
    tuning.py             NSGA-II with DEAP
    plots.py              charts
    pipeline.py           runs the whole study (python -m nifty_strategy)
tests/                    look-ahead, label, backtest and tuning tests
results/                  metrics.json, nsga2.json and the charts above
```

## Limitations

* **Survivorship bias.** The stock list is the 2024 index applied back to 2015, so it contains only
  companies that did well enough to be in the index today. This flatters both the strategy and the
  benchmark.
* **Costs are a flat 0.15% per side.** Bid-ask spread and slippage at the open are not modelled.
* **One test period.** 2021-2024 was mostly a rising market, and three and a half years is a short
  test. The validation years also decide a lot: the chosen settings were invested only 12% of the
  time in 2017-2020, which is why their validation drawdown was so small.
* **Sharpe ratios use a zero risk-free rate.** Indian T-bills paid roughly 4-7% a year over this
  period, so every Sharpe ratio here would be lower measured against cash.
