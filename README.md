# Delisting hazard

[![CI](https://github.com/petersifter/delisting-hazard/actions/workflows/ci.yml/badge.svg)](https://github.com/petersifter/delisting-hazard/actions/workflows/ci.yml)

A competing-risks Cox model of US stock delisting, using CRSP monthly data from 1962 to
2025, plus a test of whether the resulting failure-risk score is any use as a trading signal.

1. A firm's own market history predicts failure well and takeover barely at all. With data up to
   the month before each failure, the model ranks the failing firm above a firm that lasted
   longer 80% of the time. For acquisitions it is 55%, against 50% for random ordering.

2. Price, size, and past return all cut the chance of failure and raise the chance of
   acquisition, so a model that treats delisting as one event would average two opposing effects.

3. Ranked a month ahead, the riskiest tenth of firms holds two thirds of all failures. In the 2001
   to 2025 test period, that decile contained 2,250 of 3,285 failures, while the safest tenth
   produced 2 failures across 122,774 firm-months.

4. Predicting distress does not generate significant alpha. Sorting on failure risk gives a
   return spread averaging +1.1% a month, and a six-factor regression attributes it to being
   short small stocks and long profitable recent winners. Annual alpha is 2.6% at t = 0.56.
   Among firms above $5 a share and $100M in market cap, the spread earns 1.6% a year after
   costs, with a Sharpe of 0.06.

## Motivation

Bankruptcy prediction is usually set up as whether the firm fails or not. On CRSP, most firms
haven't failed yet, and many leave the exchange by being acquired, which is close to the opposite
outcome. A cause-specific hazard model treats survivors as censored and models acquisition as a
separate outcome.

The second question comes from Campbell, Hilscher and Szilagyi (2008), who found that distressed
stocks underperform, the reverse of what compensation for risk would predict. I rebuild a
distress score from scratch and test whether it predicts returns.

## Data

### Sources

CRSP through WRDS, Annual Update vintage.

| table | CIZ name | contents |
|---|---|---|
| Monthly Stock File | `crsp.msf_v2` | returns, prices, market cap, volume, shares |
| Security info history | `crsp.stksecurityinfohist` | point-in-time security type flags |
| Delisting Information | `crsp.stkdelists` | delisting date, action type, reason, return |

The queries are in [`wrds_extract.py`](src/delisting/wrds_extract.py).

### Universe

Ordinary US common stock, filtered in the query:

```sql
WHERE sharetype = 'NS' AND securitytype = 'EQTY'
  AND securitysubtype = 'COM' AND usincflg = 'Y'
```

plus `issuertype` in {ACOR, CORP} and `primaryexch` in {N, A, Q} (NYSE, NYSE American, Nasdaq),
applied in [`load.py`](src/delisting/load.py). Trading-status flags are not used as filters,
because they drop halted and delisting securities.

### Sample

| step | security-months | securities | note |
|---|---:|---:|---|
| CRSP download, 1962-01 to 2025-12 | 3,636,832 | | |
| issuer type and exchange filters | 3,504,362 | | -132,470 |
| remove distribution duplicates | 3,486,337 | 26,387 | -18,025 duplicate rows |
| require 6 months of trailing history | 3,049,855 | 24,310 | -436,482 (see Limitations) |

The final panel has 8,533 failures. The sample ends 2025-12-31; the delisting file's last event
is 2025-12-30.

### Outcomes

The delisting file has 29,321 events across the whole CRSP universe. CRSP gives the reason as a
three-letter `delactiontype`:

| code | meaning | treatment | securities |
|---|---|---|---:|
| `GDR` | dropped, failed listing standards | event | |
| `GLI` | liquidation | event | |
| | *failures combined* | | 9,622 |
| `MER` | merger or acquisition | competing risk, censored | 12,400 |
| `GEX` | moved exchange | not an exit, censored | 633 |
| `LOS` | CRSP lost the feed | censored | 3 |
| | no delisting record | still trading, censored | 3,729 |
| | total | | 26,387 |

The counts are from before the six-month history requirement, which leaves 8,533 failures in the
final panel.

There are more mergers than failures. A pooled "firm disappeared" model would mostly be fitting
acquisitions, often at a premium, with the same covariates as firms dropped for trading under a
dollar.

## Method

### Why a hazard model

3,729 securities (14.1%) have no delisting record because they were still trading at the end. A
firm listed in 2023 and one listed in 1970 have both survived, but the second has 55 years of
history behind it and the first fewer than 3. A classifier labels both "did not fail". A survival
model treats them as right-censored and models the hazard, the probability of failing in month
$t+1$ given survival to $t$, so each firm contributes every month it is known to have survived.

### Covariates

The model uses six covariates:

| covariate | definition |
|---|---|
| `log_size` | log market cap |
| `log_price` | log share price |
| `vol_12m` | trailing 12-month standard deviation of monthly returns |
| `ret_12m` | trailing 12-month compounded return |
| `turnover` | monthly volume / shares outstanding, capped at 10 |
| `log_age` | log months since entering the sample |

Rolling windows are 12 months with a 6-month minimum, and then every covariate is lagged one
month, so the row for month $t$ describes the firm at $t-1$. Without the lag, the row for the
month a firm failed would describe the firm while it was failing.

### Panel

One row per firm-month in counting-process form, `(permno, start, stop, event, covariates)`, with
time measured in months since the firm entered the sample. `event = 1` only on the last month of
a firm that exited for the cause being modeled. For most failures that is the month before the
delisting date: CRSP's monthly file has no row for the month they delist.

### Estimation

There are two cause-specific models, failure and merger, and each treats the other as censored.
Both are fitted with `lifelines.CoxTimeVaryingFitter` and a ridge penalty of 0.01.

Each covariate is clipped to its training-sample 1st and 99th percentiles and rescaled to [0, 1]:

```math
x' = \frac{\min(\max(x, p_{1}), p_{99}) - p_{1}}{p_{99} - p_{1}}
```

so a hazard ratio compares a firm at the 99th percentile of that covariate with one at the 1st,
holding the others fixed. The percentiles come from the training years only.

### Train and test

Split by date: train is 1962-2000, with 1,823,405 rows and 5,248 failures, and test is 2001-2025,
with 1,226,450 rows and 3,285 failures. A random split would put month 47 of a firm in train and
month 48 in test, which are almost the same row.

## Results

### Hazard ratios

![Hazard ratios by cause](reports/figures/hazard_ratios.png)

| covariate | failure HR | merger HR | failure HR per sd | p (failure) |
|---|---:|---:|---:|---:|
| `log_price` | 0.201 | 1.497 | 0.720 | <0.001 |
| `ret_12m` | 0.368 | 2.054 | 0.849 | <0.001 |
| `log_size` | 0.378 | 1.165 | 0.810 | <0.001 |
| `vol_12m` | 2.992 | 1.288 | 1.216 | <0.001 |
| `turnover` | 1.084 | 1.783 | 1.013 | 0.043 |
| `log_age` | 0.990 | 1.005 | 0.998 | 0.73 |

The first two columns are 1st-to-99th-percentile ratios. Going from a 1st-percentile price to a
99th-percentile price multiplies the monthly failure hazard by 0.201 and the merger hazard by
1.497. That range is 4.1 to 6.1 standard deviations wide, depending on the covariate, so the
per-standard-deviation effects in the third column are much smaller: one sd of price lowers the
failure hazard by about 28%.

### Discrimination

Concordance on the 2001-2025 test period. Each firm is scored on its last month in the data,
using data through the month before. For a random pair of a failed firm and a firm that stayed in
the sample for more months, concordance is the probability that the failed firm has the higher
score. 0.5 is random ordering. The failure model scores 0.801 and the merger model 0.554.

Failure shows up in a firm's own price and size history. An acquisition also depends on a buyer,
which none of these covariates describe.

Out-of-sample failure rate by predicted-risk decile, with firms re-ranked each month on data
through the previous month:

| decile | firm-months | failures | failure rate |
|---:|---:|---:|---:|
| 1 (safest) | 122,774 | 2 | 0.002% |
| 5 | 122,658 | 180 | 0.147% |
| 9 | 122,600 | 349 | 0.285% |
| 10 (riskiest) | 122,747 | 2,250 | 1.833% |

Decile 10 holds 2,250 of the 3,285 test failures (68.5%).

The risk score is only used to rank firms against each other.

### Ablation

Exchanges delist stocks that stay under $1, so the obvious worry is that the model has just found
that rule. Dropping `log_price` lowers concordance from 0.8007 to 0.7807, so the other covariates
still carry most of the signal.

Dropping `vol_12m` raises it to 0.8169, even though `vol_12m` has the largest hazard ratio above 1
in sample (2.99, p < 0.001).

## Time variation

The model gives each covariate one hazard ratio that applies in every year. To see whether that
holds, I refit it separately on four eras.

![Hazard ratios refitted by era](reports/figures/era_stability.png)

| covariate | 1962-79 | 1980-94 | 1995-2009 | 2010-25 | max/min |
|---|---:|---:|---:|---:|---:|
| `log_price` | 0.531 | 0.226 | 0.145 | 0.427 | 3.665 |
| `ret_12m` | 0.804 | 0.344 | 0.350 | 0.485 | 2.339 |
| `log_size` | 0.641 | 0.335 | 0.288 | 0.414 | 2.227 |
| `vol_12m` | 1.711 | 2.995 | 2.543 | 1.443 | 2.075 |
| `turnover` | 1.191 | 0.756 | 1.156 | 1.135 | 1.575 |
| `log_age` | 0.992 | 0.950 | 0.996 | 1.000 | 1.053 |

Five of the six change by a factor of 1.6 to 3.7 between eras. Only `log_age` is stable, and it
was never significant. That explains the `vol_12m` result in the ablation: its hazard ratio was
2.5 to 3.0 in 1980-2009 and 1.44 in 2010-2025, so a model trained on 1962-2000 applied an effect
that had faded by the test period.

So the hazard ratios under Results are specific to 1962-2000. Because of this drift, the backtest
refits every three years on an expanding window, so no model is used far from the years it was
fitted on.

## As a trading signal

### Walk-forward

Scoring starts in 1982, after a 20-year burn-in. The model is refit every 3 years on all earlier
data, so each block is scored by a model fitted only on months before it. That gives 15 refits
and 2,539,851 scored firm-months from 1982 to 2025.

### Returns by decile

Firms are ranked each month by predicted failure hazard and sorted into deciles. CRSP's monthly
file usually stops the month before a stock delists, so the delisting month is added back: the
stock keeps its last score and earns CRSP's delisting return, or -30% for a failure without one
(Shumway 1997). This adds 16,478 delisting months, 1,445 of them at -30%, to the 2,539,672
scored firm-months that have a return.

![Returns by risk decile](reports/figures/decile_returns.png)

| decile | value-weighted | equal-weighted | median |
|---:|---:|---:|---:|
| 1 (safest) | 1.098% | 1.178% | 1.086% |
| 2 | 1.051% | 1.195% | 0.996% |
| 3 | 1.032% | 1.228% | 0.855% |
| 4 | 0.919% | 1.198% | 0.674% |
| 5 | 0.600% | 1.077% | 0.360% |
| 6 | 0.734% | 1.010% | 0.000% |
| 7 | 0.567% | 0.842% | 0.000% |
| 8 | 0.372% | 0.732% | -0.479% |
| 9 | 0.120% | 0.556% | -1.705% |
| 10 (riskiest) | 0.009% | 1.527% | -2.857% |

Mean monthly returns, and the median of firm-month returns. The value-weighted means and the
medians fall with predicted risk, which is the distress anomaly.

The equal-weighted mean jumps at decile 10, which is mostly penny stocks:

| | decile 10 |
|---|---:|
| median price | $0.95 |
| median market cap | $9.5M |
| firm-months under $1 | 51.1% |
| median monthly return | -2.86% |
| 99th percentile monthly return | +140.5% |

A few huge months in sub-dollar microcaps drive the equal-weighted mean. The typical decile-10
stock has the worst return of any decile.

### Performance

![Growth of $1](reports/figures/equity_curves.png)

Value-weighted by the previous month's market cap and rebalanced monthly. Each month, stocks new
to the portfolio hold 3.4% of decile 1's value and 18.0% of decile 10's. Charging 50bp on both
the sale and the purchase costs the spread 0.214% a month.

| strategy | ann. return | ann. vol | Sharpe | max DD | hit rate |
|---|---:|---:|---:|---:|---:|
| decile 1 long | 12.42% | 14.17% | 0.88 | -45.20% | 65.34% |
| decile 10 long | -9.94% | 42.46% | -0.23 | -99.65% | 43.75% |
| long D1 / short D10 | 0.14% | 37.85% | 0.00 | -98.94% | 59.85% |

528 months, after costs. Sharpe here is compound annual return over annualized volatility.

The spread averages +1.089% a month but compounds to only +0.14% a year after costs. The short
leg has 42.5% annual volatility, and in January 2001 it rose 87.8% while the spread lost 89.8%.
Without that month, the spread compounds at +5.5% a year after costs. On arithmetic returns the
spread's Sharpe is 0.35 before costs and 0.28 after, and its monthly returns have a skew of -2.3.

### Factor regression

Fama-French five factors plus momentum from Ken French's library, HAC standard errors with 6
lags, 528 months. CRSP dates each month by its last trading day and the French files by calendar
month end, so returns are re-dated to month end before the merge. Returns are before costs, and
the long legs are taken in excess of the risk-free rate.

| portfolio | alpha/yr | t | Mkt-RF | SMB | HML | RMW | CMA | MOM | $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 long | -0.13% | -0.50 | 0.955 | -0.134 | -0.025 | 0.088 | 0.028 | 0.117 | 0.987 |
| D10 long | -2.65% | -0.60 | 1.073 | 1.184 | -0.337 | -1.530 | 0.559 | -0.874 | 0.665 |
| D1 - D10 | +2.59% | 0.56 | -0.118 | -1.318 | 0.312 | 1.618 | -0.532 | 0.991 | 0.570 |

No significant alpha in any of them. The spread is short small stocks (SMB -1.32) and long
profitable firms (RMW +1.62) and recent winners (MOM +0.99), since high-risk firms are small,
unprofitable and falling. The factor model already prices all three.

### Tradeable universe

The spread is concentrated where it can't be traded. Keeping firm-months with a prior-month price
of at least $5 and market cap of at least $100M leaves 1,350,174 of the 2,556,150 firm-months in
the backtest (52.8%), and the deciles are re-formed within them. Value-weighted, decile 1 earns
1.107% a month, decile 5 1.122% and decile 10 0.360%.

These deciles turn over more by value, so costs are 0.329% a month. After costs, D1 - D10 earns
1.56% a year, with a Sharpe of 0.06 and a max drawdown of -84.9%. Decile 10 still earns the
least, but the spread is too small and too volatile to trade.

### Conclusion

The hazard score predicts delisting, but it doesn't predict alpha: the factor regression gives
t = 0.56, and among tradeable stocks the spread's Sharpe is 0.06 after costs. None of this is
causal, and it doesn't show the distress anomaly is absent in general, only that this measure of it
doesn't survive factor adjustment.

## Limitations

- Six months of history are required, which drops 1,089 failures and 2,077 securities. Firms that
  fail soon after listing are excluded and aren't a random subset, so nothing here applies to
  them.
- Age and the model's clock both count from a firm's first month in the data. A firm already
  trading in January 1962, or when CRSP adds its exchange (NYSE American in July 1962, Nasdaq in
  December 1972), starts at zero like a new listing.
- Era drift is large. Walk-forward refits work around it without fixing it, and the hazard ratios
  are period-specific.
- Discrimination is measured one month ahead. Longer horizons, such as a year before failure,
  aren't tested.
- The delisting file ends 2025-12-30 and returns end 2025-12-31, so a delisting on the 31st would
  show as censored.
- Costs are 50bp on each sale and each purchase: optimistic for decile-10 microcaps, about right
  for the rest.
- `turnover` is marginal (p = 0.043) and capped at 10.
- US only.

## Running it

```bash
uv sync
uv run pytest                                   # 27 tests on synthetic data, no WRDS needed
uv run python -m delisting.wrds_extract --all --username YOU
uv run python -m delisting.reproduce
```

`wrds_extract` writes the two CSVs that `load.py` reads into `data/raw/`. `reproduce` prints every
number in this README, in the same order, and redraws the figures; it takes about 10 minutes. The
factor data comes from Ken French's site at runtime.

CRSP is licensed and isn't in the repo; `data/` is gitignored.

## Layout

| path | contents |
|---|---|
| [`wrds_extract.py`](src/delisting/wrds_extract.py) | WRDS queries |
| [`load.py`](src/delisting/load.py) | monthly and delisting files, filters, outcome codes |
| [`features.py`](src/delisting/features.py) | lagged covariates, counting-process panel, time split |
| [`model.py`](src/delisting/model.py) | scaling, Cox fits, hazard ratios, per-sd ratios, concordance |
| [`diagnostics.py`](src/delisting/diagnostics.py) | era refits, risk deciles, decile-10 profile |
| [`backtest.py`](src/delisting/backtest.py) | walk-forward scores, delisting months, deciles, costs, performance |
| [`factors.py`](src/delisting/factors.py) | Ken French factors, factor regressions |
| [`plots.py`](src/delisting/plots.py) | figures |
| [`reproduce.py`](src/delisting/reproduce.py) | runs everything and prints the README's numbers |

## References

- Campbell, J., J. Hilscher and J. Szilagyi (2008). In search of distress risk. *Journal of
  Finance* 63(6), 2899-2939.
- Cox, D. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society B*
  34(2), 187-220.
- Fama, E. and K. French (2015). A five-factor asset pricing model. *Journal of Financial
  Economics* 116(1), 1-22.
- Shumway, T. (1997). The delisting bias in CRSP data. *Journal of Finance* 52(1), 327-340.
- Shumway, T. (2001). Forecasting bankruptcy more accurately: a simple hazard model. *Journal of
  Business* 74(1), 101-124.
