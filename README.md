# ATM cash demand forecasting with conformal prediction intervals

Banks plan ATM replenishment from a point forecast of tomorrow's withdrawals. A point forecast gives no
measure of its own error, so cassettes are usually filled to capacity on every cash-in-transit (CIT) visit,
and the surplus sits idle at a funding cost. This project puts a 90% prediction interval around each
ATM-day forecast with EnbPI (Xu & Xie, ICML 2021) and adds a calendar-aware calibration for Pakistani
cash peaks. A full year of refills is then replayed to measure the effect on idle cash and cash-outs.

The data is semi-synthetic: 110 ATMs in 8 Pakistani cities, 2023 to 2025, built from public data with
simulated local effects. It is not real bank data.

## Results

Test year 2025, one day ahead, 110 ATMs, 90% intervals.

| Measure | Result |
|---|---|
| ATM-days inside the interval (target 90%) | 89.4% event-aware EnbPI; 89.3% EnbPI; 84.6% quantile regression |
| Chand Raat inside the interval: EnbPI, ACI, event-aware EnbPI | 46.6%, 47.2%, 79.0% ± 0.6% (10 trials) |
| Idle cash per ATM: full refill vs interval-based refill | PKR 3.83M vs PKR 3.14M (-18%), with 3% fewer cash-out days |
| Overnight shortfalls flagged by the 20:00 check | 95% caught; 80% of alerts correct |

The interval-based refill keeps the same CIT schedule and loads enough to cover the upper bound until
the next visit plus a 0.5-day buffer. Over 2025 it lowers the combined cost of idle cash and CIT visits
from PKR 145.2M to PKR 137.3M.

## Research question and scope

EnbPI gives approximately valid marginal coverage for time series, and Xu & Xie leave conditional
coverage open. Cash demand in Pakistan peaks before Eid and on Chand Raat, a few days a year that carry
most of the cash-out risk. The question is how far the interval holds on those days, and what a
calibration that knows the calendar changes, both for coverage and for the cash a bank holds.

Plain EnbPI keeps 89% coverage over the year but covers fewer than half of Chand Raat days, and ACI's
feedback loop does not repair this because it reacts only after the misses. Giving each calendar day type
its own error pool (Mondrian conformal prediction, Vovk et al. 2005, applied inside EnbPI's sliding window) and using asymmetric bounds
raises Chand Raat coverage to 79% with no loss on ordinary days. The contribution is therefore an applied
one: a known grouping technique, combined with EnbPI, tested on event days and carried through to a
replenishment backtest. It is not a new conformal method.

Limitations:

- The generator built the event effects into the data, so the event-aware calibration partly recovers
  structure that was placed there. The results need confirming on real bank data.
- EnbPI's guarantee is approximate and marginal. The day-type pools have no formal conditional
  guarantee, and rare day types are thin: Chand Raat occurs twice a year, and 79% is still below target.
- The repeated trials cover the gradient-boosting ensemble only; the NeuralProphet results come from one run.
- The refill simulator works per day, so it misses short overnight cash-outs fixed by the next morning's
  refill, and its costs depend on the assumed funding rate and visit cost.
- One market and one test year. SPCI (Xu & Xie, 2023), the successor to EnbPI, is not compared.
- The data has no split between the bank's own customers and other banks' customers (on-us and off-us),
  no note denominations, no van routes and no machine faults, so none of these are modelled.

## Data

`data/Pakistan_synthetic/` holds the raw exports a bank would have, generated from NN5 withdrawal series,
Spar Nord transactions, Open-Meteo weather and Pakistan's holiday notifications.

| Source | Content |
|---|---|
| `transactions/ATM_Transactions_YYYY_MM.csv` | switch log, one row per withdrawal attempt |
| `hourlydata/ATM_Switch_Hourly_*.xlsx` | ATM-hour totals, status and error codes |
| `dailybranchdata/ATM_Daily_Report_*.xlsx` | ATM-day totals and cash balances |
| `CIT_Refill_Log_2023_2025.xlsx` | CIT refills |
| `atm_master.csv` | ATM master list: city, area, site type, coordinates, demand tier, cassette capacity, CIT schedule |
| `customerdemand/atm_customer_demand.xlsx` | demand customers actually had, including days the ATM was empty |

The customer-demand file exists only because the data is generated; a real bank never observes demand on
cash-out days. It is used once, to score refill policies in step 3, and never as a model input.

The calendar and weather are built in code (`atm/preprocess.py`). `build_calendar` takes public holidays,
including extra Eid holidays, from the `holidays` package. The moon-sighted dates (Ramadan start, Eid
ul-Fitr, Eid ul-Adha) and Holi and Diwali are listed in `OBSERVED`. Chand Raat, Ramadan days and days to
each Eid are derived from them. A year not listed falls back to the package's estimates, with a
warning. `daily_weather` fetches daily weather per city from Open-Meteo, the archive for past days and the
16-day forecast for later ones, and caches each city-year, so only the first run needs internet access.

To regenerate the data after changing generator settings:
`python synthetic_scripts/generate_synthetic_pakistan.py synthetic_scripts/synthetic_inputs data/Pakistan_synthetic`

The generated data is not stored in this repository; run the command above to create it. Two inputs come
from public sources:

- NN5 ATM withdrawal series (Crone, 2008), via the Monash Time Series Forecasting Archive (CC BY 4.0):
  `synthetic_scripts/Fixed_nn5.xlsx`.
- Spar Nord Danish ATM transactions (Kaggle, `sparnord/danish-atm-transactions`). These are not
  redistributed: download them and build the two profile files with
  `python synthetic_scripts/read_existing_data_pattern.py <download folder> synthetic_scripts/synthetic_inputs`.

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).

## Method

The pipeline is `main.py`, one function per step; the building blocks are in the `atm/` package.

### ETL

`atm/preprocess.py` validates the raw exports and writes three Parquet tables to `data/clean/`:

| Table | Grain | Use |
|---|---|---|
| `dailyAtm` | ATM × day | daily report, ATM attributes, card ratios, `censored` flag |
| `hourlyAtm` | ATM × hour | withdrawals, declines, status; idle hours are zeros |
| `dailyFeatures` | ATM × day | model table: target, calendar, weather and lagged history only |

Before any table is written, the ETL reconciles the switch log, hourly report, daily report and CIT log
exactly, checks the cash balance identity (opening + loaded - dispensed = closing) and confirms a complete
ATM-day grid. Any break stops the run. `dailyFeatures` holds only information known before the day starts.
Days when an ATM was empty or offline are flagged `censored`, because recorded withdrawals on those days
understate demand; `show_outages` in `main.py` lists them by month.

```python
from atm.preprocess import feature_columns, load_clean
dailyAtm, hourlyAtm, dailyFeatures = load_clean()
X = dailyFeatures[feature_columns(dailyFeatures)]
```

### Step 1: forecasts and four interval methods

One histogram gradient-boosting model (scikit-learn) serves all ATMs. Each day's withdrawals are divided
by the ATM's mean over the previous 28 days, so ATMs of different size share one scale and yearly growth
does not bias the trees, which cannot extrapolate above their training range. The model trains on
2023-2024 and forecasts 2025 one day ahead. Censored days are excluded from training, from the EnbPI error
window and from scoring.

Four 90% intervals are compared: quantile regression; split conformal, calibrated on July-December 2024;
EnbPI, a 20-model bootstrap ensemble whose out-of-bag error window is refreshed daily; and adaptive
conformal inference (ACI, Gibbs & Candès 2021), which shares EnbPI's forecasts and errors and widens or
narrows the interval after each day's misses (`ACI_GAMMA` sets the rate). Output: `output/forecast/`.

### Step 2: event-aware EnbPI

Each calendar day type keeps its own error pool: Chand Raat, the other pre-Eid days, Eid, Ramadan, salary
days 1-3 and normal days. A second variant uses the 5th and 95th percentiles of signed errors, because
pre-Eid misses are almost all under-forecasts. The ensemble is trained once and calibrated three ways, so
any difference comes from the calibration alone. Scoring includes the Winkler interval score, which adds a
penalty for each miss to the width, so a method cannot gain by widening its intervals. Output: `output/events/`.

### Repeated trials

EnbPI's bootstrap samples are random. This step reruns step 2 with ten seeds (`N_TRIALS`) and reports
the mean, standard deviation and range of coverage, width and interval score for each group of days, as
Xu & Xie do with their ten trials. Trial 1 reproduces step 2 exactly. Output: `output/trials/`.

### Optional: NeuralProphet inside EnbPI

EnbPI accepts any forecaster, so this step replaces gradient boosting with NeuralProphet and keeps the
step 2 calibration unchanged: the same test days, error window, day-type pools and asymmetric bounds. One
global model covers all ATMs with per-ATM weekly and yearly seasonality (`NEURAL_SEASONALITY = "local"`)
and takes the same inputs as future regressors. NeuralProphet cannot take one day twice for an ATM, so
each of the 10 members trains on a random 60% of days and is scored on the rest, the subsampling form of
the EnbPI ensemble. Without NeuralProphet installed the step is skipped. Output: `output/neural/`.

| 2025, event-aware EnbPI | Gradient boosting | NeuralProphet, shared seasonality | NeuralProphet, per-ATM seasonality | Hybrid 50/50 | Hybrid weighted by day type |
|---|---|---|---|---|---|
| Forecast error (WAPE) | 17.8% | 21.4% | 18.6% | 17.7% | 17.6% |
| Bias (+ = under-forecast) | +3.3% | -0.3% | -0.6% | +1.3% | +2.4% |
| ATM-days inside the interval | 89.4% | 89.6% | 89.8% | 89.7% | 89.5% |
| Mean interval width (PKR) | 1.54M | 1.81M | 1.60M | 1.54M | 1.53M |
| Chand Raat inside the interval | 78.8% | 74.5% | 77.8% | 77.4% | 78.8% |
| Training time, whole ensemble | about 1 min | 23 min | 16 min | both models | both models |

| 2025 replay, 0.5-day buffer | Cash-out days | Idle cash per ATM (PKR) | Cost of cash and CIT visits (PKR) |
|---|---|---|---|
| Full refill | 605 | 3.83M | 145.2M |
| Gradient boosting | 586 | 3.14M | 137.3M |
| NeuralProphet, per-ATM seasonality | 579 | 3.24M | 138.5M |
| Hybrid 50/50 | 581 | 3.18M | 137.8M |
| Hybrid weighted by day type | 585 | 3.16M | 137.5M |

Every forecaster keeps the 90% level over the year once wrapped in EnbPI, and every one needs the
event-aware calibration around Eid: with one pooled error window, Chand Raat coverage falls below 50% for
all of them. Per-ATM seasonality cut NeuralProphet's error from 21.4% to 18.6% and its interval width by
12%. NeuralProphet has the best interval score in the last three days before Eid ul-Fitr and on Chand Raat,
with almost no bias; gradient boosting is slightly tighter on ordinary days and trains in about a minute.
The 50/50 average reaches 581 cash-out days at PKR 3.18M idle cash per ATM, where gradient boosting would
need about PKR 3.23M for the same service level. Weights learned per day type on 2023-2024 gave
NeuralProphet no weight before Eid, although it was the best model there in 2025; two years hold too few
pre-Eid days to estimate a weight, a case of the forecast combination puzzle. Gradient boosting remains the
forecaster for the refill plans, since it is close to the best option and needs no PyTorch.

### Step 3: replenishment backtest

Step 2's intervals become refill plans, replayed for all 110 ATMs against the customer-demand file, since
recorded withdrawals understate demand on cash-out days. The current policy fills cassettes to capacity
on each ATM's CIT schedule. The interval-based policy keeps the same visit days, loads enough to cover the
daily upper bound until the next visit plus a buffer, and tops up early when the morning balance is below
the day's upper bound. Each morning's decision uses only that day's forecast; later days in a multi-day
cover use the day's bound scaled by the ATM's weekday pattern from the training years.

A buffer sweep traces idle cash against cash-out days, so a bank can choose its point on that curve. The
step also scores the cash alert's precision and recall, flags actuals outside the interval, and produces
a per-ATM summary with a recommended action. The annual funding rate for idle cash and the cost of a CIT
visit are settings at the top of `main.py`. Output: `output/decisions/`.

### Step 4: hourly profile and the 20:00 alert

Each daily forecast is split into hours with the ATM's hourly profile (by weekday, Ramadan or not). At
20:00 the cash left in the ATM is compared with the upper-bound demand until the 10:00 CIT visit; if it
falls short, the alert estimates when the ATM may run dry. Tomorrow's bound is today's scaled by the
weekday pattern, because tomorrow's forecast needs today's full actuals. Alerts are scored against
recorded overnight shortfalls. Output: `output/hourly/`.

## Setup and running

Python 3.12 with NeuralProphet 0.8.0 (0.9.0 does not install on Python 3.12.x). On Windows, in the
project folder:

```
py -3.12 -m venv atmenv
atmenv\Scripts\activate
pip install -r requirements.txt
```

```
python main.py                     # ETL and every step
python main.py --from events       # resume from a step (earlier results must exist)
python main.py --only forecast     # one step
python main.py --force             # rerun even if nothing changed
```

Steps: `etl`, `forecast`, `events`, `trials`, `neural`, `decisions`, `hourly`. A step is
skipped when its input data, settings and code match its last successful run, so a rerun with no changes
takes about a second. The first full run takes about 8 minutes, the ETL about 5 of them; the trials add
about 10 minutes and NeuralProphet considerably more.

The ETL records each raw file's SHA-256 in `data/clean/_stagingcache_/manifest.json` and reprocesses only
changed files. Paths must stay inside `data/`, tables are Parquet so opening one cannot run code, and each
table is written to a temporary file and then swapped in, so a crash cannot leave a partial table. The
pipeline uses no pickle, eval or shell calls.

## References

- Xu, C., & Xie, Y. (2021). Conformal prediction interval for dynamic time-series. ICML.
- Xu, C., & Xie, Y. (2023). Sequential predictive conformal inference for time series. ICML.
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. NeurIPS.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). Algorithmic learning in a random world. Springer.
