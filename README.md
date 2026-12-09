# Event-aware conformal prediction for ATM cash replenishment

Banks plan ATM replenishment from a point forecast of tomorrow's withdrawals, but a point forecast gives no
measure of its own error. The baseline here is a simple policy: fill cassettes to capacity on every
cash-in-transit (CIT) visit, so any surplus sits idle at a funding cost. This project puts a 90% prediction interval around each
ATM-day forecast with EnbPI (Xu & Xie, ICML 2021) and adds an event-aware calibration for Pakistani
cash peaks. A full year of refills is then replayed to see whether the intervals matter in practice.

The data is semi-synthetic: 110 ATMs in 8 Pakistani cities, 2023 to 2025 (see Data).

**Paper:** Fatima, N. (2026). *Event-Aware Ensemble Conformal Prediction for ATM Cash Planning*. Preprint, Zenodo. [doi:10.5281/zenodo.25022906](https://doi.org/10.5281/zenodo.25022906)

## Research question and scope

EnbPI gives approximately valid marginal coverage for time series, and Xu & Xie leave conditional
coverage open. The dataset models a cash surge before Eid that peaks on Chand Raat (the eve of Eid): a few
days a year when demand is highest and, in the results, forecast errors are largest.

**Research question:** can calibrating EnbPI separately by calendar day type restore its 90% coverage on
Eid-related days (Chand Raat and the days before Eid)? The refill replay checks whether the answer matters
in practice, and a second forecaster (NeuralProphet) checks that the result is not specific to gradient boosting.

The study compares plain EnbPI, adaptive conformal inference (ACI) and an event-aware EnbPI (Step 2), which applies Mondrian conformal
prediction (Shafer & Vovk 2007) inside EnbPI's sliding window. The contribution is applied: a known
grouping technique, combined with EnbPI and tested on event days through to a replenishment backtest.

Limitations:

- The generator built the event effects into the data, so the event-aware calibration partly recovers
  structure that was placed there. The results need confirming on real bank data.
- EnbPI's guarantee is approximate and marginal. The day-type pools have no formal conditional
  guarantee, and rare day types are thin: Chand Raat occurs twice a year, and 79% is still below target.
- The repeated trials cover the gradient-boosting EnbPI variants only; the baselines (quantile regression,
  split conformal, ACI) and the NeuralProphet results come from one run.
- Model settings were fixed in advance and not tuned; tuned forecasters could narrow every method's intervals.
- The refill simulator works per day, so it misses short overnight cash-outs fixed by the next morning's
  refill, and its costs depend on the assumed funding rate and visit cost.
- One market and one test year. SPCI (Xu & Xie, 2023), the successor to EnbPI, is not compared.
- On-us and off-us withdrawals are in the data but are not used as model inputs; note denominations, van
  routes and machine faults are not modelled at all.

## Data

`data/Pakistan_synthetic/` holds the raw exports a bank would have. The generator takes real patterns
from public data and simulates the Pakistani effects on top:

- NN5 UK ATM withdrawals (Crone, 2008), via the Monash Time Series Forecasting Archive (Godahewa et al.
  2021; CC BY 4.0), in `synthetic_scripts/Fixed_nn5.xlsx`: day-to-day irregularity of each series (with
  its UK weekly and holiday pattern removed) and the relative size of ATMs.
- Spar Nord Bank, "2.5M Danish ATM Transactions from 2017" (Kaggle, `sparnord/danish-atm-transactions`;
  Open Database License v1.0, contents under Database Contents License v1.0): hour-of-day by weekday
  withdrawal profiles, separate for branch-lobby and off-site ATMs, and the share of on-us cards.
- Open-Meteo (Zippenfenig, 2023; CC BY 4.0): daily weather for the eight cities. Weather data by
  [Open-Meteo.com](https://open-meteo.com/).
- Simulated: salary days, Ramadan, the run-up to both Eids and Chand Raat, Ashura, minority festivals,
  wedding season, heat and rain effects, cassette capacity, CIT schedules, outages and cash-outs.

| Source | Content |
|---|---|
| `transactions/ATM_Transactions_YYYY_MM.csv` | switch log, one row per withdrawal attempt |
| `hourlydata/ATM_Switch_Hourly_*.xlsx` | ATM-hour totals, status and error codes |
| `dailybranchdata/ATM_Daily_Report_*.xlsx` | ATM-day totals and cash balances |
| `CIT_Refill_Log_2023_2025.xlsx` | CIT refills |
| `atm_master.csv` | ATM master list: city, area, site type, coordinates, demand tier, cassette capacity, CIT schedule |
| `customerdemand/atm_customer_demand.xlsx` | demand customers actually had, including days the ATM was empty |

The customer-demand file exists only because the data is generated; a real bank never observes demand on
cash-out days (ATM-days when the machine ran out and demand went unmet). It is used once, to score refill
policies in step 3, and never as a model input.

The calendar and weather are built in code (`atm/preprocess.py`). `build_calendar` takes public holidays,
including extra Eid holidays, from the `holidays` package. The moon-sighted dates (Ramadan start, Eid
ul-Fitr, Eid ul-Adha) and Holi and Diwali are listed in `OBSERVED`. Chand Raat, Ramadan days and days to
each Eid are derived from them. Christmas (also Quaid-e-Azam Day) and Easter are marked as minority
festivals, and 1 January and 1 July as bank holidays, when banks are closed to the public. A year not
listed falls back to the package's estimates, with a warning. `daily_weather` fetches daily weather per city from Open-Meteo, the archive for past days and the
16-day forecast for later ones, and caches each city-year, so only the first run needs internet access.

To regenerate the data after changing generator settings:
`python synthetic_scripts/generate_synthetic_pakistan.py synthetic_scripts/synthetic_inputs data/Pakistan_synthetic`

The generated data is not stored in this repository; run the command above to create it. The Spar Nord
files are not redistributed: download them and build the two profile files with
`python synthetic_scripts/read_existing_data_pattern.py <download folder> synthetic_scripts/synthetic_inputs`.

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

### Step 1 (`forecast`): forecasts and four interval methods

One gradient-boosting model (scikit-learn `HistGradientBoostingRegressor`, 200 iterations, learning
rate 0.1) serves all ATMs. Each day's withdrawals are divided
by the ATM's mean over the previous 28 days, so ATMs of different size share one scale and the target stays in a similar range as demand grows from
year to year. The model trains on
2023-2024 and forecasts 2025 one day ahead. A same-day-last-week forecast is the reference for point error. Censored days are excluded from training, from the EnbPI error
window and from scoring.

Four 90% intervals are compared: quantile regression (Koenker & Bassett 1978), here two gradient-boosting
models trained with quantile loss on the 5th and 95th percentiles; split conformal (Papadopoulos et al.
2002), calibrated on July-December 2024; EnbPI, a 20-model bootstrap ensemble whose out-of-bag error window (as many errors as the training period
produced) is refreshed daily; and adaptive
conformal inference (ACI, Gibbs & Candès 2021), which shares EnbPI's forecasts and errors and widens or
narrows the interval after each day's misses (`ACI_GAMMA` = 0.005 sets the rate). Output: `output/forecast/`.

### Step 2 (`events`): event-aware EnbPI

Each calendar day type keeps its own error pool: Chand Raat, the other pre-Eid days, Eid, Ramadan, salary
days 1-3 and normal days. A second variant uses the 5th and 95th percentiles of signed errors, because
pre-Eid misses are almost all under-forecasts. The ensemble is trained once and calibrated three ways, so
any difference comes from the calibration alone. Scoring includes the Winkler (1972) interval score, which adds a
penalty for each miss to the width, so a method cannot gain by widening its intervals. Output: `output/events/`.

### Repeated trials (`trials`)

EnbPI's bootstrap samples are random. This step reruns step 2 with ten seeds (`N_TRIALS`) and reports
the mean, standard deviation and range of coverage, width and interval score for each group of days, as
Xu & Xie do with their ten trials. Trial 1 reproduces step 2 exactly. Output: `output/trials/`.

### Robustness check (`neural`): NeuralProphet inside EnbPI

EnbPI accepts any forecaster, so this step replaces gradient boosting with NeuralProphet (Triebe et al. 2021) and keeps the
step 2 calibration unchanged: the same test days, error window, day-type pools and asymmetric bounds. One
global model covers all ATMs with per-ATM weekly and yearly seasonality (`NEURAL_SEASONALITY = "local"`)
and takes the same inputs as future regressors. This setup uses each ATM-day at most once per member, so
each of the 10 members trains on a random 60% of days and is scored on the rest, the subsampling form of
the EnbPI ensemble. Without NeuralProphet installed the step is skipped. Output: `output/neural/`. For the shared-seasonality
column below, set `NEURAL_SEASONALITY = "global"` and rerun the step: its results go to
`*_shared_seasonality` files, so the per-ATM results that step 3 uses are kept.

| 2025, event-aware EnbPI | Gradient boosting | NeuralProphet, shared seasonality | NeuralProphet, per-ATM seasonality |
|---|---|---|---|
| Forecast error (WAPE) | 17.8% | 21.4% | 18.6% |
| Bias (+ = under-forecast) | +3.3% | -0.3% | -0.6% |
| ATM-days inside the interval | 89.4% | 89.6% | 89.8% |
| Mean interval width (PKR) | 1.54M | 1.81M | 1.60M |
| Chand Raat inside the interval | 78.8% | 74.5% | 77.8% |
| Training time, whole ensemble | 2.9 min | 15.1 min | 13.2 min |

| 2025 replay, 0.5-day buffer | Cash-out days | Idle cash per ATM (PKR) | Cost of cash and CIT visits (PKR) |
|---|---|---|---|
| Full refill | 605 | 3.83M | 145.2M |
| Gradient boosting | 586 | 3.14M | 137.3M |
| NeuralProphet, per-ATM seasonality | 579 | 3.24M | 138.5M |

The result is not specific to gradient boosting: with one pooled error window, Chand Raat coverage is 46.7%
for gradient boosting and 49.1% for NeuralProphet, and the event-aware calibration raises it to 78.8% and
77.8%. Both forecasters stay within 0.6 points of the 90% target over the year once wrapped in EnbPI. Per-ATM seasonality cut NeuralProphet's error from
21.4% to 18.6% and its interval width by 12%. In this single run, NeuralProphet has the best interval score in the
last three days before Eid ul-Fitr and on Chand Raat, with almost no bias; gradient boosting is slightly
tighter on ordinary days and much faster to train. Gradient boosting remains the forecaster for the refill plans,
since its error is 0.8 points lower and it needs no PyTorch.

### Step 3 (`decisions`): replenishment backtest

Step 2's intervals become refill plans, replayed for all 110 ATMs against the customer-demand file (see
Data). The full-refill policy fills cassettes to capacity
on each ATM's CIT schedule. The interval-based refill keeps the same visit days, loads enough to cover the
daily upper bound until the next visit plus a buffer, and tops up early when the morning balance is below
the day's upper bound. Each morning's decision uses only that day's forecast; later days in a multi-day
cover use the day's bound scaled by the ATM's weekday pattern from the training years.

A buffer sweep traces idle cash against cash-out days, so a bank can choose its point on that curve. The
step also writes a per-ATM summary. The annual funding rate for idle cash and the cost of a CIT
visit are settings at the top of `main.py`. Output: `output/decisions/`.

### Extra (`hourly`): hourly profile and the 20:00 alert

This step is an operational add-on and is not part of the research question or the paper.
Each daily forecast is split into hours with the ATM's hourly profile (by weekday, Ramadan or not). At
20:00 the cash left in the ATM is compared with the upper-bound demand until the 10:00 CIT visit; if it
falls short, the alert estimates when the ATM may run dry. Tomorrow's bound is today's scaled by the
weekday pattern, because tomorrow's forecast needs today's full actuals. Alerts are scored against
recorded overnight shortfalls: in 2025 the check caught 95% of them, and 80% of alerts were correct.
Output: `output/hourly/`.

## Results

Test year 2025, one day ahead, 110 ATMs, 90% intervals.

**Answer to the research question:** partly. Event-aware calibration raised Chand Raat coverage from 46.6%
to 79.0% (means of 10 trials), but not to the 90% target.

| Measure | Result |
|---|---|
| Point forecast error (WAPE): gradient boosting vs same-day-last-week | 17.8% vs 29.8% |
| ATM-days inside the interval (target 90%) | 89.4% event-aware EnbPI; 89.3% EnbPI; 89.7% ACI; 89.1% split conformal; 84.6% quantile regression |
| Chand Raat inside the interval: EnbPI, ACI, event-aware EnbPI | 46.7%, 47.2%, 79.0% ± 0.6% (event-aware: mean of 10 trials) |
| Eid days inside the interval: EnbPI vs event-aware EnbPI | 91.6% vs 84.6% |
| Idle cash per ATM: full refill vs interval-based refill | PKR 3.83M vs PKR 3.14M (-18%), with 3% fewer cash-out days |

![Coverage by group of days](figures/coverage_by_day_type.png)

*Figure 1. Share of uncensored ATM-days whose recorded withdrawals fall inside the 90% interval, by group
of days, 2025. EnbPI with one error pool, with one pool per day type, and per day type with asymmetric
bounds.*

The event-aware calibration improves the interval score on every group of days except Eid days, where
coverage falls because their own error pool learns that demand is low; on normal days coverage is 89.3%,
against 90.0% for plain EnbPI. With the Step 3 settings and a 0.5-day buffer, the interval-based refill
lowers the combined cost of idle cash and CIT visits over 2025 by PKR 7.9M (replay table under the
NeuralProphet step), under the assumed funding rate and visit cost. Most of the saving comes from sizing
refills to an interval at all: plain EnbPI already brings idle cash to PKR 3.15M with 592 cash-out days,
and the event-aware intervals add 6 fewer cash-out days (586).

![Idle cash against cash-out days](figures/idle_cash_vs_cashouts.png)

*Figure 2. Average idle cash per ATM against ATM-days with unmet demand (cash-out days) in 2025, as the
refill buffer changes; point labels give the buffer in days. Current policy = full refill.*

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

Steps: `etl`, `forecast`, `events`, `trials`, `neural`, `decisions`, `hourly`. A step reruns only when its
input data, settings or code have changed since its last successful run. NeuralProphet is the slowest
step, about 13 to 15 minutes per run on a 4-core Intel Core i5 CPU. Row counts, training times and machine
details are written to `output/run_info.json`.

The ETL hashes each raw file (SHA-256) and reprocesses only files that changed, and writes each Parquet
table to a temporary file before swapping it in, so an interrupted run cannot leave a partial table.

## Citation

If you use this code or the results, please cite the paper:

```
Fatima, N. (2026). Event-Aware Ensemble Conformal Prediction for ATM Cash Planning.
Preprint, Zenodo. https://doi.org/10.5281/zenodo.25022906
```

## References

- Crone, S. F. (2008). NN5 forecasting competition for artificial neural networks and computational intelligence.
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. NeurIPS.
- Godahewa, R., Bergmeir, C., Webb, G. I., Hyndman, R. J., & Montero-Manso, P. (2021). Monash time series forecasting archive. NeurIPS Datasets and Benchmarks.
- Koenker, R., & Bassett, G. (1978). Regression quantiles. Econometrica, 46(1), 33-50.
- Papadopoulos, H., Proedrou, K., Vovk, V., & Gammerman, A. (2002). Inductive confidence machines for regression. ECML.
- Shafer, G., & Vovk, V. (2007). A tutorial on conformal prediction. arXiv:0706.3188.
- Spar Nord Bank. 2.5M Danish ATM transactions from 2017. Kaggle dataset, https://www.kaggle.com/datasets/sparnord/danish-atm-transactions.
- Triebe, O., Hewamalage, H., Pilyugina, P., Laptev, N., Bergmeir, C., & Rajagopal, R. (2021). NeuralProphet: explainable forecasting at scale. arXiv:2111.15397.
- Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. Journal of the American Statistical Association, 67(337), 187-191.
- Xu, C., & Xie, Y. (2021). Conformal prediction interval for dynamic time-series. ICML.
- Xu, C., & Xie, Y. (2023). Sequential predictive conformal inference for time series. ICML.
- Zippenfenig, P. (2023). Open-Meteo.com weather API. Zenodo. doi:10.5281/zenodo.7970649.
