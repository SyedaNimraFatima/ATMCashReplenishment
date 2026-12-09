import argparse
import hashlib
import inspect
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")   
import matplotlib.pyplot as plt   
import numpy as np  
import pandas as pd 
try:
    from atm import dashboard   # optional: not part of the public repository
except ImportError:
    dashboard = None
from atm import decisions, forecast, preprocess

# ---------- settings shared by the steps ----------
TEST_START = "2025-01-01"          # train on 2023-2024, test on all of 2025
CALIBRATION_START = "2024-07-01"   # split conformal holds out the last 6 months of training
N_MODELS = 20                      # EnbPI bootstrap ensemble size (the paper uses 20-30)
BEST = "enbpi_by_day_type_asym"    # step 2's best ranges, used by steps 3-5
ACI_GAMMA = 0.005                  # ACI step size: how fast the range reacts to hits and misses (as in its paper)
N_TRIALS = 10                      # repeated trials: step 2 rerun with this many random seeds
N_NEURAL_MODELS = 10               # NeuralProphet ensemble size (each member is a neural network: slow)
NEURAL_EPOCHS = 20                 # training passes per NeuralProphet member
NEURAL_LEARNING_RATE = 0.05        # fixed learning rate for NeuralProphet (its automatic finder fails on PyTorch 2.6+)
NEURAL_SEASONALITY = "local"       # "local": each ATM its own weekly/yearly pattern; "global": one shared pattern
ALERT_HOUR = 20                    # step 4's evening check
# Cost assumptions (step 3), used only to put a rupee figure on the trade-off. Change to the bank's own.
COST_OF_CASH_ANNUAL = 0.11         # what idle cash costs per year (roughly the policy interest rate)
COST_PER_VISIT_PKR = 5_000         # one cash-in-transit visit
OUTPUT_DIR = preprocess.PROJECT_ROOT / "output"          # each step's tables and charts
DASHBOARD = preprocess.PROJECT_ROOT / "dashboard.html"   # the finished page, next to main.py
EVENT_PREDICTIONS = OUTPUT_DIR / "events" / "predictions_2025.parquet"
NEURAL_PREDICTIONS = OUTPUT_DIR / "neural" / "predictions_2025.parquet"   # optional step


def output_dir(name):
    path = OUTPUT_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def require(path, step):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run the '{step}' step first")


def save_table(df, path):
    """Day-by-day tables go to Parquet (no .gz, keeps dates and types). Category columns are saved as
    plain text, so a later step can join them with any other table."""
    df.astype({c: object for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)}).to_parquet(
        path, index=False, engine="pyarrow")


def save_chart(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close("all")


def log_run_info(section, **values):
    """Write the counts, timings and machine details the paper quotes to output/run_info.json,
    so every number in the paper can be traced to a file."""
    path = OUTPUT_DIR / "run_info.json"
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        info = {}
    info["machine"] = {"platform": platform.platform(), "processor": platform.processor(),
                       "cpu_count": os.cpu_count(), "python": platform.python_version()}
    info[section] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=1), encoding="utf-8")


# ETL: raw exports -> dailyAtm, hourlyAtm, dailyFeatures (checked before anything is saved)
def step_etl(allow_errors=False):
    result = preprocess.run(preprocess.RAW_DIR, preprocess.CLEAN_DIR, strict=not allow_errors)
    for name in ("dailyAtm", "hourlyAtm", "dailyFeatures"):
        df = getattr(result, name)
        print(f"{name:14s} {len(df):>10,d} rows  {df.shape[1]:>3d} columns")
    q = result.quality
    print(f"checks: {int((q['severity'] == 'error').sum())} errors, {int((q['severity'] == 'warning').sum())} warnings"
          " (see the days with show_outages)")
    return result


def show_outages(kind="cash_out", atm=None, month=None, rows=20):
    """List the ATM-days that ran out of cash (kind="cash_out") or went offline (kind="offline").
    Filter with atm="KHI-006" and/or month="2025-03"; rows=None prints them all."""
    column, status = {"cash_out": ("cash_out_hours", "Cash Out"), "offline": ("offline_hours", "Offline")}[kind]
    daily = preprocess.read_table(preprocess.CLEAN_DIR / "dailyAtm")[["date", "atm_id", "city", column]]
    days = daily[daily[column] > 0].astype({"atm_id": str, "city": str})
    if atm:
        days = days[days["atm_id"] == atm]
    if month:
        days = days[days["date"].dt.strftime("%Y-%m") == month]
    hourly = preprocess.read_table(preprocess.CLEAN_DIR / "hourlyAtm")[["date", "atm_id", "hour", "atm_status"]]
    hours = hourly[hourly["atm_status"].astype(str) == status].astype({"atm_id": str})
    when = hours.groupby(["atm_id", "date"])["hour"].agg(["min", "max"]).reset_index()
    when["when"] = when["min"].map("{:02d}:00".format) + "-" + when["max"].map("{:02d}:59".format)
    out = (days.merge(when[["atm_id", "date", "when"]], on=["atm_id", "date"], how="left")
               .fillna({"when": ""}).rename(columns={column: "hours"}).sort_values(["date", "atm_id"]))
    print(f"{kind.replace('_', '-')}: {len(out):,} ATM-days")
    print(out.head(rows).to_string(index=False) if rows else out.to_string(index=False))
    return out.reset_index(drop=True)


# Step 1: next-day forecasts for 2025 with 90% ranges, and where the ranges hold
def step_forecast():
    out = output_dir("forecast")
    # Amounts are relative to each ATM's previous-28-day average; censored days are left out of training
    split = forecast.load_split(TEST_START)
    train, test = split.train, split.test
    X_train_all, y_train_all, fit = split.X_train, split.y_train, split.fit_mask
    X_fit, y_fit, X_test, y_test = split.X_fit, split.y_fit, split.X_test, split.y_test
    scale_back = split.test_level
    print(f"{test['atm_id'].nunique()} ATMs, train {train['date'].min():%d %b %Y}-{train['date'].max():%d %b %Y}, "
          f"test {test['date'].min():%d %b %Y}-{test['date'].max():%d %b %Y}")
    print(f"training rows {fit.sum():,} (left out {(~fit).sum():,} censored), test rows {len(test):,} "
          f"({int(test['censored'].sum())} censored)")
    log_run_info("data_split", atms=int(test["atm_id"].nunique()), train_rows_uncensored=int(fit.sum()),
                 train_rows_censored=int((~fit).sum()), test_rows=int(len(test)),
                 test_rows_censored=int(test["censored"].sum()))

    # Point forecasts: seasonal naive vs gradient boosting
    model = forecast.make_model().fit(X_fit, y_fit)
    pred = test[["date", "atm_id", "city", "demand_tier", "location_type", "censored"]].copy()
    pred["actual"] = test[forecast.TARGET].to_numpy(float)
    pred["naive_last_week"] = test[f"{forecast.TARGET}_lag7"].to_numpy(float)
    pred["gbm_point"] = model.predict(X_test) * scale_back
    print(forecast.point_errors(pred, ["naive_last_week", "gbm_point"]).round(1).to_string(index=False))

    # 90% ranges: quantile regression, split conformal, EnbPI
    lo, hi = forecast.quantile_regression(X_fit, y_fit, X_test)
    pred["quantile_reg_lower"], pred["quantile_reg_upper"] = lo * scale_back, hi * scale_back
    in_cal = (train["date"] >= pd.Timestamp(CALIBRATION_START)).to_numpy()
    lo, hi, pt = forecast.split_conformal(X_train_all[fit & ~in_cal], y_train_all[fit & ~in_cal],
                                           X_train_all[fit & in_cal], y_train_all[fit & in_cal], X_test)
    pred["split_conformal_lower"], pred["split_conformal_upper"] = lo * scale_back, hi * scale_back
    pred["split_conformal_point"] = pt * scale_back
    start = time.perf_counter()
    ens = forecast.enbpi_ensemble(X_fit, y_fit, X_test, n_models=N_MODELS)
    log_run_info("boosting_ensemble", n_models=N_MODELS, train_minutes=round((time.perf_counter() - start) / 60, 2))
    online = dict(y_test=y_test, test_dates=test["date"].to_numpy(), update_mask=~test["censored"].to_numpy())
    lo, hi, pt = forecast.enbpi_intervals(ens, **online)
    pred["enbpi_lower"], pred["enbpi_upper"], pred["enbpi_point"] = lo * scale_back, hi * scale_back, pt * scale_back
    # ACI: the same forecasts and errors as EnbPI, plus a feedback loop that widens after misses
    lo, hi, pt = forecast.aci_intervals(ens, **online, gamma=ACI_GAMMA)
    pred["aci_lower"], pred["aci_upper"], pred["aci_point"] = lo * scale_back, hi * scale_back, pt * scale_back
    methods = ["quantile_reg", "split_conformal", "enbpi", "aci"]
    for m in methods:   # withdrawals cannot be negative
        pred[f"{m}_lower"] = pred[f"{m}_lower"].clip(lower=0)
    save_table(pred, out / "predictions_2025.parquet")

    # Coverage: does 90% hold overall and on the days that matter?
    groups = forecast.segments(test.reset_index(drop=True))
    table = forecast.interval_table(pred.reset_index(drop=True), methods, groups)
    table.to_csv(out / "coverage_by_group.csv", index=False)
    wide = table.pivot(index="group", columns="method", values="coverage").reindex(list(groups))[methods]
    print("Coverage (target 0.90), uncensored days:")
    print(wide.round(3).to_string())
    print("\nMean width (PKR):")
    print(table.pivot(index="group", columns="method", values="mean_width_pkr").reindex(list(groups))[methods]
          .round(-3).astype(int).to_string())

    by = {f"City: {c}": (test["city"] == c).to_numpy() for c in sorted(test["city"].unique())}
    by |= {f"Tier: {t}": (test["demand_tier"] == t).to_numpy() for t in ("High", "Medium", "Low")}
    table_by = forecast.interval_table(pred.reset_index(drop=True), methods, by)
    table_by.to_csv(out / "coverage_by_city_tier.csv", index=False)
    print(table_by.pivot(index="group", columns="method", values="coverage")[methods].round(3).to_string())

    # Charts
    ax = wide.plot.barh(figsize=(11, 6.5), width=0.8)
    ax.axvline(0.9, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(0.4, 1.0)
    ax.invert_yaxis()
    ax.set_xlabel("Share of real withdrawals inside the 90% range (uncensored days)")
    ax.set_ylabel("")
    ax.set_title("Do 90% ranges hold? Test year 2025, 110 ATMs")
    ax.legend(["90% target", "Quantile regression", "Split conformal", "EnbPI", "ACI"], loc="upper left",
              bbox_to_anchor=(1.01, 1), fontsize=8)
    save_chart(out / "coverage_by_group.png")

    example = pred[(pred["city"] == "Karachi") & (pred["demand_tier"] == "High")]["atm_id"].iloc[0]
    one = pred[(pred["atm_id"] == example) & pred["date"].between("2025-02-15", "2025-04-20")]
    _, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(one["date"], one["enbpi_lower"], one["enbpi_upper"], alpha=0.3, label="EnbPI 90% range")
    ax.plot(one["date"], one["enbpi_point"], linewidth=1, label="Forecast")
    ax.plot(one["date"], one["actual"], color="black", linewidth=1.2, label="Actual")
    cens = one[one["censored"]]
    ax.scatter(cens["date"], cens["actual"], color="red", zorder=3, s=18, label="Censored (empty/offline)")
    ax.axvspan(pd.Timestamp("2025-03-02"), pd.Timestamp("2025-03-30"), color="green", alpha=0.07, label="Ramadan")
    ax.axvline(pd.Timestamp("2025-03-31"), color="green", linestyle=":", label="Eid ul-Fitr")
    ax.set_title(f"{example}: daily withdrawals, Ramadan and Eid ul-Fitr 2025")
    ax.set_ylabel("PKR")
    ax.legend(fontsize=8, loc="upper left")
    save_chart(out / f"example_{example}.png")
    return pred


# Step 2: event-aware EnbPI. Plain EnbPI keeps one pool of recent errors, so its ranges are too narrow before Eid. Here each calendar day type gets its own error pool; a second variant also lets the range be lopsided, since pre-Eid misses are almost all under-forecasts. One ensemble, calibrated three ways.
def step_events():
    out = output_dir("events")
    split = forecast.load_split(TEST_START)
    test = split.test.reset_index(drop=True)
    fit_types = forecast.day_type(split.train[split.fit_mask])
    test_types = forecast.day_type(test)
    counts = pd.DataFrame({"training rows": pd.Series(fit_types).value_counts(),
                           "test rows": pd.Series(test_types).value_counts()}).reindex(forecast.DAY_TYPES)
    print(counts.to_string())

    ens = forecast.enbpi_ensemble(split.X_fit, split.y_fit, split.X_test, n_models=N_MODELS)
    common = dict(y_test=split.y_test, test_dates=test["date"].to_numpy(),
                  update_mask=~test["censored"].to_numpy())
    variants = {
        "enbpi": {},                                                       # the paper: one pooled window
        "enbpi_by_day_type": dict(fit_groups=fit_types, test_groups=test_types),
        "enbpi_by_day_type_asym": dict(fit_groups=fit_types, test_groups=test_types, asymmetric=True),
    }
    pred = test[["date", "atm_id", "city", "demand_tier", "location_type", "censored"]].copy()
    pred["day_type"] = test_types
    pred["actual"] = test[forecast.TARGET].to_numpy(float)
    for name, options in variants.items():
        lo, hi, pt = forecast.enbpi_intervals(ens, **common, **options)
        pred[f"{name}_lower"] = np.clip(lo * split.test_level, 0, None)   # withdrawals cannot be negative
        pred[f"{name}_upper"] = hi * split.test_level
        pred[f"{name}_point"] = pt * split.test_level
    save_table(pred, out / "predictions_2025.parquet")

    methods = list(variants)
    groups = forecast.segments(test)
    table = forecast.interval_table(pred, methods, groups)
    table.to_csv(out / "comparison_by_group.csv", index=False)
    pivot = lambda value: table.pivot(index="group", columns="method", values=value).reindex(list(groups))[methods]
    for value, title, fmt in [("coverage", "Coverage (target 0.90), uncensored days", "{:.3f}".format),
                              ("mean_width_pkr", "Mean width (PKR)", "{:,.0f}".format),
                              ("interval_score_pkr", "Interval score (PKR, lower is better)", "{:,.0f}".format)]:
        print(f"\n{title}")
        print(pivot(value).map(fmt).to_string())

    # Charts
    labels = ["EnbPI (one error pool)", "EnbPI by day type", "EnbPI by day type, asymmetric"]
    ax = pivot("coverage").plot.barh(figsize=(11, 6.5), width=0.8)
    ax.axvline(0.9, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(0.4, 1.0)
    ax.invert_yaxis()
    ax.set_xlabel("Share of real withdrawals inside the 90% range (uncensored days)")
    ax.set_ylabel("")
    ax.set_title("Event-aware EnbPI: test year 2025, 110 ATMs")
    ax.legend(["90% target", *labels], loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    save_chart(out / "coverage_by_group.png")

    # a busy Karachi market or mall ATM, where the Eid rush shows clearly
    busy = pred["location_type"].isin(["Commercial Market", "Shopping Mall"]) & (pred["city"] == "Karachi")
    example = pred[busy & (pred["demand_tier"] == "High")]["atm_id"].iloc[0]
    one = pred[(pred["atm_id"] == example) & pred["date"].between("2025-03-15", "2025-04-10")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, method, label in zip(axes, ["enbpi", BEST], [labels[0], labels[2]]):
        ax.fill_between(one["date"], one[f"{method}_lower"], one[f"{method}_upper"], alpha=0.3, label="90% range")
        ax.plot(one["date"], one[f"{method}_point"], linewidth=1, label="Forecast")
        ax.plot(one["date"], one["actual"], color="black", linewidth=1.2, label="Actual")
        ax.axvline(pd.Timestamp("2025-03-30"), color="purple", linestyle=":", label="Chand Raat")
        ax.set_title(label, fontsize=10)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("PKR")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{example}: the run-up to Eid ul-Fitr 2025")
    save_chart(out / f"example_{example}.png")
    return pred


# Repeated trials: step 2's EnbPI depends on random bootstrap samples (which days each of the models sees), so
# it is rerun with N_TRIALS different seeds and everything else unchanged. A small spread across trials
# means the results are solid, not luck. Trial 1 uses step 2's own seed, so it reproduces step 2 exactly.
def step_trials():
    out = output_dir("trials")
    split = forecast.load_split(TEST_START)
    test = split.test.reset_index(drop=True)
    fit_types, test_types = forecast.day_type(split.train[split.fit_mask]), forecast.day_type(test)
    common = dict(y_test=split.y_test, test_dates=test["date"].to_numpy(), update_mask=~test["censored"].to_numpy())
    variants = {"enbpi": {}, BEST: dict(fit_groups=fit_types, test_groups=test_types, asymmetric=True)}
    groups = forecast.segments(test)
    base = test[["date", "atm_id", "censored"]].copy()
    base["actual"] = test[forecast.TARGET].to_numpy(float)
    tables, points = [], []
    for trial in range(N_TRIALS):
        seed = forecast.SEED + 1000 * trial
        ens = forecast.enbpi_ensemble(split.X_fit, split.y_fit, split.X_test, n_models=N_MODELS, seed=seed)
        pred = base.copy()
        for name, options in variants.items():
            lo, hi, pt = forecast.enbpi_intervals(ens, **common, **options)
            pred[f"{name}_lower"] = np.clip(lo * split.test_level, 0, None)
            pred[f"{name}_upper"] = hi * split.test_level
            pred[f"{name}_point"] = pt * split.test_level
        tables.append(forecast.interval_table(pred, list(variants), groups).assign(trial=trial + 1, seed=seed))
        points.append(forecast.point_errors(pred, [f"{BEST}_point"]).assign(trial=trial + 1))
        print(f"  trial {trial + 1}/{N_TRIALS} done", flush=True)
    trials = pd.concat(tables, ignore_index=True)
    trials.to_csv(out / "trials_by_group.csv", index=False)
    stats = ["coverage", "mean_width_pkr", "interval_score_pkr"]
    summary = trials.groupby(["method", "group"], sort=False)[stats].agg(["mean", "std", "min", "max"])
    summary.to_csv(out / "summary.csv")
    errors = pd.concat(points, ignore_index=True)
    errors.to_csv(out / "point_errors_by_trial.csv", index=False)

    def show(method, title):
        t = summary.loc[method].reindex(list(groups))
        view = pd.DataFrame({
            "coverage (mean ± sd)": [f"{m:.3f} ± {d:.3f}" for m, d in zip(t[("coverage", "mean")], t[("coverage", "std")])],
            "lowest-highest": [f"{a:.3f}-{b:.3f}" for a, b in zip(t[("coverage", "min")], t[("coverage", "max")])],
            "width PKR (mean ± sd)": [f"{m:,.0f} ± {d:,.0f}" for m, d in zip(t[("mean_width_pkr", "mean")], t[("mean_width_pkr", "std")])],
            "interval score PKR (mean ± sd)": [f"{m:,.0f} ± {d:,.0f}" for m, d in zip(t[("interval_score_pkr", "mean")], t[("interval_score_pkr", "std")])],
        }, index=t.index)
        print(f"\n{title} ({N_TRIALS} trials)")
        print(view.to_string())
    show(BEST, "Event-aware EnbPI")
    show("enbpi", "Plain EnbPI")
    w = errors["wape_pct"]
    print(f"\nForecast error (WAPE) over {N_TRIALS} trials: {w.mean():.2f}% ± {w.std():.2f} (range {w.min():.2f}-{w.max():.2f}%)")
    return summary


# NeuralProphet + EnbPI (optional): the same 2025 test and the same range calibration as step 2, with NeuralProphet as the forecaster instead of gradient boosting. NeuralProphet forecasts well, but how far can its forecasts be trusted, and does EnbPI fix that the way it does for boosting?
def step_neural():
    out = output_dir("neural")
    require(EVENT_PREDICTIONS, "events")
    # the per-ATM ("local") run feeds the decisions step; a shared ("global") run is saved alongside it, not over it
    tag = {"local": "", "global": "_shared_seasonality"}.get(NEURAL_SEASONALITY, f"_{NEURAL_SEASONALITY}")
    split = forecast.load_split(TEST_START)
    test = split.test.reset_index(drop=True)
    fit_rows = split.train[split.fit_mask].reset_index(drop=True)
    start = time.perf_counter()
    ens = forecast.neural_ensemble(fit_rows, split.X_fit, split.y_fit, test, split.X_test, split.y_test,
                                   n_models=N_NEURAL_MODELS, epochs=NEURAL_EPOCHS, learning_rate=NEURAL_LEARNING_RATE,
                                   seasonality=NEURAL_SEASONALITY)
    print(f"NeuralProphet ensemble of {N_NEURAL_MODELS} trained in {(time.perf_counter() - start) / 60:.1f} min")
    log_run_info(f"neural_ensemble_{NEURAL_SEASONALITY}", n_models=N_NEURAL_MODELS, epochs=NEURAL_EPOCHS,
                 learning_rate=NEURAL_LEARNING_RATE, train_minutes=round((time.perf_counter() - start) / 60, 2))
    fit_types, test_types = forecast.day_type(fit_rows), forecast.day_type(test)
    common = dict(y_test=split.y_test, test_dates=test["date"].to_numpy(), update_mask=~test["censored"].to_numpy())
    pred = test[["date", "atm_id", "city", "demand_tier", "location_type", "censored"]].copy()
    pred["day_type"] = test_types
    pred["actual"] = test[forecast.TARGET].to_numpy(float)
    for name, options in {"neural_enbpi": {},
                          "neural_enbpi_by_day_type_asym": dict(fit_groups=fit_types, test_groups=test_types,
                                                                asymmetric=True)}.items():
        lo, hi, pt = forecast.enbpi_intervals(ens, **common, **options)
        pred[f"{name}_lower"] = np.clip(lo * split.test_level, 0, None)   # withdrawals cannot be negative
        pred[f"{name}_upper"] = hi * split.test_level
        pred[f"{name}_point"] = pt * split.test_level
    save_table(pred, out / f"predictions_2025{tag}.parquet")

    # head to head with step 2's gradient boosting, on the same rows and the same groups of days
    boost = pd.read_parquet(EVENT_PREDICTIONS)
    keep = ["date", "atm_id"] + [f"{m}_{k}" for m in ("enbpi", BEST) for k in ("lower", "upper", "point")]
    both = pred.merge(boost[keep].rename(columns=lambda c: "boosting_" + c if c.startswith("enbpi_") else c),
                      on=["date", "atm_id"], validate="one_to_one")
    both["naive_last_week"] = test[f"{forecast.TARGET}_lag7"].to_numpy(float)
    methods = ["boosting_enbpi", "neural_enbpi", f"boosting_{BEST}", "neural_enbpi_by_day_type_asym"]
    labels = dict(zip(methods, ["Boosting + EnbPI", "NeuralProphet + EnbPI", "Boosting + event-aware EnbPI",
                                "NeuralProphet + event-aware EnbPI"]))
    groups = forecast.segments(test)
    table = forecast.interval_table(both, methods, groups)
    table.to_csv(out / f"comparison_by_group{tag}.csv", index=False)
    pivot = lambda value: table.pivot(index="group", columns="method", values=value).reindex(list(groups))[methods].rename(columns=labels)
    for value, title, fmt in [("coverage", "Coverage (target 0.90), uncensored days", "{:.3f}".format),
                              ("mean_width_pkr", "Mean width (PKR)", "{:,.0f}".format),
                              ("interval_score_pkr", "Interval score (PKR, lower is better)", "{:,.0f}".format)]:
        print(f"\n{title}")
        print(pivot(value).map(fmt).to_string())
    points = forecast.point_errors(both, ["naive_last_week", f"boosting_{BEST}_point", "neural_enbpi_by_day_type_asym_point"])
    points.insert(0, "model", ["Naive (same day last week)", "Gradient boosting", "NeuralProphet"])
    points = points.drop(columns="forecast")
    points.to_csv(out / f"point_errors{tag}.csv", index=False)
    print("\nForecast errors, uncensored days (bias > 0: forecasts too low):")
    print(points.round(1).to_string(index=False))

    ax = pivot("coverage").plot.barh(figsize=(11, 6.5), width=0.8)
    ax.axvline(0.9, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(0.4, 1.0)
    ax.invert_yaxis()
    ax.set_xlabel("Share of real withdrawals inside the 90% range (uncensored days)")
    ax.set_ylabel("")
    ax.set_title("Gradient boosting vs NeuralProphet inside EnbPI: test year 2025, 110 ATMs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    save_chart(out / f"coverage_by_group{tag}.png")
    return pred


# Step 3: refill plans from the ranges, replayed for 2025 against true demand (the customerdemand file: recorded withdrawals understate demand on cash-out days, so they cannot judge a different policy). Same visit days as today; only how much each visit loads changes.
def step_decisions():
    out = output_dir("decisions")
    require(EVENT_PREDICTIONS, "events")
    pred = pd.read_parquet(EVENT_PREDICTIONS)
    dailyAtm, _, dailyFeatures = preprocess.load_clean()
    truth = preprocess.read_customer_demand(preprocess.RAW_DIR)
    cal_cols = ["date", "atm_id", "day_of_week", "days_to_eid_fitr", "days_to_eid_adha", "bank_holiday",
                "is_ashura", f"{forecast.TARGET}_mean28"]
    df = (pred.merge(dailyFeatures[cal_cols], on=["date", "atm_id"], how="left", validate="one_to_one")
              .merge(truth, on=["date", "atm_id"], how="left", validate="one_to_one")
              .merge(dailyAtm[["date", "atm_id", "opening_balance_pkr", "cash_loaded_pkr", "cash_out_hours",
                               "capacity_pkr", "cit_every_n_days"]], on=["date", "atm_id"], how="left",
                     validate="one_to_one")
              .sort_values(["atm_id", "date"]).reset_index(drop=True))
    if df[["attempted_demand_pkr", "opening_balance_pkr", "day_of_week"]].isna().any().any():
        raise ValueError("some 2025 ATM-days are missing from the clean tables or the customer demand file")
    # optional: NeuralProphet's ranges from the neural step, replayed as an extra plan for comparison only
    neural_col = "neural_enbpi_by_day_type_asym_upper"
    if NEURAL_PREDICTIONS.exists():
        df = df.merge(pd.read_parquet(NEURAL_PREDICTIONS)[["date", "atm_id", neural_col]], on=["date", "atm_id"],
                      how="left", validate="one_to_one")
    print(f"{df['atm_id'].nunique()} ATMs x {df['date'].nunique()} days")
    # Weekday pattern per ATM from the training years only, to stretch one day's bound over a
    # multi-day cover (e.g. Saturday's load that must last until Monday) without peeking ahead
    ratio = forecast.weekday_ratio(dailyFeatures, TEST_START)

    calendar = df.drop_duplicates("date")[["date", "days_to_eid_fitr", "days_to_eid_adha", "bank_holiday",
                                           "is_ashura"]]
    runs = decisions.van_runs(calendar)
    pre_eid = (calendar["days_to_eid_fitr"].isin([-2, -1]) | calendar["days_to_eid_adha"].isin([-2, -1])).to_numpy()
    dow = calendar["date"].dt.day_of_week.to_numpy()
    policies = {   # name -> column with each day's amount to cover (None: the current policy)
        "current": None,
        "forecast_point": "enbpi_point",            # forecast only, no safety margin
        "forecast_enbpi": "enbpi_upper",            # upper bound of plain EnbPI
        "forecast_event_aware": f"{BEST}_upper",    # upper bound of step 2's best method
    }
    atm_inputs = []
    for atm_id, g in df.groupby("atm_id", sort=True):
        first = g.iloc[0]
        atm_inputs.append((atm_id, first["demand_tier"], g,
                           decisions.Atm(capacity=first["capacity_pkr"], cit_every_n_days=int(first["cit_every_n_days"]),
                                      opening_balance=first["opening_balance_pkr"],
                                      weekday_ratio=ratio.loc[atm_id].to_numpy())))

    def backtest(name, col, buffer_days=decisions.BUFFER_DAYS):
        """Replay every ATM's 2025 under one policy; one row per ATM-day."""
        rows = []
        for atm_id, tier, g, atm in atm_inputs:
            upper = None if col is None else g[col].to_numpy(float)
            sim = decisions.simulate(atm, g["attempted_demand_pkr"].to_numpy(float), runs, dow, pre_eid,
                                  "current" if col is None else "forecast", upper, buffer_days)
            sim.insert(0, "policy", name)
            sim.insert(1, "atm_id", atm_id)
            sim.insert(2, "date", g["date"].to_numpy())
            sim["demand_tier"] = tier
            rows.append(sim)
        return pd.concat(rows, ignore_index=True)

    def table(frame, by):
        t = frame.groupby(by, sort=False).apply(decisions.summarise, COST_OF_CASH_ANNUAL, COST_PER_VISIT_PKR,
                                                include_groups=False)
        t["total_cost_pkr"] = t["idle_cash_cost_pkr"] + t["visit_cost_pkr"]
        return t

    sims = pd.concat([backtest(name, col) for name, col in policies.items()], ignore_index=True)
    save_table(sims, out / "backtest_daily.parquet")
    overall = table(sims, "policy")
    overall.to_csv(out / "backtest_summary.csv")
    fmt = {"unmet_share_pct": "{:.2f}".format}
    print(overall.apply(lambda c: c.map(fmt.get(c.name, "{:,.0f}".format))).T.to_string())
    table(sims, ["demand_tier", "policy"]).to_csv(out / "backtest_by_tier.csv")
    eid_run_up = sims["date"].isin(calendar.loc[calendar["days_to_eid_fitr"].between(-10, -1)
                                                | calendar["days_to_eid_adha"].between(-10, -1), "date"])
    print("\nThe 10 days before each Eid:")
    print(table(sims[eid_run_up], "policy")[["cash_out_days", "unmet_share_pct", "avg_idle_cash_pkr"]]
          .round(2).to_string())

    # Cash test: the same plan sized by NeuralProphet's ranges instead of gradient boosting's. Kept out of the
    # files the dashboard reads; written to its own table.
    if neural_col in df and df[neural_col].notna().all():
        labels = {"current": "Today's practice", "forecast_event_aware": "Boosting + event-aware EnbPI",
                  "forecast_neural_event_aware": "NeuralProphet + event-aware EnbPI"}
        both = pd.concat([sims[sims["policy"].isin(["current", "forecast_event_aware"])],
                          backtest("forecast_neural_event_aware", neural_col)], ignore_index=True)
        both["policy"] = both["policy"].map(labels)
        run_up = both["date"].isin(sims.loc[eid_run_up, "date"].unique())
        cmp = pd.concat({"All of 2025": table(both, "policy"), "10 days before each Eid": table(both[run_up], "policy")})
        cmp.to_csv(out / "neural_vs_boosting.csv")
        cols = ["cash_out_days", "unmet_share_pct", "avg_idle_cash_pkr", "cit_visits", "total_cost_pkr"]
        print("\nCash test, same refill rule, ranges from each forecaster:")
        print(cmp[cols].apply(lambda c: c.map(fmt.get(c.name, "{:,.0f}".format))).to_string())
    print(f"Cash-out days in 2025: recorded {int((df['cash_out_hours'] > 0).sum())}, simulated current policy "
          f"{int(overall.loc['current', 'cash_out_days'])} (the simulator is daily, so it misses short "
          f"overnight cash-outs that a refill fixes the next morning)")

    # Risk appetite: idle cash vs cash-outs as the buffer changes (the bank picks its point)
    sweep = []
    for name in ("forecast_point", "forecast_enbpi", "forecast_event_aware"):
        for b in [0, 0.25, 0.5, 0.75, 1.0, 1.5]:
            sweep.append(decisions.summarise(backtest(name, policies[name], b), COST_OF_CASH_ANNUAL,
                                          COST_PER_VISIT_PKR).rename((name, b)))
    sweep = pd.DataFrame(sweep)
    sweep.index.names = ["policy", "buffer_days"]
    sweep.to_csv(out / "buffer_sweep.csv")
    print(sweep[["cash_out_days", "unmet_share_pct", "avg_idle_cash_pkr", "cit_visits"]].round(2).to_string())

    # Cash alerts on the recorded 2025 operations: did they warn before actual cash-outs?
    available = df["opening_balance_pkr"] + df["cash_loaded_pkr"]
    cash_out = df["cash_out_hours"] > 0
    alerts = pd.DataFrame({name: decisions.alert_quality(decisions.cash_alerts(available, df[f"{name}_upper"]), cash_out)
                           for name in ("enbpi", BEST)}).T
    alerts.to_csv(out / "alert_quality.csv")
    print(alerts.round(3).to_string())

    # Anomalies, demand classes and an ATM summary
    df["anomaly"] = decisions.anomalies(df["actual"], df[f"{BEST}_lower"], df[f"{BEST}_upper"], df["censored"])
    df["demand_class"] = decisions.demand_class(df[f"{BEST}_point"], df[f"{forecast.TARGET}_mean28"])
    save_table(df[["date", "atm_id", "city", "day_type", "actual", f"{BEST}_lower", f"{BEST}_upper", "anomaly",
                   "demand_class"]], out / "flags_2025.parquet")
    print(df["anomaly"].value_counts().to_string())

    per_atm = sims.pivot_table(index="atm_id", columns="policy", values=["closing", "unmet"], aggfunc="mean")
    summary = df.groupby("atm_id").agg(
        city=("city", "first"), location=("location_type", "first"), tier=("demand_tier", "first"),
        avg_daily_demand_pkr=("attempted_demand_pkr", "mean"),
        outside_range_pct=("anomaly", lambda a: 100 * a.isin(["Above range", "Below range"]).mean()))
    summary["idle_cash_current_pkr"] = per_atm[("closing", "current")]
    summary["idle_cash_forecast_pkr"] = per_atm[("closing", "forecast_event_aware")]
    summary["idle_cash_saving_pct"] = 100 * (1 - summary["idle_cash_forecast_pkr"] / summary["idle_cash_current_pkr"])
    cash_out_days = sims[sims["unmet"] > 0].groupby(["atm_id", "policy"]).size().unstack(fill_value=0)
    summary["cash_out_days_current"] = cash_out_days.get("current", 0)
    summary["cash_out_days_forecast"] = cash_out_days.get("forecast_event_aware", 0)
    summary = summary.fillna({"cash_out_days_current": 0, "cash_out_days_forecast": 0})
    # Days when even a full machine could not meet demand: no loading decision fixes these
    summary["days_demand_over_capacity"] = (df["attempted_demand_pkr"] > df["capacity_pkr"]).groupby(df["atm_id"]).sum()
    summary["recommendation"] = np.select(
        [summary["days_demand_over_capacity"] >= 3,
         summary["cash_out_days_current"] > summary["cash_out_days_forecast"] + 2,
         summary["idle_cash_saving_pct"] > 30,
         summary["outside_range_pct"] > 15],
        ["Peak days exceed cassette capacity: add a second visit on peak days or larger cassettes",
         "Load more before peaks: forecast plan avoids cash-outs",
         "Load less: most of today's load sits idle",
         "Check this ATM: demand often outside its range"], "Keep current plan")
    summary = summary.sort_values("avg_daily_demand_pkr", ascending=False)
    summary.to_csv(out / "atm_summary.csv")
    print(summary["recommendation"].value_counts().to_string())

    # Charts
    labels = {"current": "Current policy", "forecast_point": "Forecast, no margin",
              "forecast_enbpi": "EnbPI upper bound", "forecast_event_aware": "Event-aware EnbPI"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title in zip(axes, ["cash_out_days", "avg_idle_cash_pkr", "cit_visits"],
                              ["ATM-days with unmet demand", "Average idle cash per ATM (PKR)",
                               "Cash-in-transit visits"]):
        overall[col].rename(labels).plot.barh(ax=ax, color=["grey", "tab:orange", "tab:blue", "tab:green"])
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
        ax.set_ylabel("")
    axes[1].ticklabel_format(axis="x", style="plain")
    fig.suptitle("2025 backtest, 110 ATMs, replayed against true demand")
    save_chart(out / "backtest_tradeoff.png")

    _, ax = plt.subplots(figsize=(8, 5))
    for name, color in [("forecast_point", "tab:orange"), ("forecast_enbpi", "tab:blue"),
                        ("forecast_event_aware", "tab:green")]:
        curve = sweep.loc[name]
        ax.plot(curve["avg_idle_cash_pkr"] / 1e6, curve["cash_out_days"], marker="o", color=color, label=labels[name])
        for b, row in curve.iterrows() if name != "forecast_enbpi" else []:   # its labels would overlap green's
            ax.annotate(f"{b:g}d", (row["avg_idle_cash_pkr"] / 1e6, row["cash_out_days"]), fontsize=7,
                        textcoords="offset points", xytext=(4, 4))
    cur = overall.loc["current"]
    ax.scatter(cur["avg_idle_cash_pkr"] / 1e6, cur["cash_out_days"], color="black", marker="X", s=80, zorder=3,
               label="Current policy")
    ax.set_yscale("log")
    ax.set_xlabel("Average idle cash per ATM (PKR million)")
    ax.set_ylabel("ATM-days with unmet demand (log scale)")
    ax.set_title("Idle cash vs cash-outs, 2025 (labels: buffer days)")
    ax.legend(fontsize=8)
    save_chart(out / "buffer_tradeoff.png")

    busy = df["location_type"].isin(["Commercial Market", "Shopping Mall"]) & (df["city"] == "Karachi")
    example = df[busy & (df["demand_tier"] == "High")]["atm_id"].iloc[0]
    window = sims["date"].between("2025-03-10", "2025-04-10") & (sims["atm_id"] == example)
    _, ax = plt.subplots(figsize=(11, 4.5))
    for name, style in [("current", "grey"), ("forecast_event_aware", "tab:green")]:
        one = sims[window & (sims["policy"] == name)]
        ax.plot(one["date"], one["closing"], color=style, label=f"{labels[name]}: cash left at day end")
        short = one[one["unmet"] > 0]
        ax.scatter(short["date"], short["closing"], color=style, edgecolor="red", s=40, zorder=3)
    demand = sims[window & (sims["policy"] == "current")]
    ax.bar(demand["date"], demand["demand"], color="tab:blue", alpha=0.2, label="True demand that day")
    ax.axvline(pd.Timestamp("2025-03-30"), color="purple", linestyle=":", label="Chand Raat")
    ax.set_title(f"{example}: cash in the machine through Eid ul-Fitr 2025 (red rings: demand left unmet)")
    ax.set_ylabel("PKR")
    ax.ticklabel_format(axis="y", style="plain")
    ax.legend(fontsize=8, loc="upper left")
    save_chart(out / f"example_{example}.png")
    return summary


# ======================================================================================
# Step 4: split each daily forecast into hours with each ATM's learned profile, and at 20:00 check
# whether the cash will last until the 10:00 van; if not, say roughly when the ATM may run dry.
# ======================================================================================
def step_hourly():
    out = output_dir("hourly")
    require(EVENT_PREDICTIONS, "events")
    dailyAtm, hourlyAtm, dailyFeatures = preprocess.load_clean()
    calendar = dailyFeatures.drop_duplicates("date")[["date", "ramadan"]]
    test_start = pd.Timestamp(TEST_START)

    # Hourly profiles from the training years (uncensored days only)
    usable = dailyAtm.loc[(dailyAtm["date"] < test_start) & ~dailyAtm["censored"], ["atm_id", "date"]]
    shares = forecast.hourly_shares(hourlyAtm[hourlyAtm["date"] < test_start], calendar, usable)
    shares.to_csv(out / "hourly_profiles.csv")
    print(f"profiles for {shares.index.get_level_values('atm_id').nunique()} ATMs x weekday x Ramadan")

    # Hourly forecasts for 2025, checked against what happened
    pred = pd.read_parquet(EVENT_PREDICTIONS).sort_values(["atm_id", "date"]).reset_index(drop=True)
    days = pred.merge(calendar, on="date").merge(
        dailyAtm[["atm_id", "date", "opening_balance_pkr", "cash_loaded_pkr"]].assign(
            atm_id=lambda d: d["atm_id"].astype(str)), on=["atm_id", "date"])
    days["day_of_week"] = days["date"].dt.day_of_week
    days = days.sort_values(["atm_id", "date"]).reset_index(drop=True)
    S = forecast.shares_for(days, shares)   # (ATM-days, 24)

    h25 = hourlyAtm[hourlyAtm["date"] >= test_start].assign(atm_id=lambda d: d["atm_id"].astype(str)) \
        .sort_values(["atm_id", "date", "hour"])
    n = len(days)
    if len(h25) != n * 24 or not (h25["date"].to_numpy()[::24] == days["date"].to_numpy()).all():
        raise ValueError("hourly and daily 2025 tables do not line up")
    dispensed = h25["amount_dispensed_pkr"].to_numpy(float).reshape(n, 24)
    # an hour fails customers if the ATM is empty, or if it has to decline requests for lack of notes
    ran_short = ((h25["atm_status"].astype(str) == "Cash Out") | (h25["cash_declined_txn"] > 0)).to_numpy().reshape(n, 24)

    expected = days[f"{BEST}_point"].to_numpy()[:, None] * S
    ok = ~days["censored"].to_numpy()
    naive = np.full_like(dispensed, np.nan)   # same hour, same weekday last week
    same_atm = days["atm_id"].to_numpy()
    naive[7:] = np.where((same_atm[7:] == same_atm[:-7])[:, None], dispensed[:-7], np.nan)
    valid = ok[:, None] & ~np.isnan(naive)
    mae = pd.Series({"same hour last week": np.abs(naive - dispensed)[valid].mean(),
                     "daily forecast x hourly profile": np.abs(expected - dispensed)[valid].mean()})
    print("Hourly mean absolute error (PKR), uncensored days:")
    print(mae.round(0).to_string())

    # Evening alert at 20:00: will the cash last until the van tomorrow?
    ratio = forecast.weekday_ratio(dailyFeatures, TEST_START)
    nxt = np.arange(1, n + 1)
    has_next = np.append(same_atm[1:] == same_atm[:-1], False)   # last day of each ATM has no tomorrow
    nxt[~has_next] = np.arange(n)[~has_next]
    upper = days[f"{BEST}_upper"].to_numpy()
    r = ratio.loc[same_atm].to_numpy()
    dow = days["day_of_week"].to_numpy()
    # tomorrow's bound from today's, scaled by the weekday pattern: tomorrow's own forecast would use
    # today's full actuals, which are not in yet at 20:00
    upper_tomorrow = upper * r[np.arange(n), (dow + 1) % 7] / r[np.arange(n), dow]

    balance = forecast.balance_at(days["opening_balance_pkr"], days["cash_loaded_pkr"], dispensed, ALERT_HOUR)
    need = forecast.overnight_need(upper, upper_tomorrow, S, S[nxt], ALERT_HOUR)
    evening_alert = balance < need
    overnight_out = ran_short[:, ALERT_HOUR:].any(axis=1) | ran_short[nxt, :forecast.VAN_HOUR].any(axis=1)
    keep = has_next & (balance > 0)   # an ATM already empty at 20:00 needs no forecast to raise an alarm
    evening = decisions.alert_quality(evening_alert[keep], overnight_out[keep]).rename("evening alert (20:00)")
    # step 3's morning check (cash for the day vs the day's upper bound), scored on the same overnight events
    morning_alert = decisions.cash_alerts(days["opening_balance_pkr"] + days["cash_loaded_pkr"], upper)
    morning = decisions.alert_quality(morning_alert[keep], overnight_out[keep]).rename("morning alert (daily check)")
    quality = pd.DataFrame([morning, evening])
    quality.to_csv(out / "overnight_alert_quality.csv")
    print("Overnight cash shortfalls (empty or declining for lack of cash, 20:00 to 10:00): warned in advance?")
    print(quality.round(3).to_string())

    hours_left = forecast.hours_until_empty(balance, upper, upper_tomorrow, S, S[nxt], ALERT_HOUR)
    dry_by = [f"{(ALERT_HOUR + int(h)) % 24:02d}:00" if h == h else "" for h in hours_left]   # h != h for NaN
    alerts = pd.DataFrame({"date": days["date"], "atm_id": same_atm, "city": days["city"],
                           "cash_at_20h_pkr": balance.round(-2), "need_until_van_pkr": need.round(-2),
                           "alert": evening_alert, "may_run_dry_by": dry_by, "overnight_cash_out": overnight_out})[keep]
    save_table(alerts, out / "evening_alerts_2025.parquet")
    print(f"\n{int(alerts['alert'].sum())} evening alerts in 2025; examples:")
    print(alerts[alerts["alert"]].head(5).to_string(index=False))

    # Charts
    example = days.loc[days["location_type"].eq("Commercial Market") & days["city"].eq("Karachi"), "atm_id"].iloc[0]
    _, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, in_ramadan, title in zip(axes, [False, True], ["Normal days", "Ramadan"]):
        m = (same_atm == example) & (days["ramadan"].to_numpy() == in_ramadan) & ok
        ax.plot(range(24), dispensed[m].mean(axis=0), color="black", label="Actual (2025 average)")
        ax.plot(range(24), expected[m].mean(axis=0), color="tab:green", label="Forecast")
        ax.set_title(f"{example}: {title}", fontsize=10)
        ax.set_xlabel("Hour of day")
        ax.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("PKR per hour")
    axes[0].legend(fontsize=8)
    save_chart(out / "hourly_profile.png")

    ax = quality[["precision", "recall"]].plot.barh(figsize=(8, 3), color=["tab:blue", "tab:green"])
    ax.set_xlim(0, 1)
    ax.set_title("Warning before overnight cash shortfalls, 2025")
    ax.invert_yaxis()
    save_chart(out / "overnight_alerts.png")
    return alerts


# ======================================================================================
# Step 5: the interactive dashboard for business users (one self-contained HTML page)
# ======================================================================================
def step_dashboard():
    needed = {"events/predictions_2025.parquet": "events", "events/comparison_by_group.csv": "events",
              "decisions/backtest_daily.parquet": "decisions", "decisions/atm_summary.csv": "decisions",
              "decisions/buffer_sweep.csv": "decisions", "decisions/backtest_summary.csv": "decisions",
              "hourly/evening_alerts_2025.parquet": "hourly", "hourly/overnight_alert_quality.csv": "hourly"}
    for f, step in needed.items():
        require(OUTPUT_DIR / f, step)
    read = lambda f: pd.read_parquet(OUTPUT_DIR / f) if f.endswith(".parquet") else pd.read_csv(OUTPUT_DIR / f)
    dailyAtm, _, _ = preprocess.load_clean()
    atm_info = dailyAtm[["atm_id", "area", "capacity_pkr"]].astype({"atm_id": str, "area": str})
    payload = dashboard.build_payload(
        read("events/predictions_2025.parquet"),
        read("decisions/backtest_daily.parquet"),
        read("decisions/atm_summary.csv"), atm_info, read("decisions/buffer_sweep.csv"),
        read("decisions/backtest_summary.csv"), read("events/comparison_by_group.csv"),
        read("hourly/evening_alerts_2025.parquet"),
        read("hourly/overnight_alert_quality.csv"))
    out = DASHBOARD
    if not out.exists():
        raise FileNotFoundError(f"{out} not found: it holds the page design, so restore it (e.g. from git) and rerun")
    page = dashboard.render(payload, out)
    preprocess.atomic_write(out, lambda tmp: Path(tmp).write_text(page, encoding="utf-8"))   # never a half-written page
    print(f"Saved {out.resolve()} ({out.stat().st_size / 1e6:.1f} MB). Open it in any browser.")
    return out


# ======================================================================================
# Skip check: a step reruns only if its input data, settings or code changed since its last run
# ======================================================================================
STEPS = {"etl": step_etl, "forecast": step_forecast, "events": step_events, "trials": step_trials, "neural": step_neural,
         "decisions": step_decisions, "hourly": step_hourly, "dashboard": step_dashboard}
if dashboard is None:
    del STEPS["dashboard"]
STATE_FILE = OUTPUT_DIR / "_last_run.json"
ATM = Path(__file__).resolve().parent / "atm"
INPUTS = {   # data each step reads
    "etl": [preprocess.RAW_DIR],
    "forecast": [preprocess.CLEAN_DIR],
    "events": [preprocess.CLEAN_DIR],
    "decisions": [EVENT_PREDICTIONS, NEURAL_PREDICTIONS, preprocess.CLEAN_DIR, preprocess.RAW_DIR / preprocess.CUSTOMER_DEMAND_FILE],
    "trials": [preprocess.CLEAN_DIR],
    "neural": [preprocess.CLEAN_DIR, EVENT_PREDICTIONS],
    "hourly": [EVENT_PREDICTIONS, preprocess.CLEAN_DIR],
    "dashboard": [OUTPUT_DIR / "events", OUTPUT_DIR / "decisions", OUTPUT_DIR / "hourly", preprocess.CLEAN_DIR],
}
SETTINGS = {   # settings each step uses
    "etl": [], "forecast": ["TEST_START", "CALIBRATION_START", "N_MODELS", "ACI_GAMMA"], "events": ["TEST_START", "N_MODELS"],
    "trials": ["TEST_START", "N_MODELS", "N_TRIALS", "BEST"],
    "neural": ["TEST_START", "BEST", "N_NEURAL_MODELS", "NEURAL_EPOCHS", "NEURAL_LEARNING_RATE", "NEURAL_SEASONALITY"],
    "decisions": ["TEST_START", "BEST", "COST_OF_CASH_ANNUAL", "COST_PER_VISIT_PKR"],
    "hourly": ["TEST_START", "BEST", "ALERT_HOUR"], "dashboard": [],
}
CODE = {   # library code each step runs
    "etl": [ATM / "preprocess.py"], "forecast": [ATM / "forecast.py"], "events": [ATM / "forecast.py"], "trials": [ATM / "forecast.py"], "neural": [ATM / "forecast.py"],
    "decisions": [ATM / "forecast.py", ATM / "decisions.py", ATM / "preprocess.py"], "hourly": [ATM / "forecast.py", ATM / "decisions.py"],
    "dashboard": [ATM / "dashboard.py"],   # dashboard.html is the output itself: editing its design needs no rerun
}
OUTPUTS = {   # if one of these is missing the step always runs
    "etl": [preprocess.CLEAN_DIR / "dailyFeatures.parquet"], "forecast": [OUTPUT_DIR / "forecast" / "predictions_2025.parquet"],
    "events": [EVENT_PREDICTIONS], "trials": [OUTPUT_DIR / "trials" / "summary.csv"], "neural": [OUTPUT_DIR / "neural" / "comparison_by_group.csv"],
    "decisions": [OUTPUT_DIR / "decisions" / "atm_summary.csv"],
    "hourly": [OUTPUT_DIR / "hourly" / "overnight_alert_quality.csv"], "dashboard": [DASHBOARD],
}
DATA_SUFFIXES = {".csv", ".parquet", ".json", ".xlsx", ".py", ".html"}
_hash_cache = {}


def files_in(path):
    path = Path(path)
    if path.is_file():
        return [(path.name, path)]
    if not path.is_dir():
        return [(f"missing:{path.name}", None)]
    return sorted((f.relative_to(path).as_posix(), f) for f in path.rglob("*")
                  if f.is_file() and f.suffix in DATA_SUFFIXES
                  and not any(part.startswith(("_", ".")) for part in f.relative_to(path).parts))


def file_id(f, quick):
    st = f.stat()
    if quick:   # raw exports are several GB: size and modified time are enough to notice a new or changed file
        return f"{st.st_size}:{st.st_mtime_ns}"
    key = (str(f), st.st_size, st.st_mtime_ns)
    if key not in _hash_cache:   # clean tables and results: hash the content, so a rewrite with the same data still counts as unchanged
        _hash_cache[key] = preprocess.sha256_of(f)
    return _hash_cache[key]


def fingerprint(name, allow_errors=False):
    h = hashlib.sha256()
    h.update(json.dumps({k: globals()[k] for k in SETTINGS[name]} | {"allow_errors": allow_errors},
                        sort_keys=True).encode())
    h.update(inspect.getsource(STEPS[name]).encode())
    for path in INPUTS[name] + CODE[name]:
        quick = Path(path) == preprocess.RAW_DIR
        for rel, f in files_in(path):
            h.update(f"{rel}={file_id(f, quick) if f else ''};".encode())
    return h.hexdigest()


def load_state():
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def save_state(name, fp):
    state = load_state() | {name: fp}
    preprocess.atomic_write(STATE_FILE, lambda tmp: Path(tmp).write_text(json.dumps(state, indent=1), encoding="utf-8"))


def up_to_date(name, fp):
    return load_state().get(name) == fp and all(Path(o).exists() for o in OUTPUTS[name])

def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the ATM cash replenishment pipeline.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--from", dest="start", choices=STEPS, help="run from this step to the end")
    group.add_argument("--only", choices=STEPS, help="run just this step")
    ap.add_argument("--allow-errors", action="store_true", help="ETL: publish tables even if quality checks fail")
    ap.add_argument("--force", action="store_true", help="rerun the steps even if nothing changed")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    names = list(STEPS)
    todo = [args.only] if args.only else names[names.index(args.start or names[0]):]
    for name in todo:
        print(f"\n=== {name} ===", flush=True)
        start = time.perf_counter()
        fp = fingerprint(name, args.allow_errors)
        if not args.force and up_to_date(name, fp):
            print(f"--- {name}: no new data or changes since the last run, skipped (--force reruns it)", flush=True)
            continue
        try:
            STEPS[name](args.allow_errors) if name == "etl" else STEPS[name]()
        except ImportError as e:
            if name != "neural":
                raise
            print(f"--- neural: skipped, {e}", flush=True)   # optional comparison; nothing else depends on it
            continue
        except (preprocess.DataQualityError, FileNotFoundError, ValueError) as e:
            logging.error("%s step failed: %s", name, e)
            return 1
        save_state(name, fp)
        print(f"--- {name}: ok in {time.perf_counter() - start:.0f}s", flush=True)
    if "dashboard" in todo:
        print(f"\nDone. Open {DASHBOARD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
