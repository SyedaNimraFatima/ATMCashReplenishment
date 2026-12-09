import warnings
from collections import deque, namedtuple
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from atm.preprocess import feature_columns, load_clean


# ==================================================================================================
# 1. Data: what the model learns from
# ==================================================================================================
# Prepare dailyFeatures for modelling.
#
# One model serves all 110 ATMs, so each day's amount is divided by that ATM's average over the
# previous 28 days. The model then predicts "how far above or below its recent level will this ATM be
# tomorrow". This puts a busy airport ATM and a quiet hospital ATM on one scale, and it removes growth:
# tree models cannot forecast values above anything they saw in training, and with cash use growing
# about 8% a year a fixed scale left 2025 forecasts ~7% too low. The 28-day average uses only earlier
# days, so nothing about the forecast day leaks in.

TARGET = "amount_dispensed_pkr"
LEVEL = f"{TARGET}_mean28"   # average of the previous 28 days, computed by the ETL


def split_by_date(df, test_start):
    test_start = pd.Timestamp(test_start)
    return df[df["date"] < test_start].copy(), df[df["date"] >= test_start].copy()


def model_matrix(df):
    """Predictors X, target y relative to recent level, and the level to convert back to PKR."""
    level = df[LEVEL].astype(float)
    if level.isna().any() or (level <= 0).any():
        raise ValueError(f"{LEVEL} must be positive; keep only rows with has_full_history")
    X = df[feature_columns(df)].copy()
    for col in X.columns:
        if col.startswith(f"{TARGET}_") and col != f"{TARGET}_mean28":
            X[col] = X[col] / level
        elif pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype("int8")
    X = X.drop(columns=[LEVEL])                         # always 1 after scaling
    X["capacity_days"] = df["capacity_pkr"] / level     # how many recent-average days a full ATM lasts
    X = X.drop(columns=["capacity_pkr"])
    # atm_id itself is a predictor: the trees can learn ATM-specific quirks the attributes miss
    X.insert(0, "atm_id", df["atm_id"])
    return X, df[TARGET] / level, level


Split = namedtuple("Split", "train test X_train y_train X_fit y_fit fit_mask X_test y_test test_level")


def load_split(test_start):
    """Clean data -> everything the forecasting steps need, in time order.

    X_fit/y_fit are the training rows minus censored days (an empty or broken ATM understates demand,
    so those days must not teach the model what demand looks like). X_train/y_train keep all rows,
    with fit_mask marking the usable ones, for methods that carve out their own calibration period.
    """
    _, _, features = load_clean()
    df = features[features["has_full_history"]].sort_values(["date", "atm_id"]).reset_index(drop=True)
    train, test = split_by_date(df, test_start)
    X_train, y_train, _ = model_matrix(train)
    X_test, y_test, test_level = model_matrix(test)
    fit_mask = ~train["censored"].to_numpy()
    return Split(train, test, X_train, y_train, X_train[fit_mask], y_train[fit_mask], fit_mask,
                 X_test, y_test, test_level.to_numpy())


DAY_TYPES = ["Chand Raat", "Pre-Eid", "Eid", "Ramadan", "Salary days 1-3", "Normal"]


def day_type(df):
    """Calendar-based day type for each row, known in advance. Checked in this order, first match wins:
    Chand Raat; the other run-up days (2-3 days before Eid ul-Fitr, 2-7 before Eid ul-Adha, when people
    buy animals); the Eid days; the rest of Ramadan; salary days 1-3; everything else."""
    conditions = [
        df["is_chand_raat"].to_numpy(bool),
        (df["days_to_eid_fitr"].between(-3, -2) | df["days_to_eid_adha"].between(-7, -2)).to_numpy(),
        (df["is_eid_fitr"] | df["is_eid_adha"]).to_numpy(bool),
        df["ramadan"].to_numpy(bool),
        df["day_of_month"].le(3).to_numpy(),
    ]
    return np.select(conditions, DAY_TYPES[:-1], DAY_TYPES[-1])


def weekday_ratio(features, test_start):
    """Each ATM's typical demand by weekday relative to its recent level, from training days only:
    a DataFrame indexed by atm_id with columns 0 (Mon) .. 6 (Sun). Used to stretch one day's forecast
    over the following days without peeking at their actuals."""
    train = features[(features["date"] < pd.Timestamp(test_start)) & features["has_full_history"]
                     & ~features["censored"]]
    ratio = (train[TARGET] / train[LEVEL]).groupby([train["atm_id"], train["date"].dt.day_of_week],
                                                   observed=True).mean().unstack()
    if ratio.isna().any().any():
        raise ValueError("an ATM has a weekday with no usable training days")
    return ratio


# ==================================================================================================
# 2. Models and 90% ranges (EnbPI and the baselines it is compared with)
# ==================================================================================================
# Point models and prediction intervals.
#
# Three ways to get a 90% range, compared on the same test days:
#   * quantile regression: two models trained to hit the 5th and 95th percentiles directly. No
#     coverage guarantee; included as the usual non-conformal baseline.
#   * split conformal: one model, then the 90th percentile of its errors on a held-out calibration
#     period. Guaranteed only if errors are exchangeable, which time series break.
#   * EnbPI (Xu & Xie, ICML 2021): bootstrap ensemble, out-of-bag errors on the training period, and a
#     sliding window of recent errors that is refreshed as each test day's actuals arrive.

ALPHA = 0.10   # 90% intervals
SEED = 0


def make_model(**kwargs):
    # Fixed iterations and no early stopping: early stopping draws a random validation split, which
    # would make bootstrap members differ for reasons unrelated to the data they were given.
    params = dict(max_iter=200, learning_rate=0.1, categorical_features="from_dtype",
                  early_stopping=False, random_state=SEED)
    params.update(kwargs)
    return HistGradientBoostingRegressor(**params)


def quantile_regression(X_fit, y_fit, X_test, alpha=ALPHA):
    lower = make_model(loss="quantile", quantile=alpha / 2).fit(X_fit, y_fit)
    upper = make_model(loss="quantile", quantile=1 - alpha / 2).fit(X_fit, y_fit)
    return lower.predict(X_test), upper.predict(X_test)


def conformal_quantile(residuals, alpha=ALPHA):
    """(1 - alpha) quantile with the finite-sample correction of split conformal prediction."""
    residuals = np.sort(np.asarray(residuals))
    n = len(residuals)
    # k-th smallest error, k = ceil((n+1)(1-alpha)). The tiny tolerance stops floating point from
    # rounding e.g. 20 * 0.9 = 18.000000000000004 up to 19. With too few errors k > n: use the largest.
    k = min(int(np.ceil((n + 1) * (1 - alpha) - 1e-9)), n)
    return residuals[k - 1]


def split_conformal(X_train, y_train, X_cal, y_cal, X_test, alpha=ALPHA):
    model = make_model().fit(X_train, y_train)
    half_width = conformal_quantile(np.abs(y_cal - model.predict(X_cal)), alpha)
    point = model.predict(X_test)
    return point - half_width, point + half_width, point


@dataclass
class Ensemble:
    """A trained EnbPI bootstrap ensemble, ready to be turned into intervals in several ways."""
    point: np.ndarray        # ensemble-mean forecast for each test row
    oob_errors: np.ndarray   # actual - out-of-bag forecast, for training rows that have one (signed)
    oob_rows: np.ndarray     # which training rows those are (boolean mask over the training rows)


def enbpi_ensemble(X_fit, y_fit, X_test, n_models=20, seed=SEED):
    """Train the bootstrap ensemble once. X_fit/y_fit must be in time order. A different seed draws different
    bootstrap samples (used by the repeated-trials step to show how much results vary by chance)."""
    rng = np.random.default_rng(seed)
    y_fit = np.asarray(y_fit, float)
    n = len(y_fit)
    in_bag = np.zeros((n_models, n), bool)
    fit_pred = np.zeros((n_models, n))
    test_pred = np.zeros((n_models, len(X_test)))
    for b in range(n_models):
        rows = rng.integers(0, n, n)
        in_bag[b, rows] = True
        model = make_model(random_state=seed + b).fit(X_fit.iloc[rows], y_fit[rows])
        fit_pred[b] = model.predict(X_fit)
        test_pred[b] = model.predict(X_test)
    out_of_bag = ~in_bag
    usable = out_of_bag.any(axis=0)   # a row drawn into every bootstrap sample has no honest error
    oob_mean = (fit_pred * out_of_bag).sum(axis=0)[usable] / out_of_bag.sum(axis=0)[usable]
    return Ensemble(test_pred.mean(axis=0), y_fit[usable] - oob_mean, usable)


def _bounds(errors, alpha, asymmetric):
    """Offsets to add to the forecast: symmetric uses the size of past errors, asymmetric their sign too."""
    if asymmetric:
        return np.quantile(errors, alpha / 2), np.quantile(errors, 1 - alpha / 2)
    half = np.quantile(np.abs(errors), 1 - alpha)
    return -half, half


def enbpi_intervals(ens, y_test, test_dates, update_mask, alpha=ALPHA, fit_groups=None, test_groups=None,
                    asymmetric=False, window=None, min_group_errors=200):
    """EnbPI intervals for one-day-ahead forecasts.

    Rows of one day are calibrated before that day's actuals are seen; afterwards their errors enter the
    window and the oldest leave. update_mask marks test rows whose actual can be trusted (not censored):
    the rest are forecast but never used to update a window.

    fit_groups / test_groups (optional, e.g. "Chand Raat", "Normal"): one error window per group instead of
    a single pooled one, so a day type with larger errors gets wider ranges (Mondrian-style calibration).
    A group with fewer than min_group_errors errors so far borrows the pooled window.
    asymmetric: use the 5th/95th percentiles of signed errors, so a range can extend further on the side
    where misses actually happen (e.g. under-forecasts before Eid).
    window: errors kept per window; None keeps as many as the training period produced (as in the paper).
    """
    errors = ens.oob_errors
    pooled = deque(errors, maxlen=window or len(errors))
    windows = {}
    if fit_groups is not None:
        fit_groups = np.asarray(fit_groups)[ens.oob_rows]
        for g in np.unique(fit_groups):
            e = errors[fit_groups == g]
            windows[g] = deque(e, maxlen=window or max(len(e), min_group_errors))
    point = ens.point
    test_groups = np.full(len(point), "all") if test_groups is None else np.asarray(test_groups)
    lower, upper = np.empty(len(point)), np.empty(len(point))
    test_dates = np.asarray(test_dates)
    y_test, update_mask = np.asarray(y_test, float), np.asarray(update_mask, bool)
    for day in np.unique(test_dates):
        rows = np.flatnonzero(test_dates == day)
        for g in np.unique(test_groups[rows]):
            in_g = rows[test_groups[rows] == g]
            w = windows.get(g)
            source = w if w is not None and len(w) >= min_group_errors else pooled
            lo, hi = _bounds(np.fromiter(source, float), alpha, asymmetric)
            lower[in_g], upper[in_g] = point[in_g] + lo, point[in_g] + hi
        seen = rows[update_mask[rows]]
        new = y_test[seen] - point[seen]
        pooled.extend(new)
        if fit_groups is not None:
            for g in np.unique(test_groups[seen]):
                w = windows.setdefault(g, deque(maxlen=window or min_group_errors))
                w.extend(new[test_groups[seen] == g])
    return lower, upper, point


def aci_intervals(ens, y_test, test_dates, update_mask, alpha=ALPHA, gamma=0.005, window=None):
    """Adaptive conformal inference (ACI; Gibbs & Candes, NeurIPS 2021) on EnbPI's forecasts and error pool.

    Everything is as in plain EnbPI except the level used to read the range off the errors: after each day,
    level_alpha += gamma * (alpha - share of that day's actuals that fell outside). Misses make the next
    ranges wider, hits narrower, like a thermostat. Sharing EnbPI's forecasts and errors means any difference
    from EnbPI comes from this feedback alone. Censored days are forecast but never used as feedback.
    """
    errors = deque(np.abs(ens.oob_errors), maxlen=window or len(ens.oob_errors))
    point = ens.point
    lower, upper = np.empty(len(point)), np.empty(len(point))
    test_dates = np.asarray(test_dates)
    y_test, update_mask = np.asarray(y_test, float), np.asarray(update_mask, bool)
    level = alpha
    for day in np.unique(test_dates):
        rows = np.flatnonzero(test_dates == day)
        pool = np.fromiter(errors, float)
        if level <= 0:      # asking for more than 100%: the widest range past errors allow
            half = pool.max()
        elif level >= 1:    # asking for 0%: no range at all
            half = 0.0
        else:
            half = np.quantile(pool, 1 - level)
        lower[rows], upper[rows] = point[rows] - half, point[rows] + half
        seen = rows[update_mask[rows]]
        if len(seen):
            missed = (y_test[seen] < lower[seen]) | (y_test[seen] > upper[seen])
            level += gamma * (alpha - missed.mean())
            errors.extend(np.abs(y_test[seen] - point[seen]))
    return lower, upper, point


def enbpi(X_fit, y_fit, X_test, y_test, test_dates, update_mask, alpha=ALPHA, n_models=20, window=None):
    """Plain EnbPI as in the paper: one pooled window of absolute errors."""
    ens = enbpi_ensemble(X_fit, y_fit, X_test, n_models)
    return enbpi_intervals(ens, y_test, test_dates, update_mask, alpha, window=window)


# ==================================================================================================
# 2b. NeuralProphet as the forecaster inside EnbPI (optional: pip install neuralprophet, Python <= 3.12)
# ==================================================================================================
# EnbPI works with any forecasting model, so NeuralProphet can replace gradient boosting while the
# calibration above (daily window, day-type pools, asymmetric ranges) stays exactly the same. That makes
# the comparison fair: only the forecaster differs.
#
# One global NeuralProphet model serves all ATMs (one series per atm_id), predicting the same scaled
# target as gradient boosting (amount / previous-28-day average), so errors are on the same scale.
# Growth is off because the scaling already removes the level and its growth; weekly and yearly
# seasonality stay on. Everything known before the day starts (calendar, weather, recent history) is
# given as future regressors, the same information gradient boosting sees.
#
# NeuralProphet refuses a day listed twice for one ATM, so instead of bootstrap samples (drawn with
# repeats) each member trains on a random share of the days and is scored on the rest: the subsampling
# form of the ensemble, which gives the same out-of-sample errors EnbPI needs.
NEURAL_KEEP_SHARE = 0.6


def _neural_frame(rows, X, y):
    """NeuralProphet's input: ID, ds, y and numeric regressors (ATM-level text columns are left out:
    each ATM is its own series already)."""
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]   # yes/no flags are already 0/1
    df = X[numeric].astype(float).reset_index(drop=True)
    df.insert(0, "ID", rows["atm_id"].astype(str).to_numpy())
    df.insert(1, "ds", pd.to_datetime(rows["date"]).to_numpy())
    df.insert(2, "y", np.asarray(y, float))
    return df


def _neural_predict(model, df):
    """Forecast for each row of df, in df's own row order."""
    out = model.predict(df)
    return df[["ID", "ds"]].merge(out[["ID", "ds", "yhat1"]], on=["ID", "ds"], how="left")["yhat1"].to_numpy(float)


def neural_ensemble(fit_rows, X_fit, y_fit, test_rows, X_test, y_test, n_models=10, epochs=20, learning_rate=0.05,
                    seasonality="local", keep_share=NEURAL_KEEP_SHARE):
    """Train n_models NeuralProphet members on random day subsets; same Ensemble as enbpi_ensemble."""
    try:
        from neuralprophet import NeuralProphet, set_log_level, set_random_seed
    except ModuleNotFoundError as e:
        if e.name != "neuralprophet":   # installed, but one of its own packages is missing
            raise ImportError(f"NeuralProphet could not load: {e}") from e
        raise ImportError("NeuralProphet is not installed: pip install neuralprophet==0.8.0. "
                          "The other steps do not need it.") from e
    except ImportError as e:            # installed, but something inside it fails to load
        raise ImportError(f"NeuralProphet could not load: {e}") from e
    set_log_level("ERROR")
    # NeuralProphet 0.8 predates the installed pandas: its internal FutureWarnings are noise, not our problem
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"neuralprophet(\.|$)")
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    train = _neural_frame(fit_rows, X_fit, y_fit)
    test = _neural_frame(test_rows, X_test, y_test)
    # a regressor that never changes in training cannot be scaled and teaches nothing
    regressors = [c for c in train.columns[3:] if train[c].nunique(dropna=True) > 1]
    train, test = train[["ID", "ds", "y", *regressors]], test[["ID", "ds", "y", *regressors]]
    n = len(train)
    in_bag = np.random.default_rng(SEED).random((n_models, n)) < keep_share
    fit_pred, test_pred = np.zeros((n_models, n)), np.zeros((n_models, len(test)))
    for b in range(n_models):
        set_random_seed(SEED + b)
        # global_normalization: each input is scaled once across all ATMs, not per ATM. Per-ATM scaling fails
        # on inputs that never change within one ATM (its van schedule, or a rare flag such as election day
        # when this member's sample happens to miss it); the target is already on a common scale anyway.
        model = NeuralProphet(growth="off", yearly_seasonality=True, weekly_seasonality=True,
                              daily_seasonality=False, n_lags=0, epochs=epochs, global_normalization=True,
                              # a fixed learning rate skips NeuralProphet's learning-rate finder, which saves and
                              # reloads a checkpoint that PyTorch 2.6+ refuses to load safely (and it is faster)
                              learning_rate=learning_rate,
                              # "local": each ATM learns its own weekly and yearly pattern inside the one model,
                              # as at the bank; "global": all ATMs share one pattern
                              season_global_local=seasonality,
                              impute_missing=False, drop_missing=True)   # held-out days are left out, not filled in
        kept = train[in_bag[b]]
        used = [c for c in regressors if kept[c].nunique(dropna=True) > 1]   # an input constant in this sample teaches nothing
        for name in used:
            model.add_future_regressor(name)
        member = train[["ID", "ds", "y", *used]].copy()
        member.loc[~in_bag[b], "y"] = np.nan
        model.fit(member, freq="D", minimal=True)   # minimal: no progress bars, metrics or lightning_logs folder
        fit_pred[b] = _neural_predict(model, train[["ID", "ds", "y", *used]])
        test_pred[b] = _neural_predict(model, test[["ID", "ds", "y", *used]])
        print(f"  NeuralProphet member {b + 1}/{n_models} trained", flush=True)
    out_of_bag = ~in_bag
    usable = out_of_bag.any(axis=0)
    oob_mean = (fit_pred * out_of_bag).sum(axis=0)[usable] / out_of_bag.sum(axis=0)[usable]
    return Ensemble(test_pred.mean(axis=0), np.asarray(y_fit, float)[usable] - oob_mean, usable)


# ==================================================================================================
# 3. Scoring: did the ranges hold, and on which days
# ==================================================================================================
# Does each 90% range keep its promise, and where does it break?
#
# Coverage is measured only on uncensored days. When an ATM ran out of cash or went offline, the
# recorded withdrawals are lower than true demand, so "inside the range" would not mean the forecast
# was right.

def segments(df):
    """Named groups of test rows, each a boolean mask."""
    ev_fitr = df["days_to_eid_fitr"]
    event_day = (df["is_eid_fitr"] | df["is_eid_adha"] | df["is_chand_raat"] | df["is_ashura"]
                 | df["public_holiday"] | df["is_minority_festival"] | df["is_election"])
    weather = df["heat_day"] | df["heavy_rain"]
    return {
        "All days": np.ones(len(df), bool),
        "Normal days": ~(event_day | df["ramadan"] | weather | df["day_of_month"].le(3)),
        "Ramadan": df["ramadan"],
        "Last 3 days before Eid ul-Fitr": ev_fitr.between(-3, -1),
        "Chand Raat (both Eids)": df["is_chand_raat"],
        "Eid days (both Eids)": df["is_eid_fitr"] | df["is_eid_adha"],
        "Week before Eid ul-Adha": df["days_to_eid_adha"].between(-7, -1),
        "Salary days 1-3": df["day_of_month"].le(3),
        "Month end 27-31": df["day_of_month"].ge(27),
        "Public holidays": df["public_holiday"],
        "Heat days": df["heat_day"],
        "Heavy rain": df["heavy_rain"],
        "Weekends": df["is_weekend"],
    }


def interval_score(actual, lower, upper, alpha=0.10):
    """Winkler interval score: width, plus a penalty of 2/alpha times the miss distance when the actual
    falls outside. Lower is better; a method cannot win by being needlessly wide or by missing often."""
    below = np.maximum(lower - actual, 0)
    above = np.maximum(actual - upper, 0)
    return (upper - lower) + (2 / alpha) * (below + above)


def interval_table(pred, methods, groups):
    """One row per group x method: rows, coverage, mean width, mean interval score (PKR) and point
    error where available.

    pred columns: actual, censored, plus <method>_lower, <method>_upper and optionally <method>_point.
    """
    ok = ~pred["censored"].to_numpy(bool)
    actual = pred["actual"].to_numpy(float)
    rows = []
    for group, mask in groups.items():
        m = np.asarray(mask, bool) & ok
        if not m.any():
            continue
        for method in methods:
            lo, hi = pred[f"{method}_lower"].to_numpy()[m], pred[f"{method}_upper"].to_numpy()[m]
            row = {"group": group, "method": method, "rows": int(m.sum()),
                   "coverage": float(np.mean((actual[m] >= lo) & (actual[m] <= hi))),
                   "mean_width_pkr": float(np.mean(hi - lo)),
                   "interval_score_pkr": float(np.mean(interval_score(actual[m], lo, hi)))}
            if f"{method}_point" in pred:
                row["mae_pkr"] = float(np.mean(np.abs(actual[m] - pred[f"{method}_point"].to_numpy()[m])))
            rows.append(row)
    return pd.DataFrame(rows)


def point_errors(pred, columns):
    """MAE, WAPE and bias on uncensored days. WAPE (total error / total withdrawals) rather than MAPE,
    because some ATMs genuinely dispense nothing on some days (branch lobbies on Sundays)."""
    ok = ~pred["censored"].to_numpy(bool)
    actual = pred.loc[ok, "actual"].to_numpy(float)
    out = []
    for col in columns:
        diff = actual - pred.loc[ok, col].to_numpy(float)
        out.append({"forecast": col, "mae_pkr": np.abs(diff).mean(),
                    "wape_pct": 100 * np.abs(diff).sum() / actual.sum(),
                    "bias_pct": 100 * diff.sum() / actual.sum()})   # positive = forecasts too low
    return pd.DataFrame(out)


# ==================================================================================================
# 4. Hourly view and the 20:00 alert
# ==================================================================================================
# Hourly view: split each daily forecast into hours, and see when an ATM may run dry.
#
# A day's withdrawals follow a fairly stable shape per ATM (a branch lobby is busy in office hours, a
# market ATM late into the evening, everything shifts during Ramadan). The shape is learned from the
# training years as each hour's share of the day, per ATM, weekday and Ramadan/not. An hourly forecast
# is then the daily forecast (or its upper bound) times that share, so the daily ranges from steps 1-2
# carry straight through to hours.

VAN_HOUR = 10   # the cash-in-transit van refills at 10:00, before that hour's withdrawals


def hourly_shares(hourly, calendar, usable_days):
    """Share of the day's withdrawals in each hour, per ATM x Ramadan x weekday x hour (sums to 1).

    hourly: hourlyAtm rows for the training period; calendar: date -> ramadan; usable_days: (atm_id, date)
    pairs whose day was not censored, so an outage or empty ATM does not distort the shape.
    """
    h = hourly.merge(usable_days, on=["atm_id", "date"]).merge(calendar[["date", "ramadan"]], on="date")
    total = h.groupby(["atm_id", "date"], observed=True)["amount_dispensed_pkr"].transform("sum")
    h = h[total > 0].assign(share=h["amount_dispensed_pkr"] / total[total > 0],
                             day_of_week=h["date"].dt.day_of_week)
    keys = ["atm_id", "ramadan", "day_of_week"]
    shares = h.groupby(keys + ["hour"], observed=True)["share"].mean()
    shares = shares / shares.groupby(level=keys, observed=True).transform("sum")
    # every ATM gets all 24 hours (an hour never used in training gets share 0)
    full = pd.MultiIndex.from_product([shares.index.levels[0], [False, True], range(7), range(24)],
                                      names=keys + ["hour"])
    return shares.reindex(full, fill_value=0.0).rename("share")


def shares_for(days, shares):
    """24 shares per row of days (needs atm_id, ramadan, day_of_week): an array of shape (len(days), 24)."""
    idx = pd.MultiIndex.from_arrays([days["atm_id"].astype(str), days["ramadan"].astype(bool),
                                     days["day_of_week"].astype(int)])
    wide = shares.unstack("hour")
    wide.index = wide.index.set_levels(wide.index.levels[0].astype(str), level=0)
    out = wide.reindex(idx).to_numpy()
    if np.isnan(out).any():
        raise ValueError("some ATM / weekday / Ramadan combinations have no hourly profile")
    return out


def balance_at(opening, loaded, dispensed_by_hour, hour):
    """Cash in the machine at the start of `hour`: opening balance, plus the van's load if the van has
    been (it comes at VAN_HOUR), minus withdrawals in the earlier hours. dispensed_by_hour: (n, 24)."""
    spent = dispensed_by_hour[:, :hour].sum(axis=1)
    return np.asarray(opening, float) + (np.asarray(loaded, float) if hour > VAN_HOUR else 0.0) - spent


def overnight_need(upper_today, upper_tomorrow, shares_today, shares_tomorrow, from_hour=20):
    """Upper-bound demand from from_hour tonight until the van comes tomorrow at VAN_HOUR."""
    tonight = upper_today[:, None] * shares_today[:, from_hour:]
    morning = upper_tomorrow[:, None] * shares_tomorrow[:, :VAN_HOUR]
    return tonight.sum(axis=1) + morning.sum(axis=1)


def hours_until_empty(balance, upper_today, upper_tomorrow, shares_today, shares_tomorrow, from_hour=20):
    """Hours from from_hour until cumulative upper-bound demand passes the balance (NaN if it lasts until
    the van). Lets an alert say "may run dry by 03:00" instead of just "may run dry"."""
    path = np.hstack([upper_today[:, None] * shares_today[:, from_hour:],
                      upper_tomorrow[:, None] * shares_tomorrow[:, :VAN_HOUR]])
    over = np.cumsum(path, axis=1) > np.asarray(balance, float)[:, None]
    first = np.where(over.any(axis=1), over.argmax(axis=1), -1)
    return np.where(first >= 0, first + 1, np.nan)
