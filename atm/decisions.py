from dataclasses import dataclass

import numpy as np
import pandas as pd


# ==================================================================================================
# 1. Refill plans and the simulator that replays them (step 3)
# ==================================================================================================
# Refill policies and a daily cash simulator for backtesting them.
#
# The simulator replays one ATM's year day by day against true demand: each morning the policy may load
# cash (only on days the cash-in-transit van runs), then the day's demand is served up to the cash in the
# machine. It works at daily resolution, so it ignores when within the day the cash runs out; both
# policies are judged the same way, which is what a comparison needs.
#
# Two policies, with the same visit schedule so that only the loading decision differs:
#   * current: what the bank does today (and what generated the data) - on its schedule, every 1-3 days
#     depending on the ATM, fill the cassettes to capacity; top up early if cash falls below 15%; extra
#     visits on the two days before Eid.
#   * forecast: same schedule and pre-Eid visits, but load only enough to cover each day's forecast upper
#     bound until the next scheduled visit plus buffer_days spare days; top up early if this morning's cash
#     is below today's upper bound (the cash alert) instead of the fixed 15% rule.
# A first version that visited whenever cash dipped below one day's bound needed ~70% more visits and ran
# dry more often (a 90% bound is beaten about one day in twenty), so the schedule is kept fixed.

LOAD_ROUNDING_PKR = 100_000        # cash is loaded in whole bundles
EMERGENCY_SHARE = 0.15             # current policy: top up when below this share of capacity
MAX_LOOKAHEAD_DAYS = 7
BUFFER_DAYS = 0.5                  # forecast policy: spare days of cover beyond the next visit (default)


def van_runs(calendar):
    """True on days the cash-in-transit van can visit: not Sundays (except in the week before an Eid,
    when banks add runs), not bank holidays, not the first day of either Eid, not Ashura."""
    dow = calendar["date"].dt.day_of_week
    eid_week = calendar["days_to_eid_fitr"].between(-7, -1) | calendar["days_to_eid_adha"].between(-7, -1)
    blocked = ((dow == 6) & ~eid_week) | calendar["bank_holiday"] | calendar["is_ashura"] \
        | calendar["days_to_eid_fitr"].eq(0) | calendar["days_to_eid_adha"].eq(0)
    return ~blocked.to_numpy(bool)


def days_until(runs, t, at_least):
    """Days from t to the first day at least `at_least` days later on which the van runs."""
    k = at_least
    while t + k < len(runs) and not runs[t + k] and k < at_least + MAX_LOOKAHEAD_DAYS:
        k += 1
    return k


def cover_needed(upper_today, weekday_ratio, dow, cover_days):
    """Cash to hold this morning so it lasts cover_days days (a fraction counts part of the last day).

    Today uses today's forecast upper bound. Later days in the cover period use today's bound scaled by
    the ATM's weekday pattern (learned on training years), because their own forecasts would use
    actuals the planner does not have yet this morning.
    """
    day = lambda j: upper_today * weekday_ratio[(dow + j) % 7] / weekday_ratio[dow]
    whole = int(cover_days)
    total = sum(day(j) for j in range(whole))
    if cover_days > whole:
        total += (cover_days - whole) * day(whole)
    return total


@dataclass
class Atm:
    capacity: float
    cit_every_n_days: int
    opening_balance: float
    weekday_ratio: np.ndarray      # mean demand by weekday (Mon..Sun) relative to the ATM's average


def simulate(atm, demand, runs, dow, pre_eid, policy, upper=None, buffer_days=BUFFER_DAYS):
    """One ATM, one year. Returns a DataFrame with one row per day.

    demand: true demand per day (PKR); runs: van can visit; dow: weekday 0-6; pre_eid: the two days
    before an Eid; policy: "current" or "forecast"; upper: forecast upper bound per day (forecast policy);
    buffer_days: spare days of cover the forecast policy loads beyond the next scheduled visit.
    """
    n = len(demand)
    loaded, served, closing = np.zeros(n), np.zeros(n), np.zeros(n)
    visit = np.zeros(n, bool)
    balance = atm.opening_balance
    last_visit = -99
    for t in range(n):
        load = 0.0
        if runs[t]:
            due = (t - last_visit) >= atm.cit_every_n_days or pre_eid[t]
            if policy == "current":
                if due or balance < EMERGENCY_SHARE * atm.capacity:
                    load = atm.capacity - balance
            elif policy == "forecast":
                if due or balance < upper[t]:
                    cover = days_until(runs, t, atm.cit_every_n_days) + buffer_days
                    need = cover_needed(upper[t], atm.weekday_ratio, dow[t], cover)
                    target = min(atm.capacity, np.ceil(need / LOAD_ROUNDING_PKR) * LOAD_ROUNDING_PKR)
                    load = max(target - balance, 0.0)
            else:
                raise ValueError(f"unknown policy {policy!r}")
            if load > 0:
                visit[t], last_visit = True, t
        balance += load
        served[t] = min(demand[t], balance)
        balance -= served[t]
        loaded[t], closing[t] = load, balance
    return pd.DataFrame({"loaded": loaded, "visit": visit, "demand": demand, "served": served,
                         "unmet": demand - served, "closing": closing})


def summarise(sim, cost_of_cash_annual, cost_per_visit):
    """Totals for a set of simulated ATM-days (any grouping)."""
    demand = sim["demand"].sum()
    return pd.Series({
        "cit_visits": int(sim["visit"].sum()),
        "cash_out_days": int((sim["unmet"] > 0).sum()),
        "unmet_demand_pkr": sim["unmet"].sum(),
        "unmet_share_pct": 100 * sim["unmet"].sum() / demand,
        "avg_idle_cash_pkr": sim["closing"].mean(),
        "idle_cash_cost_pkr": sim["closing"].sum() * cost_of_cash_annual / 365,
        "visit_cost_pkr": sim["visit"].sum() * cost_per_visit,
    })


# ==================================================================================================
# 2. Alerts: cash warnings, how good they are, unusual days, demand class (steps 3-4)
# ==================================================================================================
# Operational flags from the forecast ranges: cash alerts, anomalies and demand classes.

def cash_alerts(available, upper):
    """Alert when the cash available for the day (opening balance plus today's load) is below the
    forecast upper bound: the ATM may run dry before the next visit."""
    return np.asarray(available, float) < np.asarray(upper, float)


def alert_quality(alert, cash_out):
    """How well alerts anticipated real cash-outs: precision (alerts that came true) and recall
    (cash-outs that were alerted)."""
    alert, cash_out = np.asarray(alert, bool), np.asarray(cash_out, bool)
    hits = np.sum(alert & cash_out)
    return pd.Series({"alerts": int(alert.sum()), "cash_outs": int(cash_out.sum()), "alerted_cash_outs": int(hits),
                      "precision": hits / max(alert.sum(), 1), "recall": hits / max(cash_out.sum(), 1)})


def anomalies(actual, lower, upper, censored):
    """Label each day: above / below the 90% range, censored (ATM empty or offline, so the actual is
    not real demand), or normal. About 10% of days fall outside a 90% range by design; an ATM that does
    so far more often deserves a look."""
    actual, lower, upper = (np.asarray(x, float) for x in (actual, lower, upper))
    return np.select([np.asarray(censored, bool), actual > upper, actual < lower],
                     ["Censored", "Above range", "Below range"], "Within range")


def demand_class(point, level, high=1.25, low=0.75):
    """Day-level demand class: forecast relative to the ATM's recent 28-day average."""
    ratio = np.asarray(point, float) / np.asarray(level, float)
    return np.select([ratio >= high, ratio <= low], ["High", "Low"], "Normal")
