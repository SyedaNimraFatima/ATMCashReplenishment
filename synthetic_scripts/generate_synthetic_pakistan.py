import argparse
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 2026
START, END = "2023-01-01", "2025-12-31"

SETTINGS = {
    "annual_growth": 0.08,
    "level_pkr_per_day": {"High": 3_000_000, "Medium": 1_500_000, "Low": 650_000},
    "capacity_cover_factor": 1.7,   # capacity = base daily level x (days between CIT visits + 1) x factor
    "cit_every_n_days": {"High": 1, "Medium": 2, "Low": 3},
    "emergency_refill_below_share": 0.15,
    "city_level": {"Karachi": 1.10, "Lahore": 1.05, "Islamabad": 1.15, "Rawalpindi": 0.95,
                   "Faisalabad": 0.90, "Multan": 0.85, "Peshawar": 0.90, "Quetta": 0.80},
    "loc_level": {"Commercial Market": 1.10, "Shopping Mall": 1.20, "Office District": 1.00,
                  "Residential": 0.90, "Bank Branch Lobby": 0.80, "University": 0.70,
                  "Hospital": 0.85, "Airport/Railway": 1.10, "Fuel Station": 0.75},
    # Mon..Sun
    "weekday_by_loc": {
        "Commercial Market": [1.00, 0.97, 0.97, 1.00, 1.05, 1.12, 1.08],
        "Shopping Mall":     [0.92, 0.90, 0.92, 0.97, 1.05, 1.20, 1.25],
        "Office District":   [1.10, 1.06, 1.05, 1.05, 1.00, 0.70, 0.50],
        "Residential":       [0.97, 0.95, 0.95, 0.98, 1.03, 1.07, 1.06],
        "Bank Branch Lobby": [1.20, 1.15, 1.15, 1.15, 1.10, 0.25, 0.10],
        "University":        [1.15, 1.12, 1.12, 1.10, 0.95, 0.55, 0.40],
        "Hospital":          [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
        "Airport/Railway":   [0.95, 0.92, 0.92, 0.98, 1.10, 1.03, 1.10],
        "Fuel Station":      [0.95, 0.93, 0.93, 0.97, 1.05, 1.12, 1.15],
    },
    "salary_uplift": {"1-3": 0.30, "4-7": 0.20, "8-10": 0.10, "27-31": 0.12},
    "wedding_season_uplift": 0.06,            # Nov-Feb
    "university_summer_factor": 0.50,          # Jun-Aug
    "ramadan_uplift": 0.08, "ramadan_last10_uplift": 0.25,
    "pre_eid_fitr_uplift": {"-3": 0.50, "-2": 0.70, "-1": 0.90},   # -1 = Chand Raat
    "eid_fitr_days": {"1": -0.35, "2": -0.20, "3": -0.10},
    "pre_eid_adha_uplift": {"-7..-4": 0.20, "-3": 0.45, "-2": 0.60, "-1": 0.70},
    "eid_adha_days": {"1": -0.40, "2": -0.25, "3": -0.10},
    "ashura_day_effect": -0.25, "pre_ashura_uplift": 0.10,
    "national_holiday_effect": -0.15, "pre_national_holiday_uplift": 0.10,
    "minority_pre3_uplift": 0.15, "minority_day_effect": -0.05,
    "minority_weight": {  # share of effect by city (community size)
        "Christmas": {"Karachi": .6, "Lahore": .6, "Islamabad": .4, "Rawalpindi": .4, "Faisalabad": .5,
                      "Multan": .3, "Peshawar": .3, "Quetta": .2},
        "Easter":    {"Karachi": .4, "Lahore": .4, "Islamabad": .3, "Rawalpindi": .3, "Faisalabad": .3,
                      "Multan": .2, "Peshawar": .2, "Quetta": .1},
        "Holi":      {"Karachi": .7, "Lahore": .2, "Islamabad": .1, "Rawalpindi": .1, "Faisalabad": .1,
                      "Multan": .2, "Peshawar": .1, "Quetta": .2},
        "Diwali":    {"Karachi": .7, "Lahore": .2, "Islamabad": .1, "Rawalpindi": .1, "Faisalabad": .1,
                      "Multan": .2, "Peshawar": .1, "Quetta": .2}},
    "event_sensitivity_by_loc": {"Commercial Market": 1.30, "Shopping Mall": 1.30, "Office District": 0.80,
                                 "Residential": 1.00, "Bank Branch Lobby": 0.90, "University": 0.60,
                                 "Hospital": 0.50, "Airport/Railway": 1.10, "Fuel Station": 1.00},
    "salary_sensitivity_by_loc": {"Commercial Market": 1.0, "Shopping Mall": 1.0, "Office District": 1.3,
                                  "Residential": 1.2, "Bank Branch Lobby": 1.2, "University": 0.6,
                                  "Hospital": 0.7, "Airport/Railway": 0.8, "Fuel Station": 0.9},
    "heat_rule": "apparent_temperature_max >= city 95th percentile AND temperature_2m_max >= 38 C",
    "heat_effect": -0.12, "heat_effect_residential": -0.05,
    "rain_heavy_mm": 20, "rain_heavy_effect": -0.25,
    "rain_extreme_mm": 50, "rain_extreme_effect": -0.40, "rain_next_day_catchup": 0.15,
    "outage_prob_per_day": 0.015, "outage_mult_heavy_rain": 3.0, "outage_mult_heat": 2.0,
    "long_outage_prob_per_day": 0.0015,
    "avg_ticket_pkr": {"Karachi": 11000, "Lahore": 10500, "Islamabad": 13000, "Rawalpindi": 10000,
                       "Faisalabad": 9000, "Multan": 8500, "Peshawar": 9500, "Quetta": 9000},
    "credit_share": {"Karachi": .07, "Lahore": .06, "Islamabad": .09, "Rawalpindi": .05,
                     "Faisalabad": .03, "Multan": .03, "Peshawar": .03, "Quetta": .02},
    "election_2024_effect": -0.30,
    "withdrawal_amounts": "multiples of 500, max 25,000 per transaction; mean tilted to avg_ticket_pkr",
    "customer_decline_rates": {"51 Insufficient funds": 0.015, "55 Incorrect PIN": 0.008, "61 Exceeds limit": 0.003},
    "debit_networks": {"Visa": .40, "Mastercard": .30, "PayPak": .22, "UnionPay": .08},
    "credit_networks": {"Visa": .55, "Mastercard": .45},
}

CITIES = {  # ATM count, lat, lon, areas
    "Karachi":    (28, 24.86, 67.01, ["Saddar", "Clifton", "DHA", "Gulshan-e-Iqbal", "Gulistan-e-Jauhar",
                                       "North Nazimabad", "Korangi", "Tariq Road", "PECHS", "Bahadurabad",
                                       "Malir", "Orangi Town", "Shahrah-e-Faisal", "Jinnah Airport"]),
    "Lahore":     (22, 31.55, 74.34, ["Gulberg", "DHA", "Johar Town", "Model Town", "Anarkali", "Mall Road",
                                       "Iqbal Town", "Bahria Town", "Liberty Market", "Cantt", "Shadman",
                                       "Allama Iqbal Airport"]),
    "Islamabad":  (12, 33.68, 73.05, ["Blue Area", "F-6", "F-7 Jinnah Super", "F-10", "G-9", "I-8", "E-11",
                                       "G-11", "Islamabad Airport"]),
    "Rawalpindi": (10, 33.60, 73.04, ["Saddar", "Commercial Market", "Bahria Town", "Chaklala",
                                       "Satellite Town", "Raja Bazar"]),
    "Faisalabad": (10, 31.42, 73.08, ["D Ground", "Clock Tower", "Madina Town", "Peoples Colony", "Susan Road",
                                       "Ghulam Muhammadabad"]),
    "Multan":     (10, 30.20, 71.47, ["Cantt", "Gulgasht", "Bosan Road", "Hussain Agahi", "Shah Rukn-e-Alam"]),
    "Peshawar":   (10, 34.01, 71.58, ["University Town", "Hayatabad", "Saddar", "Qissa Khwani", "Ring Road"]),
    "Quetta":     (8, 30.18, 66.99, ["Jinnah Road", "Satellite Town", "Cantt", "Prince Road"]),
}
CITY_CODE = {"Karachi": "KHI", "Lahore": "LHR", "Islamabad": "ISB", "Rawalpindi": "RWP",
             "Faisalabad": "FSD", "Multan": "MUX", "Peshawar": "PEW", "Quetta": "UET"}
LOC_TYPES = list(SETTINGS["loc_level"])

# Withdrawal amounts: multiples of PKR 500 up to the per-transaction limit, people prefer round figures
AMOUNT_VALUES = np.arange(500, 25_001, 500)
_POPULAR = {500: 2, 1000: 8, 2000: 10, 3000: 6, 4000: 3, 5000: 18, 6000: 2, 7000: 2, 8000: 3, 10000: 20,
            12000: 1, 15000: 8, 20000: 10, 25000: 8}
_BASE = np.array([_POPULAR.get(v, 0) for v in AMOUNT_VALUES], float)
_BASE = 0.95 * _BASE / _BASE.sum() + 0.05 / len(AMOUNT_VALUES)


def ticket_pmf(target_mean):
    #Tilt the base amount distribution so its mean equals target_mean
    lo, hi = -3.0, 3.0
    for _ in range(60):
        th = (lo + hi) / 2
        p = _BASE * (AMOUNT_VALUES / 10000.0) ** th
        p /= p.sum()
        if (AMOUNT_VALUES * p).sum() < target_mean:
            lo = th
        else:
            hi = th
    return p


RESPONSE = {0: ("00", "Approved"), 1: ("51", "Insufficient funds"), 2: ("55", "Incorrect PIN"),
            3: ("61", "Exceeds daily withdrawal limit"), 4: ("C1", "Amount not available in ATM")}
NETWORKS_DEBIT = ["Visa", "Mastercard", "PayPak", "UnionPay"]
NETWORKS_CREDIT = ["Visa", "Mastercard"]
LOC_MIX = [0.22, 0.10, 0.12, 0.20, 0.12, 0.05, 0.07, 0.04, 0.08]

# Pakistan calendar 2023-2025 (Cabinet Division notifications; Islamic dates as observed in Pakistan)
ISLAMIC = {
    2023: {"ramadan_start": "2023-03-24", "eid_fitr": "2023-04-22", "eid_adha": "2023-06-29",
           "ashura": ["2023-07-28", "2023-07-29"], "milad": "2023-09-29"},
    2024: {"ramadan_start": "2024-03-12", "eid_fitr": "2024-04-10", "eid_adha": "2024-06-17",
           "ashura": ["2024-07-16", "2024-07-17"], "milad": "2024-09-17"},
    2025: {"ramadan_start": "2025-03-02", "eid_fitr": "2025-03-31", "eid_adha": "2025-06-07",
           "ashura": ["2025-07-05", "2025-07-06"], "milad": "2025-09-06"},
}
NATIONAL = {"Kashmir Day": "02-05", "Pakistan Day": "03-23", "Labour Day": "05-01",
            "Independence Day": "08-14", "Iqbal Day": "11-09", "Quaid-e-Azam Day": "12-25"}
YOUM_E_TAKBEER = ["2024-05-28", "2025-05-28"]
BANK_HOLIDAYS = ["01-01", "07-01"]  # banks closed to public
MINORITY = {"Holi": ["2023-03-08", "2024-03-25", "2025-03-14"],
            "Diwali": ["2023-11-12", "2024-10-31", "2025-10-20"],
            "Easter": ["2023-04-09", "2024-03-31", "2025-04-20"],
            "Christmas": ["2023-12-25", "2024-12-25", "2025-12-25"]}
ELECTION = "2024-02-08"
UK_HOLIDAYS = pd.to_datetime(["1996-04-05", "1996-04-08", "1996-05-06", "1996-05-27", "1996-08-26",
                              "1996-12-25", "1996-12-26", "1997-01-01", "1997-03-28", "1997-03-31",
                              "1997-05-05", "1997-05-26", "1997-08-25", "1997-12-25", "1997-12-26",
                              "1998-01-01", "1998-04-10", "1998-04-13", "1998-05-04"])


def build_calendar(dates):
    cal = pd.DataFrame({"date": dates})
    d = cal["date"]
    cal["year"], cal["month"], cal["day"] = d.dt.year, d.dt.month, d.dt.day
    cal["weekday"] = d.dt.day_name()
    cal["is_weekend"] = d.dt.day_of_week >= 5
    cal["is_month_start"], cal["is_month_end"] = d.dt.is_month_start, d.dt.is_month_end
    cal["salary_window"] = np.select([cal.day <= 3, cal.day <= 7, cal.day <= 10, cal.day >= 27],
                                     ["1-3", "4-7", "8-10", "27-31"], "")
    cal["event"] = ""
    cal["public_holiday"] = False
    cal["bank_holiday"] = False
    cal["ramadan"] = False
    cal["ramadan_day"] = 0
    cal["days_to_eid_fitr"] = np.nan
    cal["days_to_eid_adha"] = np.nan
    idx = pd.Series(cal.index, index=cal["date"])

    def mark(date, label, public=False):
        date = pd.Timestamp(date)
        if date in idx.index:
            i = idx[date]
            cal.at[i, "event"] = (cal.at[i, "event"] + "; " if cal.at[i, "event"] else "") + label
            if public:
                cal.at[i, "public_holiday"] = True

    for y, ev in ISLAMIC.items():
        rs, ef, ea = map(pd.Timestamp, (ev["ramadan_start"], ev["eid_fitr"], ev["eid_adha"]))
        m = (cal.date >= rs) & (cal.date < ef)
        cal.loc[m, "ramadan"] = True
        cal.loc[m, "ramadan_day"] = (cal.loc[m, "date"] - rs).dt.days + 1
        mark(rs, "Ramadan starts")
        mark(ef - pd.Timedelta(days=1), "Chand Raat (Eid ul-Fitr)")
        for k in range(3):
            mark(ef + pd.Timedelta(days=k), f"Eid ul-Fitr day {k+1}", public=True)
        mark(ea - pd.Timedelta(days=1), "Chand Raat / Arafah (Eid ul-Adha)")
        for k in range(3):
            mark(ea + pd.Timedelta(days=k), f"Eid ul-Adha day {k+1}", public=True)
        for k, a in enumerate(ev["ashura"]):
            mark(a, f"Ashura ({9+k} Muharram)", public=True)
        mark(ev["milad"], "Eid Milad-un-Nabi", public=True)
        for col, e in (("days_to_eid_fitr", ef), ("days_to_eid_adha", ea)):
            dd = (cal.date - e).dt.days
            w = dd.between(-30, 5)
            cal.loc[w, col] = dd[w]
        for name, md in NATIONAL.items():
            mark(f"{y}-{md}", name, public=True)
        for md in BANK_HOLIDAYS:
            date = pd.Timestamp(f"{y}-{md}")
            if date in idx.index:
                cal.at[idx[date], "bank_holiday"] = True
                mark(date, "Bank holiday (closed to public)")
    for dt in YOUM_E_TAKBEER:
        mark(dt, "Youm-e-Takbeer", public=True)
    for fest, ds in MINORITY.items():
        for dt in ds:
            mark(dt, fest, public=(fest == "Christmas"))
    mark(ELECTION, "General Election 2024", public=True)
    cal["wedding_season"] = cal.month.isin([11, 12, 1, 2])
    return cal


def event_multipliers(cal, city, loc):
    """Daily multiplicative effect of calendar events for one ATM."""
    S = SETTINGS
    n = len(cal)
    sens = S["event_sensitivity_by_loc"][loc]
    eff = np.zeros(n)  # additive % that is then scaled by sensitivity
    eff += np.where(cal.ramadan, S["ramadan_uplift"], 0)
    eff += np.where(cal.ramadan_day >= 20, S["ramadan_last10_uplift"] - S["ramadan_uplift"], 0)
    df_ = cal.days_to_eid_fitr.values
    for k, v in S["pre_eid_fitr_uplift"].items():
        eff += np.where(df_ == int(k), v, 0)
    for k, v in S["eid_fitr_days"].items():
        eff += np.where(df_ == int(k) - 1, v, 0)
    da = cal.days_to_eid_adha.values
    eff += np.where((da >= -7) & (da <= -4), S["pre_eid_adha_uplift"]["-7..-4"], 0)
    for k in ("-3", "-2", "-1"):
        eff += np.where(da == int(k), S["pre_eid_adha_uplift"][k], 0)
    for k, v in S["eid_adha_days"].items():
        eff += np.where(da == int(k) - 1, v, 0)
    ev = cal.event.values
    has = lambda s: np.array([s in e for e in ev])
    ash = has("Ashura")
    eff += np.where(ash, S["ashura_day_effect"], 0)
    eff += np.where(np.roll(ash, -1) & ~ash, S["pre_ashura_uplift"], 0)
    nat = np.zeros(n, bool)
    for name in list(NATIONAL) + ["Youm-e-Takbeer", "Eid Milad-un-Nabi"]:
        nat |= has(name)
    eff += np.where(nat, S["national_holiday_effect"], 0)
    eff += np.where(np.roll(nat, -1) & ~nat, S["pre_national_holiday_uplift"], 0)
    for fest in MINORITY:
        w = S["minority_weight"][fest][city]
        day = has(fest)
        pre = np.zeros(n, bool)
        for s in (1, 2, 3):
            pre |= np.roll(day, -s)
        eff += np.where(pre & ~day, S["minority_pre3_uplift"] * w, 0)
        eff += np.where(day, S["minority_day_effect"] * w, 0)
    elec = has("General Election")
    eff += np.where(elec, S["election_2024_effect"], 0)
    eff += np.where(np.roll(elec, -1), 0.15, 0)
    return np.clip(1 + eff * sens, 0.2, None)


def nn5_textures(nn5, n_days, rng):
    """Day-to-day irregularity of each NN5 series with its UK weekly/holiday structure removed."""
    dates = pd.date_range("1996-03-18", periods=nn5.shape[1], freq="D")
    dow = dates.day_of_week
    near_hol = np.zeros(len(dates), bool)
    for h in UK_HOLIDAYS:
        near_hol |= np.abs((dates - h).days) <= 3
    near_hol |= ((dates.month == 12) & (dates.day >= 20)) | ((dates.month == 1) & (dates.day <= 3))
    out = []
    for row in nn5:
        x = row / row.mean()
        prof = np.array([x[dow == k].mean() for k in range(7)])
        y = x / prof[dow]
        smooth = pd.Series(y).rolling(28, center=True, min_periods=7).median().values
        r = np.clip(y / smooth, 0.35, 2.2)
        valid = ~near_hol
        starts = [s for s in range(0, len(r) - 14) if valid[s:s + 14].all()]
        blocks = []
        while sum(len(b) for b in blocks) < n_days:
            s = rng.choice(starts)
            blocks.append(r[s:s + 14])
        tex = np.concatenate(blocks)[:n_days]
        out.append(tex / tex.mean())
    return np.array(out)


def heat_rain_flags(weather):
    w = weather.copy()
    p95 = w.groupby("city").apparent_temperature_max.transform(lambda s: s.quantile(0.95))
    w["heat_day"] = (w.apparent_temperature_max >= p95) & (w.temperature_2m_max >= 38)
    w["heavy_rain"] = w.precipitation_sum >= SETTINGS["rain_heavy_mm"]
    w["extreme_rain"] = w.precipitation_sum >= SETTINGS["rain_extreme_mm"]
    return w


def weather_multiplier(w_city, loc):
    S = SETTINGS
    heat = S["heat_effect_residential"] if loc in ("Residential", "Hospital") else S["heat_effect"]
    m = np.ones(len(w_city))
    m *= np.where(w_city.heat_day, 1 + heat, 1)
    m *= np.where(w_city.extreme_rain, 1 + S["rain_extreme_effect"],
                  np.where(w_city.heavy_rain, 1 + S["rain_heavy_effect"], 1))
    prev = np.roll(w_city.heavy_rain.values, 1); prev[0] = False
    m *= np.where(prev & ~w_city.heavy_rain.values, 1 + S["rain_next_day_catchup"], 1)
    return m


def hourly_profiles(spar_dh, pk_loc, cal_day, rng):
    """24-hour weight per day (n_days x 24) from a Spar Nord ATM profile + Pakistan adjustments."""
    S = spar_dh  # 7 x 24, rows Mon..Sun, each row sums to 1
    dow = cal_day.date.dt.day_of_week.values
    P = S[dow].copy()
    if pk_loc in ("Commercial Market", "Shopping Mall", "Fuel Station", "Airport/Railway"):
        P[:, 20:24] *= 1.5
        P[:, 0:2] *= 1.3
    if pk_loc != "Bank Branch Lobby":
        P[:, 17:22] *= 1.25
    fri = dow == 4
    P[fri, 13] *= 0.5
    ram = cal_day.ramadan.values
    P[ram, 6:11] *= 0.7
    P[ram, 17:20] *= 0.45
    P[ram, 21:24] *= 1.5
    P[ram, 0:4] *= 2.0
    chand = cal_day.event.str.contains("Chand Raat").values
    P[chand, 20:24] *= 2.0
    P[chand, 0:3] *= 2.0
    P /= P.sum(axis=1, keepdims=True)
    noise = rng.gamma(6.0, 1 / 6.0, size=P.shape)
    P = P * noise
    return P / P.sum(axis=1, keepdims=True)


def simulate(in_dir):
    rng = np.random.default_rng(SEED)
    in_dir = Path(in_dir)
    dates = pd.date_range(START, END, freq="D")
    n_days = len(dates)
    cal = build_calendar(dates)

    weather = pd.read_csv(in_dir / "weather_pk_2023_2025.csv", parse_dates=["date"])
    weather = heat_rain_flags(weather)

    nn5_path = in_dir / "Fixed_nn5.xlsx"
    if not nn5_path.exists():
        nn5_path = in_dir.parent / "Fixed_nn5.xlsx"
    nn5 = pd.read_excel(nn5_path, header=None).values
    spar_meta = pd.read_csv(in_dir / "spar_atm_meta.csv")
    spar_dh = pd.read_csv(in_dir / "spar_atm_dow_hour.csv")

    # ---------- ATM master ----------
    n_atm = sum(v[0] for v in CITIES.values())
    nn5_pick = rng.choice(len(nn5), n_atm, replace=False)
    nn5_size = nn5.mean(axis=1)[nn5_pick]
    tier = pd.qcut(pd.Series(nn5_size).rank(method="first"), [0, .35, .75, 1.0],
                   labels=["Low", "Medium", "High"]).astype(str).values
    rel_in_tier = nn5_size / pd.Series(nn5_size).groupby(tier).transform("mean").values
    rows = []
    k = 0
    for city, (cnt, lat, lon, areas) in CITIES.items():
        for j in range(cnt):
            area = areas[j % len(areas)]
            if "Airport" in area:
                loc = "Airport/Railway"
            else:
                loc = rng.choice(LOC_TYPES, p=LOC_MIX)
                if loc == "Airport/Railway":
                    loc = "Commercial Market"
            rows.append(dict(atm_id=f"{CITY_CODE[city]}-{j+1:03d}", city=city, area=area, location_type=loc,
                             latitude=round(lat + rng.normal(0, 0.03), 5),
                             longitude=round(lon + rng.normal(0, 0.03), 5)))
            k += 1
    atm = pd.DataFrame(rows)
    atm["demand_tier"] = tier
    atm["cit_every_n_days"] = atm.demand_tier.map(SETTINGS["cit_every_n_days"])
    atm["manufacturer"] = rng.choice(["NCR", "Diebold Nixdorf", "GRG Banking", "Hyosung"], n_atm,
                                     p=[.35, .3, .2, .15])
    atm["install_year"] = rng.integers(2012, 2022, n_atm)
    atm["base_nn5_series"] = nn5_pick + 1
    # Spar Nord profile: branch lobbies take 'Intern' (branch-hours) ATMs, others the rest
    good = spar_meta[(spar_meta.days >= 200) & (spar_meta.n >= 3000)]
    intern_ids = good[good.intern].atm_id.values
    open_ids = good[~good.intern].atm_id.values
    atm["base_spar_atm"] = [int(rng.choice(intern_ids if l == "Bank Branch Lobby" else open_ids))
                            for l in atm.location_type]
    onus = spar_meta.set_index("atm_id").onus
    atm["onus_share"] = (atm.base_spar_atm.map(onus) * 0.8).round(3)
    level = (atm.demand_tier.map(SETTINGS["level_pkr_per_day"]) * atm.city.map(SETTINGS["city_level"])
             * atm.location_type.map(SETTINGS["loc_level"]) * rel_in_tier)
    atm["base_level_pkr"] = level.round(-3).astype(int)
    cap = atm.base_level_pkr * (atm.cit_every_n_days + 1) * SETTINGS["capacity_cover_factor"]
    atm["capacity_pkr"] = (np.clip(np.round(cap / 500_000) * 500_000, 1_500_000, 12_000_000)).astype(int)

    # Spar profiles as 7x24 arrays
    prof = {}
    for a, g in spar_dh.groupby("atm_id"):
        M = np.zeros((7, 24))
        M[g.dow.values, g.hour.values] = g.n.values
        intern = bool(spar_meta.set_index("atm_id").intern[a])
        if not intern:
            M += M.sum() * 0.0004
        M = np.where(M.sum(1, keepdims=True) > 0, M / np.maximum(M.sum(1, keepdims=True), 1e-9), 1 / 24)
        prof[a] = M

    tex = nn5_textures(nn5[nn5_pick], n_days, rng)

    t_years = np.arange(n_days) / 365.25
    dow = dates.day_of_week.values
    month = dates.month.values

    daily_truth, daily_rep, hourly_frames, refills, txn_parts = [], [], [], [], []
    # CIT does not run on Sundays, bank holidays, Eid day 1 or 10 Muharram; before each Eid every ATM is
    # topped up on the two preceding days (the usual pre-Eid loading)
    cit_blocked = (cal.event.str.contains("Eid ul-Fitr day 1|Eid ul-Adha day 1|Ashura \\(10", regex=True)
                   | (dow == 6) | cal.bank_holiday).values
    pre_eid = (cal.days_to_eid_fitr.isin([-2, -1]) | cal.days_to_eid_adha.isin([-2, -1])).values
    eid_week = (cal.days_to_eid_fitr.between(-7, -1) | cal.days_to_eid_adha.between(-7, -1)).values
    cit_blocked = cit_blocked & ~(eid_week & (dow == 6))   # extra Sunday CIT runs in the week before Eid

    for i, a in atm.iterrows():
        S = SETTINGS
        loc, city = a.location_type, a.city
        w_city = weather[weather.city == city].set_index("date").reindex(dates)
        trend = (1 + S["annual_growth"]) ** t_years
        wk = np.array(S["weekday_by_loc"][loc])[dow]
        sal = cal.salary_window.map({k: v for k, v in S["salary_uplift"].items()}).fillna(0).values
        sal = 1 + sal * S["salary_sensitivity_by_loc"][loc]
        season = np.where(cal.wedding_season, 1 + S["wedding_season_uplift"], 1.0)
        if loc == "University":
            season = season * np.where(np.isin(month, [6, 7, 8]), S["university_summer_factor"], 1)
        evm = event_multipliers(cal, city, loc)
        wm = weather_multiplier(w_city, loc)
        demand = a.base_level_pkr * trend * wk * sal * season * evm * wm * tex[i]
        demand = np.maximum(demand, 0)

        # outages (days with an offline window)
        p_out = S["outage_prob_per_day"] * np.where(w_city.heavy_rain, S["outage_mult_heavy_rain"], 1) \
            * np.where(w_city.heat_day, S["outage_mult_heat"], 1)
        out_day = rng.random(n_days) < p_out
        offline = np.zeros((n_days, 24), bool)
        for d in np.where(out_day)[0]:
            s = rng.integers(0, 24); L = rng.integers(2, 9)
            for h in range(s, s + L):
                dd, hh = d + h // 24, h % 24
                if dd < n_days:
                    offline[dd, hh] = True
        for d in np.where(rng.random(n_days) < S["long_outage_prob_per_day"])[0]:
            offline[d:d + rng.integers(1, 4)] = True

        # hourly demand -> individual withdrawal attempts
        P = hourly_profiles(prof[a.base_spar_atm], loc, cal, rng)
        Hd = demand[:, None] * P
        target_ticket = S["avg_ticket_pkr"][city] * (1.15 if loc in ("Shopping Mall", "Airport/Railway") else 1.0)
        p_amt = ticket_pmf(target_ticket)
        ticket = float((AMOUNT_VALUES * p_amt).sum())
        n_att = rng.poisson(Hd / ticket).ravel()
        flat = np.repeat(np.arange(n_days * 24), n_att)
        N = len(flat)
        sec = rng.integers(0, 3600, N)
        order = np.argsort(flat * 3600 + sec, kind="stable")
        flat, sec = flat[order], sec[order]
        amt = rng.choice(AMOUNT_VALUES, N, p=p_amt)
        onus_f = rng.random(N) < a.onus_share
        credit_f = rng.random(N) < S["credit_share"][city]
        net = np.where(credit_f, rng.choice([0, 1], N, p=[.55, .45]),
                       rng.choice([0, 1, 2, 3], N, p=[.40, .30, .22, .08]))
        r = rng.random(N)
        cust = np.select([r < .015, r < .023, r < .026], [1, 2, 3], 0)   # 51 funds, 55 PIN, 61 limit
        off_f = offline.ravel()[flat]

        # cash simulation, one withdrawal at a time
        cap = a.capacity_pkr
        bal = int(round(cap * rng.uniform(0.5, 1.0) / 1000) * 1000)
        resp = np.zeros(N, np.int8)
        cashout_h = np.zeros(n_days * 24, bool)
        open_bal = np.zeros(n_days); loaded = np.zeros(n_days); close_bal = np.zeros(n_days)
        day_start = np.searchsorted(flat, np.arange(n_days) * 24)
        ten = np.searchsorted(flat, np.arange(n_days) * 24 + 10)
        day_end = np.append(day_start[1:], N)
        amt_l, off_l, cust_l, flat_l = amt.tolist(), off_f.tolist(), cust.tolist(), flat.tolist()
        EMPTY = 1000
        empty, empty_from = False, 0
        last_cit = -99

        def run(lo, hi, bal, empty, empty_from):
            for j in range(lo, hi):
                if off_l[j]:
                    resp[j] = -1; continue
                if empty:
                    resp[j] = -2; continue
                c = cust_l[j]
                if c:
                    resp[j] = c; continue
                x = amt_l[j]
                if x <= bal:
                    bal -= x
                    if bal < EMPTY:
                        empty, empty_from = True, flat_l[j]
                else:
                    resp[j] = 4
            return bal, empty, empty_from

        for d in range(n_days):
            open_bal[d] = bal
            bal, empty, empty_from = run(day_start[d], ten[d], bal, empty, empty_from)
            if not cit_blocked[d]:
                sched = (d - last_cit) >= a.cit_every_n_days or pre_eid[d]
                emerg = bal < S["emergency_refill_below_share"] * cap
                if sched or emerg:
                    add = cap - bal
                    if add > 0:
                        refills.append((dates[d], a.atm_id, "10:00-11:00", add,
                                        "Scheduled" if sched else "Emergency", int(bal)))
                        loaded[d] += add; bal += add
                    if empty:
                        cashout_h[empty_from:d * 24 + 10] = True
                        empty = False
                    last_cit = d
            bal, empty, empty_from = run(ten[d], day_end[d], bal, empty, empty_from)
            close_bal[d] = bal
        if empty:
            cashout_h[empty_from:] = True

        H = n_days * 24
        ok = resp == 0
        wanted = cust == 0
        disp_h = np.bincount(flat[ok], weights=amt[ok], minlength=H)
        n_ok = np.bincount(flat[ok], minlength=H)
        onus_h = np.bincount(flat[ok & onus_f], minlength=H)
        credit_h = np.bincount(flat[ok & credit_f], minlength=H)
        logged = resp >= 0
        decl_h = np.bincount(flat[logged & ~ok], minlength=H)
        lowcash_h = np.bincount(flat[resp == 4], minlength=H) > 0
        unmet_h = np.bincount(flat[wanted & ~ok], weights=amt[wanted & ~ok], minlength=H)
        demand_h = np.bincount(flat[wanted], weights=amt[wanted], minlength=H)
        offl = offline.ravel()
        status = np.where(offl, "Offline", np.where(cashout_h, "Cash Out", "In Service"))
        err = np.where(offl, rng.choice(["E101 COMMS_DOWN", "E205 POWER_FAILURE", "E310 HW_FAULT"], size=H,
                                        p=[.5, .35, .15]),
                       np.where(cashout_h, "E401 CASSETTES_EMPTY", np.where(lowcash_h, "W402 LOW_CASH", "")))
        keep = (n_ok > 0) | (decl_h > 0) | (status != "In Service")
        hk = np.where(keep)[0]
        hourly_frames.append(pd.DataFrame({
            "date": dates[hk // 24], "hour": hk % 24, "atm_id": a.atm_id,
            "txn_count": n_ok[hk], "amount_dispensed_pkr": disp_h[hk].astype(np.int64),
            "onus_txn": onus_h[hk], "offus_txn": n_ok[hk] - onus_h[hk],
            "debit_txn": n_ok[hk] - credit_h[hk], "credit_txn": credit_h[hk],
            "declined_txn": decl_h[hk], "atm_status": status[hk], "error_code": err[hk]}))
        day_idx = flat // 24
        dsum = lambda m, w=None: np.bincount(day_idx[m], weights=None if w is None else w[m], minlength=n_days)
        amt_d = dsum(ok, amt).astype(np.int64)
        onus_amt = dsum(ok & onus_f, amt).astype(np.int64)
        cred_amt = dsum(ok & credit_f, amt).astype(np.int64)
        daily_rep.append(pd.DataFrame({
            "date": dates, "atm_id": a.atm_id, "city": city, "area": a.area, "location_type": loc,
            "txn_count": dsum(ok), "amount_dispensed_pkr": amt_d,
            "onus_amount_pkr": onus_amt, "offus_amount_pkr": amt_d - onus_amt,
            "debit_card_amount_pkr": amt_d - cred_amt, "credit_card_amount_pkr": cred_amt,
            "declined_txn": dsum(logged & ~ok), "opening_balance_pkr": open_bal.astype(np.int64),
            "cash_loaded_pkr": loaded.astype(np.int64), "closing_balance_pkr": close_bal.astype(np.int64),
            "cash_out_hours": cashout_h.reshape(n_days, 24).sum(1), "offline_hours": offline.sum(1)}))
        daily_truth.append(pd.DataFrame({
            "date": dates, "atm_id": a.atm_id, "expected_demand_pkr": demand.round(-2),
            "attempted_demand_pkr": demand_h.reshape(n_days, 24).sum(1).astype(np.int64),
            "dispensed_pkr": amt_d, "unmet_demand_pkr": unmet_h.reshape(n_days, 24).sum(1).astype(np.int64),
            "f_trend": trend.round(4), "f_weekday": wk, "f_salary": sal.round(3), "f_season": season,
            "f_events": evm.round(3), "f_weather": wm.round(3), "f_noise_nn5": tex[i].round(3)}))
        lg = np.where(logged)[0]
        txn_parts.append(dict(t=flat[lg].astype(np.int64) * 3600 + sec[lg], atm=np.full(len(lg), i, np.int16),
                              amt=amt[lg].astype(np.int32), resp=resp[lg], onus=onus_f[lg], credit=credit_f[lg],
                              net=net[lg].astype(np.int8)))
        print(f"{i+1}/{n_atm} {a.atm_id}", flush=True)

    hourly = pd.concat(hourly_frames, ignore_index=True).sort_values(["date", "hour", "atm_id"])
    daily = pd.concat(daily_rep, ignore_index=True)
    col_order = ["date", "atm_id", "city", "area", "location_type", "txn_count", "amount_dispensed_pkr",
                 "onus_amount_pkr", "offus_amount_pkr", "debit_card_amount_pkr", "credit_card_amount_pkr",
                 "declined_txn", "opening_balance_pkr", "cash_loaded_pkr", "closing_balance_pkr",
                 "cash_out_hours", "offline_hours"]
    daily = daily[col_order].sort_values(["date", "atm_id"])
    truth = pd.concat(daily_truth, ignore_index=True)
    refill = pd.DataFrame(refills, columns=["date", "atm_id", "time_window", "amount_loaded_pkr",
                                            "refill_type", "balance_before_pkr"])
    wx = weather[["city", "date", "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
                  "apparent_temperature_max", "precipitation_sum", "rain_sum", "precipitation_hours",
                  "relative_humidity_2m_mean", "wind_speed_10m_max", "weather_code", "heat_day",
                  "heavy_rain", "extreme_rain"]]
    txn = {k: np.concatenate([p[k] for p in txn_parts]) for k in txn_parts[0]}
    order = np.argsort(txn["t"], kind="stable")
    txn = {k: v[order] for k, v in txn.items()}
    return dict(atm=atm, cal=cal, wx=wx, daily=daily, hourly=hourly, truth=truth, refill=refill, txn=txn)


def halves(df):
    for y in (2023, 2024, 2025):
        for h, (m1, m2) in (("H1", (1, 6)), ("H2", (7, 12))):
            sel = df[(df.date.dt.year == y) & df.date.dt.month.between(m1, m2)]
            yield f"{y}_{h}", sel


def write_excel(path, sheets):
    """Stream rows with openpyxl's write-only mode, so a 450k-row sheet never sits in memory as cells.
    The file is built in a temp folder and moved into place, which is much faster on synced folders."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    wb = Workbook(write_only=True)
    for name, df in sheets.items():
        ws = wb.create_sheet(name)
        cols = list(df.columns)
        date_cols = {i for i, c in enumerate(cols) if pd.api.types.is_datetime64_any_dtype(df[c])}
        for i in range(len(cols)):
            ws.column_dimensions[get_column_letter(i + 1)].width = 12 if i in date_cols else 15
        ws.freeze_panes = "A2"
        header = []
        for c in cols:
            cell = WriteOnlyCell(ws, value=c)
            cell.font = Font(bold=True)
            header.append(cell)
        ws.append(header)
        data = df.astype(object).where(df.notna(), None)
        for row in data.itertuples(index=False, name=None):
            out = []
            for i, v in enumerate(row):
                if v == "":
                    v = None
                if i in date_cols and v is not None:
                    v = WriteOnlyCell(ws, value=v.to_pydatetime())
                    v.number_format = "yyyy-mm-dd"
                elif isinstance(v, np.generic):
                    v = v.item()
                out.append(v)
            ws.append(out)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_file = Path(tmp) / Path(path).name
        wb.save(tmp_file)
        shutil.move(str(tmp_file), str(path))


# The bank's ATM list. Calendar and weather are not written: the ETL builds them in code (holidays
# package + announced Islamic dates, and Open-Meteo), the same sources this generator simulated from.
ATM_MASTER_COLUMNS = ["atm_id", "city", "area", "location_type", "latitude", "longitude", "demand_tier",
                      "capacity_pkr", "cit_every_n_days", "manufacturer", "install_year"]


def write_reference(out, o):
    o["atm"][ATM_MASTER_COLUMNS].to_csv(out / "atm_master.csv", index=False)
    write_excel(out / "CIT_Refill_Log_2023_2025.xlsx", {"refills": o["refill"]})
    (out / "customerdemand").mkdir(exist_ok=True)
    write_excel(out / "customerdemand" / "atm_customer_demand.xlsx", {"customer_demand": o["truth"]})


def write_daily(out, o):
    (out / "dailybranchdata").mkdir(exist_ok=True)
    for tag, d in halves(o["daily"]):
        write_excel(out / "dailybranchdata" / f"ATM_Daily_Report_{tag}.xlsx", {"daily_report": d})
        print("daily", tag, len(d), flush=True)


def write_hourly(out, o):
    (out / "hourlydata").mkdir(exist_ok=True)
    for tag, h in halves(o["hourly"]):
        write_excel(out / "hourlydata" / f"ATM_Switch_Hourly_{tag}.xlsx", {"hourly_switch": h})
        print("hourly", tag, len(h), flush=True)


def write_transactions(out, o):
    """Monthly CSV files, one row per withdrawal attempt that reached the ATM.
    Each file is written to a local temp file first, then moved into place (fast on synced folders)."""
    atm, txn = o["atm"], o["txn"]
    tdir = out / "transactions"
    tdir.mkdir(exist_ok=True)
    atm_ids = atm.atm_id.values
    code = np.array([RESPONSE[k][0] for k in range(5)])
    start = pd.Timestamp(START)
    month_starts = pd.date_range(START, periods=37, freq="MS")
    bounds = np.searchsorted(txn["t"], ((month_starts - start).total_seconds()).astype(np.int64))
    for k in range(36):
        mk = month_starts[k].year * 100 + month_starts[k].month
        lo, hi = bounds[k], bounds[k + 1]
        ts = start + pd.to_timedelta(txn["t"][lo:hi], unit="s")
        credit = txn["credit"][lo:hi]
        net = txn["net"][lo:hi]
        network = np.where(credit, np.array(NETWORKS_CREDIT)[np.minimum(net, 1)], np.array(NETWORKS_DEBIT)[net])
        resp = txn["resp"][lo:hi]
        amt = txn["amt"][lo:hi]
        df = pd.DataFrame({
            "txn_id": np.char.add("TX", np.char.zfill(np.arange(lo + 1, hi + 1).astype(str), 9)),
            "txn_datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "atm_id": atm_ids[txn["atm"][lo:hi]],
            "card_issuer": np.where(txn["onus"][lo:hi], "On-us", "Off-us"),
            "card_category": np.where(credit, "Credit", "Debit"),
            "card_network": network,
            "amount_requested_pkr": amt,
            "amount_dispensed_pkr": np.where(resp == 0, amt, 0),
            "response_code": code[resp],
        })
        name = f"ATM_Transactions_{mk // 100}_{mk % 100:02d}.csv"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_file = Path(tmp) / name
            df.to_csv(tmp_file, index=False)
            shutil.move(str(tmp_file), str(tdir / name))
        print("month", mk, len(df), flush=True)


def main():
    ap = argparse.ArgumentParser(description="Generate the semi-synthetic Pakistan ATM dataset.")
    ap.add_argument("input_dir", type=Path, help="folder with the prepared inputs (synthetic_scripts/synthetic_inputs)")
    ap.add_argument("output_dir", type=Path, help="where to write the dataset (data/Pakistan_synthetic)")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    o = simulate(args.input_dir)
    print(json.dumps({"atms": len(o["atm"]), "hourly_rows": len(o["hourly"]), "daily_rows": len(o["daily"]),
                      "transactions": len(o["txn"]["t"]), "refills": len(o["refill"])}), flush=True)
    write_reference(args.output_dir, o)
    write_daily(args.output_dir, o)
    write_hourly(args.output_dir, o)
    write_transactions(args.output_dir, o)


if __name__ == "__main__":
    main()
