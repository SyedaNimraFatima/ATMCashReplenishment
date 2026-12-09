import hashlib
import json
import logging
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import namedtuple
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ==================================================================================================
# 1. Settings: where the raw files are, their names, and the bank's rules
# ==================================================================================================
# Where the ETL reads and writes, and the business rules its checks enforce.
#
# Paths are resolved from this file rather than the working directory, so the ETL behaves the same
# whether it is run from the project folder, a notebook or a scheduler.

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # atm/preprocess.py -> project folder
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "Pakistan_synthetic"
CLEAN_DIR = DATA_DIR / "clean"

ATM_MASTER_FILE = "atm_master.csv"   # calendar and weather are built in code (sections 5 and 6)
REFILL_FILE = "CIT_Refill_Log_2023_2025.xlsx"
# Simulated true demand, for evaluating decisions only: never a model input
CUSTOMER_DEMAND_FILE = "customerdemand/atm_customer_demand.xlsx"
TXN_GLOB = "transactions/ATM_Transactions_*.csv"
HOURLY_GLOB = "hourlydata/ATM_Switch_Hourly_*.xlsx"
DAILY_GLOB = "dailybranchdata/ATM_Daily_Report_*.xlsx"

# Card-scheme and bank rules for a Pakistani ATM network
NOTE_PKR = 500                 # smallest note the cassettes hold
MAX_WITHDRAWAL_PKR = 25_000    # per-transaction limit
APPROVED = "00"
CUSTOMER_DECLINES = ("51", "55", "61")   # funds, PIN, daily limit: the customer's problem, not the ATM's
CASH_DECLINE = "C1"                      # ATM could not dispense the amount
RESPONSE_CODES = (APPROVED, *CUSTOMER_DECLINES, CASH_DECLINE)
ATM_STATUSES = ("In Service", "Cash Out", "Offline")

# Feature windows (days). 28 covers a full salary cycle, so the longest window sees both month ends.
LAGS = (1, 7, 14)
ROLLING_WINDOWS = (7, 28)


# ==================================================================================================
# 2. Saving and loading tables safely
# ==================================================================================================
# Reading and writing ETL files safely.
#
# Two risks this module handles:
#   * a path argument that points outside the data folder (typo or ../ trick) would read or
#     overwrite files the ETL has no business touching;
#   * an interrupted run must not leave a half-written table that the next step trusts, so
#     every table is written to a temp file and moved into place in one step.
# Tables are Parquet files: column types (dates, categories, booleans) are stored inside the file,
# reading and writing are much faster than compressed CSV, and unlike pickle a Parquet file holds
# only data, never code that runs when it is opened.

def inside(base, path):
    """Return path resolved, or raise if it is not inside base."""
    base, path = Path(base).resolve(), Path(path).resolve()
    if path != base and base not in path.parents:
        raise ValueError(f"{path} is outside {base}")
    return path


def sha256_of(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def table_path(path):
    return Path(path).with_suffix(".parquet")


def write_table(df, path):
    """Write df to <path>.parquet."""
    atomic_write(table_path(path), lambda tmp: df.to_parquet(tmp, index=False, engine="pyarrow"))


def read_table(path):
    """Read a table written by write_table, with its original dtypes."""
    return pd.read_parquet(table_path(path), engine="pyarrow")


# ==================================================================================================
# 3. Quality checks
# ==================================================================================================
# Data-quality checks.
#
# Each check returns Issue records instead of raising, so one run reports every problem at once
# and the pipeline decides what is fatal. Missing columns are the exception: nothing downstream can
# work without them, so require_columns raises straight away.
#
# Severity:
#   error   - the numbers would be wrong if this went through (broken balances, unknown ATMs,
#             transactions that do not add up to the reports)
#   warning - worth a look but the data is still usable (outage hours, cash declines)

class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Issue:
    source: str
    check: str
    severity: str
    rows: int
    detail: str = ""


def require_columns(df, columns, source):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SchemaError(f"{source}: missing columns {missing}")


def flag(source, check, mask, detail, severity="error"):
    """One Issue if any row in mask is True, else nothing."""
    n = int(np.count_nonzero(mask))
    return [Issue(source, check, severity, n, detail)] if n else []


def check_transactions(txn, source, known_atms, month_start):
    """One monthly switch file. month_start is the first day of the month the file claims to hold."""
    month_end = month_start + pd.offsets.MonthBegin(1)
    code = txn["response_code"]
    amount = txn["amount_requested_pkr"]
    dispensed = txn["amount_dispensed_pkr"]
    approved = code.eq(APPROVED)
    issues = []
    issues += flag(source, "duplicate_txn_id", txn["txn_id"].duplicated(), "same transaction ID twice")
    issues += flag(source, "bad_timestamp", txn["txn_time"].isna(), "timestamp could not be parsed")
    issues += flag(source, "outside_month",
                     txn["txn_time"].notna() & ~txn["txn_time"].between(month_start, month_end, inclusive="left"),
                     f"timestamp outside {month_start:%Y-%m}")
    issues += flag(source, "unknown_atm", ~txn["atm_id"].isin(known_atms), "ATM not in ATM_Master")
    issues += flag(source, "unknown_response_code", ~code.isin(RESPONSE_CODES), "response code not in list")
    issues += flag(source, "amount_not_note_multiple", amount.mod(NOTE_PKR).ne(0),
                     f"requested amount not a multiple of PKR {NOTE_PKR}")
    issues += flag(source, "amount_out_of_range", ~amount.between(NOTE_PKR, MAX_WITHDRAWAL_PKR),
                     f"requested amount outside PKR {NOTE_PKR}-{MAX_WITHDRAWAL_PKR}")
    issues += flag(source, "dispensed_mismatch",
                     (approved & dispensed.ne(amount)) | (~approved & dispensed.ne(0)),
                     "approved must dispense the amount requested, declines must dispense 0")
    return issues


def check_daily_reports(daily, known_atms):
    source = "daily_report"
    balance_gap = (daily["opening_balance_pkr"] + daily["cash_loaded_pkr"]
                   - daily["amount_dispensed_pkr"] - daily["closing_balance_pkr"])
    hours = daily[["cash_out_hours", "offline_hours"]]
    issues = []
    issues += flag(source, "duplicate_atm_day", daily.duplicated(["date", "atm_id"]), "two rows for one ATM-day")
    issues += flag(source, "unknown_atm", ~daily["atm_id"].isin(known_atms), "ATM not in ATM_Master")
    issues += flag(source, "balance_not_reconciled", balance_gap.ne(0),
                     "opening + loaded - dispensed != closing")
    issues += flag(source, "negative_balance",
                     daily[["opening_balance_pkr", "closing_balance_pkr"]].lt(0).any(axis=1), "balance below zero")
    issues += flag(source, "card_split_mismatch",
                     (daily["onus_amount_pkr"] + daily["offus_amount_pkr"]).ne(daily["amount_dispensed_pkr"])
                     | (daily["debit_card_amount_pkr"] + daily["credit_card_amount_pkr"])
                     .ne(daily["amount_dispensed_pkr"]),
                     "on-us + off-us or debit + credit != dispensed")
    issues += flag(source, "hours_out_of_range", (hours.lt(0) | hours.gt(24)).any(axis=1), "hour counts not in 0-24")
    issues += flag(source, "atm_offline_hours", hours["offline_hours"].gt(0), "ATM-days with offline hours",
                     severity="warning")
    issues += flag(source, "atm_cash_out_hours", hours["cash_out_hours"].gt(0), "ATM-days with cash-out hours",
                     severity="warning")
    return issues


def check_complete_grid(df, keys, expected_index, source):
    """Every ATM should report every day (or hour); gaps mean a missing export."""
    present = pd.MultiIndex.from_frame(df[keys].drop_duplicates())
    missing = expected_index.difference(present)
    return flag(source, "missing_rows", np.ones(len(missing), bool),
                  f"{len(missing)} expected {'/'.join(keys)} combinations absent")


def check_reconciled(left, right, keys, columns, source):
    """Two sources describing the same thing must agree exactly (money has no rounding tolerance)."""
    merged = left[keys + columns].merge(right[keys + columns], on=keys, how="outer",
                                        suffixes=("_a", "_b"), indicator=True)
    issues = flag(source, "rows_in_one_source_only", merged["_merge"].ne("both"),
                    "key present in one source only")
    both = merged["_merge"].eq("both")
    for col in columns:
        issues += flag(source, f"{col}_mismatch", both & merged[f"{col}_a"].ne(merged[f"{col}_b"]),
                         f"{col} differs between sources")
    return issues


def check_calendar(cal, start, end):
    source = "calendar"
    expected = pd.date_range(start, end, freq="D")
    issues = flag(source, "duplicate_date", cal["date"].duplicated(), "date listed twice")
    issues += flag(source, "missing_date", ~expected.isin(cal["date"]), "day absent from calendar")
    return issues


def check_weather(weather, cities, start, end):
    source = "weather"
    issues = flag(source, "duplicate_city_date", weather.duplicated(["city", "date"]), "two rows for one city-day")
    issues += flag(source, "unknown_city", ~weather["city"].isin(cities), "city has no ATMs")
    issues += flag(source, "temperature_implausible", ~weather["temperature_2m_max"].between(-30, 60),
                     "max temperature outside -30..60 C")
    issues += flag(source, "precipitation_negative", weather["precipitation_sum"].lt(0), "negative rainfall")
    expected = pd.MultiIndex.from_product([sorted(cities), pd.date_range(start, end, freq="D")])
    issues += check_complete_grid(weather, ["city", "date"], expected, source)
    return issues


def quality_report(issues):
    cols = ["source", "check", "severity", "rows", "detail"]
    if not issues:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([asdict(i) for i in issues], columns=cols).sort_values(
        ["severity", "source", "check"]).reset_index(drop=True)


# ==================================================================================================
# 4. Reading the raw bank exports
# ==================================================================================================
# Read the raw bank exports into typed DataFrames.
#
# Columns are read as text first and converted explicitly, so a corrupt cell shows up as a
# quality issue (NaN after conversion) instead of crashing the whole run on one bad row.

MASTER_COLS = ["atm_id", "city", "area", "location_type", "latitude", "longitude", "demand_tier", "capacity_pkr",
               "cit_every_n_days"]
DAILY_COLS = ["date", "atm_id", "city", "area", "location_type", "txn_count", "amount_dispensed_pkr",
              "onus_amount_pkr", "offus_amount_pkr", "debit_card_amount_pkr", "credit_card_amount_pkr",
              "declined_txn", "opening_balance_pkr", "cash_loaded_pkr", "closing_balance_pkr",
              "cash_out_hours", "offline_hours"]
SWITCH_COLS = ["date", "hour", "atm_id", "txn_count", "amount_dispensed_pkr", "declined_txn", "atm_status",
               "error_code"]
REFILL_COLS = ["date", "atm_id", "amount_loaded_pkr", "refill_type"]
CUSTOMER_DEMAND_COLS = ["date", "atm_id", "attempted_demand_pkr"]
TXN_COLS = ["txn_id", "txn_datetime", "atm_id", "card_issuer", "card_category", "card_network",
            "amount_requested_pkr", "amount_dispensed_pkr", "response_code"]


def source_files(raw_dir, pattern):
    """Matching files, sorted, each confirmed to live under raw_dir."""
    files = sorted(Path(raw_dir).glob(pattern))
    return [inside(raw_dir, f) for f in files]


def _read_xlsx(path, columns, sheet_name=0):
    # .xlsm/.xls are refused outright: the bank exports are plain .xlsx, anything else is unexpected
    if Path(path).suffix.lower() != ".xlsx":
        raise ValueError(f"{path}: only .xlsx files are accepted")
    df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    require_columns(df, columns, Path(path).name)
    return df[columns]


def _numbers(df, columns):
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def read_atm_master(raw_dir):
    """The bank's ATM list: one row per ATM with its location, cassette capacity and van schedule."""
    path = inside(raw_dir, Path(raw_dir) / ATM_MASTER_FILE)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    require_columns(df, MASTER_COLS, path.name)
    df = df[MASTER_COLS].copy()
    return _numbers(df, ["latitude", "longitude", "capacity_pkr", "cit_every_n_days"])


def read_daily_report(path):
    df = _read_xlsx(path, DAILY_COLS)
    df["date"] = pd.to_datetime(df["date"])
    return _numbers(df, DAILY_COLS[5:])


def read_refills(path):
    df = _read_xlsx(path, REFILL_COLS)
    df["date"] = pd.to_datetime(df["date"])
    return _numbers(df, ["amount_loaded_pkr"])


def read_customer_demand(raw_dir):
    """True daily demand per ATM (what customers tried to withdraw, including attempts an empty or
    offline ATM could not serve). Exists only because the data is simulated; use it to score decisions."""
    path = inside(raw_dir, Path(raw_dir) / CUSTOMER_DEMAND_FILE)
    df = _read_xlsx(path, CUSTOMER_DEMAND_COLS)
    df["date"] = pd.to_datetime(df["date"])
    return _numbers(df, ["attempted_demand_pkr"])


def read_switch_hourly(path):
    df = _read_xlsx(path, SWITCH_COLS)
    df["date"] = pd.to_datetime(df["date"])
    df["error_code"] = df["error_code"].fillna("")
    return _numbers(df, ["hour", "txn_count", "amount_dispensed_pkr", "declined_txn"])


def read_transactions(path):
    """One monthly switch CSV. txn_datetime becomes txn_time (datetime); bad values become NaN/NaT."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    require_columns(df, TXN_COLS, Path(path).name)
    df = df[TXN_COLS]
    df["txn_time"] = pd.to_datetime(df.pop("txn_datetime"), format="%Y-%m-%d %H:%M:%S", errors="coerce")
    return _numbers(df, ["amount_requested_pkr", "amount_dispensed_pkr"])


def month_of(path):
    """ATM_Transactions_2024_05.csv -> Timestamp('2024-05-01')."""
    year, month = Path(path).stem.split("_")[-2:]
    return pd.Timestamp(int(year), int(month), 1)


# ==================================================================================================
# 5. Pakistan calendar
# ==================================================================================================
# The Pakistan calendar the model uses, built in code instead of read from a spreadsheet.
#
# Public holidays come from the holidays package (pip install holidays), which also lists the extra days
# off the government declares around Eid. A few dates cannot come from it:
#   * the moon-sighted Islamic dates as Pakistan observed them: Ramadan start, Eid ul-Fitr day 1 and
#     Eid ul-Adha day 1. The package lists every Eid day off under one name, and in some years the first
#     day off is the eve (Chand Raat), so it cannot say which day was Eid itself;
#   * Holi and Diwali, which are not public holidays in Pakistan, so the package's Pakistan list lacks them;
#   * one-off events such as an election.
# Add each year's line to OBSERVED once the dates are announced. Until then the year is built from the
# package's estimates and a warning says so. Chand Raat, Ramadan days and days to each Eid are worked out
# from the three Islamic dates; Easter, Christmas, salary days and the wedding season from the date.

# Dates as observed in Pakistan (Cabinet Division notifications)
OBSERVED = {
    2023: {"ramadan_start": "2023-03-24", "eid_fitr": "2023-04-22", "eid_adha": "2023-06-29",
           "holi": "2023-03-08", "diwali": "2023-11-12"},
    2024: {"ramadan_start": "2024-03-12", "eid_fitr": "2024-04-10", "eid_adha": "2024-06-17",
           "holi": "2024-03-25", "diwali": "2024-10-31"},
    2025: {"ramadan_start": "2025-03-02", "eid_fitr": "2025-03-31", "eid_adha": "2025-06-07",
           "holi": "2025-03-14", "diwali": "2025-10-20"},
}
ONE_OFF = {"2024-02-08": "General Election 2024"}   # public holidays that no rule can predict
BANK_HOLIDAYS = ("01-01", "07-01")                   # banks closed to the public
WEDDING_MONTHS = (11, 12, 1, 2)
EID_WINDOW = (-30, 5)                                # days before/after Eid that get a "days to Eid" value
CALENDAR_COLUMNS = ["date", "salary_window", "event", "public_holiday", "bank_holiday", "ramadan", "ramadan_day",
           "days_to_eid_fitr", "days_to_eid_adha", "wedding_season"]


def easter(year):
    """Easter Sunday (Gregorian), by the anonymous Gregorian algorithm."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * l + 433) // 432
    month = (h + l - 7 * m + 90) // 25
    return pd.Timestamp(year, month, (h + l + 33 * month + 19) % 32)


def _first(package_days, word):
    days = sorted(d for d, name in package_days.items() if word in name.lower())
    return pd.Timestamp(days[0]) if days else None


def _key_dates(year, pk_days, issues, in_range):
    """The year's Islamic and minority-festival dates: announced ones, else the package's estimates."""
    if year in OBSERVED:
        return {k: pd.Timestamp(v) for k, v in OBSERVED[year].items()}
    fitr, adha = _first(pk_days, "fitr"), _first(pk_days, "adha")
    if fitr is None or adha is None:
        if not in_range:   # a neighbouring year only matters for the edges of the window
            return None
        raise ValueError(f"no Eid dates for {year}: add them to OBSERVED in atm/preprocess.py")
    if in_range:
        issues.append(Issue("calendar", "estimated_dates", "warning", 1,
                        f"{year}: Eid dates are the holidays package's estimates and Ramadan is assumed to be "
                        "29 days; Holi and Diwali are not flagged. Add the announced dates to OBSERVED."))
    return {"ramadan_start": fitr - pd.Timedelta(days=29), "eid_fitr": fitr, "eid_adha": adha}


def build_calendar(start, end):
    """One row per day from start to end, plus the issues found while building it."""
    try:
        import holidays
    except ImportError as e:
        raise ImportError("the ETL builds the calendar with the holidays package: pip install holidays") from e
    dates = pd.date_range(start, end, freq="D")
    years = range(dates[0].year - 1, dates[-1].year + 2)   # a neighbouring year's Eid can fall in the window
    pk = holidays.country_holidays("PK", years=years)
    issues = []
    events = {d: [] for d in dates}
    public = set()

    def mark(day, label, is_public=False):
        day = pd.Timestamp(day)
        if day in events:
            if label:
                events[day].append(label)
            if is_public:
                public.add(day)

    cal = pd.DataFrame({"date": dates})
    cal["ramadan"], cal["ramadan_day"] = False, 0
    cal["days_to_eid_fitr"], cal["days_to_eid_adha"] = np.nan, np.nan
    for year in years:
        key = _key_dates(year, {d: n for d, n in pk.items() if d.year == year}, issues,
                         dates[0].year <= year <= dates[-1].year)
        if key is None:
            continue
        fitr, adha = key["eid_fitr"], key["eid_adha"]
        in_ramadan = cal["date"].between(key["ramadan_start"], fitr - pd.Timedelta(days=1))
        cal.loc[in_ramadan, "ramadan"] = True
        cal.loc[in_ramadan, "ramadan_day"] = (cal.loc[in_ramadan, "date"] - key["ramadan_start"]).dt.days + 1
        for col, eid in (("days_to_eid_fitr", fitr), ("days_to_eid_adha", adha)):
            offset = (cal["date"] - eid).dt.days
            near = offset.between(*EID_WINDOW)
            cal.loc[near, col] = offset[near]
        mark(key["ramadan_start"], "Ramadan starts")
        mark(fitr - pd.Timedelta(days=1), "Chand Raat (Eid ul-Fitr)")
        mark(adha - pd.Timedelta(days=1), "Chand Raat / Arafah (Eid ul-Adha)")
        for k in range(3):
            mark(fitr + pd.Timedelta(days=k), f"Eid ul-Fitr day {k + 1}", is_public=True)
            mark(adha + pd.Timedelta(days=k), f"Eid ul-Adha day {k + 1}", is_public=True)
        for festival in ("holi", "diwali"):
            if festival in key:
                mark(key[festival], festival.capitalize())
        mark(easter(year), "Easter")
        mark(f"{year}-12-25", "Christmas")
        for md in BANK_HOLIDAYS:
            mark(f"{year}-{md}", "Bank holiday (closed to public)")
    for day, label in ONE_OFF.items():
        mark(day, label, is_public=True)
    eid_days = {d for d, labels in events.items() if any(x.startswith("Eid ul-") for x in labels)}
    for day, name in sorted(pk.items()):
        day = pd.Timestamp(day)
        is_eid = "fitr" in name.lower() or "adha" in name.lower()
        # Eid days are already labelled from the observed dates; an extra declared day off is labelled as such
        mark(day, None if day in eid_days else ("Eid holiday (declared day off)" if is_eid else name), is_public=True)

    labels = cal["date"].map(lambda d: list(dict.fromkeys(events[d])))   # drop repeats, keep order
    cal["event"] = labels.map("; ".join)
    cal["public_holiday"] = cal["date"].isin(public)
    cal["bank_holiday"] = cal["date"].dt.strftime("%m-%d").isin(BANK_HOLIDAYS)
    day = cal["date"].dt.day
    cal["salary_window"] = np.select([day <= 3, day <= 7, day <= 10, day >= 27], ["1-3", "4-7", "8-10", "27-31"], "")
    cal["wedding_season"] = cal["date"].dt.month.isin(WEDDING_MONTHS)
    return cal[CALENDAR_COLUMNS], issues


# ==================================================================================================
# 6. Weather from Open-Meteo
# ==================================================================================================
# Daily weather per city from Open-Meteo (https://open-meteo.com), free and keyless.
#
# Past days come from its historical archive, the next 16 days from its forecast. Each city-year is
# saved in the ETL cache once fetched: a finished past year is never fetched again, so reruns work
# offline; the current year is refreshed while it still has days to come.
# Only Python's built-in urllib is used. Requests go only to the two fixed Open-Meteo addresses below
# over HTTPS, with a timeout, and an answer is used only if it has every expected column and day.


OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
WEATHER_VARIABLES = ["temperature_2m_max", "temperature_2m_min", "apparent_temperature_max", "precipitation_sum",
             "relative_humidity_2m_mean", "wind_speed_10m_max"]
ARCHIVE_DELAY_DAYS = 5      # the archive runs a few days behind today
FORECAST_DAYS = 16
HEAVY_RAIN_MM, EXTREME_RAIN_MM = 20, 50
HOT_MIN_C = 38              # a heat day: among the city's hottest 5% (feels-like) and at least 38 C


def _get(url, params, tries=4):
    query = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(query, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:   # 429: the free service's per-minute limit
                raise
            log.info("Open-Meteo limit reached, waiting 65 seconds")
            time.sleep(65)
        except urllib.error.URLError as e:
            if attempt == tries - 1:
                raise ConnectionError(f"cannot reach Open-Meteo ({e.reason}); weather needs internet "
                                      "the first time each year is fetched") from e
            time.sleep(5)


def _fetch(url, lat, lon, start, end):
    params = {"latitude": lat, "longitude": lon, "daily": ",".join(WEATHER_VARIABLES), "timezone": "Asia/Karachi",
              "start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d")}
    data = _get(url, params)
    daily = data.get("daily") if isinstance(data, dict) else None
    if not daily or any(k not in daily for k in ["time", *WEATHER_VARIABLES]):
        raise ValueError(f"unexpected answer from Open-Meteo: {str(data)[:200]}")
    df = pd.DataFrame({k: daily[k] for k in ["time", *WEATHER_VARIABLES]}).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"])
    expected = pd.date_range(start, end, freq="D")
    if not df["date"].equals(pd.Series(expected, name="date")):
        raise ValueError(f"Open-Meteo returned {len(df)} days, expected {len(expected)} ({start:%Y-%m-%d}..{end:%Y-%m-%d})")
    df[WEATHER_VARIABLES] = df[WEATHER_VARIABLES].apply(pd.to_numeric, errors="coerce")
    return df


def _fetch_span(lat, lon, start, end, today):
    """Archive up to a few days ago, forecast after that."""
    last_archived = today - pd.Timedelta(days=ARCHIVE_DELAY_DAYS)
    parts = []
    if start <= last_archived:
        parts.append(_fetch(OPEN_METEO_ARCHIVE, lat, lon, start, min(end, last_archived)))
    if end > last_archived:
        first = max(start, last_archived + pd.Timedelta(days=1))
        last = min(end, today + pd.Timedelta(days=FORECAST_DAYS - 1))
        if first <= last:
            parts.append(_fetch(OPEN_METEO_FORECAST, lat, lon, first, last))
    if not parts:   # all of it beyond the forecast: the quality check reports the missing days
        return pd.DataFrame(columns=["date", *WEATHER_VARIABLES]).astype({"date": "datetime64[ns]"})
    return pd.concat(parts, ignore_index=True)


def daily_weather(cities, start, end, cache_dir, today=None):
    """cities: DataFrame with city, latitude, longitude. Returns one row per city-day with the flags."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    today = pd.Timestamp(today or pd.Timestamp.now(tz="Asia/Karachi").date())
    frames = []
    for row in cities.itertuples(index=False):
        for year in range(start.year, end.year + 1):
            first, last = max(start, pd.Timestamp(year, 1, 1)), min(end, pd.Timestamp(year, 12, 31))
            cache = cache_dir / f"weather__{row.city}_{year}"
            finished = pd.Timestamp(year, 12, 31) < today - pd.Timedelta(days=ARCHIVE_DELAY_DAYS)
            cached = read_table(cache) if table_path(cache).exists() else None
            if cached is not None and finished and cached["date"].min() <= first and cached["date"].max() >= last:
                df = cached
            else:
                log.info("fetching weather %s %d", row.city, year)
                ahead = today + pd.Timedelta(days=FORECAST_DAYS - 1)   # the current year also keeps its forecast
                df = _fetch_span(row.latitude, row.longitude, pd.Timestamp(year, 1, 1),
                                 min(pd.Timestamp(year, 12, 31), max(last, ahead)), today)
                write_table(df, cache)
            frames.append(df[df["date"].between(first, last)].assign(city=row.city))
    w = pd.concat(frames, ignore_index=True)[["city", "date", *WEATHER_VARIABLES]]
    p95 = w.groupby("city")["apparent_temperature_max"].transform(lambda s: s.quantile(0.95))
    w["heat_day"] = (w["apparent_temperature_max"] >= p95) & (w["temperature_2m_max"] >= HOT_MIN_C)
    w["heavy_rain"] = w["precipitation_sum"] >= HEAVY_RAIN_MM
    w["extreme_rain"] = w["precipitation_sum"] >= EXTREME_RAIN_MM
    return w


# ==================================================================================================
# 7. Building dailyAtm, hourlyAtm and dailyFeatures
# ==================================================================================================
# Turn checked raw tables into hourlyAtm, dailyAtm and dailyFeatures.

HOURLY_METRICS = ["txn_count", "amount_dispensed_pkr", "onus_txn", "offus_txn", "debit_txn", "credit_txn",
                  "customer_declined_txn", "cash_declined_txn", "declined_txn", "requested_pkr_logged"]

EVENT_FLAGS = {
    "is_eid_fitr": "Eid ul-Fitr day",
    "is_eid_adha": "Eid ul-Adha day",
    "is_chand_raat": "Chand Raat",
    "is_ashura": "Ashura",
    "is_minority_festival": "Christmas|Easter|Holi|Diwali",
    "is_election": "Election",
}
# Columns of dailyFeatures a forecasting model may use: all known before the day starts (calendar,
# weather forecast, ATM attributes, history). Same-day results such as that day's transaction count or
# closing balance stay in dailyAtm only; feeding them to a model would leak the answer.
ID_COLUMNS = ["date", "atm_id"]
ATM_ATTRIBUTES = ["city", "area", "location_type", "demand_tier", "capacity_pkr", "cit_every_n_days"]
CALENDAR_FEATURES = ["day_of_week", "is_weekend", "day_of_month", "month", "year", "salary_window",
                     "is_salary_window", "public_holiday", "bank_holiday", "ramadan", "ramadan_day",
                     "days_to_eid_fitr", "days_to_eid_adha", "wedding_season", *EVENT_FLAGS]
WEATHER_FEATURES = ["temperature_2m_max", "temperature_2m_min", "apparent_temperature_max", "precipitation_sum",
                    "relative_humidity_2m_mean", "wind_speed_10m_max", "heat_day", "heavy_rain", "extreme_rain"]

# Outside the +-30 day window the calendar leaves "days to Eid" empty; a fixed far-away value keeps the
# column numeric for any model, and is clearly outside the real range (-30..5).
FAR_FROM_EID = 99


def aggregate_transactions(txn):
    """Transaction rows -> one row per ATM-hour with activity."""
    t = txn.dropna(subset=["txn_time"])
    code = t["response_code"]
    ok = code.eq(APPROVED)
    cash_decline = code.eq(CASH_DECLINE)
    parts = pd.DataFrame({
        "atm_id": t["atm_id"],
        "date": t["txn_time"].dt.normalize(),
        "hour": t["txn_time"].dt.hour,
        "txn_count": ok,
        "amount_dispensed_pkr": t["amount_dispensed_pkr"].where(ok, 0),
        "onus_txn": ok & t["card_issuer"].eq("On-us"),
        "credit_txn": ok & t["card_category"].eq("Credit"),
        "customer_declined_txn": code.isin(CUSTOMER_DECLINES),
        "cash_declined_txn": cash_decline,
        # What customers asked the ATM for, counting requests it could not meet for lack of cash.
        # Customer-side declines (PIN, funds, limit) are not demand for the ATM's cash.
        "requested_pkr_logged": t["amount_requested_pkr"].where(ok | cash_decline, 0),
    })
    agg = parts.groupby(["atm_id", "date", "hour"], sort=False).sum().reset_index()
    agg["offus_txn"] = agg["txn_count"] - agg["onus_txn"]
    agg["debit_txn"] = agg["txn_count"] - agg["credit_txn"]
    agg["declined_txn"] = agg["customer_declined_txn"] + agg["cash_declined_txn"]
    agg[HOURLY_METRICS] = agg[HOURLY_METRICS].astype("int64")
    agg["hour"] = agg["hour"].astype("int64")
    return agg


def build_hourly_atm(txn_hourly, switch_hourly, atm_ids, dates):
    """Full ATM x hour grid: hours with no withdrawals are real zeros, not missing data."""
    keys = ["atm_id", "date", "hour"]
    grid = pd.MultiIndex.from_product([sorted(atm_ids), pd.DatetimeIndex(dates), range(24)], names=keys)
    hourly = (txn_hourly.set_index(keys)[HOURLY_METRICS]
              .reindex(grid, fill_value=0).reset_index())
    status = switch_hourly[keys + ["atm_status", "error_code"]]
    hourly = hourly.merge(status, on=keys, how="left")
    hourly["atm_status"] = hourly["atm_status"].fillna("In Service").astype(
        pd.CategoricalDtype(ATM_STATUSES))
    hourly["error_code"] = hourly["error_code"].fillna("").astype("category")
    hourly["atm_id"] = hourly["atm_id"].astype("category")
    hourly.insert(1, "timestamp", hourly["date"] + pd.to_timedelta(hourly["hour"], unit="h"))
    return hourly


def build_daily_atm(daily_reports, atm_master):
    """Daily report per ATM, plus ATM attributes and ratios the dashboards and models use."""
    attrs = atm_master[["atm_id", "demand_tier", "capacity_pkr", "cit_every_n_days"]]
    daily = daily_reports.merge(attrs, on="atm_id", how="left", validate="many_to_one")
    daily = daily.sort_values(["atm_id", "date"]).reset_index(drop=True)
    amount = daily["amount_dispensed_pkr"]
    with np.errstate(divide="ignore", invalid="ignore"):
        daily["avg_ticket_pkr"] = (amount / daily["txn_count"]).where(daily["txn_count"] > 0)
        daily["credit_share"] = (daily["credit_card_amount_pkr"] / amount).where(amount > 0)
        daily["onus_share"] = (daily["onus_amount_pkr"] / amount).where(amount > 0)
    daily["closing_fill_ratio"] = daily["closing_balance_pkr"] / daily["capacity_pkr"]
    daily["refilled"] = daily["cash_loaded_pkr"] > 0
    # On these days withdrawals were capped by an empty or broken ATM, so they understate demand.
    daily["censored"] = (daily["cash_out_hours"] > 0) | (daily["offline_hours"] > 0)
    for col in ("atm_id", "city", "area", "location_type", "demand_tier"):
        daily[col] = daily[col].astype("category")
    return daily


def _event_flags(calendar):
    flags = pd.DataFrame({"date": calendar["date"]})
    for name, pattern in EVENT_FLAGS.items():
        flags[name] = calendar["event"].str.contains(pattern, regex=True)
    return flags


def build_daily_features(daily_atm, calendar, weather, target="amount_dispensed_pkr"):
    """Model-ready table: one row per ATM-day with calendar, weather and history features.

    History features use only earlier days (shift before rolling), so a model trained on them never
    sees the value it is asked to predict. Rows in an ATM's first 28 days have incomplete history and
    are flagged rather than dropped, so the caller decides.
    """
    df = daily_atm.sort_values(["atm_id", "date"]).copy()
    d = df["date"].dt
    df["day_of_week"] = d.day_of_week
    df["is_weekend"] = df["day_of_week"] >= 5
    df["day_of_month"] = d.day
    df["month"] = d.month
    df["year"] = d.year

    cal = calendar[["date", "salary_window", "public_holiday", "bank_holiday", "ramadan", "ramadan_day",
                    "days_to_eid_fitr", "days_to_eid_adha", "wedding_season"]].copy()
    cal[["days_to_eid_fitr", "days_to_eid_adha"]] = cal[["days_to_eid_fitr", "days_to_eid_adha"]].fillna(FAR_FROM_EID)
    cal["is_salary_window"] = cal["salary_window"].ne("")
    cal = cal.merge(_event_flags(calendar), on="date")
    df = df.merge(cal, on="date", how="left", validate="many_to_one")
    df["salary_window"] = df["salary_window"].astype("category")

    wx = weather.copy()
    wx["city"] = wx["city"].astype(df["city"].dtype)
    df = df.merge(wx, on=["city", "date"], how="left", validate="many_to_one")

    by_atm = df.groupby("atm_id", observed=True)[target]
    for lag in LAGS:
        df[f"{target}_lag{lag}"] = by_atm.shift(lag)
    previous = by_atm.shift(1)
    for window in ROLLING_WINDOWS:
        rolling = previous.groupby(df["atm_id"], observed=True).rolling(window, min_periods=window)
        df[f"{target}_mean{window}"] = rolling.mean().reset_index(level=0, drop=True)
        df[f"{target}_std{window}"] = rolling.std().reset_index(level=0, drop=True)
    df["censored_lag1"] = df.groupby("atm_id", observed=True)["censored"].shift(1, fill_value=False)
    df["has_full_history"] = df[f"{target}_mean{max(ROLLING_WINDOWS)}"].notna()
    history = [c for c in df.columns if c.startswith(f"{target}_")] + ["censored_lag1"]
    # target and censored are labels (what happened that day), kept so the table can train and evaluate
    keep = ID_COLUMNS + [target, "censored", "has_full_history"] + ATM_ATTRIBUTES + CALENDAR_FEATURES \
        + WEATHER_FEATURES + history
    return df[keep].reset_index(drop=True)


def feature_columns(daily_features, target="amount_dispensed_pkr"):
    """Predictor columns of dailyFeatures: everything except ids, the target and the labels."""
    labels = set(ID_COLUMNS) | {target, "censored", "has_full_history"}
    return [c for c in daily_features.columns if c not in labels]


# ==================================================================================================
# 8. Running it all: cache, checks, publish
# ==================================================================================================
# Run the ETL end to end and hand back the three clean DataFrames.
#
# Raw exports are large (36 monthly switch files, six hourly workbooks), so each source file is processed
# once and its result kept in data/clean/_stagingcache_. A manifest records the SHA-256 of every source
# file; on the next run a file is reprocessed only if its hash changed. The hash doubles as an integrity
# record: if an export is altered after it was loaded, the manifest no longer matches.
# The calendar is built in code (build_calendar) and the weather fetched from Open-Meteo (daily_weather, cached in
# the same folder), for exactly the days the daily reports cover.
#
# Outputs are published only when no error-level quality issue is found (unless strict=False), so a
# model or dashboard never reads a table built from data that failed its checks. Failed checks are
# printed in the log; nothing is saved as a report (main.show_outages lists cash-out and offline days).


CleanData = namedtuple("CleanData", ["dailyAtm", "hourlyAtm", "dailyFeatures", "quality"])
OUTPUT_TABLES = ("dailyAtm", "hourlyAtm", "dailyFeatures")
STAGING_VERSION = 2   # bump when a staging step changes, so old staged results are not reused


class DataQualityError(RuntimeError):
    pass


class Staging:
    """Per-source-file results, reused while the source file's hash is unchanged."""

    def __init__(self, raw_dir, clean_dir):
        self.raw_dir = raw_dir
        self.dir = clean_dir / "_stagingcache_"
        self.manifest_path = self.dir / "manifest.json"
        self.manifest = {}
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def get(self, source, build):
        """Return (DataFrame, issues) for one source file, building it only if needed."""
        key = source.relative_to(self.raw_dir).as_posix()
        digest = sha256_of(source)
        stem = self.dir / key.replace("/", "__")
        entry = self.manifest.get(key, {})
        if (entry.get("sha256") == digest and entry.get("version") == STAGING_VERSION
                and table_path(stem).exists()):
            issues = [Issue(**i) for i in entry.get("issues", [])]
            return read_table(stem), issues
        log.info("processing %s", key)
        df, issues = build(source)
        write_table(df, stem)
        self.manifest[key] = {"sha256": digest, "bytes": source.stat().st_size, "rows": len(df),
                              "version": STAGING_VERSION, "issues": [asdict(i) for i in issues]}
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self.manifest, indent=1), encoding="utf-8")
        return df, issues


def _concat(staging, raw_dir, pattern, build):
    files = source_files(raw_dir, pattern)
    if not files:
        raise FileNotFoundError(f"no files match {pattern} in {raw_dir}")
    frames, issues = [], []
    for f in files:
        df, found = staging.get(f, build)
        frames.append(df)
        issues += found
    return pd.concat(frames, ignore_index=True), issues


def run(raw_dir=RAW_DIR, clean_dir=CLEAN_DIR, strict=True):
    raw_dir = inside(DATA_DIR, raw_dir)
    clean_dir = inside(DATA_DIR, clean_dir)
    staging = Staging(raw_dir, clean_dir)

    master = read_atm_master(raw_dir)
    known_atms = set(master["atm_id"])
    issues = []

    def transactions(path):
        txn = read_transactions(path)
        found = check_transactions(txn, path.name, known_atms, month_of(path))
        return aggregate_transactions(txn), found

    txn_hourly, found = _concat(staging, raw_dir, TXN_GLOB, transactions)
    issues += found
    switch, _ = _concat(staging, raw_dir, HOURLY_GLOB, lambda p: (read_switch_hourly(p), []))
    daily_reports, _ = _concat(staging, raw_dir, DAILY_GLOB, lambda p: (read_daily_report(p), []))
    refills, _ = staging.get(inside(raw_dir, raw_dir / REFILL_FILE),
                             lambda p: (read_refills(p), []))
    log.info("read %d transaction-hours, %d switch rows, %d daily rows, %d refills",
             len(txn_hourly), len(switch), len(daily_reports), len(refills))

    # the calendar and weather cover exactly the days the bank's daily reports cover
    start, end = daily_reports["date"].min(), daily_reports["date"].max()
    dates = pd.date_range(start, end, freq="D")
    calendar, found = build_calendar(start, end)
    issues += found + check_calendar(calendar, start, end)
    cities = master.groupby("city", as_index=False)[["latitude", "longitude"]].mean().round(4)
    wx = daily_weather(cities, start, end, staging.dir)
    issues += check_weather(wx, set(master["city"]), start, end)

    issues += check_daily_reports(daily_reports, known_atms)
    expected_days = pd.MultiIndex.from_product([sorted(known_atms), dates])
    issues += check_complete_grid(daily_reports, ["atm_id", "date"], expected_days, "daily_report")
    issues += _reconcile(txn_hourly, switch, daily_reports, refills)

    report = quality_report(issues)
    errors = report[report["severity"] == "error"]
    if len(errors):
        log.error("%d quality checks failed:\n%s", len(errors), errors.to_string(index=False))
        if strict:
            raise DataQualityError(f"{len(errors)} quality checks failed; see the list above")

    hourly_atm = build_hourly_atm(txn_hourly, switch, known_atms, dates)
    daily_atm = build_daily_atm(daily_reports, master)
    daily_features = build_daily_features(daily_atm, calendar, wx)
    for name, df in zip(OUTPUT_TABLES, (daily_atm, hourly_atm, daily_features)):
        write_table(df, clean_dir / name)
        log.info("wrote %s: %d rows x %d columns", name, *df.shape)
    return CleanData(daily_atm, hourly_atm, daily_features, report)


def _reconcile(txn_hourly, switch, daily_reports, refills):
    """The same money seen by three systems (switch log, hourly switch report, branch daily report,
    CIT log) must agree exactly. Rows with no activity are left out: a report may list an idle hour
    that the transaction log, having no transactions, cannot."""
    keys_h = ["atm_id", "date", "hour"]
    cols = ["txn_count", "amount_dispensed_pkr", "declined_txn"]
    active = lambda df: df[(df["txn_count"] > 0) | (df["declined_txn"] > 0)]
    issues = check_reconciled(active(txn_hourly), active(switch), keys_h, cols,
                                      "transactions_vs_hourly_switch")
    from_txn = txn_hourly.groupby(["atm_id", "date"], as_index=False)[cols].sum()
    issues += check_reconciled(from_txn, active(daily_reports), ["atm_id", "date"], cols,
                                       "transactions_vs_daily_report")
    # Status hours: an hour that is both empty and offline is shown as Offline in the hourly file but
    # counted under both columns in the daily report, so offline must match and cash-out may only be lower.
    status = switch.assign(offline=switch["atm_status"].eq("Offline"), cash_out=switch["atm_status"].eq("Cash Out"))
    status = status.groupby(["atm_id", "date"], as_index=False)[["offline", "cash_out"]].sum()
    both = daily_reports.merge(status, on=["atm_id", "date"], how="left").fillna({"offline": 0, "cash_out": 0})
    issues += flag("hourly_switch_vs_daily_report", "offline_hours_mismatch",
                             both["offline"].ne(both["offline_hours"]), "offline hours differ")
    issues += flag("hourly_switch_vs_daily_report", "cash_out_hours_exceed_report",
                             both["cash_out"].gt(both["cash_out_hours"]), "more cash-out hours than reported")
    loaded = refills.groupby(["atm_id", "date"], as_index=False)["amount_loaded_pkr"].sum().rename(
        columns={"amount_loaded_pkr": "cash_loaded_pkr"})
    issues += check_reconciled(loaded, daily_reports[daily_reports["cash_loaded_pkr"] > 0],
                                       ["atm_id", "date"], ["cash_loaded_pkr"], "cit_log_vs_daily_report")
    return issues


def load_clean(clean_dir=CLEAN_DIR):
    """Read the published tables without rerunning the ETL: dailyAtm, hourlyAtm, dailyFeatures."""
    clean_dir = inside(DATA_DIR, clean_dir)
    return tuple(read_table(Path(clean_dir) / name) for name in OUTPUT_TABLES)
