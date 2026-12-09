from pathlib import Path
import pandas as pd, numpy as np, sys
base, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cols = ["month","day","weekday","hour","atm_status","atm_id","atm_location","card_type","message_code"]
df = pd.concat([pd.read_csv(f"{base}/atm_data_part{i}.csv", usecols=cols) for i in (1,2)], ignore_index=True)
print(df.shape)
print(df.hour.describe())
print(df.card_type.value_counts())
print(df.message_code.value_counts().head(10), df.message_code.notna().mean())
df["intern"] = df.atm_location.str.contains("Intern", case=False)
print(df.groupby("atm_id").intern.first().value_counts())
months = {m:i for i,m in enumerate(["January","February","March","April","May","June","July","August","September","October","November","December"],1)}
df["date"] = pd.to_datetime(dict(year=2017, month=df.month.map(months), day=df.day))
df["dow"] = df.date.dt.dayofweek
df["onus"] = df.card_type.str.contains("on-us")
# hourly x dow counts per ATM
prof = df.groupby(["atm_id","dow","hour"]).size().rename("n").reset_index()
prof.to_csv(out / "spar_atm_dow_hour.csv", index=False)
meta = df.groupby("atm_id").agg(location=("atm_location","first"), intern=("intern","first"),
        n=("hour","size"), onus=("onus","mean"), err=("message_code", lambda s: s.notna().mean()),
        days=("date","nunique"))
meta.to_csv(out / "spar_atm_meta.csv")
print(meta.describe())
