"""ETL + ML: fetch daily weather (Open-Meteo, no API key) -> clean -> features -> forecast next-day temperature.
Compares a gradient boosting model against a naive 'tomorrow = today' baseline using a time-based split."""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

CITIES = {"Astana": (51.17, 71.43), "Almaty": (43.24, 76.89), "London": (51.51, -0.13)}
OUT = Path("data")
OUT.mkdir(exist_ok=True)


def extract(lat, lon, days=730):
    end = dt.date.today() - dt.timedelta(days=7)  # archive data lags a few days
    start = end - dt.timedelta(days=days)
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=30, params={
        "latitude": lat, "longitude": lon, "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": "temperature_2m_mean,precipitation_sum", "timezone": "auto"})
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.DataFrame({"date": pd.to_datetime(d["time"]), "temp": d["temperature_2m_mean"], "precip": d["precipitation_sum"]})


def clean(df):
    df = df.drop_duplicates("date").sort_values("date").set_index("date")
    df = df.asfreq("D")                              # make missing days explicit
    df["temp"] = df["temp"].interpolate(limit=3)     # fill only short gaps
    df["precip"] = df["precip"].fillna(0)
    return df.dropna().reset_index()


def features(df):
    df = df.copy()
    for lag in (1, 2, 3):
        df[f"temp_lag{lag}"] = df["temp"].shift(lag - 1)  # lag1 = today's temp (known when predicting tomorrow)
    df["roll7"] = df["temp"].rolling(7).mean()
    doy = df["date"].dt.dayofyear
    df["sin_doy"], df["cos_doy"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    df["target"] = df["temp"].shift(-1)              # tomorrow's temperature
    return df.dropna()


def main():
    clean_frames, pred_frames, metrics = [], [], {}
    for city, (lat, lon) in CITIES.items():
        df = clean(extract(lat, lon))
        clean_frames.append(df.assign(city=city))
        f = features(df)
        cols = ["temp_lag1", "temp_lag2", "temp_lag3", "roll7", "sin_doy", "cos_doy"]
        split = len(f) - 60                          # last 60 days = test (no shuffling: avoids leaking the future)
        tr, te = f.iloc[:split], f.iloc[split:]
        model = GradientBoostingRegressor(random_state=42).fit(tr[cols], tr["target"])
        p_model, p_base = model.predict(te[cols]), te["temp"].values
        metrics[city] = {"mae_model": round(mean_absolute_error(te["target"], p_model), 3),
                         "mae_baseline": round(mean_absolute_error(te["target"], p_base), 3)}
        pred_frames.append(pd.DataFrame({"city": city, "date": te["date"].values + np.timedelta64(1, "D"),
                                         "actual": te["target"].values, "model": p_model, "baseline": p_base}))
        print(city, metrics[city])
    pd.concat(clean_frames).to_csv(OUT / "clean.csv", index=False)
    pd.concat(pred_frames).to_csv(OUT / "predictions.csv", index=False)
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
