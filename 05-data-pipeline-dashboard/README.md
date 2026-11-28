# Weather Data Pipeline + Forecast Dashboard

End-to-end data project: **collect -> clean -> feature engineering -> model -> dashboard**.

## Pipeline
1. **Extract:** 2 years of daily temperature/precipitation for Astana, Almaty and London from the free Open-Meteo API.
2. **Clean:** dedupe, enforce a daily index, interpolate short gaps only, fill missing precipitation with 0.
3. **Features:** lagged temperatures, 7-day rolling mean, seasonality (sin/cos of day-of-year).
4. **Model:** Gradient Boosting predicts tomorrow's temperature. Evaluated on the **last 60 days (time-based split, no shuffling)** against a "tomorrow = today" baseline.
5. **Dashboard:** Streamlit + Plotly with per-city metrics and actual-vs-predicted charts.

## Run
```bash
pip install -r requirements.txt
python pipeline.py
streamlit run dashboard.py
```

## Results
Evaluated on the last 60 days of each city (time-based split, no shuffling).

| City | Gradient Boosting MAE (°C) | Baseline MAE (°C) |
|---|---|---|
| Astana | 1.866 | 1.72 |
| Almaty | 2.067 | 1.837 |
| London | 1.641 | 1.635 |

<img width="1878" height="805" alt="image" src="https://github.com/user-attachments/assets/734e28ae-c261-468f-a3d6-90edd2e4da1b" />



**Finding:** the model did not beat the "tomorrow = today" baseline in any city. Day-to-day temperature changes slowly, so persistence is a strong baseline, and my lag/seasonality features added little. Predicting the *change* in temperature, or adding weather features such as humidity, wind and pressure, would be the next experiments.

## Next steps
- Add more features (humidity, wind), try multi-day horizons, schedule the pipeline with GitHub Actions or cron.
