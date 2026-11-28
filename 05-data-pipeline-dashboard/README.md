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
> After running, copy your MAE numbers from `data/metrics.json` here and note honestly whether the model beats the baseline in each city.

## Next steps
- Add more features (humidity, wind), try multi-day horizons, schedule the pipeline with GitHub Actions or cron.
