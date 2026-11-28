import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Weather Forecast Dashboard", layout="wide")
st.title("🌡️ Next-Day Temperature Forecast")

if not Path("data/clean.csv").exists():
    st.error("No data found. Run `python pipeline.py` first.")
    st.stop()

clean = pd.read_csv("data/clean.csv", parse_dates=["date"])
preds = pd.read_csv("data/predictions.csv", parse_dates=["date"])
metrics = json.load(open("data/metrics.json"))

city = st.sidebar.selectbox("City", sorted(clean["city"].unique()))
c = clean[clean["city"] == city]
p = preds[preds["city"] == city]

m = metrics[city]
col1, col2, col3 = st.columns(3)
col1.metric("Model MAE (°C)", m["mae_model"])
col2.metric("Baseline MAE (°C)", m["mae_baseline"])
col3.metric("Improvement", f"{(1 - m['mae_model'] / m['mae_baseline']) * 100:.1f}%")

st.subheader("Historical daily temperature")
st.plotly_chart(px.line(c, x="date", y="temp", labels={"temp": "°C"}), use_container_width=True)

st.subheader("Last 60 days: actual vs. predicted")
st.plotly_chart(px.line(p, x="date", y=["actual", "model", "baseline"], labels={"value": "°C"}), use_container_width=True)
