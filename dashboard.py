import streamlit as st
import requests
import numpy as np
import pandas as pd
import time
import random
from datetime import datetime

API_URL = "http://localhost:8000/predict"

st.set_page_config(
    page_title="Pump Health Monitor",
    page_icon="🔧",
    layout="wide"
)

st.title("Centrifugal Pump — Predictive Maintenance Dashboard")
st.caption("Oil & Gas | Real-time failure prediction | AI4I dataset model")

# Sidebar controls
st.sidebar.header("Simulation controls")
inject_failure = st.sidebar.checkbox("Inject failure condition", value=False)
failure_type   = st.sidebar.selectbox("Failure type", ["heat", "power", "wear"])
refresh_rate   = st.sidebar.slider("Refresh interval (seconds)", 1, 5, 2)

# Initialize session state for history
if "history" not in st.session_state:
    st.session_state.history = []

def get_reading():
    reading = {
        "product_type": 1,
        "air_temp":   round(np.random.normal(300, 2), 1),
        "proc_temp":  round(np.random.normal(310, 1.5), 1),
        "rpm":        round(np.random.normal(1500, 50)),
        "torque":     round(np.random.normal(40, 5), 1),
        "tool_wear":  round(np.random.uniform(0, 200), 1)
    }
    if inject_failure:
        if failure_type == "heat":
            reading["proc_temp"] += random.uniform(12, 18)
        elif failure_type == "power":
            reading["torque"] += random.uniform(20, 30)
            reading["rpm"]    -= random.uniform(200, 350)
        elif failure_type == "wear":
            reading["tool_wear"] = random.uniform(220, 250)
            reading["torque"]   += random.uniform(15, 20)
    return reading

placeholder = st.empty()

while True:
    reading = get_reading()

    try:
        resp   = requests.post(API_URL, json=reading, timeout=10)
        result = resp.json()
    except Exception as e:
        st.error(f"Cannot reach API: {e}. Make sure uvicorn is running.")
        st.stop()

    # Append to history
    st.session_state.history.append({
        "time":        datetime.now().strftime("%H:%M:%S"),
        "health":      result["health_score"],
        "probability": result["failure_probability"],
        "risk":        result["risk_level"],
        **reading
    })

    # Keep last 60 records
    history = st.session_state.history[-60:]
    df      = pd.DataFrame(history)

    with placeholder.container():

        # ── Top KPI row ──────────────────────────────────────────
        col1, col2, col3, col4 = st.columns(4)

        health = result["health_score"]
        risk   = result["risk_level"]
        prob   = result["failure_probability"]

        health_color = (
            "normal" if risk == "HEALTHY" else
            "inverse" if risk == "CRITICAL" else
            "off"
        )

        col1.metric("Health score",      f"{health}%",
                    delta=None, delta_color=health_color)
        col2.metric("Failure probability", f"{prob*100:.1f}%")
        col3.metric("Risk level",        risk)
        col4.metric("Readings logged",   len(st.session_state.history))

        # ── Alert banner ─────────────────────────────────────────
        if risk == "CRITICAL":
            st.error(f"CRITICAL ALERT — Failure predicted! "
                     f"Schedule immediate inspection. P(fail) = {prob:.3f}")
        elif risk == "WARNING":
            st.warning(f"WARNING — Elevated failure risk detected. "
                       f"Monitor closely. P(fail) = {prob:.3f}")
        else:
            st.success("Machine operating normally.")

        st.divider()

        # ── Charts row ───────────────────────────────────────────
        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Health score over time")
            st.line_chart(df.set_index("time")["health"],
                          color="#1D9E75", height=220)

        with c2:
            st.subheader("Failure probability over time")
            st.line_chart(df.set_index("time")["probability"],
                          color="#D85A30", height=220)

        # ── Sensor readings row ──────────────────────────────────
        st.subheader("Live sensor readings")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Air temp (K)",     reading["air_temp"])
        s2.metric("Process temp (K)", reading["proc_temp"])
        s3.metric("RPM",              reading["rpm"])
        s4.metric("Torque (Nm)",      reading["torque"])
        s5.metric("Tool wear (min)",  reading["tool_wear"])

        # ── Recent alert log ─────────────────────────────────────
        st.subheader("Recent readings log")
        log_df = df[["time", "health", "probability", "risk"]].tail(10)
        log_df = log_df.rename(columns={
            "time": "Time", "health": "Health %",
            "probability": "P(failure)", "risk": "Risk level"
        })
        st.dataframe(log_df[::-1], use_container_width=True, hide_index=True)

    time.sleep(refresh_rate)