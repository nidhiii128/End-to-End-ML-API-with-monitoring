"""
Sentiment ML API — Monitoring Dashboard
========================================
Streamlit app that polls the FastAPI /metrics* endpoints every 30 seconds
and renders live charts for:
  - Prediction volume over time
  - Label distribution (POSITIVE vs NEGATIVE)
  - Confidence score distribution (histogram)
  - Average latency trend
  - Positive ratio drift (data/concept drift proxy)
  - Recent predictions table
"""

import time
import os
import requests
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_BASE = os.environ.get("API_BASE_URL", "http://api:8000")
REFRESH_INTERVAL = int(os.environ.get("REFRESH_INTERVAL_SECS", "30"))

st.set_page_config(
    page_title="Sentiment API — Monitor",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fetch(path: str, params: dict = None) -> dict | list | None:
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.warning(f"Could not reach API at {API_BASE}{path}: {e}")
        return None


def color_label(val):
    color = "#22c55e" if val == "POSITIVE" else "#ef4444"
    return f"color: {color}; font-weight: bold"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")
    history_hours = st.slider("History window (hours)", 1, 72, 24)
    hist_bins = st.slider("Confidence histogram bins", 5, 20, 10)
    auto_refresh = st.toggle("Auto-refresh every 30s", value=True)
    if st.button("🔄 Refresh now"):
        st.rerun()
    st.markdown("---")
    st.markdown(f"**API:** `{API_BASE}`")
    st.markdown(f"**Docs:** [{API_BASE}/docs]({API_BASE}/docs)")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📊 Sentiment API — Live Monitor")
st.caption("Powered by DistilBERT (SST-2) · Refreshes every 30s")

# ---------------------------------------------------------------------------
# Health banner
# ---------------------------------------------------------------------------
health = fetch("/health")
if health:
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Status", "✅ Online" if health["status"] == "ok" else "❌ Down")
    h2.metric("Total Predictions", f"{health['total_predictions']:,}")
    h3.metric("Uptime", f"{health['uptime_seconds'] / 3600:.1f}h")
    h4.metric("Model Loaded", "Yes" if health["model_loaded"] else "No")
else:
    st.error("🔴 API is unreachable. Make sure the API container is running.")

st.divider()

# ---------------------------------------------------------------------------
# Aggregate metrics row
# ---------------------------------------------------------------------------
metrics = fetch("/metrics")
if metrics:
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Positive Ratio", f"{metrics['positive_ratio']*100:.1f}%")
    m2.metric("Negative Ratio", f"{metrics['negative_ratio']*100:.1f}%")
    m3.metric("Avg Confidence", f"{metrics['avg_confidence']*100:.1f}%")
    m4.metric("Avg Latency", f"{metrics['avg_latency_ms']:.1f} ms")
    m5.metric("Last Hour", f"{metrics['predictions_last_hour']:,}")
    m6.metric("Last 24h", f"{metrics['predictions_last_24h']:,}")

st.divider()

# ---------------------------------------------------------------------------
# Time-series charts
# ---------------------------------------------------------------------------
history = fetch("/metrics/history", params={"hours": history_hours})

if history:
    df_h = pd.DataFrame(history)
    if not df_h.empty:
        # hour_bucket is relative; convert to label
        df_h["hour_label"] = df_h["hour_bucket"].apply(
            lambda b: f"T-{int(history_hours - b)}h" if b < history_hours else "Now"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📈 Prediction Volume per Hour")
            fig_vol = px.bar(
                df_h, x="hour_label", y="count",
                color_discrete_sequence=["#6366f1"],
                labels={"count": "Predictions", "hour_label": "Time"},
            )
            fig_vol.update_layout(margin=dict(t=10, b=10), height=300)
            st.plotly_chart(fig_vol, use_container_width=True)

        with col2:
            st.subheader("📉 Positive Ratio Drift (concept drift proxy)")
            fig_drift = px.line(
                df_h, x="hour_label", y="pos_ratio",
                markers=True,
                color_discrete_sequence=["#22c55e"],
                labels={"pos_ratio": "Positive Ratio", "hour_label": "Time"},
            )
            fig_drift.add_hline(
                y=0.5, line_dash="dash", line_color="gray",
                annotation_text="Baseline 50%"
            )
            fig_drift.update_layout(
                yaxis=dict(range=[0, 1]),
                margin=dict(t=10, b=10),
                height=300,
            )
            st.plotly_chart(fig_drift, use_container_width=True)

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("⏱️ Average Latency Trend (ms)")
            fig_lat = px.line(
                df_h, x="hour_label", y="avg_latency",
                markers=True,
                color_discrete_sequence=["#f59e0b"],
                labels={"avg_latency": "Latency (ms)", "hour_label": "Time"},
            )
            fig_lat.update_layout(margin=dict(t=10, b=10), height=300)
            st.plotly_chart(fig_lat, use_container_width=True)

        with col4:
            st.subheader("🎯 Avg Confidence per Hour")
            fig_conf = px.line(
                df_h, x="hour_label", y="avg_confidence",
                markers=True,
                color_discrete_sequence=["#8b5cf6"],
                labels={"avg_confidence": "Avg Confidence", "hour_label": "Time"},
            )
            fig_conf.add_hline(
                y=0.9, line_dash="dash", line_color="gray",
                annotation_text="High-confidence threshold"
            )
            fig_conf.update_layout(
                yaxis=dict(range=[0.5, 1.0]),
                margin=dict(t=10, b=10),
                height=300,
            )
            st.plotly_chart(fig_conf, use_container_width=True)

# ---------------------------------------------------------------------------
# Confidence score histogram
# ---------------------------------------------------------------------------
st.divider()
histogram = fetch("/metrics/histogram", params={"bins": hist_bins})

if histogram:
    df_hist = pd.DataFrame(histogram)
    if not df_hist.empty:
        df_hist["bin_label"] = df_hist.apply(
            lambda r: f"{r['bin_start']:.1f}–{r['bin_end']:.1f}", axis=1
        )
        st.subheader("🔬 Confidence Score Distribution")
        st.caption(
            "Low-confidence predictions (score < 0.7) may indicate distribution shift "
            "or ambiguous inputs."
        )
        fig_hist = px.bar(
            df_hist, x="bin_label", y="count",
            color="count",
            color_continuous_scale="Viridis",
            labels={"bin_label": "Confidence Score Range", "count": "# Predictions"},
        )
        fig_hist.update_layout(
            showlegend=False, coloraxis_showscale=False,
            margin=dict(t=10, b=10), height=320,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# ---------------------------------------------------------------------------
# Recent predictions table
# ---------------------------------------------------------------------------
st.divider()
st.subheader("🗂️ Recent Predictions")

recent = fetch("/predictions", params={"limit": 50})
if recent:
    df_r = pd.DataFrame(recent)
    if not df_r.empty:
        df_r["created_at"] = pd.to_datetime(df_r["created_at"], unit="s").dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        df_r["score_pct"] = (df_r["score"] * 100).round(1).astype(str) + "%"
        df_r["latency_ms"] = df_r["latency_ms"].round(1).astype(str) + " ms"
        df_r = df_r[["id", "created_at", "label", "score_pct", "latency_ms", "text"]]
        df_r.columns = ["ID", "Time (UTC)", "Label", "Confidence", "Latency", "Text"]

        st.dataframe(
            df_r.style.applymap(color_label, subset=["Label"]),
            use_container_width=True,
            height=400,
        )
    else:
        st.info("No predictions yet — call /predict to get started!")

# ---------------------------------------------------------------------------
# Footer + auto-refresh
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    f"Last updated: {time.strftime('%H:%M:%S UTC', time.gmtime())} · "
    f"Auto-refresh: {'ON' if auto_refresh else 'OFF'} ({REFRESH_INTERVAL}s)"
)

if auto_refresh:
    time.sleep(REFRESH_INTERVAL)
    st.rerun()
