"""
Alaska Wildfire Risk GIS Dashboard
====================================
A web-based interactive dashboard to visualize wildfire risk predictions
across Alaska, built with Streamlit and Folium.

Addresses MVP requirement from project README:
  "A web-based GIS dashboard to visualize fire-prone regions in Alaska"

Usage:
    streamlit run dashboard/app.py

Author: Ketan Kumar (GSoC 2026 Proposal)
"""

import streamlit as st
import folium
from streamlit_folium import st_folium
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os

# ─── Page Config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Alaska Wildfire Risk Dashboard",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Constants ───────────────────────────────────────────────────────────────

# Geographic center of Alaska
ALASKA_CENTER = [64.2008, -153.4937]
ALASKA_ZOOM = 4

RISK_COLORS = {
    "High": "#d62728",      # Red
    "Moderate": "#ff7f0e",  # Orange
    "Low": "#2ca02c",       # Green
}

RISK_ORDER = {"High": 3, "Moderate": 2, "Low": 1}

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "sample_predictions.csv")

# ─── Data Loading ─────────────────────────────────────────────────────────────

@st.cache_data
def load_predictions() -> pd.DataFrame:
    """
    Load fire risk prediction data.
    Falls back to synthetic demo data if no real model output is present.
    """
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH, parse_dates=["date"])
        return df
    return _generate_synthetic_data()


def _generate_synthetic_data() -> pd.DataFrame:
    """
    Generate realistic synthetic wildfire risk data for Alaska.
    Simulates model output across 60 Alaska communities over 6 time steps.

    In production this would be replaced by actual CNN-LSTM model predictions.
    """
    np.random.seed(42)

    # Representative Alaska communities with approximate coordinates
    communities = [
        ("Anchorage",       61.2181, -149.9003),
        ("Fairbanks",       64.8378, -147.7164),
        ("Juneau",          58.3005, -134.4197),
        ("Sitka",           57.0531, -135.3300),
        ("Ketchikan",       55.3422, -131.6461),
        ("Kenai",           60.5544, -151.2583),
        ("Kodiak",          57.7900, -152.4072),
        ("Bethel",          60.7922, -161.7558),
        ("Palmer",          61.5994, -149.1147),
        ("Homer",           59.6425, -151.5483),
        ("Wasilla",         61.5814, -149.4414),
        ("Barrow",          71.2906, -156.7887),
        ("Nome",            64.5011, -165.4064),
        ("Dillingham",      59.0439, -158.5058),
        ("Kotzebue",        66.8983, -162.6000),
        ("Valdez",          61.1308, -146.3483),
        ("Cordova",         60.5428, -145.7575),
        ("Seward",          60.1042, -149.4428),
        ("Wrangell",        56.4708, -132.3761),
        ("Petersburg",      56.8128, -132.9575),
        ("Fort Yukon",      66.5650, -145.2600),
        ("Galena",          64.7361, -156.9367),
        ("McGrath",         62.9531, -155.5964),
        ("Talkeetna",       62.3272, -150.1064),
        ("Glennallen",      62.1078, -145.5353),
        ("Tok",             63.3358, -143.0003),
        ("Delta Junction",  64.0444, -145.7317),
        ("Nenana",          64.5636, -149.0942),
        ("Healy",           63.8598, -149.0017),
        ("Cantwell",        63.3917, -148.9303),
        ("Soldotna",        60.4878, -151.0589),
        ("Kasilof",         60.3475, -151.3000),
        ("Nikiski",         60.6867, -151.2969),
        ("Sterling",        60.5322, -150.7611),
        ("North Pole",      64.7511, -147.3497),
        ("College",         64.8579, -147.8022),
        ("Ester",           64.8467, -148.0217),
        ("Sutton",          61.7175, -148.8811),
        ("Houston",         61.6306, -149.8253),
        ("Big Lake",        61.5267, -149.9486),
        ("Eagle River",     61.3217, -149.5683),
        ("Chugiak",         61.3878, -149.4831),
        ("Girdwood",        60.9417, -149.1661),
        ("Whittier",        60.7736, -148.6836),
        ("Moose Pass",      60.4867, -149.3567),
        ("Cooper Landing",  60.4894, -149.8511),
        ("Ninilchik",       60.0447, -151.6722),
        ("Anchor Point",    59.7761, -151.8347),
        ("Seldovia",        59.4394, -151.7197),
        ("Halibut Cove",    59.6003, -151.2264),
    ]

    # Generate 6 bi-weekly time steps (3 months of predictions)
    base_date = datetime(2026, 5, 1)
    dates = [base_date + timedelta(weeks=2 * i) for i in range(6)]

    rows = []
    for name, lat, lon in communities:
        # Simulate spatiotemporal risk: inland/tundra = higher summer risk
        base_risk_score = np.random.uniform(0.1, 0.9)
        # Fairbanks interior corridor gets higher risk
        if lat > 63 and -152 < lon < -143:
            base_risk_score = min(base_risk_score + 0.25, 1.0)

        for date in dates:
            # Risk peaks in June-July (Alaska fire season)
            month = date.month
            seasonal_factor = 1.0 + 0.4 * np.sin(np.pi * (month - 4) / 4)
            score = min(base_risk_score * seasonal_factor + np.random.normal(0, 0.05), 1.0)
            score = max(score, 0.0)

            if score >= 0.65:
                risk_label = "High"
            elif score >= 0.35:
                risk_label = "Moderate"
            else:
                risk_label = "Low"

            rows.append({
                "community":    name,
                "lat":          lat,
                "lon":          lon,
                "date":         date.strftime("%Y-%m-%d"),
                "risk_score":   round(score, 4),
                "risk_label":   risk_label,
                "ndvi":         round(np.random.uniform(0.2, 0.8), 3),
                "temperature":  round(np.random.uniform(5, 28), 1),
                "humidity":     round(np.random.uniform(20, 80), 1),
                "wind_speed":   round(np.random.uniform(0, 25), 1),
            })

    return pd.DataFrame(rows)


# ─── Map Builder ─────────────────────────────────────────────────────────────

def build_risk_map(df: pd.DataFrame, selected_date: str, selected_risk: list) -> folium.Map:
    """
    Build a Folium choropleth map showing wildfire risk per community.

    Args:
        df: DataFrame with fire risk predictions
        selected_date: ISO date string to filter predictions
        selected_risk: List of risk labels to display

    Returns:
        Configured folium.Map object
    """
    m = folium.Map(
        location=ALASKA_CENTER,
        zoom_start=ALASKA_ZOOM,
        tiles="CartoDB dark_matter",
        control_scale=True,
    )

    # ── Legend ──
    legend_html = """
    <div style="
        position: fixed; bottom: 30px; left: 30px; z-index: 1000;
        background: rgba(20,20,20,0.85); padding: 12px 18px;
        border-radius: 8px; border: 1px solid #444;
        font-family: Arial, sans-serif; font-size: 13px; color: #eee;
    ">
        <b>🔥 Wildfire Risk Level</b><br><br>
        <span style="color:#d62728;">●</span> High Risk<br>
        <span style="color:#ff7f0e;">●</span> Moderate Risk<br>
        <span style="color:#2ca02c;">●</span> Low Risk<br>
        <br><small>Circle size = risk score magnitude</small>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    # ── Filter data ──
    filtered = df[(df["date"] == selected_date) & (df["risk_label"].isin(selected_risk))]

    if filtered.empty:
        return m

    # ── Plot each community ──
    for _, row in filtered.iterrows():
        color = RISK_COLORS[row["risk_label"]]
        radius = 8 + row["risk_score"] * 20   # 8–28px based on score

        popup_html = f"""
        <div style="font-family:Arial; min-width:200px;">
            <h4 style="margin:0 0 8px 0; color:{color};">
                🔥 {row['community']}
            </h4>
            <table style="width:100%; font-size:13px;">
                <tr><td><b>Risk Level</b></td>
                    <td style="color:{color};"><b>{row['risk_label']}</b></td></tr>
                <tr><td><b>Risk Score</b></td>
                    <td>{row['risk_score']:.2%}</td></tr>
                <tr><td><b>NDVI</b></td>
                    <td>{row['ndvi']}</td></tr>
                <tr><td><b>Temperature</b></td>
                    <td>{row['temperature']}°C</td></tr>
                <tr><td><b>Humidity</b></td>
                    <td>{row['humidity']}%</td></tr>
                <tr><td><b>Wind Speed</b></td>
                    <td>{row['wind_speed']} km/h</td></tr>
                <tr><td><b>Date</b></td>
                    <td>{row['date']}</td></tr>
            </table>
        </div>
        """

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            opacity=0.9,
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"{row['community']} — {row['risk_label']} ({row['risk_score']:.1%})",
        ).add_to(m)

    return m


# ─── Sidebar ─────────────────────────────────────────────────────────────────

def render_sidebar(df: pd.DataFrame):
    """Render sidebar controls and return selected filter values."""
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e6/Alaska_flag.svg/"
        "200px-Alaska_flag.svg.png",
        width=80,
    )
    st.sidebar.title("🔥 AK Wildfire Risk")
    st.sidebar.markdown("**Alaska Wildfire Prediction Dashboard**")
    st.sidebar.markdown("---")

    # Date selector
    available_dates = sorted(df["date"].unique())
    selected_date = st.sidebar.select_slider(
        "📅 Prediction Date",
        options=available_dates,
        value=available_dates[0],
        help="Move the slider to view risk predictions for different dates",
    )

    # Risk filter
    st.sidebar.markdown("### 🎯 Filter by Risk Level")
    show_high = st.sidebar.checkbox("🔴 High Risk", value=True)
    show_moderate = st.sidebar.checkbox("🟠 Moderate Risk", value=True)
    show_low = st.sidebar.checkbox("🟢 Low Risk", value=True)

    selected_risk = []
    if show_high:
        selected_risk.append("High")
    if show_moderate:
        selected_risk.append("Moderate")
    if show_low:
        selected_risk.append("Low")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ About")
    st.sidebar.info(
        "This dashboard visualizes wildfire risk predictions across "
        "Alaska communities. Predictions are generated by a CNN-LSTM "
        "model trained on Sentinel-2 satellite imagery and ERA5 "
        "weather data.\n\n"
        "**Data shown is synthetic** — for GSoC 2026 demonstration."
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "📦 [GitHub Repo](https://github.com/YaliWang2019/AK-Satellite-Imagery-Wildfire-Prediction)"
    )

    return selected_date, selected_risk


# ─── Metrics Row ─────────────────────────────────────────────────────────────

def render_metrics(df: pd.DataFrame, selected_date: str):
    """Render KPI metric cards for the selected date."""
    day_df = df[df["date"] == selected_date]

    high_count = len(day_df[day_df["risk_label"] == "High"])
    moderate_count = len(day_df[day_df["risk_label"] == "Moderate"])
    low_count = len(day_df[day_df["risk_label"] == "Low"])
    avg_score = day_df["risk_score"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🔴 High Risk Communities", high_count)
    col2.metric("🟠 Moderate Risk Communities", moderate_count)
    col3.metric("🟢 Low Risk Communities", low_count)
    col4.metric("📊 Average Risk Score", f"{avg_score:.1%}")


# ─── Data Table ──────────────────────────────────────────────────────────────

def render_data_table(df: pd.DataFrame, selected_date: str, selected_risk: list):
    """Render sortable data table of predictions."""
    filtered = df[
        (df["date"] == selected_date) & (df["risk_label"].isin(selected_risk))
    ].sort_values("risk_score", ascending=False).reset_index(drop=True)

    display_cols = ["community", "risk_label", "risk_score", "temperature",
                    "humidity", "wind_speed", "ndvi"]

    styled = filtered[display_cols].rename(columns={
        "community":  "Community",
        "risk_label": "Risk Level",
        "risk_score": "Risk Score",
        "temperature": "Temp (°C)",
        "humidity":   "Humidity (%)",
        "wind_speed": "Wind (km/h)",
        "ndvi":       "NDVI",
    })

    def color_risk(val):
        if val == "High":
            return "background-color: #5c1010; color: #ff6b6b;"
        elif val == "Moderate":
            return "background-color: #4a2d00; color: #ffaa4d;"
        return "background-color: #0a3012; color: #66cc66;"

    st.dataframe(
        styled.style
        .format({"Risk Score": "{:.2%}"})
        .applymap(color_risk, subset=["Risk Level"]),
        use_container_width=True,
        height=350,
    )

    # CSV download
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download CSV",
        data=csv,
        file_name=f"ak_wildfire_risk_{selected_date}.csv",
        mime="text/csv",
    )


# ─── Risk Trend Chart ─────────────────────────────────────────────────────────

def render_trend_chart(df: pd.DataFrame, selected_risk: list):
    """Render a time-series trend of risk counts across all dates."""
    trend = (
        df[df["risk_label"].isin(selected_risk)]
        .groupby(["date", "risk_label"])
        .size()
        .reset_index(name="count")
    )
    pivot = trend.pivot(index="date", columns="risk_label", values="count").fillna(0)

    st.markdown("### 📈 Risk Trend Over Time")
    st.area_chart(pivot, use_container_width=True)


# ─── Main App ────────────────────────────────────────────────────────────────

def main():
    # ── CSS ──
    st.markdown("""
    <style>
        .stApp { background-color: #0e1117; }
        h1, h2, h3 { color: #ff6b35; }
        .stMetric { background: #1a1d23; border-radius: 8px; padding: 12px; }
        .block-container { padding-top: 1.5rem; }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ──
    st.markdown("# 🔥 Alaska Wildfire Risk Dashboard")
    st.markdown(
        "Interactive GIS visualization of fire risk predictions across Alaska communities. "
        "Built for GSoC 2026 — **University of Alaska Anchorage** wildfire prediction project."
    )
    st.markdown("---")

    # ── Load data ──
    with st.spinner("Loading predictions..."):
        df = load_predictions()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    # ── Sidebar ──
    selected_date, selected_risk = render_sidebar(df)

    if not selected_risk:
        st.warning("⚠️ Please select at least one risk level in the sidebar.")
        return

    # ── Metrics ──
    render_metrics(df, selected_date)
    st.markdown("---")

    # ── Map & Table layout ──
    map_col, table_col = st.columns([3, 2])

    with map_col:
        st.markdown(f"### 🗺️ Fire Risk Map — `{selected_date}`")
        risk_map = build_risk_map(df, selected_date, selected_risk)
        st_folium(risk_map, width=700, height=500, returned_objects=[])

    with table_col:
        st.markdown("### 📋 Community Risk Data")
        render_data_table(df, selected_date, selected_risk)

    st.markdown("---")

    # ── Trend chart ──
    render_trend_chart(df, selected_risk)

    # ── Footer ──
    st.markdown("---")
    st.caption(
        "⚠️ Data shown is **synthetic** for demonstration purposes. "
        "In production, predictions would come from the CNN-LSTM model "
        "trained on real Sentinel-2 and ERA5 data. | "
        "GSoC 2026 — Alaska Wildfire Prediction Project"
    )


if __name__ == "__main__":
    main()
