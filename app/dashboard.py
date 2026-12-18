"""Interactive Women Safety Analytics Dashboard (Days 24-25)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import CITY_NAME, DB_PATH, EMERGENCY_CONTACTS, PROCESSED_DATA_DIR, TIME_BUCKETS
from src.ingestion.osm_loader import DELHI_LOCALITIES
from src.models.hotspot_map import build_safety_map
from src.recommend.engine import generate_recommendations
from src.recommend.routing import suggest_safer_route
from src.storage.db import read_table, table_exists

st.set_page_config(
    page_title="Women Safety Analytics – New Delhi",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(ttl=300)
def load_dashboard_data():
    if not table_exists("risk_scores", DB_PATH):
        from run_pipeline import run_full_pipeline

        run_full_pipeline()

    risk_df = read_table("risk_scores", DB_PATH)
    anomaly_df = read_table("anomalies", DB_PATH)
    hs_path = PROCESSED_DATA_DIR / "hotspots.geojson"
    hotspots = []
    if hs_path.exists():
        fc = json.loads(hs_path.read_text(encoding="utf-8"))
        hotspots = [{**f["properties"], "geometry": f["geometry"]} for f in fc.get("features", [])]
    metrics_path = PROCESSED_DATA_DIR / "pipeline_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return risk_df, anomaly_df, hotspots, metrics


risk_df, anomaly_df, hotspots, metrics = load_dashboard_data()

# Persistent Emergency Banner (FR-10)
st.error(
    f"🚨 **Emergency Helplines (India):** "
    f"National Emergency: **{EMERGENCY_CONTACTS['national_emergency']}** | "
    f"Women Helpline: **{EMERGENCY_CONTACTS['women_helpline']}** | "
    f"NCW 24x7: **{EMERGENCY_CONTACTS['ncw_helpline']}** | "
    f"Cyber Crime: **{EMERGENCY_CONTACTS['cyber_crime']}**"
)

st.title(f"🛡️ Women Safety Analytics — {CITY_NAME} Pilot")
st.caption(
    "Decision-support tool combining spatial clustering, temporal anomaly detection, "
    "NLP social signals, and urban environment factors. Not a guarantee of safety or individual prediction."
)

# Sidebar Filters
st.sidebar.header("Filters & Controls")
selected_time = st.sidebar.selectbox("Time Bucket", options=list(TIME_BUCKETS), index=3)
risk_levels = st.sidebar.multiselect(
    "Risk Levels",
    options=["High", "Medium", "Low"],
    default=["High", "Medium", "Low"],
)
crime_options = sorted(c for c in risk_df["dominant_crime_type"].dropna().unique() if c != "none")
selected_crimes = st.sidebar.multiselect(
    "Dominant Crime Category",
    options=crime_options,
    default=crime_options,
)

# Safer Route Planner in Sidebar (Day 25)
st.sidebar.divider()
st.sidebar.subheader("🧭 Safer-Route Suggestion")
loc_names = [loc["name"] for loc in DELHI_LOCALITIES]
enable_route = st.sidebar.checkbox("Show Safer Route on Map", value=False)
start_loc_name = st.sidebar.selectbox("Origin", options=loc_names, index=0)
end_loc_name = st.sidebar.selectbox("Destination", options=loc_names, index=1)

# Filter dataset
filtered = risk_df[
    (risk_df["time_bucket"] == selected_time)
    & (risk_df["risk_level"].isin(risk_levels))
    & (
        risk_df["dominant_crime_type"].isin(selected_crimes)
        | (risk_df["dominant_crime_type"] == "none")
    )
].copy()

route_result = None
route_coords = None
if enable_route:
    loc_lookup = {loc["name"]: loc for loc in DELHI_LOCALITIES}
    s_loc = loc_lookup[start_loc_name]
    e_loc = loc_lookup[end_loc_name]
    route_result = suggest_safer_route(
        risk_df,
        s_loc["lat"],
        s_loc["lon"],
        e_loc["lat"],
        e_loc["lon"],
        time_bucket=selected_time,
    )
    route_coords = [(pt[0], pt[1]) for pt in route_result["waypoints"]]

# KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Monitored H3 Cells", int(risk_df["h3_index"].nunique()))
c2.metric(f"High-Risk Cells ({selected_time})", int((filtered["risk_level"] == "High").sum()))
c3.metric("Active Hotspot Polygons", len(hotspots))
c4.metric("Active Anomaly Alerts", int(anomaly_df["is_anomaly"].sum()))

# Main Map + Area Detail Panel
col_map, col_detail = st.columns([1.65, 1.0])

loc_map = risk_df.groupby("h3_index")["nearest_locality"].first().to_dict()
flagged_anomalies = anomaly_df[anomaly_df["is_anomaly"].astype(bool)].copy()
flagged_anomalies["nearest_locality"] = flagged_anomalies["h3_index"].map(
    lambda c: loc_map.get(c, CITY_NAME)
)

with col_map:
    st.subheader(f"Risk Heatmap & Hotspots ({selected_time.title()})")
    fmap = build_safety_map(
        filtered,
        hotspots=hotspots,
        anomalies=flagged_anomalies.to_dict(orient="records"),
        route_coords=route_coords,
    )
    st_folium(fmap, width=None, height=520, returned_objects=[])

    if route_result:
        st.info(
            f"**Safer Route ({start_loc_name} → {end_loc_name})**: "
            f"Distance ~`{route_result['total_distance_km']} km` | "
            f"Avg Path Risk: `{route_result['avg_risk_score']}/100` | "
            f"Max Cell Risk: `{route_result['max_risk_score']}/100`"
        )

with col_detail:
    st.subheader("Area Explainability & Precautions")
    if filtered.empty:
        st.warning("No cells match the selected filters.")
    else:
        filtered_sorted = filtered.sort_values("risk_score", ascending=False)
        options = [
            f"{r['nearest_locality']} ({r['h3_index'][:8]}…) — {r['risk_score']:.1f} [{r['risk_level']}]"
            for _, r in filtered_sorted.iterrows()
        ]
        chosen_idx = st.selectbox(
            "Select Area / H3 Cell",
            options=range(len(options)),
            format_func=lambda i: options[i],
        )
        sel_row = filtered_sorted.iloc[chosen_idx]
        rec = generate_recommendations(sel_row)

        st.metric(
            label=f"{rec['locality']} ({rec['time_bucket']})",
            value=f"{rec['risk_score']:.1f} / 100",
            delta=rec["risk_level"],
            delta_color="inverse" if rec["risk_level"] == "High" else "normal",
        )

        # Explainability Bar Chart
        comp_df = pd.DataFrame(
            {
                "Factor": [
                    "Hotspot Density",
                    "Anomaly Spike",
                    "Social Signal",
                    "Environment Risk",
                    "Time of Day",
                ],
                "Normalized Score": [
                    float(sel_row["comp_hotspot_density"]),
                    float(sel_row["comp_anomaly_score"]),
                    float(sel_row["comp_social_signal"]),
                    float(sel_row["comp_environment_factors"]),
                    float(sel_row["comp_time_of_day_factor"]),
                ],
            }
        ).set_index("Factor")
        st.bar_chart(comp_df, height=200)

        tab_cit, tab_auth = st.tabs(["For Women & Citizens", "For Police & Urban Planners"])
        with tab_cit:
            for tip in rec["citizen_recommendations"]:
                st.write(f"• {tip}")
        with tab_auth:
            for act in rec["authority_recommendations"]:
                st.write(f"• {act}")

# Anomaly Alert Feed & Model Summary
st.divider()
col_anom, col_hs = st.columns(2)
with col_anom:
    st.subheader("🚨 Anomaly Alert Feed (Emerging Risk Spikes)")
    if flagged_anomalies.empty:
        st.success("No abnormal recent spikes detected.")
    else:
        st.dataframe(
            flagged_anomalies[
                ["nearest_locality", "h3_index", "anomaly_score", "z_score", "recent_count", "hist_daily_mean"]
            ].sort_values("anomaly_score", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

with col_hs:
    st.subheader("📍 Ranked Hotspot Clusters")
    if hotspots:
        hs_table = pd.DataFrame(
            [
                {
                    "Rank": h["severity_rank"],
                    "Area": h["label"],
                    "Incidents": h["incident_count"],
                    "Mean Severity": h["mean_severity"],
                    "Peak Window": f"{h['peak_time_bucket']} ({h['peak_hour']}:00)",
                    "Top Category": h["dominant_crime_type"],
                }
                for h in hotspots
            ]
        )
        st.dataframe(hs_table, use_container_width=True, hide_index=True)
