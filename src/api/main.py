"""FastAPI backend serving risk lookup, hotspots, anomalies, recommendations, and admin retrain (Day 23)."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query

from src.api.schemas import (
    AnomaliesResponse,
    AnomalyAlert,
    HotspotItem,
    HotspotsResponse,
    RecommendationsResponse,
    RetrainResponse,
    RiskResponse,
)
from src.config import (
    CITY_BBOX,
    CITY_NAME,
    DB_PATH,
    DEFAULT_ADMIN_TOKEN,
    EMERGENCY_CONTACTS,
    PROCESSED_DATA_DIR,
    TIME_BUCKETS,
)
from src.features.grid import haversine_km, lat_lon_to_h3
from src.recommend.engine import generate_recommendations
from src.recommend.routing import suggest_safer_route
from src.storage.db import read_table, table_exists

app = FastAPI(
    title="Women Safety Analytics API",
    version="1.0.0",
    description="Explainable urban safety risk scores, hotspots, anomaly alerts, and preventive recommendations.",
)


class AnalyticsState:
    """In-memory serving cache loaded from SQLite / GeoJSON for < 50 ms p95 API latency."""

    def __init__(self) -> None:
        self.risk_df: pd.DataFrame | None = None
        self.anomaly_df: pd.DataFrame | None = None
        self.hotspots: list[dict[str, Any]] | None = None

    def ensure_loaded(self) -> None:
        if self.risk_df is not None and self.anomaly_df is not None and self.hotspots is not None:
            return
        if not table_exists("risk_scores", DB_PATH):
            from run_pipeline import run_full_pipeline

            run_full_pipeline()

        self.risk_df = read_table("risk_scores", DB_PATH)
        self.anomaly_df = read_table("anomalies", DB_PATH)
        hs_path = PROCESSED_DATA_DIR / "hotspots.geojson"
        if hs_path.exists():
            fc = json.loads(hs_path.read_text(encoding="utf-8"))
            self.hotspots = [
                {**feat["properties"], "geometry": feat["geometry"]}
                for feat in fc.get("features", [])
            ]
        else:
            self.hotspots = []

    def invalidate(self) -> None:
        self.risk_df = None
        self.anomaly_df = None
        self.hotspots = None


state = AnalyticsState()


def _validate_coordinates(lat: float, lon: float) -> None:
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise HTTPException(status_code=422, detail="Coordinates out of global WGS84 range.")
    # Soft bounding guard with 0.15 deg margin around Delhi pilot
    margin = 0.15
    if not (
        CITY_BBOX["min_lat"] - margin <= lat <= CITY_BBOX["max_lat"] + margin
        and CITY_BBOX["min_lon"] - margin <= lon <= CITY_BBOX["max_lon"] + margin
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Coordinates ({lat}, {lon}) are outside the {CITY_NAME} pilot coverage area.",
        )


def _lookup_cell_row(lat: float, lon: float, time_bucket: str) -> pd.Series:
    state.ensure_loaded()
    assert state.risk_df is not None
    sub = state.risk_df[state.risk_df["time_bucket"] == time_bucket]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No risk data for time bucket '{time_bucket}'.")

    target_h3 = lat_lon_to_h3(lat, lon)
    exact = sub[sub["h3_index"] == target_h3]
    if not exact.empty:
        return exact.iloc[0]

    # Nearest observed cell fallback within pilot area
    dists = [
        haversine_km(lat, lon, float(r["cell_lat"]), float(r["cell_lon"]))
        for _, r in sub.iterrows()
    ]
    nearest_idx = int(pd.Series(dists).idxmin())
    return sub.iloc[nearest_idx]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "city": CITY_NAME, "version": "1.0.0"}


@app.get("/risk", response_model=RiskResponse)
def get_risk(
    lat: float = Query(..., description="Latitude in New Delhi"),
    lon: float = Query(..., description="Longitude in New Delhi"),
    time: str = Query("night", description="Time bucket: morning, afternoon, evening, night"),
) -> RiskResponse:
    time_bucket = time.strip().lower()
    if time_bucket not in TIME_BUCKETS:
        raise HTTPException(status_code=422, detail=f"time must be one of {TIME_BUCKETS}")
    _validate_coordinates(lat, lon)

    row = _lookup_cell_row(lat, lon, time_bucket)
    factors = [f.strip() for f in str(row.get("factor_breakdown", "")).split("|") if f.strip()]
    return RiskResponse(
        h3_index=str(row["h3_index"]),
        locality=str(row.get("nearest_locality", CITY_NAME)),
        time_bucket=time_bucket,
        risk_score=float(row["risk_score"]),
        risk_level=str(row["risk_level"]),
        top_factors=factors,
        components={
            "hotspot_density": float(row["comp_hotspot_density"]),
            "anomaly_score": float(row["comp_anomaly_score"]),
            "social_signal": float(row["comp_social_signal"]),
            "environment_factors": float(row["comp_environment_factors"]),
            "time_of_day_factor": float(row["comp_time_of_day_factor"]),
        },
        cell_center={"lat": float(row["cell_lat"]), "lon": float(row["cell_lon"])},
        emergency_contacts=EMERGENCY_CONTACTS,
        disclaimer=(
            "Analytical decision-support score only; not a guarantee of safety. "
            "Emergency: 112 | Women Helpline: 1091."
        ),
    )


@app.get("/hotspots", response_model=HotspotsResponse)
def get_hotspots(
    city: str = Query(CITY_NAME, description="Pilot city name"),
    min_incidents: int = Query(1, ge=1),
) -> HotspotsResponse:
    state.ensure_loaded()
    assert state.hotspots is not None
    filtered = [HotspotItem(**h) for h in state.hotspots if h["incident_count"] >= min_incidents]
    return HotspotsResponse(city=city, count=len(filtered), hotspots=filtered)


@app.get("/anomalies", response_model=AnomaliesResponse)
def get_anomalies(
    only_flagged: bool = Query(True, description="Return only flagged anomaly cells"),
    limit: int = Query(20, ge=1, le=100),
) -> AnomaliesResponse:
    state.ensure_loaded()
    assert state.anomaly_df is not None
    assert state.risk_df is not None

    loc_map = (
        state.risk_df.groupby("h3_index")["nearest_locality"].first().to_dict()
        if not state.risk_df.empty
        else {}
    )
    df = state.anomaly_df.copy()
    if only_flagged:
        df = df[df["is_anomaly"].astype(bool)]
    df = df.sort_values("anomaly_score", ascending=False).head(limit)

    alerts = [
        AnomalyAlert(
            h3_index=str(r["h3_index"]),
            locality=str(loc_map.get(r["h3_index"], "New Delhi")),
            cell_lat=float(r["cell_lat"]),
            cell_lon=float(r["cell_lon"]),
            anomaly_score=float(r["anomaly_score"]),
            z_score=float(r["z_score"]),
            recent_count=int(r["recent_count"]),
            hist_daily_mean=float(r["hist_daily_mean"]),
            is_anomaly=bool(r["is_anomaly"]),
        )
        for _, r in df.iterrows()
    ]
    return AnomaliesResponse(count=len(alerts), alerts=alerts)


@app.get("/recommendations", response_model=RecommendationsResponse)
def get_recommendations(
    lat: float = Query(...),
    lon: float = Query(...),
    time: str = Query("night"),
) -> RecommendationsResponse:
    time_bucket = time.strip().lower()
    if time_bucket not in TIME_BUCKETS:
        raise HTTPException(status_code=422, detail=f"time must be one of {TIME_BUCKETS}")
    _validate_coordinates(lat, lon)

    row = _lookup_cell_row(lat, lon, time_bucket)
    rec = generate_recommendations(row)
    return RecommendationsResponse(**rec)


@app.get("/route")
def get_safer_route(
    start_lat: float = Query(...),
    start_lon: float = Query(...),
    end_lat: float = Query(...),
    end_lon: float = Query(...),
    time: str = Query("night"),
) -> dict[str, Any]:
    time_bucket = time.strip().lower()
    if time_bucket not in TIME_BUCKETS:
        raise HTTPException(status_code=422, detail=f"time must be one of {TIME_BUCKETS}")
    _validate_coordinates(start_lat, start_lon)
    _validate_coordinates(end_lat, end_lon)
    state.ensure_loaded()
    assert state.risk_df is not None
    return suggest_safer_route(state.risk_df, start_lat, start_lon, end_lat, end_lon, time_bucket)


@app.post("/admin/retrain", response_model=RetrainResponse)
def admin_retrain(
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> RetrainResponse:
    expected = os.getenv("WSA_ADMIN_TOKEN", DEFAULT_ADMIN_TOKEN)
    if x_admin_token != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing admin token.")

    from run_pipeline import run_full_pipeline

    summary = run_full_pipeline()
    state.invalidate()
    state.ensure_loaded()
    return RetrainResponse(
        status="retrained",
        incidents_processed=int(summary["incidents_count"]),
        clusters_found=int(summary["clustering"]["n_clusters"]),
        anomalies_flagged=int(summary["anomalies_flagged"]),
        nlp_f1=float(summary["nlp"]["upgraded_f1"]),
        spearman_rho=float(summary["risk_validation"]["spearman_rho"]),
    )
