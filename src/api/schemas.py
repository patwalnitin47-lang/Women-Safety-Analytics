"""Pydantic response schemas for the Women Safety Analytics REST API (Day 23)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RiskResponse(BaseModel):
    h3_index: str
    locality: str
    time_bucket: str
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_level: str
    top_factors: list[str]
    components: dict[str, float]
    cell_center: dict[str, float]
    emergency_contacts: dict[str, str]
    disclaimer: str


class HotspotItem(BaseModel):
    cluster_id: int
    severity_rank: int
    label: str
    incident_count: int
    mean_severity: float
    severity_score: float
    centroid_lat: float
    centroid_lon: float
    peak_hour: int
    peak_time_bucket: str
    dominant_crime_type: str
    crime_mix: dict[str, float]
    geometry: dict[str, Any]


class HotspotsResponse(BaseModel):
    city: str
    count: int
    hotspots: list[HotspotItem]


class AnomalyAlert(BaseModel):
    h3_index: str
    locality: str
    cell_lat: float
    cell_lon: float
    anomaly_score: float
    z_score: float
    recent_count: int
    hist_daily_mean: float
    is_anomaly: bool


class AnomaliesResponse(BaseModel):
    count: int
    alerts: list[AnomalyAlert]


class RecommendationsResponse(BaseModel):
    h3_index: str
    locality: str
    time_bucket: str
    risk_score: float
    risk_level: str
    citizen_recommendations: list[str]
    authority_recommendations: list[str]
    emergency_contacts: dict[str, str]
    disclaimer: str


class RetrainResponse(BaseModel):
    status: str
    incidents_processed: int
    clusters_found: int
    anomalies_flagged: int
    nlp_f1: float
    spearman_rho: float
