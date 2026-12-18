"""Comprehensive unit and integration tests for Women Safety Analytics (Day 27)."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app, state
from src.config import DEFAULT_ADMIN_TOKEN
from src.evaluation.bias_audit import run_bias_and_privacy_audit
from src.features.engineering import build_cell_features
from src.features.grid import aggregate_cell_time, h3_to_lat_lon, lat_lon_to_h3
from src.ingestion.crime_loader import assign_time_bucket, clean_incidents, strip_pii
from src.ingestion.osm_loader import DELHI_LOCALITIES, load_or_fetch_osm_data
from src.ingestion.social_collector import generate_anonymized_social_dataset
from src.ingestion.synthetic_generator import generate_synthetic_incidents
from src.models.anomaly import build_cell_timeseries_features, detect_anomalies
from src.models.clustering import profile_hotspots, tune_and_select_hotspots
from src.models.nlp import SafetyNLPClassifier, extract_location, score_and_aggregate_social_signals
from src.models.risk import classify_risk_level, compute_risk_scores, validate_and_tune_risk_weights
from src.recommend.engine import generate_recommendations
from src.recommend.routing import suggest_safer_route


@pytest.fixture(scope="module")
def sample_pipeline_data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("wsa_test")
    raw_inc = generate_synthetic_incidents(n_incidents=600, days=90, output_path=tmp / "inc.csv")
    incidents = clean_incidents(raw_inc)
    incidents["h3_index"] = [lat_lon_to_h3(la, lo) for la, lo in zip(incidents["lat"], incidents["lon"])]
    pois, _ = load_or_fetch_osm_data(raw_dir=tmp, fetch_overpass=False)
    social = generate_anonymized_social_dataset(n_posts=160, days=90, output_path=tmp / "soc.csv")
    localities = pd.DataFrame(DELHI_LOCALITIES)
    return incidents, pois, social, localities


def test_pii_stripping_and_time_buckets():
    raw = "User @rahul_99 called 9876543210 or emailed test@example.com near metro"
    cleaned = strip_pii(raw)
    assert "@rahul_99" not in cleaned
    assert "9876543210" not in cleaned
    assert "test@example.com" not in cleaned

    assert assign_time_bucket(8) == "morning"
    assert assign_time_bucket(14) == "afternoon"
    assert assign_time_bucket(19) == "evening"
    assert assign_time_bucket(23) == "night"
    assert assign_time_bucket(2) == "night"


def test_h3_grid_and_feature_engineering(sample_pipeline_data):
    incidents, pois, _, localities = sample_pipeline_data
    cell = lat_lon_to_h3(28.6315, 77.2167)
    lat, lon = h3_to_lat_lon(cell)
    assert 28.5 <= lat <= 28.7
    assert 77.1 <= lon <= 77.3

    agg = aggregate_cell_time(incidents)
    assert len(agg) == incidents["h3_index"].nunique() * 4

    feats = build_cell_features(incidents, pois, localities)
    required = {"dist_police_km", "dist_transit_km", "lighting_proxy", "environment_risk", "night_ratio"}
    assert required.issubset(feats.columns)
    assert (feats["environment_risk"] >= 0.0).all() and (feats["environment_risk"] <= 1.0).all()


def test_clustering_hotspots(sample_pipeline_data):
    incidents, _, _, _ = sample_pipeline_data
    clustered, metrics = tune_and_select_hotspots(incidents)
    assert metrics["n_clusters"] >= 4
    assert metrics["silhouette"] > 0.35
    profiles = profile_hotspots(clustered)
    assert len(profiles) == metrics["n_clusters"]
    assert profiles[0]["severity_rank"] == 1
    assert profiles[0]["geometry"]["type"] == "Polygon"


def test_anomaly_detection_and_nlp(sample_pipeline_data):
    incidents, _, social, _ = sample_pipeline_data
    ts_df = build_cell_timeseries_features(incidents, recent_days=10)
    anom_df, anom_metrics = detect_anomalies(ts_df)
    assert "anomaly_score" in anom_df.columns
    assert anom_metrics["precision_at_10"] >= 0.5

    clf = SafetyNLPClassifier()
    scored_soc, cell_sig, nlp_metrics = score_and_aggregate_social_signals(social, classifier=clf)
    assert nlp_metrics["upgraded_f1"] >= 0.80
    assert not cell_sig.empty
    loc_name, lat, lon = extract_location("Streetlights broken near Hauz Khas metro exit")
    assert loc_name is not None and lat is not None and lon is not None


def test_risk_scoring_recommendations_routing_and_audit(sample_pipeline_data):
    incidents, pois, social, localities = sample_pipeline_data
    feats = build_cell_features(incidents, pois, localities)
    ts_df = build_cell_timeseries_features(incidents, recent_days=10)
    anom_df, _ = detect_anomalies(ts_df)
    scored_soc, cell_sig, _ = score_and_aggregate_social_signals(social)
    weights, val_report = validate_and_tune_risk_weights(
        incidents, pois, localities, anomaly_df=anom_df, social_cell_df=cell_sig
    )
    assert "spearman_rho" in val_report

    risk_df = compute_risk_scores(feats, anom_df, cell_sig, weights=weights)
    assert (risk_df["risk_score"] >= 0.0).all() and (risk_df["risk_score"] <= 100.0).all()
    assert classify_risk_level(15) == "Low"
    assert classify_risk_level(50) == "Medium"
    assert classify_risk_level(80) == "High"

    sample_row = risk_df.sort_values("risk_score", ascending=False).iloc[0]
    rec = generate_recommendations(sample_row)
    assert rec["citizen_recommendations"]
    assert rec["authority_recommendations"]
    assert rec["emergency_contacts"]["women_helpline"] == "1091"

    route = suggest_safer_route(risk_df, 28.6315, 77.2167, 28.5494, 77.2001, time_bucket="night")
    assert len(route["waypoints"]) >= 2
    assert route["total_distance_km"] > 0

    audit = run_bias_and_privacy_audit(incidents, risk_df, scored_soc)
    assert audit["privacy_audit"]["dpdp_2023_compliant"] is True


def test_fastapi_endpoints():
    state.invalidate()
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_risk = client.get("/risk", params={"lat": 28.6315, "lon": 77.2167, "time": "night"})
    assert r_risk.status_code == 200
    body = r_risk.json()
    assert 0.0 <= body["risk_score"] <= 100.0
    assert body["emergency_contacts"]["national_emergency"] == "112"

    r_bad = client.get("/risk", params={"lat": 12.97, "lon": 77.59, "time": "night"})
    assert r_bad.status_code == 400

    r_hs = client.get("/hotspots")
    assert r_hs.status_code == 200
    assert r_hs.json()["count"] >= 1

    r_anom = client.get("/anomalies")
    assert r_anom.status_code == 200

    r_rec = client.get("/recommendations", params={"lat": 28.5562, "lon": 77.1737, "time": "night"})
    assert r_rec.status_code == 200
    assert r_rec.json()["citizen_recommendations"]

    r_route = client.get(
        "/route",
        params={"start_lat": 28.6315, "start_lon": 77.2167, "end_lat": 28.5494, "end_lon": 77.2001},
    )
    assert r_route.status_code == 200
    assert len(r_route.json()["waypoints"]) >= 2

    r_unauth = client.post("/admin/retrain")
    assert r_unauth.status_code == 401

    r_auth = client.post("/admin/retrain", headers={"X-Admin-Token": DEFAULT_ADMIN_TOKEN})
    assert r_auth.status_code == 200
    assert r_auth.json()["status"] == "retrained"
