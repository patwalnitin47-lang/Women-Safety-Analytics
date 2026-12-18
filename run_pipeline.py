"""One-command end-to-end pipeline: ingestion -> features -> ML models -> risk -> audit -> artifacts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib

from src.config import DB_PATH, MODELS_DIR, PROCESSED_DATA_DIR
from src.evaluation.bias_audit import run_bias_and_privacy_audit
from src.evaluation.eda import run_eda
from src.features.engineering import build_cell_features
from src.ingestion.pipeline import run_ingestion_pipeline
from src.models.anomaly import build_cell_timeseries_features, detect_anomalies
from src.models.clustering import (
    evaluate_kmeans_elbow,
    profile_hotspots,
    save_hotspots_geojson,
    tune_and_select_hotspots,
)
from src.models.hotspot_map import build_safety_map, save_map_html
from src.models.nlp import SafetyNLPClassifier, score_and_aggregate_social_signals
from src.models.risk import compute_risk_scores, validate_and_tune_risk_weights
from src.storage.db import write_table


def run_full_pipeline(
    fetch_overpass: bool = False,
    fetch_rss: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Run the complete Women Safety Analytics pipeline end-to-end."""
    t0 = time.perf_counter()
    target_db = db_path or DB_PATH
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Week 1: Ingestion & EDA
    ingested = run_ingestion_pipeline(
        fetch_overpass=fetch_overpass,
        fetch_rss=fetch_rss,
        db_path=target_db,
    )
    incidents = ingested["incidents"]
    pois = ingested["pois"]
    social_posts = ingested["social_posts"]
    localities = ingested["localities"]
    eda_summary = run_eda(incidents)

    # Week 2: Spatial Features & Hotspot Clustering
    cell_features = build_cell_features(incidents, pois, localities)
    kmeans_summary = evaluate_kmeans_elbow(cell_features)
    clustered_incidents, cluster_metrics = tune_and_select_hotspots(incidents)
    hotspot_profiles = profile_hotspots(clustered_incidents)
    save_hotspots_geojson(hotspot_profiles, PROCESSED_DATA_DIR / "hotspots.geojson")

    # Week 3: Anomaly Detection, NLP Social Signals, and Risk Scoring
    ts_features = build_cell_timeseries_features(incidents, recent_days=10)
    anomaly_df, anomaly_metrics = detect_anomalies(ts_features)

    nlp_clf = SafetyNLPClassifier()
    scored_social_df, social_cell_df, nlp_metrics = score_and_aggregate_social_signals(
        social_posts, classifier=nlp_clf
    )

    best_weights, risk_val_report = validate_and_tune_risk_weights(
        incidents, pois, localities, anomaly_df=anomaly_df, social_cell_df=social_cell_df
    )
    risk_df = compute_risk_scores(
        cell_features, anomaly_df=anomaly_df, social_cell_df=social_cell_df, weights=best_weights
    )

    # Persist processed tables & artifacts
    write_table(cell_features, "cell_features", target_db)
    write_table(anomaly_df, "anomalies", target_db)
    write_table(scored_social_df, "social_posts_scored", target_db)
    write_table(risk_df, "risk_scores", target_db)

    risk_df.to_csv(PROCESSED_DATA_DIR / "risk_scores.csv", index=False)
    joblib.dump(nlp_clf, MODELS_DIR / "nlp_classifier.joblib")

    # Generate interactive Folium map snapshot for night peak
    night_risk = risk_df[risk_df["time_bucket"] == "night"]
    flagged_anomalies = (
        anomaly_df[anomaly_df["is_anomaly"]]
        .merge(
            risk_df.groupby("h3_index")["nearest_locality"].first().reset_index(),
            on="h3_index",
            how="left",
        )
        .to_dict(orient="records")
    )
    fmap = build_safety_map(night_risk, hotspots=hotspot_profiles, anomalies=flagged_anomalies)
    save_map_html(fmap, PROCESSED_DATA_DIR / "delhi_safety_map.html")

    # Week 4: Privacy & Bias Audit
    audit_report = run_bias_and_privacy_audit(incidents, risk_df, scored_social_df)

    elapsed = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "status": "success",
        "elapsed_seconds": elapsed,
        "incidents_count": int(len(incidents)),
        "social_posts_count": int(len(scored_social_df)),
        "pois_count": int(len(pois)),
        "eda": eda_summary,
        "kmeans": {
            "best_k": kmeans_summary["best_k"],
            "best_silhouette": kmeans_summary["best_silhouette"],
        },
        "clustering": {
            k: v for k, v in cluster_metrics.items() if k != "comparison"
        },
        "clustering_comparison": cluster_metrics.get("comparison", []),
        "anomalies_flagged": int(anomaly_df["is_anomaly"].sum()),
        "anomaly_detection": anomaly_metrics,
        "nlp": nlp_metrics,
        "risk_weights": best_weights,
        "risk_validation": risk_val_report,
        "audit": audit_report,
    }
    (PROCESSED_DATA_DIR / "pipeline_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_full_pipeline()
    print(json.dumps(result, indent=2))
