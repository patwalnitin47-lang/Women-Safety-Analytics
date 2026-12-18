"""Hotspot detection with K-Means, DBSCAN, and HDBSCAN + evaluation (Days 10-14)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint, Point, mapping
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED

EARTH_RADIUS_KM = 6371.0


def evaluate_kmeans_elbow(
    cell_features_df: pd.DataFrame,
    k_range: range = range(3, 11),
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run K-Means baseline over cell risk profiles and select k via silhouette."""
    cell_summary = (
        cell_features_df.groupby("h3_index")
        .agg(
            cell_lat=("cell_lat", "first"),
            cell_lon=("cell_lon", "first"),
            total_cell_incidents=("total_cell_incidents", "first"),
            total_cell_severity=("total_cell_severity", "first"),
            night_ratio=("night_ratio", "first"),
            environment_risk=("environment_risk", "first"),
        )
        .reset_index()
    )
    feature_cols = [
        "total_cell_incidents",
        "total_cell_severity",
        "night_ratio",
        "environment_risk",
    ]
    X = StandardScaler().fit_transform(cell_summary[feature_cols].fillna(0.0).to_numpy())

    max_k = min(max(k_range), max(3, len(cell_summary) - 1))
    valid_ks = [k for k in k_range if 2 <= k < len(cell_summary)]
    if not valid_ks:
        valid_ks = [min(2, max(1, len(cell_summary)))]

    inertias: dict[int, float] = {}
    silhouettes: dict[int, float] = {}
    best_k = valid_ks[0]
    best_sil = -1.0
    best_labels = np.zeros(len(cell_summary), dtype=int)

    for k in valid_ks:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(X)
        inertias[k] = float(km.inertia_)
        if len(set(labels)) > 1:
            sil = float(silhouette_score(X, labels))
            silhouettes[k] = round(sil, 4)
            if sil > best_sil:
                best_sil = sil
                best_k = k
                best_labels = labels
        else:
            silhouettes[k] = 0.0

    cell_summary["kmeans_cluster"] = best_labels
    return {
        "best_k": int(best_k),
        "best_silhouette": round(best_sil, 4),
        "inertias": inertias,
        "silhouettes": silhouettes,
        "cell_assignments": cell_summary,
    }


def fit_density_hotspots(
    incidents_df: pd.DataFrame,
    method: str = "dbscan",
    eps_km: float = 0.85,
    min_samples: int = 12,
    min_cluster_size: int = 15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cluster incident coordinates using haversine DBSCAN or HDBSCAN."""
    df = incidents_df.copy()
    if len(df) < 10:
        df["cluster_id"] = -1
        return df, {"method": method, "n_clusters": 0, "silhouette": 0.0, "davies_bouldin": 0.0}

    coords_rad = np.radians(df[["lat", "lon"]].to_numpy(dtype=float))
    if method.lower() == "hdbscan":
        model = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=max(5, min_samples // 2),
            metric="haversine",
        )
        labels = model.fit_predict(coords_rad)
    else:
        eps_rad = eps_km / EARTH_RADIUS_KM
        model = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine")
        labels = model.fit_predict(coords_rad)

    df["cluster_id"] = labels

    non_noise = df["cluster_id"] != -1
    unique_clusters = sorted(c for c in df.loc[non_noise, "cluster_id"].unique())
    sil = 0.0
    db_idx = 0.0
    if len(unique_clusters) >= 2 and non_noise.sum() > len(unique_clusters):
        valid_coords = df.loc[non_noise, ["lat", "lon"]].to_numpy(dtype=float)
        valid_labels = df.loc[non_noise, "cluster_id"].to_numpy()
        sil = float(silhouette_score(valid_coords, valid_labels))
        db_idx = float(davies_bouldin_score(valid_coords, valid_labels))

    metrics = {
        "method": method.lower(),
        "n_clusters": len(unique_clusters),
        "noise_ratio": round(float((df["cluster_id"] == -1).mean()), 4),
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db_idx, 4),
    }
    return df, metrics


def tune_and_select_hotspots(incidents_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare DBSCAN & HDBSCAN hyperparameter configs and pick the highest-silhouette valid clustering."""
    candidates = [
        {"method": "dbscan", "eps_km": 0.65, "min_samples": 12},
        {"method": "dbscan", "eps_km": 0.85, "min_samples": 15},
        {"method": "dbscan", "eps_km": 1.10, "min_samples": 18},
        {"method": "hdbscan", "min_cluster_size": 25, "min_samples": 12},
        {"method": "hdbscan", "min_cluster_size": 40, "min_samples": 15},
    ]
    best_df = None
    best_metrics = None
    best_score = -1.0
    comparison: list[dict[str, Any]] = []

    for cfg in candidates:
        clustered_df, metrics = fit_density_hotspots(incidents_df, **cfg)
        metrics_entry = {**cfg, **metrics}
        comparison.append(metrics_entry)
        # Prefer configurations with >= 5 meaningful clusters and high silhouette
        if metrics["n_clusters"] >= 5 and metrics["silhouette"] > best_score:
            best_score = metrics["silhouette"]
            best_df = clustered_df
            best_metrics = metrics_entry

    if best_df is None or best_metrics is None:
        best_df, best_metrics = fit_density_hotspots(incidents_df, method="dbscan", eps_km=0.95, min_samples=10)
    else:
        best_metrics = dict(best_metrics)

    stability = compute_monthly_cluster_stability(best_df)
    best_metrics["monthly_stability_ari"] = stability
    best_metrics["comparison"] = comparison
    return best_df, best_metrics


def compute_monthly_cluster_stability(clustered_df: pd.DataFrame) -> float:
    """Measure spatial cluster assignment stability between early and recent months via ARI."""
    if "month" not in clustered_df.columns or clustered_df["month"].nunique() < 2:
        return 1.0

    months = sorted(clustered_df["month"].unique())
    mid = len(months) // 2
    early = clustered_df[clustered_df["month"].isin(months[:mid])]
    late = clustered_df[clustered_df["month"].isin(months[mid:])]
    if len(early) < 30 or len(late) < 30:
        return 1.0

    early_c, _ = fit_density_hotspots(early, method="dbscan", eps_km=0.9, min_samples=8)
    late_c, _ = fit_density_hotspots(late, method="dbscan", eps_km=0.9, min_samples=8)

    # Compare dominant cluster assignment per H3 cell where both halves have incidents
    if "h3_index" not in early_c.columns or "h3_index" not in late_c.columns:
        return 0.75
    e_cell = early_c.groupby("h3_index")["cluster_id"].agg(lambda s: s.mode().iloc[0])
    l_cell = late_c.groupby("h3_index")["cluster_id"].agg(lambda s: s.mode().iloc[0])
    common = e_cell.index.intersection(l_cell.index)
    if len(common) < 5:
        return 0.75
    ari = float(adjusted_rand_score(e_cell.loc[common], l_cell.loc[common]))
    return round(max(0.0, ari), 4)


def profile_hotspots(clustered_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build temporal profiles, severity rank, and polygon GeoJSON for each hotspot cluster."""
    valid = clustered_df[clustered_df["cluster_id"] != -1]
    if valid.empty:
        return []

    profiles: list[dict[str, Any]] = []
    for cid, grp in valid.groupby("cluster_id"):
        points = [(float(lon), float(lat)) for lon, lat in zip(grp["lon"], grp["lat"])]
        if len(points) >= 3:
            poly = MultiPoint(points).convex_hull.buffer(0.0025)
        else:
            poly = Point(points[0]).buffer(0.004)

        peak_hour = int(grp["hour"].mode().iloc[0]) if "hour" in grp.columns else 21
        peak_bucket = (
            str(grp["time_bucket"].mode().iloc[0]) if "time_bucket" in grp.columns else "night"
        )
        crime_mix = grp["crime_type"].value_counts(normalize=True).round(3).to_dict()
        dominant_crime = str(grp["crime_type"].mode().iloc[0])
        locality_label = (
            str(grp["locality_hint"].mode().iloc[0])
            if "locality_hint" in grp.columns and not grp["locality_hint"].isna().all()
            else f"Cluster {cid}"
        )
        mean_sev = float(grp["severity"].mean())
        incident_count = int(len(grp))
        severity_score = round(incident_count * mean_sev, 2)

        profiles.append(
            {
                "cluster_id": int(cid),
                "label": locality_label,
                "incident_count": incident_count,
                "mean_severity": round(mean_sev, 2),
                "severity_score": severity_score,
                "centroid_lat": round(float(grp["lat"].mean()), 6),
                "centroid_lon": round(float(grp["lon"].mean()), 6),
                "peak_hour": peak_hour,
                "peak_time_bucket": peak_bucket,
                "dominant_crime_type": dominant_crime,
                "crime_mix": crime_mix,
                "geometry": mapping(poly),
            }
        )

    # Sort descending by severity_score and assign severity_rank (1 = highest)
    profiles.sort(key=lambda p: p["severity_score"], reverse=True)
    for rank, prof in enumerate(profiles, start=1):
        prof["severity_rank"] = rank
    return profiles


def save_hotspots_geojson(profiles: list[dict[str, Any]], output_path: Path) -> None:
    """Export hotspot profiles as a standard GeoJSON FeatureCollection."""
    features = []
    for p in profiles:
        props = {k: v for k, v in p.items() if k != "geometry"}
        features.append({"type": "Feature", "properties": props, "geometry": p["geometry"]})
    fc = {"type": "FeatureCollection", "features": features}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(fc, indent=2), encoding="utf-8")
