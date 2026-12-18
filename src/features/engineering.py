"""Spatial & environmental feature engineering per H3 cell and time bucket (Day 9)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.grid import aggregate_cell_time, h3_to_lat_lon, haversine_km


def _min_distance_km(
    cell_coords: list[tuple[float, float]],
    target_coords: list[tuple[float, float]],
) -> np.ndarray:
    """Compute nearest-neighbor haversine distance (km) from each cell to a set of POIs."""
    if not target_coords:
        return np.full(len(cell_coords), 5.0, dtype=float)
    dists = np.empty(len(cell_coords), dtype=float)
    for idx, (clat, clon) in enumerate(cell_coords):
        dists[idx] = min(haversine_km(clat, clon, tlat, tlon) for tlat, tlon in target_coords)
    return dists


def _poi_count_within_km(
    cell_coords: list[tuple[float, float]],
    poi_coords: list[tuple[float, float]],
    radius_km: float = 1.5,
) -> np.ndarray:
    if not poi_coords:
        return np.zeros(len(cell_coords), dtype=int)
    counts = np.zeros(len(cell_coords), dtype=int)
    for idx, (clat, clon) in enumerate(cell_coords):
        counts[idx] = sum(
            1 for plat, plon in poi_coords if haversine_km(clat, clon, plat, plon) <= radius_km
        )
    return counts


def build_cell_features(
    incidents_df: pd.DataFrame,
    pois_df: pd.DataFrame,
    localities_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build full spatial + environmental + temporal feature table per (h3_index, time_bucket)."""
    cell_time = aggregate_cell_time(incidents_df)
    if cell_time.empty:
        return cell_time

    # Cell-level total & night ratio
    cell_totals = (
        incidents_df.assign(is_night=(incidents_df["time_bucket"] == "night").astype(int))
        .groupby("h3_index")
        .agg(
            total_cell_incidents=("incident_id", "count"),
            total_cell_severity=("severity", "sum"),
            night_incidents=("is_night", "sum"),
            distinct_crime_types=("crime_type", "nunique"),
        )
        .reset_index()
    )
    cell_totals["night_ratio"] = (
        cell_totals["night_incidents"] / cell_totals["total_cell_incidents"].clip(lower=1)
    )

    unique_cells = sorted(cell_time["h3_index"].unique())
    cell_coords = [h3_to_lat_lon(c) for c in unique_cells]

    def _coords(cat: str) -> list[tuple[float, float]]:
        sub = pois_df[pois_df["category"] == cat]
        return list(zip(sub["lat"].astype(float), sub["lon"].astype(float)))

    all_poi_coords = list(zip(pois_df["lat"].astype(float), pois_df["lon"].astype(float)))
    police_coords = _coords("police")
    transit_coords = _coords("metro_transit")
    hospital_coords = _coords("hospital")
    lighting_coords = _coords("lighting_hub")
    nightlife_coords = _coords("nightlife_bar")

    dist_police = _min_distance_km(cell_coords, police_coords)
    dist_transit = _min_distance_km(cell_coords, transit_coords)
    dist_hospital = _min_distance_km(cell_coords, hospital_coords)
    dist_lighting = _min_distance_km(cell_coords, lighting_coords)
    poi_density = _poi_count_within_km(cell_coords, all_poi_coords, radius_km=1.5)
    nightlife_count = _poi_count_within_km(cell_coords, nightlife_coords, radius_km=1.2)

    # Nearest locality metadata (lighting_score, pop_density, nearest_locality)
    nearest_locality = ["New Delhi"] * len(unique_cells)
    loc_lighting = np.full(len(unique_cells), 0.65, dtype=float)
    pop_density = np.full(len(unique_cells), 0.75, dtype=float)

    if localities_df is not None and not localities_df.empty:
        loc_rows = localities_df.to_dict(orient="records")
        for idx, (clat, clon) in enumerate(cell_coords):
            best = min(
                loc_rows,
                key=lambda r: haversine_km(clat, clon, float(r["lat"]), float(r["lon"])),
            )
            nearest_locality[idx] = str(best["name"])
            loc_lighting[idx] = float(best.get("lighting_score", 0.65))
            pop_density[idx] = float(best.get("pop_density", 0.75))

    # Lighting proxy combines locality lighting baseline and distance to well-lit hubs
    lighting_proxy = np.clip(loc_lighting - 0.08 * np.minimum(dist_lighting, 4.0), 0.1, 1.0)
    poor_lighting_risk = 1.0 - lighting_proxy
    isolation_risk = np.clip(
        0.5 * np.minimum(dist_transit / 3.0, 1.0) + 0.5 * np.minimum(dist_police / 3.5, 1.0),
        0.0,
        1.0,
    )
    nightlife_risk = np.clip(nightlife_count / 2.0, 0.0, 1.0)
    environment_risk = np.clip(
        0.45 * poor_lighting_risk + 0.40 * isolation_risk + 0.15 * nightlife_risk,
        0.0,
        1.0,
    )

    env_df = pd.DataFrame(
        {
            "h3_index": unique_cells,
            "nearest_locality": nearest_locality,
            "dist_police_km": np.round(dist_police, 3),
            "dist_transit_km": np.round(dist_transit, 3),
            "dist_hospital_km": np.round(dist_hospital, 3),
            "poi_density_1500m": poi_density,
            "nightlife_poi_count": nightlife_count,
            "lighting_proxy": np.round(lighting_proxy, 3),
            "pop_density_proxy": np.round(pop_density, 3),
            "isolation_risk": np.round(isolation_risk, 3),
            "environment_risk": np.round(environment_risk, 3),
        }
    )

    features = cell_time.merge(cell_totals, on="h3_index", how="left").merge(
        env_df, on="h3_index", how="left"
    )
    return features
