"""H3 spatial hex grid system and cell-time aggregation (Day 8)."""

from __future__ import annotations

from math import atan2, cos, radians, sin, sqrt
from typing import Iterable

import h3
import pandas as pd

from src.config import H3_RESOLUTION, TIME_BUCKETS


def lat_lon_to_h3(lat: float, lon: float, resolution: int = H3_RESOLUTION) -> str:
    """Convert WGS84 coordinates to an H3 cell index (supports h3 v3 and v4)."""
    if hasattr(h3, "latlng_to_cell"):
        return str(h3.latlng_to_cell(float(lat), float(lon), resolution))
    return str(h3.geo_to_h3(float(lat), float(lon), resolution))


def h3_to_lat_lon(h3_index: str) -> tuple[float, float]:
    """Return centroid (lat, lon) for an H3 cell."""
    if hasattr(h3, "cell_to_latlng"):
        lat, lon = h3.cell_to_latlng(h3_index)
    else:
        lat, lon = h3.h3_to_geo(h3_index)
    return float(lat), float(lon)


def h3_to_polygon_coords(h3_index: str) -> list[tuple[float, float]]:
    """Return polygon vertices as (lon, lat) pairs for GeoJSON/Shapely."""
    if hasattr(h3, "cell_to_boundary"):
        boundary = h3.cell_to_boundary(h3_index)
    else:
        boundary = h3.h3_to_geo_boundary(h3_index)
    coords = [(float(lon), float(lat)) for lat, lon in boundary]
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def h3_neighbors(h3_index: str, k: int = 1) -> list[str]:
    """Return k-ring H3 neighbors including the center cell."""
    if hasattr(h3, "grid_disk"):
        return [str(c) for c in h3.grid_disk(h3_index, k)]
    return [str(c) for c in h3.k_ring(h3_index, k)]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = (
        sin(dlat / 2.0) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2.0) ** 2
    )
    return 2.0 * r * atan2(sqrt(a), sqrt(1.0 - a))


def aggregate_cell_time(
    incidents_df: pd.DataFrame,
    time_buckets: Iterable[str] = TIME_BUCKETS,
) -> pd.DataFrame:
    """Aggregate incidents into a complete (h3_index, time_bucket) table."""
    if incidents_df.empty:
        return pd.DataFrame(
            columns=[
                "h3_index",
                "time_bucket",
                "cell_lat",
                "cell_lon",
                "incident_count",
                "severity_sum",
                "mean_severity",
                "dominant_crime_type",
            ]
        )

    df = incidents_df.copy()
    if "h3_index" not in df.columns:
        df["h3_index"] = [lat_lon_to_h3(la, lo) for la, lo in zip(df["lat"], df["lon"])]

    cells = sorted(df["h3_index"].unique())
    buckets = list(time_buckets)
    full_idx = pd.MultiIndex.from_product([cells, buckets], names=["h3_index", "time_bucket"])

    grouped = (
        df.groupby(["h3_index", "time_bucket"])
        .agg(
            incident_count=("incident_id", "count"),
            severity_sum=("severity", "sum"),
            mean_severity=("severity", "mean"),
            dominant_crime_type=(
                "crime_type",
                lambda s: s.mode().iloc[0] if not s.mode().empty else "harassment",
            ),
        )
        .reindex(full_idx)
    )
    grouped["incident_count"] = grouped["incident_count"].fillna(0).astype(int)
    grouped["severity_sum"] = grouped["severity_sum"].fillna(0.0)
    grouped["mean_severity"] = grouped["mean_severity"].fillna(0.0)
    grouped["dominant_crime_type"] = grouped["dominant_crime_type"].fillna("none")
    grouped = grouped.reset_index()

    centroids = {c: h3_to_lat_lon(c) for c in cells}
    grouped["cell_lat"] = grouped["h3_index"].map(lambda c: centroids[c][0])
    grouped["cell_lon"] = grouped["h3_index"].map(lambda c: centroids[c][1])
    return grouped
