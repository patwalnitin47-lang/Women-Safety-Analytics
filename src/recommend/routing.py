"""Safer-route suggestion minimizing risk-weighted distance across H3 neighbors (Day 22/25)."""

from __future__ import annotations

import heapq
from typing import Any

import pandas as pd

from src.features.grid import h3_neighbors, h3_to_lat_lon, haversine_km, lat_lon_to_h3


def suggest_safer_route(
    risk_df: pd.DataFrame,
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    time_bucket: str = "night",
    risk_penalty: float = 2.5,
) -> dict[str, Any]:
    """Find a low-risk path between two coordinates over the observed H3 risk grid."""
    sub = risk_df[risk_df["time_bucket"] == time_bucket].copy()
    if sub.empty:
        return {
            "waypoints": [[start_lat, start_lon], [end_lat, end_lon]],
            "cell_ids": [],
            "avg_risk_score": 0.0,
            "max_risk_score": 0.0,
            "total_distance_km": round(haversine_km(start_lat, start_lon, end_lat, end_lon), 3),
        }

    cell_lookup = {
        str(r["h3_index"]): {
            "lat": float(r["cell_lat"]),
            "lon": float(r["cell_lon"]),
            "risk": float(r["risk_score"]),
            "locality": str(r.get("nearest_locality", "")),
        }
        for _, r in sub.iterrows()
    }

    def _nearest_cell(lat: float, lon: float) -> str:
        direct = lat_lon_to_h3(lat, lon)
        if direct in cell_lookup:
            return direct
        return min(
            cell_lookup.keys(),
            key=lambda cid: haversine_km(lat, lon, cell_lookup[cid]["lat"], cell_lookup[cid]["lon"]),
        )

    start_cell = _nearest_cell(start_lat, start_lon)
    end_cell = _nearest_cell(end_lat, end_lon)

    if start_cell == end_cell:
        info = cell_lookup[start_cell]
        return {
            "waypoints": [[start_lat, start_lon], [info["lat"], info["lon"]], [end_lat, end_lon]],
            "cell_ids": [start_cell],
            "avg_risk_score": round(info["risk"], 2),
            "max_risk_score": round(info["risk"], 2),
            "total_distance_km": round(haversine_km(start_lat, start_lon, end_lat, end_lon), 3),
        }

    # Build sparse spatial graph connecting H3 k-ring(2) neighbors + nearest 4 cells so graph is connected
    adj: dict[str, set[str]] = {cid: set() for cid in cell_lookup}
    all_cells = list(cell_lookup.keys())
    for cid in all_cells:
        for nb in h3_neighbors(cid, k=2):
            if nb in cell_lookup and nb != cid:
                adj[cid].add(nb)
        # Ensure connectivity across sparse regions by linking nearest 4 grid cells
        clat, clon = cell_lookup[cid]["lat"], cell_lookup[cid]["lon"]
        nearest = sorted(
            (c for c in all_cells if c != cid),
            key=lambda c: haversine_km(clat, clon, cell_lookup[c]["lat"], cell_lookup[c]["lon"]),
        )[:4]
        for nb in nearest:
            adj[cid].add(nb)
            adj[nb].add(cid)

    # Dijkstra with risk-weighted edge cost
    pq: list[tuple[float, str]] = [(0.0, start_cell)]
    dist: dict[str, float] = {start_cell: 0.0}
    prev: dict[str, str | None] = {start_cell: None}

    while pq:
        cost, u = heapq.heappop(pq)
        if u == end_cell:
            break
        if cost > dist.get(u, float("inf")):
            continue
        u_info = cell_lookup[u]
        for v in adj[u]:
            v_info = cell_lookup[v]
            d_km = haversine_km(u_info["lat"], u_info["lon"], v_info["lat"], v_info["lon"])
            edge_cost = d_km * (1.0 + risk_penalty * (v_info["risk"] / 100.0))
            nd = cost + edge_cost
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    # Reconstruct path
    path_cells: list[str] = []
    cur: str | None = end_cell
    while cur is not None:
        path_cells.append(cur)
        cur = prev.get(cur)
    path_cells.reverse()

    waypoints: list[list[float]] = [[start_lat, start_lon]]
    for cid in path_cells:
        lat, lon = h3_to_lat_lon(cid)
        waypoints.append([round(lat, 6), round(lon, 6)])
    waypoints.append([end_lat, end_lon])

    risks = [cell_lookup[c]["risk"] for c in path_cells]
    total_km = sum(
        haversine_km(waypoints[i][0], waypoints[i][1], waypoints[i + 1][0], waypoints[i + 1][1])
        for i in range(len(waypoints) - 1)
    )
    return {
        "waypoints": waypoints,
        "cell_ids": path_cells,
        "avg_risk_score": round(sum(risks) / max(1, len(risks)), 2),
        "max_risk_score": round(max(risks) if risks else 0.0, 2),
        "total_distance_km": round(total_km, 3),
    }
