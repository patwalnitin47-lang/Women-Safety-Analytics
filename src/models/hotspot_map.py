"""Interactive Folium heatmap and hotspot polygon map builder (Day 13)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import folium
import pandas as pd
from folium.plugins import HeatMap

from src.config import CITY_CENTER
from src.features.grid import h3_to_polygon_coords


def build_safety_map(
    risk_df: pd.DataFrame,
    hotspots: list[dict[str, Any]] | None = None,
    anomalies: list[dict[str, Any]] | None = None,
    route_coords: list[tuple[float, float]] | None = None,
    center: tuple[float, float] = CITY_CENTER,
) -> folium.Map:
    """Build a multi-layer Folium map with H3 risk hexes, heatmap, hotspot polygons, and alerts."""
    fmap = folium.Map(location=list(center), zoom_start=11, tiles="OpenStreetMap")

    # Layer 1: H3 risk hexagons
    if not risk_df.empty:
        hex_group = folium.FeatureGroup(name="H3 Risk Cells", show=True)
        for _, row in risk_df.iterrows():
            score = float(row["risk_score"])
            level = str(row["risk_level"])
            color = "#d62728" if level == "High" else ("#ff7f0e" if level == "Medium" else "#2ca02c")
            coords = h3_to_polygon_coords(str(row["h3_index"]))
            latlon_coords = [[lat, lon] for lon, lat in coords]
            popup_html = (
                f"<b>{row.get('nearest_locality', 'Delhi Cell')}</b><br>"
                f"H3: <code>{row['h3_index']}</code><br>"
                f"Time: {row['time_bucket']}<br>"
                f"Risk Score: <b>{score:.1f}/100 ({level})</b><br>"
                f"Top Factor: {row.get('top_factor', 'N/A')}"
            )
            folium.Polygon(
                locations=latlon_coords,
                color=color,
                weight=1.2,
                fill=True,
                fill_color=color,
                fill_opacity=0.45,
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"{row.get('nearest_locality', '')}: {score:.1f} ({level})",
            ).add_to(hex_group)
        hex_group.add_to(fmap)

        # Layer 2: Density Heatmap
        heat_data = [
            [float(r["cell_lat"]), float(r["cell_lon"]), float(r["risk_score"]) / 100.0]
            for _, r in risk_df.iterrows()
        ]
        HeatMap(heat_data, name="Risk Heatmap", radius=22, blur=16, min_opacity=0.25).add_to(fmap)

    # Layer 3: Hotspot Polygons
    if hotspots:
        hs_group = folium.FeatureGroup(name="Hotspot Polygons", show=True)
        for hs in hotspots:
            geom = hs.get("geometry", {})
            if geom.get("type") == "Polygon":
                ring = [[lat, lon] for lon, lat in geom["coordinates"][0]]
                folium.Polygon(
                    locations=ring,
                    color="#8b0000",
                    weight=2.2,
                    dash_array="5",
                    fill=False,
                    popup=(
                        f"<b>Hotspot #{hs['severity_rank']}: {hs['label']}</b><br>"
                        f"Incidents: {hs['incident_count']} | Peak: {hs['peak_time_bucket']}"
                    ),
                ).add_to(hs_group)
        hs_group.add_to(fmap)

    # Layer 4: Anomaly Alert Markers
    if anomalies:
        anom_group = folium.FeatureGroup(name="Anomaly Alerts", show=True)
        for al in anomalies[:15]:
            folium.Marker(
                location=[float(al["cell_lat"]), float(al["cell_lon"])],
                icon=folium.Icon(color="red", icon="exclamation-triangle", prefix="fa"),
                popup=(
                    f"<b>ANOMALY: {al.get('nearest_locality', al['h3_index'])}</b><br>"
                    f"Score: {al['anomaly_score']:.2f} | Z-Score: {al.get('z_score', 0):.2f}<br>"
                    f"Recent Count: {al.get('recent_count', 0)}"
                ),
            ).add_to(anom_group)
        anom_group.add_to(fmap)

    # Layer 5: Optional Safer Route polyline
    if route_coords and len(route_coords) >= 2:
        folium.PolyLine(
            locations=[[lat, lon] for lat, lon in route_coords],
            color="#1f77b4",
            weight=5,
            opacity=0.85,
            tooltip="Suggested Safer Route",
        ).add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap


def save_map_html(fmap: folium.Map, output_path: Path) -> None:
    """Save Folium map to an HTML file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(output_path))
