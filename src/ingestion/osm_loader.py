"""OpenStreetMap / Overpass POI & boundary loader with Delhi reference cache (Day 4)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import CITY_BBOX, CITY_NAME, RAW_DATA_DIR

logger = logging.getLogger(__name__)

# Verified New Delhi localities & urban hubs (coordinates in WGS84)
DELHI_LOCALITIES: list[dict[str, Any]] = [
    {"name": "Connaught Place", "lat": 28.6315, "lon": 77.2167, "zone": "Central", "lighting_score": 0.88, "pop_density": 0.85, "nightlife": True},
    {"name": "Hauz Khas", "lat": 28.5494, "lon": 77.2001, "zone": "South", "lighting_score": 0.72, "pop_density": 0.76, "nightlife": True},
    {"name": "Karol Bagh", "lat": 28.6519, "lon": 77.1909, "zone": "Central", "lighting_score": 0.78, "pop_density": 0.92, "nightlife": False},
    {"name": "Lajpat Nagar", "lat": 28.5677, "lon": 77.2433, "zone": "South", "lighting_score": 0.74, "pop_density": 0.86, "nightlife": False},
    {"name": "Dwarka Sector 10", "lat": 28.5811, "lon": 77.0588, "zone": "West", "lighting_score": 0.65, "pop_density": 0.68, "nightlife": False},
    {"name": "Rohini Sector 7", "lat": 28.7041, "lon": 77.1180, "zone": "North", "lighting_score": 0.60, "pop_density": 0.80, "nightlife": False},
    {"name": "Saket", "lat": 28.5245, "lon": 77.2066, "zone": "South", "lighting_score": 0.80, "pop_density": 0.78, "nightlife": True},
    {"name": "Chandni Chowk", "lat": 28.6506, "lon": 77.2303, "zone": "North", "lighting_score": 0.68, "pop_density": 0.96, "nightlife": False},
    {"name": "Anand Vihar ISBT", "lat": 28.6469, "lon": 77.3160, "zone": "East", "lighting_score": 0.54, "pop_density": 0.90, "nightlife": False},
    {"name": "Nehru Place", "lat": 28.5491, "lon": 77.2533, "zone": "South", "lighting_score": 0.66, "pop_density": 0.82, "nightlife": False},
    {"name": "Sarojini Nagar", "lat": 28.5756, "lon": 77.1966, "zone": "South", "lighting_score": 0.76, "pop_density": 0.88, "nightlife": False},
    {"name": "Kashmere Gate ISBT", "lat": 28.6675, "lon": 77.2282, "zone": "North", "lighting_score": 0.58, "pop_density": 0.89, "nightlife": False},
    {"name": "Rajouri Garden", "lat": 28.6415, "lon": 77.1211, "zone": "West", "lighting_score": 0.73, "pop_density": 0.84, "nightlife": True},
    {"name": "Mayur Vihar Phase 1", "lat": 28.6090, "lon": 77.2945, "zone": "East", "lighting_score": 0.64, "pop_density": 0.79, "nightlife": False},
    {"name": "Vasant Kunj", "lat": 28.5293, "lon": 77.1520, "zone": "South", "lighting_score": 0.62, "pop_density": 0.64, "nightlife": False},
    {"name": "Janakpuri", "lat": 28.6219, "lon": 77.0878, "zone": "West", "lighting_score": 0.69, "pop_density": 0.81, "nightlife": False},
    {"name": "Shahdara", "lat": 28.6733, "lon": 77.2896, "zone": "East", "lighting_score": 0.52, "pop_density": 0.91, "nightlife": False},
    {"name": "AIIMS / Green Park", "lat": 28.5672, "lon": 77.2100, "zone": "South", "lighting_score": 0.84, "pop_density": 0.83, "nightlife": False},
    {"name": "Pitampura", "lat": 28.6989, "lon": 77.1310, "zone": "North", "lighting_score": 0.70, "pop_density": 0.77, "nightlife": False},
    {"name": "Kalkaji", "lat": 28.5419, "lon": 77.2584, "zone": "South", "lighting_score": 0.67, "pop_density": 0.80, "nightlife": False},
    {"name": "Munirka", "lat": 28.5562, "lon": 77.1737, "zone": "South", "lighting_score": 0.49, "pop_density": 0.83, "nightlife": False},
    {"name": "Paharganj", "lat": 28.6448, "lon": 77.2145, "zone": "Central", "lighting_score": 0.55, "pop_density": 0.93, "nightlife": True},
    {"name": "Noida Link Corridor", "lat": 28.5890, "lon": 77.3100, "zone": "East", "lighting_score": 0.45, "pop_density": 0.62, "nightlife": False},
    {"name": "Jahangirpuri", "lat": 28.7259, "lon": 77.1627, "zone": "North", "lighting_score": 0.46, "pop_density": 0.87, "nightlife": False},
]

# Reference POIs for New Delhi (police stations, metro/transit, hospitals, lighting hubs, nightlife)
REFERENCE_POIS: list[dict[str, Any]] = [
    # Police Stations
    {"poi_id": "pol_cp", "name": "Connaught Place Police Station", "category": "police", "lat": 28.6328, "lon": 77.2197},
    {"poi_id": "pol_hk", "name": "Hauz Khas Police Station", "category": "police", "lat": 28.5478, "lon": 77.2063},
    {"poi_id": "pol_kb", "name": "Karol Bagh Police Station", "category": "police", "lat": 28.6502, "lon": 77.1932},
    {"poi_id": "pol_ln", "name": "Lajpat Nagar Police Station", "category": "police", "lat": 28.5689, "lon": 77.2412},
    {"poi_id": "pol_dw", "name": "Dwarka North Police Station", "category": "police", "lat": 28.5920, "lon": 77.0540},
    {"poi_id": "pol_rh", "name": "Rohini South Police Station", "category": "police", "lat": 28.7010, "lon": 77.1145},
    {"poi_id": "pol_sk", "name": "Saket Police Station", "category": "police", "lat": 28.5221, "lon": 77.2121},
    {"poi_id": "pol_cc", "name": "Kotwali Chandni Chowk Police Station", "category": "police", "lat": 28.6552, "lon": 77.2351},
    {"poi_id": "pol_av", "name": "Anand Vihar Police Station", "category": "police", "lat": 28.6512, "lon": 77.3095},
    {"poi_id": "pol_rg", "name": "Rajouri Garden Police Station", "category": "police", "lat": 28.6442, "lon": 77.1180},
    {"poi_id": "pol_mv", "name": "Mayur Vihar Police Station", "category": "police", "lat": 28.6062, "lon": 77.2912},
    {"poi_id": "pol_kj", "name": "Kalkaji Police Station", "category": "police", "lat": 28.5389, "lon": 77.2591},
    {"poi_id": "pol_vk", "name": "Vasant Kunj Police Station", "category": "police", "lat": 28.5315, "lon": 77.1570},
    {"poi_id": "pol_jp", "name": "Janakpuri Police Station", "category": "police", "lat": 28.6245, "lon": 77.0842},
    # Metro & Transit Hubs
    {"poi_id": "tr_rajiv", "name": "Rajiv Chowk Metro Station", "category": "metro_transit", "lat": 28.6328, "lon": 77.2195},
    {"poi_id": "tr_kashmere", "name": "Kashmere Gate Metro & ISBT", "category": "metro_transit", "lat": 28.6675, "lon": 77.2282},
    {"poi_id": "tr_hk", "name": "Hauz Khas Metro Station", "category": "metro_transit", "lat": 28.5433, "lon": 77.2067},
    {"poi_id": "tr_lajpat", "name": "Lajpat Nagar Metro Station", "category": "metro_transit", "lat": 28.5700, "lon": 77.2367},
    {"poi_id": "tr_anand", "name": "Anand Vihar ISBT & Metro", "category": "metro_transit", "lat": 28.6469, "lon": 77.3160},
    {"poi_id": "tr_dw10", "name": "Dwarka Sector 10 Metro", "category": "metro_transit", "lat": 28.5811, "lon": 77.0588},
    {"poi_id": "tr_np", "name": "Nehru Place Metro Station", "category": "metro_transit", "lat": 28.5515, "lon": 77.2516},
    {"poi_id": "tr_aiims", "name": "AIIMS Metro Station", "category": "metro_transit", "lat": 28.5689, "lon": 77.2077},
    {"poi_id": "tr_rajouri", "name": "Rajouri Garden Metro Station", "category": "metro_transit", "lat": 28.6491, "lon": 77.1225},
    {"poi_id": "tr_ndls", "name": "New Delhi Railway Station", "category": "metro_transit", "lat": 28.6428, "lon": 77.2191},
    {"poi_id": "tr_saket", "name": "Saket Metro Station", "category": "metro_transit", "lat": 28.5206, "lon": 77.2015},
    {"poi_id": "tr_shahdara", "name": "Shahdara Metro Station", "category": "metro_transit", "lat": 28.6734, "lon": 77.2895},
    # Hospitals
    {"poi_id": "hosp_aiims", "name": "AIIMS New Delhi", "category": "hospital", "lat": 28.5672, "lon": 77.2100},
    {"poi_id": "hosp_safdarjung", "name": "Safdarjung Hospital", "category": "hospital", "lat": 28.5681, "lon": 77.2063},
    {"poi_id": "hosp_lnjp", "name": "LNJP Hospital", "category": "hospital", "lat": 28.6383, "lon": 77.2390},
    {"poi_id": "hosp_max", "name": "Max Super Speciality Saket", "category": "hospital", "lat": 28.5276, "lon": 77.2124},
    {"poi_id": "hosp_gangaram", "name": "Sir Ganga Ram Hospital", "category": "hospital", "lat": 28.6387, "lon": 77.1897},
    # Nightlife / Bars / Late-evening hotspots
    {"poi_id": "bar_cp", "name": "Connaught Place Outer Circle Bars", "category": "nightlife_bar", "lat": 28.6330, "lon": 77.2212},
    {"poi_id": "bar_hk", "name": "Hauz Khas Village Nightlife", "category": "nightlife_bar", "lat": 28.5535, "lon": 77.1944},
    {"poi_id": "bar_pg", "name": "Paharganj Main Bazaar Late Corridor", "category": "nightlife_bar", "lat": 28.6442, "lon": 77.2130},
    {"poi_id": "bar_sk", "name": "Saket District Centre", "category": "nightlife_bar", "lat": 28.5285, "lon": 77.2191},
    {"poi_id": "bar_rg", "name": "Rajouri Garden Market Bars", "category": "nightlife_bar", "lat": 28.6422, "lon": 77.1195},
    # Well-lit arterial commercial hubs
    {"poi_id": "lit_cp", "name": "Connaught Place Central Park Lighting", "category": "lighting_hub", "lat": 28.6315, "lon": 77.2167},
    {"poi_id": "lit_india_gate", "name": "Kartavya Path Arterial Lighting", "category": "lighting_hub", "lat": 28.6129, "lon": 77.2295},
    {"poi_id": "lit_khan", "name": "Khan Market Hub", "category": "lighting_hub", "lat": 28.6001, "lon": 77.2270},
    {"poi_id": "lit_sarojini", "name": "Sarojini Nagar Market", "category": "lighting_hub", "lat": 28.5756, "lon": 77.1966},
    {"poi_id": "lit_karol", "name": "Karol Bagh Ajmal Khan Road", "category": "lighting_hub", "lat": 28.6512, "lon": 77.1905},
]


def build_city_boundary_geojson(bbox: dict[str, float] | None = None) -> dict[str, Any]:
    """Return a GeoJSON FeatureCollection representing the pilot city bounding polygon."""
    b = bbox or CITY_BBOX
    coords = [
        [
            [b["min_lon"], b["min_lat"]],
            [b["max_lon"], b["min_lat"]],
            [b["max_lon"], b["max_lat"]],
            [b["min_lon"], b["max_lat"]],
            [b["min_lon"], b["min_lat"]],
        ]
    ]
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"city": CITY_NAME, "source": "pilot_bbox"},
                "geometry": {"type": "Polygon", "coordinates": coords},
            }
        ],
    }


def fetch_overpass_pois(bbox: dict[str, float] | None = None, timeout: int = 15) -> list[dict[str, Any]]:
    """Query OpenStreetMap Overpass API for safety-relevant POIs in the city bbox."""
    b = bbox or CITY_BBOX
    bbox_str = f"{b['min_lat']},{b['min_lon']},{b['max_lat']},{b['max_lon']}"
    query = f"""
    [out:json][timeout:{timeout}];
    (
      node["amenity"="police"]({bbox_str});
      node["railway"="station"]({bbox_str});
      node["amenity"="hospital"]({bbox_str});
      node["amenity"~"bar|pub|nightclub"]({bbox_str});
    );
    out body 150;
    """
    resp = requests.post(
        "https://overpass-api.de/api/interpreter",
        data={"data": query},
        timeout=timeout,
    )
    resp.raise_for_status()
    elements = resp.json().get("elements", [])
    pois: list[dict[str, Any]] = []
    for el in elements:
        tags = el.get("tags", {})
        amenity = tags.get("amenity", "")
        if amenity == "police":
            cat = "police"
        elif tags.get("railway") == "station":
            cat = "metro_transit"
        elif amenity == "hospital":
            cat = "hospital"
        else:
            cat = "nightlife_bar"
        pois.append(
            {
                "poi_id": f"osm_{el['id']}",
                "name": tags.get("name", f"OSM {cat}"),
                "category": cat,
                "lat": float(el["lat"]),
                "lon": float(el["lon"]),
            }
        )
    return pois


def load_or_fetch_osm_data(
    raw_dir: Path | None = None,
    fetch_overpass: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load POIs and city boundary, falling back cleanly to verified Delhi reference data."""
    out_dir = raw_dir or RAW_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    pois_path = out_dir / "delhi_pois.json"
    boundary_path = out_dir / "delhi_boundary.geojson"

    boundary = build_city_boundary_geojson()
    boundary_path.write_text(json.dumps(boundary, indent=2), encoding="utf-8")

    pois = list(REFERENCE_POIS)
    if fetch_overpass:
        try:
            live_pois = fetch_overpass_pois()
            if live_pois:
                # Merge live POIs with reference POIs deduplicated by poi_id
                seen = {p["poi_id"] for p in pois}
                for lp in live_pois:
                    if lp["poi_id"] not in seen:
                        pois.append(lp)
                        seen.add(lp["poi_id"])
                logger.info("Fetched %d live Overpass POIs", len(live_pois))
        except Exception as exc:
            logger.warning("Overpass fetch failed (%s); using reference POIs.", exc)

    pois_path.write_text(json.dumps(pois, indent=2), encoding="utf-8")
    return pd.DataFrame(pois), boundary
