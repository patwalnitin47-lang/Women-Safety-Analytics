"""End-to-end Day 6 ingestion pipeline: raw/synthetic -> validated, geocoded, SQLite."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DB_PATH, PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.features.grid import lat_lon_to_h3
from src.ingestion.crime_loader import clean_incidents, load_incidents_file
from src.ingestion.osm_loader import DELHI_LOCALITIES, load_or_fetch_osm_data
from src.ingestion.social_collector import generate_anonymized_social_dataset
from src.ingestion.synthetic_generator import generate_synthetic_incidents
from src.storage.db import write_table


def run_ingestion_pipeline(
    incidents_path: str | Path | None = None,
    social_path: str | Path | None = None,
    fetch_overpass: bool = False,
    fetch_rss: bool = False,
    db_path: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Ingest, clean, geocode to H3, and persist incidents, POIs, and social posts."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    pois_df, _ = load_or_fetch_osm_data(RAW_DATA_DIR, fetch_overpass=fetch_overpass)

    if incidents_path and Path(incidents_path).exists():
        raw_incidents = load_incidents_file(incidents_path)
    else:
        default_raw = RAW_DATA_DIR / "delhi_incidents_raw.csv"
        if default_raw.exists():
            raw_incidents = load_incidents_file(default_raw)
        else:
            raw_incidents = generate_synthetic_incidents(output_path=default_raw)

    incidents = clean_incidents(raw_incidents)
    incidents["h3_index"] = [
        lat_lon_to_h3(lat, lon) for lat, lon in zip(incidents["lat"], incidents["lon"])
    ]

    if social_path and Path(social_path).exists():
        social_df = pd.read_csv(social_path)
    else:
        default_social = RAW_DATA_DIR / "delhi_social_posts.csv"
        if default_social.exists():
            social_df = pd.read_csv(default_social)
        else:
            social_df = generate_anonymized_social_dataset(
                fetch_live_rss=fetch_rss,
                output_path=default_social,
            )

    localities_df = pd.DataFrame(DELHI_LOCALITIES)
    target_db = db_path or DB_PATH
    write_table(incidents, "incidents", target_db)
    write_table(pois_df, "pois", target_db)
    write_table(social_df, "social_posts", target_db)
    write_table(localities_df, "localities", target_db)

    incidents.to_csv(PROCESSED_DATA_DIR / "incidents_clean.csv", index=False)
    return {
        "incidents": incidents,
        "pois": pois_df,
        "social_posts": social_df,
        "localities": localities_df,
    }
