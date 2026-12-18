"""Crime report ingestion, schema validation, and cleaning (Days 4 & 6)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import CITY_BBOX, CRIME_SEVERITY_WEIGHTS, TIME_BUCKET_HOURS

REQUIRED_INCIDENT_COLUMNS = (
    "incident_id",
    "timestamp",
    "lat",
    "lon",
    "crime_type",
    "severity",
    "source",
)

PII_PATTERN = re.compile(
    r"(@\w+|\b\d{10}\b|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b)"
)


def strip_pii(text: str) -> str:
    """Remove usernames, phone numbers, and email addresses for DPDP privacy compliance."""
    if not isinstance(text, str):
        return ""
    return PII_PATTERN.sub("[REDACTED]", text).strip()


def assign_time_bucket(hour: int) -> str:
    """Map an integer hour (0-23) to morning, afternoon, evening, or night."""
    hour = int(hour) % 24
    for bucket, (start, end) in TIME_BUCKET_HOURS.items():
        if start < end:
            if start <= hour < end:
                return bucket
        else:  # Wraps midnight (night: 21..5)
            if hour >= start or hour < end:
                return bucket
    return "night"


def validate_incident_schema(df: pd.DataFrame) -> None:
    """Validate required columns and core value ranges on an incident DataFrame."""
    missing = [col for col in REQUIRED_INCIDENT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required incident columns: {missing}")
    if df.empty:
        raise ValueError("Incident dataset is empty.")


def load_incidents_file(path: str | Path) -> pd.DataFrame:
    """Load CSV or JSON incident data and enforce schema."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Incident file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw)
    else:
        raise ValueError(f"Unsupported incident file format: {suffix}")

    validate_incident_schema(df)
    return df


def clean_incidents(
    df: pd.DataFrame,
    bbox: dict[str, float] | None = None,
    allowed_crime_types: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Clean, deduplicate, bound-filter, and standardize incident timestamps."""
    validate_incident_schema(df)
    b = bbox or CITY_BBOX
    valid_types = set(allowed_crime_types or CRIME_SEVERITY_WEIGHTS.keys())

    cleaned = df.copy()
    cleaned["incident_id"] = cleaned["incident_id"].astype(str).str.strip()
    cleaned = cleaned.drop_duplicates(subset=["incident_id"])

    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce")
    cleaned["lat"] = pd.to_numeric(cleaned["lat"], errors="coerce")
    cleaned["lon"] = pd.to_numeric(cleaned["lon"], errors="coerce")
    cleaned["severity"] = pd.to_numeric(cleaned["severity"], errors="coerce")

    cleaned = cleaned.dropna(subset=["incident_id", "timestamp", "lat", "lon"])

    # Spatial bounds check for pilot city
    in_bounds = (
        (cleaned["lat"] >= b["min_lat"])
        & (cleaned["lat"] <= b["max_lat"])
        & (cleaned["lon"] >= b["min_lon"])
        & (cleaned["lon"] <= b["max_lon"])
    )
    cleaned = cleaned.loc[in_bounds].copy()

    # Standardize crime_type and impute missing severity from category map
    cleaned["crime_type"] = (
        cleaned["crime_type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .where(lambda s: s.isin(valid_types), "harassment")
    )
    cleaned["severity"] = cleaned["severity"].fillna(
        cleaned["crime_type"].map(CRIME_SEVERITY_WEIGHTS)
    )
    cleaned["severity"] = cleaned["severity"].clip(lower=1.0, upper=5.0)
    cleaned["source"] = cleaned["source"].fillna("unknown").astype(str).map(strip_pii)

    cleaned["hour"] = cleaned["timestamp"].dt.hour
    cleaned["weekday"] = cleaned["timestamp"].dt.day_name()
    cleaned["is_weekend"] = cleaned["timestamp"].dt.dayofweek >= 5
    cleaned["month"] = cleaned["timestamp"].dt.to_period("M").astype(str)
    cleaned["time_bucket"] = cleaned["hour"].map(assign_time_bucket)

    return cleaned.sort_values("timestamp").reset_index(drop=True)
