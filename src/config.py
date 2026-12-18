"""Central configuration for Women Safety Analytics (New Delhi Pilot)."""

from __future__ import annotations

from pathlib import Path

# Repository paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"
FIGURES_DIR = DOCS_DIR / "figures"

DB_PATH = PROCESSED_DATA_DIR / "safety_analytics.db"

# Reproducibility
RANDOM_SEED = 42

# Pilot city: New Delhi (NCT of Delhi core urban area)
CITY_NAME = "New Delhi"
CITY_BBOX = {
    "min_lat": 28.48,
    "max_lat": 28.76,
    "min_lon": 77.04,
    "max_lon": 77.34,
}
CITY_CENTER = (28.6139, 77.2090)

# H3 resolution 8 (~0.74 km2 area, ~460m edge length -> ~500m grid equivalent)
H3_RESOLUTION = 8

# Time buckets (4 buckets per PRD FR-6)
TIME_BUCKETS = ("morning", "afternoon", "evening", "night")

TIME_BUCKET_HOURS = {
    "morning": (6, 12),     # 06:00 - 11:59
    "afternoon": (12, 17),  # 12:00 - 16:59
    "evening": (17, 21),    # 17:00 - 20:59
    "night": (21, 6),       # 21:00 - 05:59
}

# Crime categories & severity weights (aligned with NCRB women-safety categories)
CRIME_SEVERITY_WEIGHTS = {
    "harassment": 2.5,
    "stalking": 3.0,
    "snatching_robbery": 2.2,
    "assault": 4.0,
    "domestic_public_dispute": 2.0,
    "unsafe_transport_incident": 2.8,
    "poor_lighting_hazard": 1.2,
}

# Initial / tuned Risk Score component weights (sum = 1.0)
DEFAULT_RISK_WEIGHTS = {
    "hotspot_density": 0.30,
    "anomaly_score": 0.20,
    "social_signal": 0.15,
    "environment_factors": 0.20,
    "time_of_day_factor": 0.15,
}

# Risk level thresholds (0 - 100)
RISK_LEVEL_THRESHOLDS = {
    "low_max": 34.99,
    "medium_max": 64.99,
}

# Emergency contacts (India - FR-10)
EMERGENCY_CONTACTS = {
    "national_emergency": "112",
    "women_helpline": "1091",
    "ncw_helpline": "7827170170",
    "cyber_crime": "1930",
}

# Admin API token (override via env var WSA_ADMIN_TOKEN in production)
DEFAULT_ADMIN_TOKEN = "wsa-admin-dev-token"
