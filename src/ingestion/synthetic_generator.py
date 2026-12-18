"""Deterministic synthetic incident and social dataset generator calibrated to NCRB Delhi data (Day 5)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import CRIME_SEVERITY_WEIGHTS, RANDOM_SEED, RAW_DATA_DIR, SAMPLE_DATA_DIR
from src.ingestion.osm_loader import DELHI_LOCALITIES

# Locality risk weights & spatial spread (smaller std -> tighter realistic hotspot corridors)
LOCALITY_RISK_PROFILES: dict[str, dict[str, float]] = {
    "Paharganj": {"weight": 1.9, "night_boost": 1.8, "spread": 0.0045},
    "Anand Vihar ISBT": {"weight": 1.8, "night_boost": 1.9, "spread": 0.0045},
    "Munirka": {"weight": 1.7, "night_boost": 2.0, "spread": 0.0045},
    "Kashmere Gate ISBT": {"weight": 1.6, "night_boost": 1.7, "spread": 0.0045},
    "Jahangirpuri": {"weight": 1.6, "night_boost": 1.8, "spread": 0.0050},
    "Shahdara": {"weight": 1.4, "night_boost": 1.5, "spread": 0.0050},
    "Noida Link Corridor": {"weight": 1.3, "night_boost": 2.1, "spread": 0.0055},
    "Hauz Khas": {"weight": 1.2, "night_boost": 1.6, "spread": 0.0050},
    "Connaught Place": {"weight": 1.1, "night_boost": 1.3, "spread": 0.0050},
    "Karol Bagh": {"weight": 1.0, "night_boost": 1.2, "spread": 0.0055},
    "Lajpat Nagar": {"weight": 0.9, "night_boost": 1.2, "spread": 0.0055},
    "Sarojini Nagar": {"weight": 0.9, "night_boost": 1.1, "spread": 0.0050},
    "Nehru Place": {"weight": 0.85, "night_boost": 1.3, "spread": 0.0055},
    "Chandni Chowk": {"weight": 1.0, "night_boost": 1.2, "spread": 0.0045},
    "Rajouri Garden": {"weight": 0.85, "night_boost": 1.3, "spread": 0.0055},
    "Kalkaji": {"weight": 0.75, "night_boost": 1.2, "spread": 0.0055},
    "Mayur Vihar Phase 1": {"weight": 0.70, "night_boost": 1.2, "spread": 0.0055},
    "Saket": {"weight": 0.65, "night_boost": 1.2, "spread": 0.0055},
    "Dwarka Sector 10": {"weight": 0.55, "night_boost": 1.3, "spread": 0.0060},
    "Rohini Sector 7": {"weight": 0.60, "night_boost": 1.3, "spread": 0.0060},
    "Vasant Kunj": {"weight": 0.50, "night_boost": 1.4, "spread": 0.0060},
    "Janakpuri": {"weight": 0.55, "night_boost": 1.2, "spread": 0.0060},
    "AIIMS / Green Park": {"weight": 0.50, "night_boost": 1.1, "spread": 0.0050},
    "Pitampura": {"weight": 0.45, "night_boost": 1.1, "spread": 0.0060},
}

# Injected recent anomaly spike locations (last 10 days of window)
SPIKE_LOCALITIES = ("Munirka", "Anand Vihar ISBT", "Noida Link Corridor")


def _load_ncrb_shares() -> tuple[list[str], list[float]]:
    ncrb_path = SAMPLE_DATA_DIR / "ncrb_delhi_summary.csv"
    if ncrb_path.exists():
        ncrb = pd.read_csv(ncrb_path)
        shares = ncrb["annual_share"].astype(float).to_numpy()
        shares = shares / shares.sum()
        return ncrb["crime_type"].tolist(), shares.tolist()
    types = list(CRIME_SEVERITY_WEIGHTS.keys())
    return types, [1.0 / len(types)] * len(types)


def generate_synthetic_incidents(
    n_incidents: int = 2400,
    days: int = 180,
    end_date: str = "2026-12-15",
    seed: int = RANDOM_SEED,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate deterministic NCRB-calibrated incidents across New Delhi with injected recent spikes."""
    rng = np.random.default_rng(seed)
    crime_types, crime_probs = _load_ncrb_shares()

    localities = pd.DataFrame(DELHI_LOCALITIES)
    weights = np.array(
        [LOCALITY_RISK_PROFILES.get(n, {}).get("weight", 0.6) for n in localities["name"]],
        dtype=float,
    )
    loc_probs = weights / weights.sum()

    end_dt = datetime.fromisoformat(end_date)
    start_dt = end_dt - timedelta(days=days)

    # Hour weights: peak in evening (17-21) and night (21-01)
    hour_weights = np.array(
        [
            0.035, 0.025, 0.015, 0.012, 0.012, 0.018,  # 00-05
            0.022, 0.030, 0.040, 0.042, 0.038, 0.035,  # 06-11
            0.035, 0.035, 0.038, 0.040, 0.048, 0.065,  # 12-17
            0.075, 0.085, 0.090, 0.085, 0.070, 0.050,  # 18-23
        ],
        dtype=float,
    )
    hour_weights /= hour_weights.sum()

    records: list[dict[str, Any]] = []
    n_base = int(n_incidents * 0.92)
    n_spikes = n_incidents - n_base

    # 1. Baseline historical incidents
    chosen_locs = rng.choice(len(localities), size=n_base, p=loc_probs)
    for idx in range(n_base):
        loc = localities.iloc[chosen_locs[idx]]
        prof = LOCALITY_RISK_PROFILES.get(loc["name"], {"spread": 0.0055, "night_boost": 1.2})
        day_offset = int(rng.integers(0, days))
        hour = int(rng.choice(24, p=hour_weights))
        minute = int(rng.integers(0, 60))
        ts = start_dt + timedelta(days=day_offset, hours=hour, minutes=minute)

        lat = float(loc["lat"] + rng.normal(0, prof["spread"]))
        lon = float(loc["lon"] + rng.normal(0, prof["spread"]))
        ctype = str(rng.choice(crime_types, p=crime_probs))
        base_sev = CRIME_SEVERITY_WEIGHTS[ctype]
        if hour >= 21 or hour < 5:
            base_sev = min(5.0, base_sev + 0.35)
        severity = float(np.clip(base_sev + rng.normal(0, 0.35), 1.0, 5.0))

        records.append(
            {
                "incident_id": f"DEL-{idx + 1:05d}",
                "timestamp": ts.isoformat(),
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "crime_type": ctype,
                "severity": round(severity, 2),
                "source": "ncrb_calibrated_synth",
                "locality_hint": loc["name"],
                "is_injected_spike": False,
            }
        )

    # 2. Inject emerging anomaly spikes in the last 10 days (for anomaly validation)
    spike_locs_df = localities[localities["name"].isin(SPIKE_LOCALITIES)]
    for s_idx in range(n_spikes):
        loc = spike_locs_df.iloc[s_idx % len(spike_locs_df)]
        day_offset = int(rng.integers(max(0, days - 10), days))
        hour = int(rng.choice([20, 21, 22, 23, 0, 1]))
        minute = int(rng.integers(0, 60))
        ts = start_dt + timedelta(days=day_offset, hours=hour, minutes=minute)
        ctype = str(rng.choice(["harassment", "stalking", "unsafe_transport_incident", "poor_lighting_hazard"]))
        severity = float(np.clip(CRIME_SEVERITY_WEIGHTS[ctype] + 0.4, 1.0, 5.0))
        records.append(
            {
                "incident_id": f"DEL-SPK-{s_idx + 1:04d}",
                "timestamp": ts.isoformat(),
                "lat": round(float(loc["lat"] + rng.normal(0, 0.0025)), 6),
                "lon": round(float(loc["lon"] + rng.normal(0, 0.0025)), 6),
                "crime_type": ctype,
                "severity": round(severity, 2),
                "source": "ncrb_calibrated_synth",
                "locality_hint": loc["name"],
                "is_injected_spike": True,
            }
        )

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
    else:
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(RAW_DATA_DIR / "delhi_incidents_raw.csv", index=False)
    return df
