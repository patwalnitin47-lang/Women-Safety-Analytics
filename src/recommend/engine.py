"""Rule-based preventive recommendation engine for citizens and authorities (Day 22)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import EMERGENCY_CONTACTS


def generate_recommendations(cell_row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Produce non-victim-blaming advice for citizens and infrastructure actions for authorities."""
    row = dict(cell_row)
    risk_score = float(row.get("risk_score", 0.0))
    risk_level = str(row.get("risk_level", "Low"))
    time_bucket = str(row.get("time_bucket", "evening"))
    lighting_proxy = float(row.get("lighting_proxy", 0.7))
    dist_police = float(row.get("dist_police_km", 1.0))
    dist_transit = float(row.get("dist_transit_km", 1.0))
    is_anomaly = bool(row.get("is_anomaly", False))
    social_signal = float(row.get("comp_social_signal", row.get("social_signal", 0.0)))
    dominant_crime = str(row.get("dominant_crime_type", "harassment"))
    locality = str(row.get("nearest_locality", "this area"))

    citizen_tips: list[str] = []
    authority_actions: list[str] = []

    # Time-of-day rules
    if time_bucket in ("evening", "night") and risk_score >= 45:
        citizen_tips.append(
            f"Prefer well-lit arterial roads in {locality}; share live trip status with a trusted contact and use verified transit or cabs."
        )
        authority_actions.append(
            f"Deploy visible PCR/Beat patrols and women police desks in {locality} during {time_bucket} hours."
        )

    # Lighting factor rules
    if lighting_proxy < 0.62 or dominant_crime == "poor_lighting_hazard":
        citizen_tips.append(
            "Avoid unlit cut-throughs or service lanes; report broken streetlights via civic portals (MCD 311 / Delhi Govt)."
        )
        authority_actions.append(
            f"Prioritise LED streetlight repair, trimming foliage obscuring lamps, and dark-spot audit in {locality}."
        )

    # Isolation / transit & police proximity rules
    if dist_transit > 1.2:
        citizen_tips.append(
            "Last-mile stretch to nearest metro/bus stop exceeds 1.2 km—plan verified shared/shuttle transport for the last mile."
        )
        authority_actions.append(
            f"Improve last-mile feeder e-rickshaw / bus frequency and illuminated waiting bays near {locality}."
        )

    if dist_police > 1.5:
        authority_actions.append(
            f"Nearest police station is {dist_police:.1f} km away—position a mobile police kiosk or emergency call box."
        )

    # Anomaly spike rules
    if is_anomaly:
        citizen_tips.append(
            f"Recent unusual spike in safety reports around {locality}—check active alerts and consider an alternate corridor if travelling alone."
        )
        authority_actions.append(
            f"Investigate emerging incident spike in {locality} immediately; review CCTV feeds and increase rapid-response coverage."
        )

    # Transit-hub / harassment / stalking rules
    if dominant_crime in ("harassment", "stalking", "unsafe_transport_incident"):
        authority_actions.append(
            f"Install/verify high-resolution CCTV and dedicated Pink Booth signage near transit exits in {locality}."
        )

    # Social signal rules
    if social_signal >= 0.45:
        authority_actions.append(
            f"Cross-verify elevated civic/news safety complaints in {locality} with ground Beat officers."
        )

    # Baseline empowering guidance
    if not citizen_tips:
        citizen_tips.append(
            f"Risk indicators in {locality} are currently {risk_level.lower()}; keep emergency speed-dial (112 / 1091) accessible and stay on active corridors."
        )
    if not authority_actions:
        authority_actions.append(
            f"Maintain routine lighting inspections, CCTV uptime checks, and community safety audits in {locality}."
        )

    return {
        "h3_index": str(row.get("h3_index", "")),
        "locality": locality,
        "time_bucket": time_bucket,
        "risk_score": round(risk_score, 2),
        "risk_level": risk_level,
        "citizen_recommendations": citizen_tips,
        "authority_recommendations": authority_actions,
        "emergency_contacts": EMERGENCY_CONTACTS,
        "disclaimer": (
            "Decision-support guidance only; risk estimates do not guarantee safety or predict individual events. "
            "In immediate danger, call 112 (National Emergency) or 1091 (Women Helpline)."
        ),
    }
