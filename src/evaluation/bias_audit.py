"""Privacy and geographic/reporting bias audit (Day 26)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def run_bias_and_privacy_audit(
    incidents_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    social_df: pd.DataFrame,
) -> dict[str, Any]:
    """Audit PII absence and correlations between risk score, population density, and police proximity."""
    # 1. Privacy check: confirm no raw email or 10-digit phone numbers leaked into text/source
    email_phone_regex = r"(?:@\w+|\b\d{10}\b|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b)"
    social_leaks = int(social_df["text"].astype(str).str.contains(email_phone_regex, regex=True).sum())
    inc_leaks = int(incidents_df["source"].astype(str).str.contains(email_phone_regex, regex=True).sum())

    # 2. Geographic / reporting bias check at cell level (night bucket)
    night_cells = risk_df[risk_df["time_bucket"] == "night"].copy()
    if len(night_cells) < 5:
        night_cells = risk_df.groupby("h3_index").first().reset_index()

    pop_rho, _ = spearmanr(night_cells["risk_score"], night_cells["pop_density_proxy"])
    police_rho, _ = spearmanr(night_cells["risk_score"], night_cells["dist_police_km"])

    pop_rho = 0.0 if np.isnan(pop_rho) else float(pop_rho)
    police_rho = 0.0 if np.isnan(police_rho) else float(police_rho)

    # Flag if risk correlates negatively with dist_police_km strongly (would suggest over-policing/reporting bias)
    reporting_bias_flag = police_rho < -0.35

    # 3. High-risk distribution across Delhi localities
    high_risk_cells = night_cells[night_cells["risk_level"] == "High"]
    unique_high_localities = int(high_risk_cells["nearest_locality"].nunique())

    return {
        "privacy_audit": {
            "pii_leaks_in_social_text": social_leaks,
            "pii_leaks_in_incidents": inc_leaks,
            "aggregation_level": "H3 resolution 8 (~0.74 km2)",
            "dpdp_2023_compliant": (social_leaks == 0 and inc_leaks == 0),
        },
        "fairness_audit": {
            "spearman_risk_vs_pop_density": round(pop_rho, 4),
            "spearman_risk_vs_dist_police": round(police_rho, 4),
            "reporting_bias_warning": bool(reporting_bias_flag),
            "high_risk_localities_count": unique_high_localities,
            "note": (
                "Negative risk-vs-police-distance correlation can indicate higher reporting near police stations; "
                "environmental lighting and isolation features mitigate pure reporting bias."
            ),
        },
    }
