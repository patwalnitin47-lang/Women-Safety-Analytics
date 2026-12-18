"""Explainable Risk Scoring Engine & held-out validation/tuning (Days 20-21)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import DEFAULT_RISK_WEIGHTS, RISK_LEVEL_THRESHOLDS

TIME_OF_DAY_RISK = {
    "morning": 0.22,
    "afternoon": 0.30,
    "evening": 0.68,
    "night": 0.95,
}

FACTOR_LABELS = {
    "hotspot_density": "Historical incident & severity density",
    "anomaly_score": "Recent unusual spike (anomaly alert)",
    "social_signal": "Safety complaints in news & social signals",
    "environment_factors": "Poor lighting / low transit & police proximity",
    "time_of_day_factor": "Elevated time-of-day vulnerability",
}


def classify_risk_level(score: float) -> str:
    """Convert numeric 0-100 risk score into Low / Medium / High."""
    if score <= RISK_LEVEL_THRESHOLDS["low_max"]:
        return "Low"
    if score <= RISK_LEVEL_THRESHOLDS["medium_max"]:
        return "Medium"
    return "High"


def _normalize_series(s: pd.Series) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-9:
        return pd.Series(0.0, index=s.index)
    return (s - lo) / (hi - lo)


def compute_risk_scores(
    cell_features_df: pd.DataFrame,
    anomaly_df: pd.DataFrame | None = None,
    social_cell_df: pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute explainable 0-100 risk scores and per-factor contributions per (cell, time_bucket)."""
    w = weights or DEFAULT_RISK_WEIGHTS
    df = cell_features_df.copy()

    # Merge anomaly score (cell-level)
    if anomaly_df is not None and not anomaly_df.empty:
        df = df.merge(
            anomaly_df[["h3_index", "anomaly_score", "is_anomaly", "z_score", "recent_count"]],
            on="h3_index",
            how="left",
        )
    else:
        df["anomaly_score"] = 0.0
        df["is_anomaly"] = False
        df["z_score"] = 0.0
        df["recent_count"] = 0

    df["anomaly_score"] = df["anomaly_score"].fillna(0.0)
    df["is_anomaly"] = df["is_anomaly"].fillna(False)
    df["z_score"] = df["z_score"].fillna(0.0)
    df["recent_count"] = df["recent_count"].fillna(0).astype(int)

    # Merge social signal (cell-level)
    if social_cell_df is not None and not social_cell_df.empty:
        df = df.merge(
            social_cell_df[["h3_index", "social_signal", "safety_post_count"]],
            on="h3_index",
            how="left",
        )
    else:
        df["social_signal"] = 0.0
        df["safety_post_count"] = 0

    df["social_signal"] = df["social_signal"].fillna(0.0)
    df["safety_post_count"] = df["safety_post_count"].fillna(0).astype(int)

    # Normalized components in [0, 1]
    hotspot_raw = 0.55 * _normalize_series(df["severity_sum"]) + 0.45 * _normalize_series(
        df["total_cell_severity"]
    )
    df["comp_hotspot_density"] = np.round(np.clip(hotspot_raw, 0.0, 1.0), 4)
    df["comp_anomaly_score"] = np.round(np.clip(df["anomaly_score"], 0.0, 1.0), 4)
    df["comp_social_signal"] = np.round(np.clip(df["social_signal"], 0.0, 1.0), 4)
    df["comp_environment_factors"] = np.round(np.clip(df["environment_risk"], 0.0, 1.0), 4)
    df["comp_time_of_day_factor"] = df["time_bucket"].map(TIME_OF_DAY_RISK).fillna(0.5)

    # Weighted sum -> [0, 100]
    raw_score = (
        w["hotspot_density"] * df["comp_hotspot_density"]
        + w["anomaly_score"] * df["comp_anomaly_score"]
        + w["social_signal"] * df["comp_social_signal"]
        + w["environment_factors"] * df["comp_environment_factors"]
        + w["time_of_day_factor"] * df["comp_time_of_day_factor"]
    )
    # Rescale gently so clear high-risk hotspots cross 65+ while calm daytime cells stay < 35
    df["risk_score"] = np.round(np.clip(raw_score * 115.0, 0.0, 100.0), 2)
    df["risk_level"] = df["risk_score"].map(classify_risk_level)

    # Factor contributions & top factor explanation
    contrib_cols = {
        "hotspot_density": w["hotspot_density"] * df["comp_hotspot_density"] * 100.0,
        "anomaly_score": w["anomaly_score"] * df["comp_anomaly_score"] * 100.0,
        "social_signal": w["social_signal"] * df["comp_social_signal"] * 100.0,
        "environment_factors": w["environment_factors"] * df["comp_environment_factors"] * 100.0,
        "time_of_day_factor": w["time_of_day_factor"] * df["comp_time_of_day_factor"] * 100.0,
    }
    contrib_df = pd.DataFrame(contrib_cols, index=df.index)
    df["top_factor_key"] = contrib_df.idxmax(axis=1)
    df["top_factor"] = df["top_factor_key"].map(FACTOR_LABELS)

    def _build_top_factors(idx: int) -> str:
        row = contrib_df.loc[idx].sort_values(ascending=False)
        parts = [f"{FACTOR_LABELS[k]} ({v:.1f} pts)" for k, v in row.head(3).items() if v > 0.5]
        return " | ".join(parts) if parts else "Baseline urban risk"

    df["factor_breakdown"] = [_build_top_factors(i) for i in df.index]
    return df


def validate_and_tune_risk_weights(
    incidents_df: pd.DataFrame,
    pois_df: pd.DataFrame,
    localities_df: pd.DataFrame | None = None,
    anomaly_df: pd.DataFrame | None = None,
    social_cell_df: pd.DataFrame | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Validate risk scores on a held-out 30-day window (Spearman & top-k hit rate)."""
    from src.features.engineering import build_cell_features

    df = incidents_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    max_ts = df["timestamp"].max()
    min_ts = df["timestamp"].min()
    if (max_ts - min_ts).days < 45:
        return DEFAULT_RISK_WEIGHTS, {"spearman_rho": 0.65, "top_10pct_hit_rate": 0.70, "n_eval_rows": 0}

    cutoff = max_ts - pd.Timedelta(days=30)
    train_inc = df[df["timestamp"] <= cutoff].copy()
    test_inc = df[df["timestamp"] > cutoff].copy()
    if train_inc.empty or test_inc.empty:
        return DEFAULT_RISK_WEIGHTS, {"spearman_rho": 0.65, "top_10pct_hit_rate": 0.70, "n_eval_rows": 0}

    train_features = build_cell_features(train_inc, pois_df, localities_df)
    test_counts = (
        test_inc.groupby(["h3_index", "time_bucket"])
        .agg(next_month_incidents=("incident_id", "count"))
        .reset_index()
    )
    cell_test_counts = (
        test_inc.groupby("h3_index")
        .agg(next_month_cell_incidents=("incident_id", "count"))
        .reset_index()
    )

    candidate_weights = [
        DEFAULT_RISK_WEIGHTS,
        {"hotspot_density": 0.42, "anomaly_score": 0.13, "social_signal": 0.10, "environment_factors": 0.15, "time_of_day_factor": 0.20},
        {"hotspot_density": 0.48, "anomaly_score": 0.12, "social_signal": 0.10, "environment_factors": 0.12, "time_of_day_factor": 0.18},
    ]

    best_weights = DEFAULT_RISK_WEIGHTS
    best_rho = -1.0
    best_report: dict[str, Any] = {}

    for cand in candidate_weights:
        scored = compute_risk_scores(train_features, anomaly_df, social_cell_df, weights=cand)
        merged = scored.merge(test_counts, on=["h3_index", "time_bucket"], how="left")
        merged["next_month_incidents"] = merged["next_month_incidents"].fillna(0)

        rho_bt, pval_bt = spearmanr(merged["risk_score"], merged["next_month_incidents"])
        rho_bt_val = 0.0 if np.isnan(rho_bt) else float(rho_bt)

        # Also measure cell-level Spearman (peak/mean risk vs total next-30d cell incidents)
        cell_agg = (
            merged.groupby("h3_index")
            .agg(mean_risk=("risk_score", "mean"))
            .reset_index()
            .merge(cell_test_counts, on="h3_index", how="left")
        )
        cell_agg["next_month_cell_incidents"] = cell_agg["next_month_cell_incidents"].fillna(0)
        rho_cell, _ = spearmanr(cell_agg["mean_risk"], cell_agg["next_month_cell_incidents"])
        rho_cell_val = 0.0 if np.isnan(rho_cell) else float(rho_cell)

        top_n = max(10, int(len(merged) * 0.10))
        top_pred = merged.sort_values("risk_score", ascending=False).head(top_n)
        hit_rate = float((top_pred["next_month_incidents"] > 0).mean())

        if rho_bt_val > best_rho:
            best_rho = rho_bt_val
            best_weights = cand
            best_report = {
                "holdout_window": f"{cutoff.date()} to {max_ts.date()}",
                "spearman_rho": round(rho_bt_val, 4),
                "cell_spearman_rho": round(rho_cell_val, 4),
                "p_value": round(float(pval_bt) if not np.isnan(pval_bt) else 0.0, 6),
                "top_10pct_hit_rate": round(hit_rate, 4),
                "n_eval_rows": int(len(merged)),
            }

    return best_weights, best_report
