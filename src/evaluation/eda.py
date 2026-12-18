"""Exploratory Data Analysis & publication-ready figure generation (Day 7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR


def run_eda(incidents_df: pd.DataFrame, figures_dir: Path | None = None) -> dict[str, Any]:
    """Generate EDA charts (hourly, time-bucket, crime-type) and return summary stats."""
    out_dir = figures_dir or FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Hourly distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    hourly = incidents_df.groupby("hour").size().reindex(range(24), fill_value=0)
    sns.barplot(x=hourly.index, y=hourly.values, color="#c0392b", ax=ax)
    ax.set_title("New Delhi Safety Incidents by Hour of Day")
    ax.set_xlabel("Hour (IST)")
    ax.set_ylabel("Incident Count")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_hourly_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Crime-type breakdown
    fig, ax = plt.subplots(figsize=(9, 4.5))
    counts = incidents_df["crime_type"].value_counts()
    sns.barplot(x=counts.values, y=counts.index, color="#2c3e50", ax=ax)
    ax.set_title("Incident Distribution by Category (NCRB-Calibrated)")
    ax.set_xlabel("Incident Count")
    ax.set_ylabel("Category")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_crime_types.png", dpi=150)
    plt.close(fig)

    # 3. Time-bucket x weekday heatmap
    fig, ax = plt.subplots(figsize=(8, 4))
    pivot = (
        incidents_df.pivot_table(
            index="time_bucket",
            columns="weekday",
            values="incident_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(["morning", "afternoon", "evening", "night"])
    )
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = pivot[[d for d in day_order if d in pivot.columns]]
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set_title("Incidents by Time Bucket and Day of Week")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_time_weekday_heatmap.png", dpi=150)
    plt.close(fig)

    return {
        "total_incidents": int(len(incidents_df)),
        "unique_cells": int(incidents_df["h3_index"].nunique()) if "h3_index" in incidents_df else 0,
        "night_share": round(float((incidents_df["time_bucket"] == "night").mean()), 4),
        "top_crime_type": str(counts.index[0]) if not counts.empty else "none",
    }
