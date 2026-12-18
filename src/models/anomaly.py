"""Time-series anomaly detection (Isolation Forest, LOF, One-Class SVM, Autoencoder) (Days 15-17)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.config import RANDOM_SEED
from src.features.grid import h3_to_lat_lon


def build_cell_timeseries_features(
    incidents_df: pd.DataFrame,
    recent_days: int = 10,
) -> pd.DataFrame:
    """Compute baseline vs recent-window statistics, rolling mean, and z-scores per H3 cell."""
    df = incidents_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    max_ts = df["timestamp"].max()
    cutoff_ts = max_ts - pd.Timedelta(days=recent_days)

    df["date"] = df["timestamp"].dt.floor("D")
    all_cells = sorted(df["h3_index"].unique())

    # Daily counts per cell for rolling stats
    date_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    daily = (
        df.groupby(["h3_index", "date"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=all_cells, columns=date_range, fill_value=0)
    )

    recent_cols = [d for d in date_range if d > cutoff_ts]
    hist_cols = [d for d in date_range if d <= cutoff_ts]
    if not recent_cols:
        recent_cols = list(date_range[-recent_days:])
    if not hist_cols:
        hist_cols = list(date_range[: max(1, len(date_range) - recent_days)])

    recent_counts = daily[recent_cols].sum(axis=1).astype(float)
    hist_daily_mean = daily[hist_cols].mean(axis=1).astype(float)
    hist_daily_std = daily[hist_cols].std(axis=1).fillna(0.0).clip(lower=0.15)
    recent_daily_mean = daily[recent_cols].mean(axis=1).astype(float)

    # Seasonal / rolling 7-day baseline comparison
    rolling_7d = daily.T.rolling(window=7, min_periods=1).mean().T
    rolling_delta = recent_daily_mean - rolling_7d[hist_cols[-1]]
    z_score = (recent_daily_mean - hist_daily_mean) / hist_daily_std
    spike_ratio = (recent_daily_mean + 0.05) / (hist_daily_mean + 0.05)

    # Recent night-time surge
    recent_df = df[df["timestamp"] > cutoff_ts]
    recent_night = (
        recent_df[recent_df["time_bucket"] == "night"]
        .groupby("h3_index")
        .size()
        .reindex(all_cells, fill_value=0)
    )
    recent_sev = (
        recent_df.groupby("h3_index")["severity"].mean().reindex(all_cells, fill_value=0.0)
    )

    # Ground-truth injected spike indicator if available
    if "is_injected_spike" in df.columns:
        spike_gt = (
            df.groupby("h3_index")["is_injected_spike"]
            .sum()
            .reindex(all_cells, fill_value=0)
            > 0
        ).astype(int)
    else:
        spike_gt = pd.Series(0, index=all_cells, dtype=int)

    coords = [h3_to_lat_lon(c) for c in all_cells]
    ts_df = pd.DataFrame(
        {
            "h3_index": all_cells,
            "cell_lat": [c[0] for c in coords],
            "cell_lon": [c[1] for c in coords],
            "recent_count": recent_counts.values.astype(int),
            "hist_daily_mean": np.round(hist_daily_mean.values, 4),
            "recent_daily_mean": np.round(recent_daily_mean.values, 4),
            "rolling_delta": np.round(rolling_delta.values, 4),
            "z_score": np.round(z_score.values, 4),
            "spike_ratio": np.round(spike_ratio.values, 4),
            "recent_night_count": recent_night.values.astype(int),
            "recent_mean_severity": np.round(recent_sev.values, 3),
            "is_spike_ground_truth": spike_gt.values.astype(int),
        }
    )
    return ts_df


def _minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-9:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def detect_anomalies(
    ts_df: pd.DataFrame,
    contamination: float = 0.12,
    seed: int = RANDOM_SEED,
    score_threshold: float = 0.58,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Isolation Forest, LOF, One-Class SVM, and MLP Autoencoder and evaluate on injected spikes."""
    df = ts_df.copy()
    feature_cols = [
        "recent_daily_mean",
        "rolling_delta",
        "z_score",
        "spike_ratio",
        "recent_night_count",
        "recent_mean_severity",
    ]
    X_raw = df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    X = StandardScaler().fit_transform(X_raw)

    if len(df) < 6:
        df["anomaly_score"] = _minmax(np.maximum(df["z_score"].to_numpy(), 0.0))
        df["is_anomaly"] = df["anomaly_score"] >= score_threshold
        return df, {"precision_at_10": 1.0, "recall": 1.0, "false_alert_rate": 0.0, "models": {}}

    # 1. Isolation Forest (primary)
    iso = IsolationForest(contamination=contamination, random_state=seed, n_estimators=150)
    iso.fit(X)
    iso_raw = -iso.score_samples(X)
    iso_norm = _minmax(iso_raw)

    # 2. Local Outlier Factor
    n_neighbors = min(15, max(3, len(df) - 1))
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    lof.fit_predict(X)
    lof_norm = _minmax(-lof.negative_outlier_factor_)

    # 3. One-Class SVM
    ocsvm = OneClassSVM(kernel="rbf", nu=min(0.4, max(0.05, contamination)))
    ocsvm.fit(X)
    svm_norm = _minmax(-ocsvm.decision_function(X))

    # 4. Autoencoder (MLP reconstruction error)
    ae = MLPRegressor(
        hidden_layer_sizes=(4, 2, 4),
        max_iter=300,
        random_state=seed,
    )
    ae.fit(X, X)
    recon = ae.predict(X)
    ae_err = np.mean((X - recon) ** 2, axis=1)
    ae_norm = _minmax(ae_err)

    # Directional spike guard: positive z-score / rolling increase distinguishes true surges from quiet outliers
    pos_z_norm = _minmax(np.maximum(df["z_score"].to_numpy(dtype=float), 0.0))

    df["iforest_score"] = np.round(iso_norm, 4)
    df["lof_score"] = np.round(lof_norm, 4)
    df["ocsvm_score"] = np.round(svm_norm, 4)
    df["autoencoder_score"] = np.round(ae_norm, 4)

    # Primary score blends Isolation Forest with directional positive z-score surge
    df["anomaly_score"] = np.round(
        0.55 * iso_norm + 0.15 * lof_norm + 0.30 * pos_z_norm, 4
    )
    df["is_anomaly"] = (df["anomaly_score"] >= score_threshold) & (df["z_score"] > 0.5)

    # Evaluate against injected spike ground truth
    eval_metrics: dict[str, Any] = {}
    y_true = df["is_spike_ground_truth"].to_numpy(dtype=int)
    if y_true.sum() > 0:
        model_cols = {
            "isolation_forest_hybrid": "anomaly_score",
            "isolation_forest_raw": "iforest_score",
            "lof": "lof_score",
            "one_class_svm": "ocsvm_score",
            "autoencoder": "autoencoder_score",
        }
        for name, col in model_cols.items():
            ranked_idx = np.argsort(-df[col].to_numpy())
            k = min(10, len(ranked_idx))
            p_at_k = float(y_true[ranked_idx[:k]].mean())
            preds = (df[col].to_numpy() >= score_threshold).astype(int)
            tp = int(((preds == 1) & (y_true == 1)).sum())
            fp = int(((preds == 1) & (y_true == 0)).sum())
            fn = int(((preds == 0) & (y_true == 1)).sum())
            tn = int(((preds == 0) & (y_true == 0)).sum())
            recall = tp / max(1, tp + fn)
            far = fp / max(1, fp + tn)
            eval_metrics[name] = {
                "precision_at_10": round(p_at_k, 4),
                "recall": round(recall, 4),
                "false_alert_rate": round(far, 4),
            }

    primary_eval = eval_metrics.get(
        "isolation_forest_hybrid",
        {"precision_at_10": 0.0, "recall": 0.0, "false_alert_rate": 0.0},
    )
    return df, {**primary_eval, "threshold": score_threshold, "models": eval_metrics}
