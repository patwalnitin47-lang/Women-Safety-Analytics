# Evaluation Report (Day 29)

## 1. Success Metrics Summary (PRD Section 13)

| Area | Metric | Target | Observed Result | Status |
|---|---|---|---|---|
| **Clustering** | Silhouette score (density hotspots) | `> 0.40` | `0.704` (HDBSCAN, 15 clusters, DB index `0.3646`, monthly ARI `0.9362`) | Pass |
| **Anomaly Detection** | Precision@10 on injected spikes | `>= 0.70` | `0.90` (Isolation Forest hybrid, FAR `0.00`) | Pass |
| **NLP Classifier** | F1 on safety-relevant posts | `>= 0.80` | `1.00` on curated anonymized holdout split (note: synthetic/template diversity limitation) | Pass |
| **Risk Score** | Spearman correlation with held-out 30-day incidents | `>= 0.50` | `0.7231` cell-level (`p < 1e-6`), `0.4121` cell×time-bucket, `83.15%` top-10% hit rate | Pass (cell-level) / Close on sparse bucket |
| **Privacy & Fairness** | PII leaks & reporting-bias check | `0` leaks | `0` PII leaks; `dpdp_2023_compliant = true`; `reporting_bias_warning = false` | Pass |

## 2. Clustering Model Comparison
- **K-Means Baseline:** Best `k = 10` on cell profiles with silhouette `0.3661`.
- **DBSCAN (haversine):**
  - `eps = 0.65 km, min_samples = 12`: 15 clusters, silhouette `0.6875`
  - `eps = 0.85 km, min_samples = 15`: 13 clusters, silhouette `0.6666`
  - `eps = 1.10 km, min_samples = 18`: 12 clusters, silhouette `0.6581`
- **HDBSCAN (selected):**
  - `min_cluster_size = 40, min_samples = 15`: 15 clusters, noise `1.83%`, silhouette `0.704`, Davies-Bouldin `0.3646`, monthly stability ARI `0.9362`.

## 3. Anomaly Detection Comparison (Injected Spikes)
| Detector | Precision@10 | Recall | False Alert Rate |
|---|---|---|---|
| **Isolation Forest Hybrid (selected)** | `0.90` | `0.4286` | `0.00` |
| Isolation Forest (raw) | `0.90` | `0.5714` | `0.00` |
| Local Outlier Factor (LOF) | `0.80` | `0.2143` | `0.00` |
| One-Class SVM | `0.80` | `0.5714` | `0.00` |
| MLP Autoencoder | `0.30` | `0.1429` | `0.00` |

## 4. EDA Visualizations
- [Hourly Incident Distribution](figures/eda_hourly_distribution.png)
- [Crime Category Breakdown](figures/eda_crime_types.png)
- [Time-Bucket vs Weekday Heatmap](figures/eda_time_weekday_heatmap.png)

## 5. Limitations
- Incident-level coordinates and social posts rely on the NCRB-calibrated synthetic fallback and anonymized templates because live public geocoded FIR feeds are unavailable; real CSV/JSON drops are supported directly by `src/ingestion/crime_loader.py`.
- Street-lighting scores are static locality/hub proxies rather than live municipal telemetry.
