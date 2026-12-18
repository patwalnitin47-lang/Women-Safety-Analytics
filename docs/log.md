# 30-Day Execution Log – Women Safety Analytics

## Week 1 – Foundation and Data (Days 1–7)
- **Day 1:** Finalized scope and selected **New Delhi (NCT)** as the pilot city (`28.48–28.76 N, 77.04–77.34 E`). Initialized Git repository linked to `https://github.com/patwalnitin47-lang/Women-Safety-Analytics`, configured `.gitignore`, `requirements.txt`, `src/config.py`, and wrote `docs/one_pager.md`.
- **Day 2:** Completed literature/competitor review (Safetipin, Himmat Plus/112, spatial criminology hotspot mapping) and formalized the 0–100 area-time risk equation in `docs/research.md`.
- **Day 3:** Documented data sources, licenses (GODL, ODbL, public RSS), and schemas in `docs/data_dictionary.md`; added NCRB-calibrated macro shares in `data/sample/ncrb_delhi_summary.csv`.
- **Day 4:** Built schema-validated crime ingestion (`src/ingestion/crime_loader.py`) and OSM/Overpass POI + city boundary loader with verified Delhi reference cache (`src/ingestion/osm_loader.py`).
- **Day 5:** Built anonymized news/RSS social collector (`src/ingestion/social_collector.py`) and NCRB-calibrated deterministic synthetic incident generator (`src/ingestion/synthetic_generator.py`) with injected emerging night spikes.
- **Day 6:** Implemented H3 geocoding, timestamp standardization, PII regex stripping, and SQLite persistence (`src/storage/db.py`, `src/ingestion/pipeline.py`).
- **Day 7 (M1 Review):** Generated EDA charts (`src/evaluation/eda.py`, `docs/figures/eda_*.png`) and `notebooks/01_eda.ipynb`. *Milestone M1 complete.*

## Week 2 – Features and Clustering (Days 8–14)
- **Day 8:** Built H3 resolution-8 spatial hex grid and complete `(h3_index, time_bucket)` aggregation (`src/features/grid.py`).
- **Day 9:** Engineered spatial & environmental features: severity sums, night ratio, haversine distances to police/transit/hospitals, POI density, isolation risk, and lighting proxies (`src/features/engineering.py`).
- **Day 10:** Implemented K-Means baseline with elbow inertia and silhouette selection across `k=3..10` (`src/models/clustering.py`).
- **Day 11:** Added haversine DBSCAN and HDBSCAN clustering with automated hyperparameter comparison (`eps`, `min_samples`, `min_cluster_size`).
- **Day 12:** Implemented temporal hotspot profiling (peak hour, peak bucket, crime mix, severity ranking).
- **Day 13:** Converted clusters to buffered Shapely polygons (`hotspots.geojson`) and built interactive multi-layer Folium map (`src/models/hotspot_map.py`).
- **Day 14 (M2 Review):** Evaluated clustering (`HDBSCAN silhouette = 0.704`, `Davies-Bouldin = 0.3646`, `monthly ARI = 0.9362`) and saved `notebooks/02_clustering_eval.ipynb`. *Milestone M2 complete.*

## Week 3 – Anomaly Detection, NLP and Risk Score (Days 15–21)
- **Day 15:** Built per-cell rolling 7-day baseline, z-score, and spike-ratio features + Isolation Forest detector (`src/models/anomaly.py`).
- **Day 16:** Added Local Outlier Factor (LOF), One-Class SVM, and MLP Autoencoder reconstruction-error detectors for side-by-side comparison.
- **Day 17:** Evaluated detectors on injected synthetic spikes (`Precision@10 = 0.90`, `False Alert Rate = 0.00`) and documented in `notebooks/03_anomaly_eval.ipynb`.
- **Day 18:** Built NLP preprocessing, PII stripping, and TF-IDF + Logistic Regression baseline (`src/models/nlp.py`).
- **Day 19:** Upgraded to Word+Char TF-IDF ensemble + Delhi gazetteer location extraction aggregated to cell-level `social_signal`.
- **Day 20:** Implemented explainable Risk Scoring Engine (`src/models/risk.py`) with 0–100 score, Low/Medium/High bands, and per-factor point contributions.
- **Day 21 (M3 Review):** Validated risk scores on a 30-day held-out window (`cell Spearman rho = 0.7231`, `top-10% hit rate = 0.8315`) and tuned weights. *Milestone M3 complete.*

## Week 4 – Product, Quality and Launch (Days 22–30)
- **Day 22:** Built rule-based Preventive Recommendation Engine (`src/recommend/engine.py`) with citizen + authority guidance and risk-weighted Dijkstra safer-route planner (`src/recommend/routing.py`).
- **Day 23:** Built FastAPI REST service (`src/api/main.py`, `src/api/schemas.py`) exposing `/health`, `/risk`, `/hotspots`, `/anomalies`, `/recommendations`, `/route`, and `/admin/retrain`.
- **Day 24:** Built Streamlit + Folium dashboard (`app/dashboard.py`) with filters, clickable area breakdown, and persistent India emergency contacts (**112** / **1091**).
- **Day 25:** Added Anomaly Alert Feed, 5-factor explainability bar chart, and Safer-Route map overlay to Dashboard v2.
- **Day 26:** Ran automated privacy & geographic/reporting bias audit (`src/evaluation/bias_audit.py`) and published `docs/ethics.md`.
- **Day 27:** Wrote unit & integration `pytest` suite (`tests/test_pipeline_and_api.py`), verified `>= 70%` core test coverage, and benchmarked API latency.
- **Day 28:** Added `Dockerfile`, `docker-compose.yml`, `.dockerignore`, and `render.yaml` deployment manifest.
- **Day 29:** Completed `README.md`, Mermaid architecture (`docs/architecture.md`), `docs/evaluation_report.md`, `docs/demo_and_slides.md`, and `docs/usability_test.md`.
- **Day 30 (M4 Release):** Ran final end-to-end verification, tagged release `v1.0`, wrote `docs/retrospective.md` and `docs/backlog.md`, and pushed daywise history to GitHub.
