# Women Safety Analytics – Protecting Women from Safety Threats

An end-to-end, privacy-preserving ML analytics system for **New Delhi (NCT)** that combines spatial crime/incident clustering, temporal anomaly detection, NLP safety-signal extraction, and urban environment factors into an explainable **0–100 area-time risk score**, REST API, and interactive dashboard.

> **Decision-Support Disclaimer:** This tool is an analytical decision-support aid, not a guarantee of safety or a replacement for emergency services. In immediate danger in India, call **112** (National Emergency) or **1091** (Women Helpline).

## Key Features
- **One-Command Reproducible Pipeline (`run_pipeline.py`):** Ingests NCRB-calibrated incidents (CSV/JSON + synthetic fallback), OpenStreetMap POIs (with offline Delhi reference cache), and anonymized social/news signals into SQLite (`data/processed/safety_analytics.db`).
- **H3 Resolution-8 Spatial Grid & Features:** Aggregates incidents across `morning`, `afternoon`, `evening`, and `night` buckets with severity sums, night ratios, POI density, lighting proxies, and nearest police/transit/hospital distances.
- **Hotspot Clustering (`src/models/clustering.py`):** Compares K-Means, haversine DBSCAN, and HDBSCAN (`silhouette = 0.704`, `monthly ARI = 0.9362`), exporting ranked polygons (`hotspots.geojson`).
- **Anomaly Detection (`src/models/anomaly.py`):** Compares Isolation Forest, LOF, One-Class SVM, and MLP Autoencoder on rolling cell baselines (`Precision@10 = 0.90`, `False Alert Rate = 0.00`).
- **Social Signal NLP (`src/models/nlp.py`):** PII-redacted TF-IDF + ensemble classifier with Delhi gazetteer location extraction.
- **Explainable Risk Score & Recommendations (`src/models/risk.py`, `src/recommend/`):** 0–100 risk score with per-factor point contributions, non-victim-blaming advice for citizens & authorities, and risk-weighted safer-route suggestions.
- **FastAPI Backend & Streamlit Dashboard:** Sub-500 ms REST endpoints and interactive Folium heatmap with persistent **112 / 1091** emergency banner.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run end-to-end pipeline (data -> models -> SQLite -> maps -> audit)
python run_pipeline.py

# 3. Run unit & integration tests with coverage
pytest -v --cov=src --cov-report=term-missing

# 4. Launch REST API (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn src.api.main:app --reload

# 5. Launch Interactive Dashboard (in a second terminal)
streamlit run app/dashboard.py
```

## API Endpoints (v1.0)
| Method & Path | Description |
|---|---|
| `GET /health` | Service health and pilot city metadata |
| `GET /risk?lat=..&lon=..&time=..` | Area risk score (0–100), level, factor breakdown, emergency contacts |
| `GET /hotspots?city=..` | Ranked hotspot polygons with severity & peak-hour profiles |
| `GET /anomalies?only_flagged=true` | Recent abnormal risk spike alerts |
| `GET /recommendations?lat=..&lon=..&time=..` | Tailored precautions for citizens & action items for authorities |
| `GET /route?start_lat=..&start_lon=..&end_lat=..&end_lon=..&time=..` | Risk-weighted safer route across H3 cells |
| `POST /admin/retrain` | Protected retraining trigger (`X-Admin-Token` header) |

## Docker Deployment
```bash
docker compose up --build
```
- FastAPI available at `http://localhost:8000/docs`
- Streamlit dashboard available at `http://localhost:8501`

## Repository Structure
```
├── app/dashboard.py              # Interactive Streamlit + Folium dashboard
├── data/sample/                  # NCRB Delhi macro calibration table
├── docs/                         # Daywise logs, architecture, ethics, evaluation report
├── notebooks/                    # 01_eda.ipynb, 02_clustering_eval.ipynb, 03_anomaly_eval.ipynb
├── src/
│   ├── ingestion/                # Crime loader, OSM POI loader, social collector, synthetic gen
│   ├── storage/                  # SQLite persistence layer
│   ├── features/                 # H3 grid & spatial/environmental feature engineering
│   ├── models/                   # Clustering, anomaly detection, NLP, Folium map, risk scorer
│   ├── recommend/                # Preventive recommendations & safer-route planner
│   ├── evaluation/               # EDA & DPDP/bias audit
│   └── api/                      # FastAPI backend & Pydantic schemas
├── tests/                        # Pytest unit & integration suite (90% coverage)
├── run_pipeline.py               # One-command pipeline runner
├── Dockerfile / docker-compose.yml / render.yaml
└── requirements.txt
```

## Documentation Index
- [30-Day Execution Log](docs/log.md)
- [Project One-Pager](docs/one_pager.md)
- [Research & Risk Definition](docs/research.md)
- [Data Dictionary](docs/data_dictionary.md)
- [System Architecture](docs/architecture.md)
- [Evaluation Report](docs/evaluation_report.md)
- [Ethics, Privacy & Bias Audit](docs/ethics.md)
- [Demo Script & Slides](docs/demo_and_slides.md)
- [Usability Test Protocol](docs/usability_test.md)
- [v2.0 Backlog](docs/backlog.md) & [v1.0 Retrospective](docs/retrospective.md)
