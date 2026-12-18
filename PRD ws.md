# Product Requirements Document (PRD)

## Women Safety Analytics – Protecting Women from Safety Threats

| | |
|---|---|
| **Project type** | ML-based analytics system (anomaly detection + clustering) |
| **Version** | 1.0 |
| **Timeline** | 30 days |
| **Status** | Draft |

---

## 1. Overview

Urban safety is a major concern for women. Authorities and citizens often lack a clear, data-driven picture of *where* and *when* risk is highest. This project builds an ML-based analytics system that combines **location data, crime reports, and social media signals** to:

1. Identify unsafe areas (hotspots) using **clustering**.
2. Detect unusual spikes in risk (emerging threats) using **anomaly detection**.
3. Produce an explainable **risk score** per area and time window.
4. Suggest **preventive measures** to women, city planners and police.

## 2. Problem Statement

Build an ML-based analytics system to enhance women's safety in urban areas.

## 3. Goals and Non-Goals

### 3.1 Goals
- G1: Identify spatial crime/safety hotspots for a pilot city with clustering algorithms.
- G2: Detect abnormal patterns (sudden spikes in incidents or negative social signals) with anomaly detection.
- G3: Compute an area-level, time-aware risk score (0–100) with clear explanations of the top contributing factors.
- G4: Provide an interactive dashboard (map + filters) and a REST API.
- G5: Generate actionable, rule-based preventive recommendations per area.
- G6: Be privacy-preserving and fair by design.

### 3.2 Non-Goals
- Real-time tracking of individual people or predicting whether a specific person will be harmed.
- Replacing emergency services (the system links to them, it does not replace them).
- Facial recognition or any biometric identification.
- Native mobile app (a responsive web dashboard is enough for v1).

## 4. Target Users and Personas

| Persona | Needs |
|---|---|
| **Women commuters / students** | Know which areas and times are riskier, get safety tips, find safer routes |
| **Police / city administrators** | Hotspot maps, trend and anomaly alerts, patrol planning |
| **Urban planners / NGOs** | Evidence for lighting, CCTV and transport improvements |
| **Researchers / evaluators** | Reproducible pipeline, transparent metrics |

## 5. User Stories

- As a woman commuter, I want to see a risk heatmap for my area by time of day so I can plan my travel.
- As a woman commuter, I want preventive tips for a high-risk area so I can stay safe.
- As a police analyst, I want to be alerted when an area shows an unusual rise in incidents so I can respond early.
- As a city planner, I want to see which factors (poor lighting, isolated areas, no transit nearby) correlate with high risk.
- As an admin, I want to upload new crime data and retrain the models without writing code.

## 6. Scope and Features

### 6.1 MVP (Must Have)
1. **Data ingestion pipeline** for crime reports, location/POI data and social/news text.
2. **Hotspot detection** using clustering (DBSCAN / HDBSCAN / K-Means).
3. **Anomaly detection** on area-time incident counts (Isolation Forest, LOF).
4. **Social media signal analysis** (NLP classification of safety-related posts and news).
5. **Risk scoring engine** combining clusters, anomalies and signals.
6. **Interactive dashboard** with a heatmap, filters (time, day, crime type) and area details.
7. **Preventive measures engine** (rule-based recommendations).
8. **REST API** for risk lookup and hotspots.

### 6.2 Should Have
- Safer-route suggestion that avoids high-risk cells.
- Alert feed for newly detected anomalies.
- Explainability panel (feature contributions per area).

### 6.3 Could Have (Future)
- Crowd-sourced anonymous incident reporting.
- Live SOS integration and push notifications.
- Multi-city support.

## 7. Functional Requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-1 | System ingests CSV/JSON crime data and validates schema | Must |
| FR-2 | System geocodes incidents and maps them to a spatial grid (H3 hexagons or ~500 m cells) | Must |
| FR-3 | System clusters incidents to produce hotspot polygons with a severity ranking | Must |
| FR-4 | System detects anomalies in area-time incident counts and flags them with an anomaly score | Must |
| FR-5 | System classifies text posts/news as safety-relevant or not and extracts a location where possible | Must |
| FR-6 | System computes a risk score (0–100) per cell per time bucket (morning / afternoon / evening / night) | Must |
| FR-7 | Dashboard shows a heatmap, hotspots, anomaly alerts and filters | Must |
| FR-8 | Clicking an area shows the risk score, top factors and recommended precautions | Must |
| FR-9 | API exposes `GET /risk`, `GET /hotspots`, `GET /anomalies`, `GET /recommendations` | Must |
| FR-10 | Dashboard always displays emergency contacts (India: **112** emergency, **1091** women helpline) | Must |
| FR-11 | Admin can retrain models from new data via a script or command | Should |
| FR-12 | Safe route suggestion between two points | Could |

## 8. Non-Functional Requirements

- **Performance:** Risk lookup API responds in < 500 ms; dashboard map loads in < 3 s for the pilot city.
- **Privacy:** No personally identifiable information stored. Location is aggregated to grid cells, and incidents are shown at area level only. Compliance with India's DPDP Act 2023 principles (data minimisation, purpose limitation).
- **Fairness:** Audit for geographic and demographic bias; avoid stigmatising neighbourhoods based only on under- or over-reporting.
- **Explainability:** Every risk score has human-readable contributing factors.
- **Reproducibility:** Fixed random seeds, versioned data and models, one-command setup.
- **Maintainability:** Modular code, tests for the core logic, README and docs.

## 9. Data Requirements

| Source | Content | Notes |
|---|---|---|
| Crime reports | NCRB "Crime in India", data.gov.in, city police open data, Kaggle datasets | Incident-level geocoded data is rarely public, so a **synthetic data generator** is the fallback for the demo |
| Location / geo data | OpenStreetMap (roads, POIs: police stations, hospitals, bars, bus stops, metro, street lighting where tagged), city boundary | Via OSMnx / Overpass |
| Social media / news | Reddit API, news RSS feeds, GDELT, public datasets of safety-related posts | X/Twitter API access is limited or paid, so use alternatives or a stored sample dataset |
| Temporal context | Hour, weekday, holiday, season | Derived |

**Data schema (core incident table):** `incident_id, timestamp, lat, lon, crime_type, severity, source`

**Ethics note:** Use only public or properly licensed data. Do not scrape private accounts. Strip usernames and identifiers from text data.

## 10. ML Approach

### 10.1 Spatial Feature Engineering
- Divide the city into H3 hex cells (resolution 8–9) or a 500 m grid.
- Per cell and time bucket: incident count, weighted severity, crime-type mix, night-time ratio, distance to nearest police station / transit / lit main road, POI density, population density proxy.

### 10.2 Clustering (Hotspot Detection)
- **K-Means:** baseline for grouping areas by risk profile.
- **DBSCAN / HDBSCAN:** density-based hotspot polygons on incident coordinates (haversine metric); handles noise and irregular shapes.
- **Evaluation:** silhouette score, Davies-Bouldin index, cluster stability across months, domain sanity check on a map.

### 10.3 Anomaly Detection
- **Isolation Forest** (primary), **Local Outlier Factor**, and optionally **Autoencoder** or One-Class SVM.
- Input: rolling counts per cell/time bucket plus deviation from the historical baseline (z-score or seasonal decomposition).
- Output: anomaly score and flag (for example, a 3x spike in night incidents in a normally calm area).
- **Evaluation:** inject synthetic spikes into held-out data and measure precision@k, recall and false alert rate.

### 10.4 Social Signal NLP
- Preprocess text (cleaning, language handling, stopwords).
- Classify as safety-relevant (harassment, stalking, unsafe area, poor lighting, etc.) using TF-IDF + Logistic Regression as the baseline and a small transformer or zero-shot model as an upgrade.
- Extract location mentions (spaCy NER / gazetteer) and aggregate to cell-level "signal intensity".

### 10.5 Risk Score
```
risk = w1 * hotspot_density
     + w2 * anomaly_score
     + w3 * social_signal
     + w4 * environment_factors   # lighting, isolation, transit, POIs
     + w5 * time_of_day_factor
```
Normalised to 0–100. Weights are first set by hand, then tuned by validation against held-out historical incidents (rank correlation, top-k hit rate). Contributions are shown to the user as top factors.

### 10.6 Preventive Recommendation Engine
Rule-based mapping from risk factors to advice, for example:
- High night risk → "Prefer well-lit main roads; share live location with a trusted contact; use verified cabs."
- Poor lighting factor → "Report to the municipal authority; for planners: prioritise streetlight installation."
- Hotspot near transit → "Suggest increased patrols and CCTV at this stop (for authorities)."

## 11. System Architecture

```
 Data Sources                 Pipeline                    Models                    Serving
┌──────────────┐        ┌──────────────────┐       ┌────────────────┐       ┌──────────────────┐
│ Crime CSVs   │        │ Ingest + validate│       │ Clustering     │       │ FastAPI backend  │
│ OSM / POIs   │ ─────► │ Clean + geocode  │ ───►  │ Anomaly detect │ ───►  │ /risk /hotspots  │
│ News/Social  │        │ Grid + features  │       │ NLP classifier │       │ /anomalies       │
└──────────────┘        │ (PostGIS/SQLite) │       │ Risk scorer    │       ├──────────────────┤
                        └──────────────────┘       └────────────────┘       │ Dashboard (map)  │
                                                                            └──────────────────┘
```

### Tech Stack
- **Language:** Python 3.10+
- **Data / ML:** pandas, numpy, scikit-learn, hdbscan, h3, geopandas, shapely, OSMnx, scipy, statsmodels
- **NLP:** spaCy, scikit-learn, Hugging Face Transformers (optional)
- **Storage:** SQLite + SpatiaLite, or PostgreSQL + PostGIS
- **Backend:** FastAPI + Uvicorn
- **Frontend:** Streamlit with Folium / pydeck (or React + Leaflet)
- **DevOps:** Git, Docker, pytest, GitHub Actions (optional)

### Suggested Repository Structure
```
women-safety-analytics/
├── data/            # raw, processed (gitignored), sample
├── notebooks/       # EDA and experiments
├── src/
│   ├── ingestion/
│   ├── features/
│   ├── models/      # clustering.py, anomaly.py, nlp.py, risk.py
│   ├── recommend/
│   └── api/
├── app/             # dashboard
├── tests/
├── docs/
├── PRD.md
├── requirements.txt
└── README.md
```

## 12. API Design (v1)

| Endpoint | Description |
|---|---|
| `GET /risk?lat=..&lon=..&time=..` | Risk score, level (Low / Medium / High), top factors |
| `GET /hotspots?city=..&from=..&to=..` | Hotspot polygons with severity rank |
| `GET /anomalies?since=..` | Recent anomaly alerts |
| `GET /recommendations?lat=..&lon=..&time=..` | Preventive measures for the location |
| `POST /admin/retrain` | Trigger model retraining (admin only) |

## 13. Success Metrics

| Area | Metric | Target |
|---|---|---|
| Clustering | Silhouette score / visually coherent hotspots | > 0.4 and validated on map |
| Anomaly detection | Precision@10 on injected spikes | ≥ 0.7 |
| NLP classifier | F1 on safety-relevant posts | ≥ 0.80 |
| Risk score | Spearman correlation with next-month incidents (held-out) | ≥ 0.5 |
| Performance | API p95 latency | < 500 ms |
| Usability | 5 test users complete the "find risk and tips for an area" task without help | ≥ 4 of 5 |
| Quality | Unit test coverage for core modules | ≥ 70% |

## 14. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| No public incident-level geocoded data | High | Use aggregated data plus a documented synthetic generator; design the pipeline to accept real data later |
| Reporting bias (under-reporting in some areas) | High | Document the limitation, use multiple signals, avoid labelling areas as "dangerous" without context |
| Social media API limits or cost | Medium | Use news/RSS/GDELT and stored sample datasets |
| False alarms from anomaly detector | Medium | Threshold tuning, seasonal baselines, human review of alerts |
| Privacy or misuse concerns | High | Aggregate to grid cells, no individual tracking, anonymised text, clear disclaimer |
| Scope creep in 30 days | Medium | Strict MVP list; "Could Have" items only if ahead of schedule |

## 15. Ethics, Privacy and Responsible AI

- The tool is a **decision-support aid**, not a guarantee of safety. Show a clear disclaimer.
- Avoid victim-blaming language in recommendations; advice should be practical and empowering, and include actions for authorities, not only for women.
- Run a bias audit: compare risk output against population density and reporting rates; check that no neighbourhood is flagged only because of heavier policing or reporting.
- Retain only aggregated data; document data sources and licences.

## 16. Deliverables

1. Working data pipeline and trained models
2. Dashboard and REST API
3. Evaluation report (metrics, plots, limitations)
4. Ethics and privacy note
5. README, architecture diagram, demo video (3–5 min) and presentation slides

---

## 17. 30-Day Execution Plan

> Estimated effort: 3–5 focused hours per day. Each week ends with a review checkpoint.

### Week 1 – Foundation and Data (Days 1–7)

| Day | Tasks | Output |
|---|---|---|
| **1** | Finalise scope and choose the pilot city; set up Git repo, virtual environment, folder structure; write the project one-pager | Repo + environment ready |
| **2** | Literature and competitor review (existing safety apps, hotspot-mapping papers); define what "unsafe" and "risk" mean for this project | `docs/research.md`, risk definition |
| **3** | Identify datasets (NCRB, data.gov.in, Kaggle, OSM, news/Reddit); check licences; draft the data dictionary | Data source list + data dictionary |
| **4** | Download and load crime data; pull OSM boundary, roads and POIs with OSMnx | Raw data in `data/raw/` |
| **5** | Build the news/social text collector (RSS, GDELT or Reddit API); store anonymised text; write the synthetic data generator as a fallback | Text dataset + synthetic generator |
| **6** | Clean data, handle missing values, geocode, standardise timestamps; load into SQLite/PostGIS | Clean processed dataset |
| **7** | Exploratory data analysis: maps, hour/day distributions, crime-type breakdown. **Week 1 review** | EDA notebook, week-1 notes |

### Week 2 – Features and Clustering (Days 8–14)

| Day | Tasks | Output |
|---|---|---|
| **8** | Build the H3 hex / grid system; aggregate incidents per cell and time bucket | Cell-level table |
| **9** | Engineer features: severity-weighted counts, night ratio, distance to police/transit, POI density, lighting proxy | Feature table v1 |
| **10** | K-Means baseline; choose k using elbow and silhouette | Baseline clusters |
| **11** | DBSCAN and HDBSCAN on incident coordinates (haversine); tune `eps`, `min_samples` / `min_cluster_size` | Hotspot clusters |
| **12** | Temporal hotspot analysis (hour, weekday, season); profile each cluster (crime mix, peak hours) | Cluster profiles |
| **13** | Convert clusters to hotspot polygons (convex/alpha hull); build a Folium heatmap and hotspot map | Interactive hotspot map |
| **14** | Evaluate clustering (silhouette, stability across months); document; refactor notebook code into `src/models/clustering.py`. **Week 2 review** | Clustering module + report |

### Week 3 – Anomaly Detection, NLP and Risk Score (Days 15–21)

| Day | Tasks | Output |
|---|---|---|
| **15** | Build time-series features per cell (rolling mean, z-score, seasonal baseline); implement Isolation Forest | Anomaly baseline |
| **16** | Add LOF and One-Class SVM / Autoencoder; compare approaches | Model comparison |
| **17** | Evaluate anomaly detection using injected spikes (precision@k, recall, false alerts); choose threshold | Evaluation notebook |
| **18** | NLP preprocessing; label a small set of posts (or use a public dataset); TF-IDF + Logistic Regression baseline | Text classifier v1 |
| **19** | Improve the classifier (zero-shot or small transformer); location extraction with NER/gazetteer; aggregate to cell-level signal | Social signal feature |
| **20** | Build the risk scoring engine: normalise components, set initial weights, add per-factor explanations | `src/models/risk.py` |
| **21** | Validate risk score on held-out data (Spearman, top-k hit rate); tune weights. **Week 3 review** | Validation report |

### Week 4 – Product, Quality and Launch (Days 22–30)

| Day | Tasks | Output |
|---|---|---|
| **22** | Implement the recommendation engine (rules mapped to risk factors, separate advice for citizens and authorities) | `src/recommend/` |
| **23** | Build the FastAPI backend: `/risk`, `/hotspots`, `/anomalies`, `/recommendations`; add input validation | Working API |
| **24** | Build the dashboard: map, time-of-day and crime-type filters, area detail panel, emergency contacts banner (112 / 1091) | Dashboard v1 |
| **25** | Add the anomaly alert feed and explainability panel; optional: safer-route suggestion | Dashboard v2 |
| **26** | Privacy and bias audit; write the ethics and limitations section; add disclaimers in the UI | `docs/ethics.md` |
| **27** | Write unit and integration tests (ingestion, features, risk score, API); fix bugs; profile performance | Tests passing, ≥70% coverage on core |
| **28** | Containerise with Docker; deploy to Streamlit Cloud / Render / Hugging Face Spaces; smoke test | Live demo link |
| **29** | Finish README, architecture diagram and evaluation report; record the demo video; prepare slides; run a 5-user usability test | Docs, video, slides, feedback notes |
| **30** | Final polish, fix top feedback items, rehearse the demo, tag release `v1.0`; write a retrospective and a backlog for v2 | v1.0 release + backlog |

### Milestones

| Milestone | Day |
|---|---|
| M1 – Clean data and EDA complete | 7 |
| M2 – Hotspot clustering working | 14 |
| M3 – Anomaly detection, NLP and risk score validated | 21 |
| M4 – Dashboard and API live, v1.0 released | 30 |

### Contingency Rules
- If real incident-level data is not available by Day 5, switch fully to synthetic plus aggregated NCRB data and note this in the report.
- If a day slips, drop "Could Have" items first (safe route, autoencoder, transformer NLP), never the testing and ethics days.
- Keep a daily log (what was done, blockers, next step) in `docs/log.md`.

## 18. Acceptance Criteria (Definition of Done)

- [ ] Pipeline runs end to end from raw data to risk scores with one command
- [ ] Hotspot map and anomaly alerts visible in the dashboard
- [ ] Risk API returns score, level, factors and recommendations
- [ ] Evaluation metrics meet or are honestly reported against the targets in Section 13
- [ ] Privacy, bias and limitation notes are published
- [ ] Tests pass, README is complete and the demo is deployed
