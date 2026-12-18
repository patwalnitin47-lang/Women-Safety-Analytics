# Demo Script & Presentation Slide Outline (Day 29)

## 4-Minute Live Demo Script
1. **0:00–0:45 | Problem & Responsible AI Framing:** Introduce the gap in time-aware urban safety visibility for New Delhi commuters and civic planners, highlighting the persistent **112 / 1091** helpline banner and non-victim-blaming disclaimer.
2. **0:45–1:30 | One-Command Pipeline:** Show `python run_pipeline.py` ingesting NCRB-calibrated incidents, Delhi OSM POIs, and anonymized social posts into H3 resolution-8 cells.
3. **1:30–2:30 | Interactive Dashboard Tour:** Filter between `morning` and `night`, inspect ranked hotspot polygons (HDBSCAN), click a high-risk cell (e.g., Munirka / Anand Vihar ISBT) to show the 5-factor explainability bar chart, citizen tips vs authority infrastructure actions, and the Anomaly Alert Feed.
4. **2:30–3:15 | Safer-Route Planner:** Toggle "Show Safer Route on Map" from Connaught Place to Hauz Khas at night to demonstrate risk-weighted Dijkstra routing.
5. **3:15–4:00 | REST API & Quality Metrics:** Hit `/risk` and `/hotspots` via Swagger UI (`/docs`), review test coverage (`>= 70%`) and privacy/bias audit results.

## 10-Slide Deck Outline
1. Title & Problem Statement
2. Personas & Goals (Commuters, Police, Urban Planners)
3. Pilot City & Data Architecture (New Delhi, H3 Res-8, DPDP Act 2023)
4. Exploratory Data Analysis (Hourly & Crime-Type Insights)
5. Hotspot Detection (K-Means vs DBSCAN vs HDBSCAN + Polygon Extraction)
6. Anomaly Detection (Isolation Forest vs LOF / SVM / Autoencoder on Injected Spikes)
7. Social Signal NLP (TF-IDF + Gazetteer Location Extraction)
8. Explainable Risk Scoring & Held-Out Validation
9. Preventive Recommendations, API & Safer-Route Demo
10. Ethics, Bias Audit, Evaluation Summary & v2 Roadmap
