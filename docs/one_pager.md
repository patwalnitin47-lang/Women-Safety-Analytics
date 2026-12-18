# Women Safety Analytics – Project One-Pager (Day 1)

## Pilot City Selection: New Delhi (NCT of Delhi)
- **Bounding Box:** Lat `28.48` to `28.76`, Lon `77.04` to `77.34`
- **Spatial Grid:** H3 hexagons at resolution `8` (~0.74 km² / ~460 m edge length)
- **Why New Delhi:** High public transit density (Delhi Metro + DTC bus corridors), rich OpenStreetMap POI coverage (police stations, metro stations, hospitals, commercial hubs), publicly available NCRB "Crime in India" city-level benchmarks, and direct applicability of Indian emergency helplines (**112** National Emergency, **1091** Women Helpline).

## Problem & Objective
Urban safety data is fragmented across police reports, environmental context (lighting, transit access, police proximity), and public discourse (news/social signals). Women Safety Analytics unifies these signals into an **explainable, area-level, time-aware risk score (0–100)** across four time buckets (`morning`, `afternoon`, `evening`, `night`), paired with density-based hotspot mapping, anomaly spike detection, and non-victim-blaming preventive recommendations for both citizens and civic authorities.

## Core Scope (v1.0)
1. **Ingestion & Storage:** Schema-validated crime ingestion, OSM POI & boundary loader, anonymized social/news text collector, deterministic synthetic generator fallback, and SQLite persistence.
2. **Spatial & Temporal ML:** H3 feature engineering, K-Means / DBSCAN / HDBSCAN hotspot clustering, Isolation Forest / LOF / One-Class SVM / MLP Autoencoder anomaly detection, and TF-IDF + Logistic Regression + lexicon/NER social signal NLP.
3. **Product & Governance:** Explainable risk engine, rule-based recommendations, FastAPI REST API (`< 500 ms` p95), Streamlit + Folium interactive dashboard, privacy/bias audit (DPDP Act 2023 aligned), pytest suite (`>= 70%` core coverage), and Docker deployment.
