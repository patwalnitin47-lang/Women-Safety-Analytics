# System Architecture (Day 29)

```mermaid
flowchart LR
    subgraph Sources["1. Data Sources"]
        C["Crime CSV/JSON\n(NCRB-calibrated + Synthetic)"]
        O["OpenStreetMap POIs\n(Overpass / Delhi Cache)"]
        S["News RSS / GDELT /\nAnonymized Civic Posts"]
    end

    subgraph Pipeline["2. Ingestion & Feature Pipeline"]
        ING["Schema Validation,\nPII Redaction, Geocoding"]
        DB[("SQLite Spatial Store\n(data/processed/safety_analytics.db)")]
        FEAT["H3 Res-8 Grid &\nEnvironment Features"]
    end

    subgraph Models["3. ML & Scoring Engine"]
        CLU["Hotspot Clustering\n(K-Means, DBSCAN, HDBSCAN)"]
        ANO["Anomaly Detection\n(Isolation Forest, LOF, SVM, AE)"]
        NLP["Safety NLP Classifier\n(TF-IDF + Gazetteer NER)"]
        RISK["Explainable Risk Scorer\n(0–100 + Top Factors)"]
    end

    subgraph Serving["4. Serving & Product"]
        REC["Preventive Recommendations\n(Citizen + Authority + Safe Route)"]
        API["FastAPI Backend\n(/risk, /hotspots, /anomalies, /recommendations)"]
        UI["Streamlit + Folium Dashboard\n(Heatmap, Alerts, 112/1091 Banner)"]
    end

    C --> ING
    O --> ING
    S --> ING
    ING --> DB --> FEAT
    FEAT --> CLU
    FEAT --> ANO
    S --> NLP
    CLU --> RISK
    ANO --> RISK
    NLP --> RISK
    FEAT --> RISK
    RISK --> REC
    RISK --> API
    REC --> API
    API --> UI
```
