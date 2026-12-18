# Literature, Competitor Review & Risk Definition (Day 2)

## 1. Existing Safety Platforms & Research Review
| System / Paper | Focus | Strengths | Gaps Addressed by This Project |
|---|---|---|---|
| **Safetipin (India)** | Crowdsourced safety audits (lighting, openness, visibility, walkpath, security) | Strong environmental audit taxonomy; widely piloted in Delhi | Limited predictive anomaly detection and automated fusion with incident time-series + social signals |
| **Himmat Plus / 112 India** | Reactive SOS button and emergency dispatch | Immediate response linkage | Reactive rather than preventive spatial-temporal planning |
| **Crime Hotspot Mapping (Chainey & Ratcliffe; DBSCAN/HDBSCAN spatial criminology)** | Density-based clustering of crime coordinates | Captures irregular street-corridor and transit-hub clusters without spherical assumptions | Needs temporal slicing (`morning`/`afternoon`/`evening`/`night`) and environmental explainability |
| **Urban Anomaly Detection (Isolation Forest / LOF on spatiotemporal grids)** | Detecting sudden shifts over rolling seasonal baselines | Catches emerging threats before long-term averages shift | Requires synthetic spike evaluation and false-alarm thresholding |

## 2. Operational Definition of "Risk" and "Unsafe"
In this system, **risk** is defined as the **relative, area-level likelihood of an adverse safety condition** in a given H3 hex cell $c$ during time bucket $t \in \{\text{morning}, \text{afternoon}, \text{evening}, \text{night}\}$:

$$\text{Risk}(c, t) = 100 \cdot \text{clip}\Big(w_1 \cdot \text{HotspotDensity}(c, t) + w_2 \cdot \text{AnomalyScore}(c, t) + w_3 \cdot \text{SocialSignal}(c, t) + w_4 \cdot \text{EnvironmentRisk}(c) + w_5 \cdot \text{TimeFactor}(t),\; 0,\; 1\Big)$$

### Key Principles
- **Area-level, never individual-level:** No person tracking, no demographic profiling, no PII.
- **Reporting-bias awareness:** High reported incidents can reflect *higher reporting access* (e.g., near metro hubs or police stations) rather than strictly higher underlying harm. Therefore, environmental isolation, poor lighting proxies, and social signals are weighted alongside reported incidents.
- **Decision-support framing:** Risk levels (`Low`: 0–34.99, `Medium`: 35–64.99, `High`: 65–100) represent analytical risk indicators with explicit top contributing factors—never a guarantee of safety or danger.
