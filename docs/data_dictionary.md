# Data Sources, Licensing & Data Dictionary (Day 3)

## 1. Data Sources & Licenses
| Source | Usage | License / Terms | Notes |
|---|---|---|---|
| **NCRB "Crime in India" / data.gov.in** | Macro calibration of crime-type proportions and severity distribution for Delhi NCT | Government Open Data License – India (GODL) | Aggregated statistics only; stored in `data/sample/ncrb_delhi_summary.csv` |
| **Synthetic Incident Generator (Fallback)** | Reproducible incident-level spatiotemporal dataset for Delhi H3 cells | Project MIT / Apache-compatible generated data | Activated per PRD Contingency Rule when public incident-level geocoded feeds are unavailable |
| **OpenStreetMap (Overpass API / cached Delhi POIs)** | Police stations, metro/transit stops, hospitals, street lighting proxies, city boundary | ODbL (Open Database License) | Live Overpass query with offline verified Delhi POI cache fallback |
| **News RSS / GDELT / Anonymized Safety Posts** | Public safety-related news headlines & anonymized civic reports | Public RSS / GDELT open metadata; usernames stripped | Strictly anonymized; no private account scraping |

## 2. Core Data Dictionary

### 2.1 Incidents Table (`incidents`)
| Column | Type | Constraints / Values | Description |
|---|---|---|---|
| `incident_id` | `string` | Unique, non-null | Synthetic or anonymized event identifier |
| `timestamp` | `datetime (ISO-8601)` | `YYYY-MM-DDTHH:MM:SS` | Standardized local IST timestamp |
| `lat` | `float` | `28.48 <= lat <= 28.76` | Latitude within New Delhi bounding box |
| `lon` | `float` | `77.04 <= lon <= 77.34` | Longitude within New Delhi bounding box |
| `crime_type` | `string` | `harassment`, `stalking`, `snatching_robbery`, `assault`, `domestic_public_dispute`, `unsafe_transport_incident`, `poor_lighting_hazard` | Standardized category |
| `severity` | `float` | `1.0` to `5.0` | Incident severity scale |
| `source` | `string` | e.g., `ncrb_calibrated_synth`, `news_extracted`, `civic_audit` | Provenance label |
| `h3_index` | `string` | H3 res-8 cell ID | Derived spatial cell |
| `time_bucket` | `string` | `morning`, `afternoon`, `evening`, `night` | Derived 4-bucket temporal window |

### 2.2 Social / News Signals Table (`social_posts`)
| Column | Type | Description |
|---|---|---|
| `post_id` | `string` | Unique anonymized ID |
| `timestamp` | `datetime` | Post or article publication time |
| `source` | `string` | `rss_news`, `gdelt`, `civic_forum_anon` |
| `text` | `string` | Cleaned text with usernames/handles/phones stripped |
| `label_safety_relevant` | `int` (`0`/`1`) | Ground-truth or predicted safety relevance |
| `extracted_locality` | `string` | Matched Delhi locality from gazetteer/NER |
| `lat`, `lon`, `h3_index` | `float`, `string` | Geocoded locality center mapped to H3 cell |

### 2.3 Points of Interest Table (`pois`)
| Column | Type | Description |
|---|---|---|
| `poi_id` | `string` | OSM or reference ID |
| `name` | `string` | Facility / station name |
| `category` | `string` | `police`, `metro_transit`, `hospital`, `lighting_hub`, `nightlife_bar`, `commercial_hub` |
| `lat`, `lon` | `float` | Geographic coordinates |
