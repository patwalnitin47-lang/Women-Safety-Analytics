# v1.0 Retrospective (Day 30)

## What Went Well
- **Strict MVP discipline:** Delivered an end-to-end, reproducible pipeline from ingestion to REST API, dashboard, tests, and Docker in one cohesive architecture.
- **Privacy & fairness first:** Enforced H3 hex aggregation and PII regex redaction from Day 4 onward, backed by automated bias checks.
- **Reproducible fallback:** Synthetic NCRB-calibrated generator and verified Delhi POI cache kept development deterministic without external API rate-limit failures.

## Key Challenges & Resolutions
- **Lack of public geocoded FIR feeds:** Handled via PRD contingency rule (NCRB-calibrated synthetic incidents + documented schema ready for real CSV/JSON drops).
- **Sparse 15-day partial-month holdout:** Switched validation to a rolling 30-day holdout window for stable Spearman correlation measurement.

## Lessons for v2.0
- Incorporate road-network (OSMnx) edge weights for finer pedestrian last-mile routing.
- Add Hindi/Hinglish NLP support for broader local social media coverage.
