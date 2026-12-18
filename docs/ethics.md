# Ethics, Privacy, Fairness & Limitations Note (Day 26)

## 1. Purpose & Decision-Support Disclaimer
Women Safety Analytics is a **spatial-temporal decision-support aid** designed to help commuters make informed travel choices and help civic authorities prioritize streetlights, CCTV, transit connectivity, and patrols. **It does not predict individual victimization, track individuals, or guarantee safety in any "Low" risk cell.**

## 2. Privacy & DPDP Act 2023 Alignment
- **Data Minimisation & Purpose Limitation:** No personally identifiable information (names, phone numbers, account handles, vehicle numbers, or biometric identifiers) is collected or stored.
- **Regex Redaction:** Text ingestion strips `@handles`, email addresses, and 10-digit phone numbers via `strip_pii()` prior to NLP scoring or database persistence.
- **Spatial Aggregation:** All coordinates are aggregated to **H3 resolution 8 hexagons (~0.74 km²)**; the dashboard and REST API never expose raw complainant locations or individual records.

## 3. Fairness & Reporting-Bias Mitigation
Crime datasets suffer from structural reporting bias:
- **Over-reporting / policing concentration:** Busy transit hubs and areas close to police stations often register more formal complaints simply because reporting infrastructure is accessible.
- **Under-reporting in marginalized or poorly connected areas:** Lower complaint counts do not automatically imply safety.
- **Mitigation:**
  1. The risk engine incorporates **environmental proxies** (lighting proxy, distance to police/transit, isolation) and **anonymized civic/social signals** alongside crime counts.
  2. `src/evaluation/bias_audit.py` continuously audits Spearman correlations between predicted risk, population density, and police proximity, raising a `reporting_bias_warning` if strong inverse police-distance skew appears.
  3. Language avoids stigmatizing neighborhoods or blaming victims; recommendations pair citizen travel tips with concrete civic infrastructure actions.

## 4. Known Limitations (v1.0)
- **Synthetic Fallback Data:** Because public incident-level geocoded FIR data for Delhi is not openly published in real time, v1.0 uses NCRB-calibrated synthetic incidents plus verified reference POIs and anonymized social templates, while preserving full schema compatibility for real municipal feeds.
- **Static Street-Lighting Proxy:** Lighting scores are derived from locality audits and arterial hub proximity rather than live smart-grid streetlight telemetry.
- **Single-City Scope:** Configured for New Delhi (NCT); expanding to another city requires updating `CITY_BBOX`, `DELHI_LOCALITIES`, and `REFERENCE_POIS`.
