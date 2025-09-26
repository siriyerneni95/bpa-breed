# Model Card — BPA Breed Identification Prototype

**Intended use:** Assist FLWs to *suggest* cattle/buffalo breeds. Human confirms.  
**Not a replacement for veterinary judgment.**

## Data
- Source: field images collected with consent; public exemplars where permitted.
- Coverage: ~30–40 common Indian breeds + Crossbred.
- Known gaps: rare/region-specific breeds, calves under 3 months, heavy mud/occlusion.

## Metrics (to track in pilot)
- Species accuracy ≥ 98%
- Top-3 breed accuracy ≥ 90% (clean), ≥ 80% (field)
- Rejection precision ≥ 90%
- Latency on low-end device ≤ 150ms (224×224, int8)

## Risks & mitigations
- **Crossbred ambiguity:** provide “Crossbred/Other” and low-confidence flag.
- **Lighting/pose:** capture guidance UI; augmentation during training.
- **Privacy:** blur human faces; store only de-identified telemetry.
- **Model drift:** quarterly retraining; versioned releases.

## Governance
- Versioned breed taxonomy, change logs.
- Human-in-loop review for corrections.
- Contact: program lead email here.
