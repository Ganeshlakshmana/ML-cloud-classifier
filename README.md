# ML-cloud-classifier

Cloud-type classification from 180° all-sky camera images (TU Berlin ML Hackathon, 12 Dec 2026).
7 classes, scored by macro-F1.

- `cloudkit/` - training, cross-validation, ensembling, explainability and submission tools
- `cloudkit/prep_skyclass.py` - converts the hackathon data and builds leak-safe pseudo-day groups
- `PLAN.md` - evaluation protocol (grouped K-fold, bootstrap CIs, paired comparisons) and experiment plan

Data, model weights and run outputs are not in the repo.
