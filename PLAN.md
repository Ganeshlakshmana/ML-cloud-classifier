# Winning plan: TU Berlin Cloud Classification Hackathon (12 Dec, hacking 13:30–18:30)

## 1. The judging rules (from the opening slides) and what they force us to do

| Slide says | What it means for us |
|---|---|
| Train = images + labels; **Validation & Test = images only** | We may use val/test images *without labels*: distribution-shift check, normalization stats, pseudo-labels (ask first, see section 3). |
| **Public LB = validation set; Final private LB includes test set** | The public LB can mislead us. A big public/private gap is the classic way to drop places. **Our own cross-validation decides, not the public LB.** |
| **F1 score**, "best score from the **last 10** submissions" | Only the last 10 uploads count. Ten late junk uploads push the good one out of the window. Every upload after ~16:00 must be a strong candidate. |
| Top 5 on the leaderboard pitch | Leaderboard first, pitch second: rank gets you in, the pitch decides the winner. |
| **Valued: thought processes, creative ideas, experimenting with models, transparency / explainable AI** | Keep a logged ablation table (mean ± spread). Use Grad-CAM heatmaps and Claude explanations, and compare models honestly (CNN vs transformer vs VLM). |
| **+ LightningChart Challenge** | A separate challenge, so a second way to win. One person owns it from the start. |
| Host's own slides: "Preprocessing: normalize distributions!", min-max → logit, skewed data; their research platform "with a focus on preprocessing" | The judges care about preprocessing. Show that we measured and normalized distributions: pixel brightness and colour cast, class imbalance, confidence. |
| Climate slide: high clouds warm, low clouds cool | Pitch hook: cloud type affects both climate and solar power. |
| Sample image: reddish fisheye frame → "Stratocumulus" | The images may have a colour cast, so colour normalization and the fisheye mask matter. |

## 2. Ask the organizers NOW (answers change the plan)
1. F1 **macro, weighted or micro**? (Macro: rare classes count as much as common ones, so we tune for them.)
2. Is the final ranking the best **private** score among the last 10? Or is one submission selected?
3. May we use the **unlabeled val/test images** (pseudo-labels, normalization)? Are external data and pretrained models allowed?
4. Were val/test drawn from the **same days** as train, or different days or periods?
5. **LightningChart Challenge**: what's the task, deliverable, deadline and prize? Licence keys?
6. Submission format and class list. Night images? Timestamps in filenames?
7. Credit codes for Anthropic, Nebius and n8n.

## 3. "Trust nothing" evaluation protocol (no single accuracy, no normality assumption)
1. **Grouped 5-fold CV** by day or time block, never random frames. Neighbouring frames are near-copies and would inflate scores.
2. **Report the leaderboard metric**: macro-F1 (or whatever the organizers say), plus **per-class F1, precision and recall**. Accuracy is only shown alongside, never decides.
3. **Out-of-fold (OOF) predictions for every training image.** One confusion matrix over all data, not one small fold.
4. **Two seeds per serious config.** Score = mean across folds × seeds, shown as a spread (min–max), not just ±std.
5. **Bootstrap 95% CI** on OOF macro-F1 (non-parametric: no normal-distribution assumption). **Paired bootstrap** to compare two models on the same images.
   - **Rule: a change counts only if its paired-bootstrap CI excludes 0.** Otherwise it's noise.
6. **Leakage checks:** near-duplicate hashes across folds; train/val gap per epoch (overfitting alarm); learning curves.
7. **Distribution-shift checks with the unlabeled val/test images:**
   - **Adversarial validation:** if a model can tell train from test, our CV is too optimistic. Then pick the folds that look most like test.
   - **Compare brightness and colour histograms** between train and test, using a logit/log scale as in the host's slides.
   - **Compare predicted class mix on test vs train priors.** If they differ, apply a label-shift correction: re-estimate class priors with EM.
8. **Calibration:** check how far confidence matches correctness (expected calibration error, ECE) and plot a reliability diagram. Overconfident models fail on the private LB.
9. **Slice metrics:** F1 on night, glare and overexposed subsets (from audit.py flags) plus the stress test.
10. **CV ↔ public LB tracking:** log both for every upload. If they diverge, trust CV and investigate. Never tune on the public LB.

## 4. Experiment ladder (time-boxed, each step logged in `experiments.csv`)

| # | Experiment | Why | Time box |
|---|---|---|---|
| E0 | Audit data, distribution plots, class balance, adversarial validation | Thought process; catches shift and corrupt files | 14:00 |
| E1 | Frozen DINOv2 / ConvNeXt features + logistic regression, 5-fold | Floor score in minutes; **first upload validates the format** | 14:15 |
| E2 | Fine-tune EfficientNet-B0 @224, 5-fold | Strong fast baseline | 14:45 |
| E3 | ConvNeXt-Tiny @288–384, 5-fold | Usually the best single model | 15:30 |
| E4 | Ablations on the best model: mask on/off, colour normalization, robust augs, resolution | "Experimenting with models", the slide table | 16:00 |
| E5 | Pseudo-labels from high-confidence val/test (if allowed), retrain | Often +1–3 F1 | 16:45 |
| E6 | Ensemble of fold models from the 2–3 best configs + TTA. Weights from OOF. Per-class bias tuned for macro-F1 on OOF | Final robust score | 17:30 |
| E7 | VLM zero-shot comparison on ~200 images (Claude or a Nebius VLM) | Creative, honest "can a VLM do it?" slide | parallel |

Go/no-go: if an epoch on the Mac takes over 2–3 minutes at 13:59, start a Nebius GPU. If it isn't running with data by 14:15, drop it.

## 5. Partner tech: do / maybe / skip

| Partner | Decision | What exactly |
|---|---|---|
| **LightningChart** | **DO (own challenge)** | Interactive dashboard: polar sky-dome view of the image with Grad-CAM overlay, confusion matrix, per-class F1 across experiments, stress-test bars, live prediction stream. Get a trial key now. Rehearse offline. |
| **Anthropic (Claude)** | **DO** | Explainable AI: image + Grad-CAM + top-2 + confidence → structured JSON explanation with solar/climate impact. Label-noise audit of the training images the model disagrees with. Claude Code for speed. |
| **Nebius** | MAYBE (compute) | GPU only if the Mac is too slow (go/no-go rule above). Token Factory VLM for E7. |
| **n8n** | MAYBE (if 5 people) | Ops demo: new image → /predict → Claude explanation → alert on cumulus (solar ramp risk). |
| Basler, BoxLite, Science & Startups, ECDF, Stiftung | SKIP building | One pitch line: ONNX export for an edge camera, plus startup path. |

## 6. Roles (3–5 people; merge roles if fewer)
- **ML lead:** training, folds, ensembles (E1–E6)
- **Eval & data:** audit, distributions/normalization, adversarial validation, OOF analysis, bootstrap CIs, leakage checks
- **XAI & LightningChart:** Grad-CAM, dashboard, LightningChart Challenge entry
- **Partners & submissions:** Claude explainer, Nebius, submission log; guards the last-10 rule
- **Pitch:** experiment table, slides, story (can merge with Eval)

## 7. Upload plan (only the last 10 count)
- 14:15 #1 E1 baseline (format check). 14:45 #2 E2. 15:30 #3 E3. Then at most one upload per ~30 min, **only if CV improved by a significant margin**.
- **From 17:00, every upload is a finalist**: the ensemble, its pseudo-label variant, and the best single model.
- Keep the 3 most robust (best CV, lowest variance) as the **last** uploads. Final upload by 18:15.
- `submissions.csv` log: time, file, model, CV mean, CV spread, public LB score.

## 8. Two-minute pitch
1. **Hook (15 s):** clouds change climate and solar output; we classify them from the 180° camera.
2. **Preprocessing (25 s):** distributions before/after normalization, fisheye mask, colour cast, day-grouped CV.
3. **Experiments (25 s):** ablation table with spreads and CIs. CNN vs transformer vs VLM. What helped, what was noise.
4. **Trust (20 s):** OOF confusion matrix, calibration, CV↔LB gap, robustness at night and under glare.
5. **Explainability (20 s):** Grad-CAM + Claude explanation for one hard image (LightningChart dashboard live).
6. **Next (15 s):** multi-label for mixed skies, temporal frames, edge camera.

## 9. Code to build after approval (on top of cloudkit)
- `cv.py`: grouped K-fold × seeds → OOF preds, fold models, `experiments.csv`, bootstrap CI, paired-bootstrap compare
- `shift.py`: adversarial validation + train/test histogram plots (log/logit scale) + label-shift prior check
- `ensemble.py`: OOF-weighted fold-model ensemble + per-class bias tuning for macro-F1 + prediction for val/test
- `pseudo.py`: high-confidence pseudo-labels from val/test
- `explain.py`: Grad-CAM overlays + Claude JSON explanations (+ label-noise audit)
- `dashboard_lc.py`: LightningChart dashboard reading the CSVs (separate from the pipeline, so a licence issue can't break submissions)
- `submissions.csv` logger + extend `check_submission.py` to val+test format
