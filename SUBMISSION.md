# SkyClass: submission notes (TU Berlin AI4Land Hackathon, 12 Dec 2026)

7-class cloud classification from 180° all-sky fisheye images, scored by macro-F1.

## 1. Result

| File | Held-out macro-F1 (grouped 5-fold) | Plain accuracy | Leaderboard |
|---|---|---|---|
| Ensemble v1 (first upload) | 0.928 | 94.0% | **0.93** |
| Ensemble v2 (2 ConvNeXt seeds + DINOv2 physics model) | 0.935 | 94.6% | |
| **Ensemble v2 + Swin-T transformer (best upload)** | **0.938** | **94.9%** | **0.96** |

Our held-out estimate tracked the validation leaderboard all day: 0.928 vs 0.93 for the first upload, and the best held-out ensemble was also the best on the leaderboard.

## 2. Approach (what moved the score, measured)

- **Honest validation first.** Grouped 5-fold CV keeps near-duplicate frames from one sky sequence in one fold. A paired bootstrap labels every comparison REAL or NOISE.
- **Domain preprocessing.** An obstruction mask removes the camera housing and lightning rod. Colour-safe sky augmentation (rotations, flips, no hue shifts) keeps colour, a physical cue (red/blue ratio), intact. This was the one big real gain: **0.895 → 0.923**.
- **Backbones, chosen from the literature** (Li et al. 2022; Hernández-López et al. 2024; Kopeć et al. 2026):
  - ConvNeXt-Tiny (ImageNet-22k), 0.923.
  - Swin-T transformer, 0.918 and 0.924 over two seeds.
  - ConvNeXt with DINOv3 self-supervised pretraining, trained with layer-wise LR decay, 0.924.
  - Frozen DINOv2 plus sky-physics features, 0.912.
- **Tested, no gain:**
  - Class weights vs none: equal.
  - 384 px images: 0.920.
  - Layer-wise LR decay on supervised ConvNeXt: 0.923.
- **Ensembling** models that make different mistakes: 0.935 → 0.938 with Swin-T.

## 3. Final file

The candidates and the decision rule were fixed before the results came in. A candidate replaces Ensemble v2 only if it beats it by at least 0.003 held-out and does not lose on 3 or more of the 5 folds.

| Candidate | Held-out macro-F1 | Folds | Verdict |
|---|---|---|---|
| A: Ensemble v2 | 0.9347 | .946 .938 .949 .911 .931 | rule's pick, uploaded |
| **B: A + Swin-T (2 seeds)** | **0.9377** | .956 .934 .942 .927 .930 | +0.0031 and the best worst fold, but loses on 3 folds; also uploaded: **validation LB 0.96, our best** |
| D: Swin-T only | 0.9261 | | below A |
| E: A + DINOv3-ConvNeXt | 0.9343 | | no gain |
| F: A + Swin-T + DINOv3 | 0.9358 | | below the +0.003 margin |

Last checks on B (plain probability average): nested-fold per-class bias correction (−0.006) and fitted member weights (−0.009, a real drop) both hurt, so the plain average stays.

Single models: ConvNeXt-T 0.923, Swin-T 0.918 / 0.924, DINOv3-ConvNeXt 0.924. All are within noise of each other, which is what the small-data literature predicts.

## 4. How we used the partners

### Nebius (GPU cloud)
- All transformer and DINOv3 training ran on a Nebius H100 (MIG 2g.20gb slice) with the same pipeline as local runs: mask, sky augmentation, grouped folds, test-time augmentation.
- Runs: Swin-T ×2 seeds, ConvNeXt-DINOv3, ConvNeXt seed 1, layer-wise LR decay, 384 px.
- Nebius is also the retraining target of the n8n loop. When n8n requests a retrain, the station uploads labels and queues a GPU fine-tune that starts when the slice is free.

### n8n Pro: "SkyOps", a trust-aware operations loop
The classifier outputs a cloud type plus a confidence. We measured that confidence ≥ 0.6 is right **96.7%** of the time, covering 93.8% of frames. Below 0.6 the model is wrong **about a third** of the time. n8n turns that into operations. Both workflows were built and published through the n8n MCP server from Claude Code.

1. **SkyOps router**: webhook `/webhook/skyops-frame`, 12 nodes.
   - A Code node assigns trust and maps each cloud type to solar-power impact (PV output and ramp risk 0–3).
   - **Alert**: a trusted regime change, debounced so one flicker frame does not fire. Claude writes a 2–3 sentence operator briefing ("pre-charge battery, enable ramp-rate control").
   - **Log**: trusted, no change. Logged quietly.
   - **Review**: unsure (< 0.6). The sky image goes to **Claude vision** for a second opinion, plus a link to an expert form.
   - Claude runs on n8n's managed AI credits, with no API key in the workflow.
2. **Expert review form**: `/form/skyops-review`. A human picks the cloud type. The label returns to the station, which scores it against the held-out truth.
3. **Retrain trigger.** n8n counts new labels and asks for a Nebius retrain every 3. Retraining uses only self-labels with confidence ≥ 0.8, which were **98.7%** correct on held-out folds.
4. **Honest finding.** On the 20 unsure frames of a replayed day, Claude vision was right 10/20 and our CNN 12/20. When both agreed, the label was right only 7/10 times. Claude vision is therefore an explainer and dispute flag, **never a training-label source**. This matches the literature: small vision-language models do poorly at cloud typing.
5. **A full day replayed through n8n:** 55 frames, 6 alerts, 29 quiet logs, 20 reviews, 0 errors.

Files: `skyops/live.py` (station and local label server), `skyops/n8n/*.json` (workflow exports, no credentials).

### Anthropic Claude
- Claude Code (Opus) built and ran the pipeline: data audit, validation design, training on Nebius, the n8n workflows via MCP, and the dashboard exports.
- Inside n8n: Claude writes the operator briefings, and Claude vision gives the second opinion on unsure frames.

### Dashtera: dashboard (Best Data Visualization prize)
The 7 CSVs in `skyops/exports/` are built for Dashtera's drag-and-drop designer. The build recipe is in section 5.

### Industry context (for Q&A)
- Production sky cameras (DLR/CSP Services WobaS, EKO, Reuniwatt) mainly measure **cloud cover, segmentation and motion** for solar nowcasting.
- Japan's JMA stopped reporting cloud type in March 2024 rather than automate it.
- We found no public, verified production classifier for cloud *type*. That is the gap this project addresses.

## 5. Dashtera build recipe (about 15 minutes, dark theme)

Upload all 7 CSVs: Data Sources → Imported Files → drag and drop. Build three tabs:

**Tab 1: "Is the model right?"** (chart suitability, variety)

| Chart type | CSV | Mapping |
|---|---|---|
| Bar (horizontal) | `4_model_journey.csv` | model → Y, heldout_macro_f1 → X. A second series, worst_fold, shows robustness |
| Grouped bar | `3_per_class.csv` | cloud_class → X; precision, recall, f1 → Y |
| Heatmap | `7_confusion.csv` | true_class × predicted_class, value = count |
| Bar + line | `2_trust_reliability.csv` | confidence_bin → X, accuracy → Y. The 0.6 step is where n8n routes to review |

**Tab 2: "What the model sees"** (difficulty: 3D and polar)

| Chart type | CSV | Mapping |
|---|---|---|
| 3D point cloud | `5_cloud_galaxy_3d.csv` | x, y, z; colour = cloud_class. 1,381 skies in DINOv2 feature space, where clouds cluster by type |
| Polar heatmap | `6_sky_dome_polar.csv` | azimuth_deg = angle, zenith_deg = radius, red_blue_ratio = colour. The sky dome as the camera sees it |
| Polar heatmap | `6_sky_dome_polar.csv` | same axes, model_attention = colour. Where the model looks (Grad-CAM) |

**Tab 3: "Live operations (n8n)"** (animation and responsiveness)

| Chart type | CSV | Mapping |
|---|---|---|
| Line / point-line | `1_live_day.csv` | replay_second → X, confidence → Y, trust_threshold → second series |
| Gauge | `1_live_day.csv` | confidence, current frame |
| KPI panels | `1_live_day.csv` | ramp_risk_0to3, cloud_cover, predicted |
| Bar | `1_live_day.csv` | count per n8n_route (alert / log / review) |

- Turn on **Data playback** (left toolbar ▶): duration about 60 s, auto-play, loop, so every chart on the tab replays the day together.
- Add **hover drill-through** from the confidence line to the other charts.

How this covers the four judging criteria:
- **Suitability:** every chart answers one question an operator or judge asks.
- **Variety and difficulty:** 3D point cloud, polar heatmaps, heatmap, playback.
- **Looks:** one dark theme, a consistent class palette.
- **Animation:** data playback of the replayed day.

## 6. Two-minute pitch (if top 5)

1. **Problem (15 s).** Sky cameras already sit at solar plants and airports, but the cloud *type* is still judged by eye. Japan's weather agency dropped cloud-type reports in 2024 rather than automate them. We classify 7 cloud types from a fisheye image.
2. **What made it work (40 s).**
   - We masked the camera housing and lightning rod, and augmented without hue shifts, because colour is physics (the red/blue ratio). That was our biggest real gain.
   - We validated honestly: grouped folds and bootstrap tests. Our held-out score predicted the leaderboard all day.
   - Following the literature, we trained a CNN (ConvNeXt), a transformer (Swin-T, on Nebius GPUs) and a DINOv2 + sky-physics model. Single models plateau. Combining models that make different mistakes gave our best result.
3. **Make it useful: n8n SkyOps (40 s).**
   - The confidence is calibrated: above 0.6 it is right 97% of the time.
   - n8n routes each frame:
     - Confident regime change → alert with a Claude briefing for the grid operator ("pre-charge battery").
     - Routine frame → quiet log.
     - Unsure frame → Claude vision second opinion plus an expert form.
   - Retraining on Nebius triggers automatically.
   - We measured that Claude vision alone is less accurate than our CNN on hard frames, so it explains and flags but never labels the training data.
4. **Close (15 s).** Honest numbers, a model that knows when it is unsure, and an operations loop around it. Code, notebook and every experiment are on GitHub.

Likely Q&A:
- *Why not 100%?* Adjacent stratiform types are ambiguous even for human observers. We optimised for the hidden test, not the visible leaderboard.
- *Why ConvNeXt?* Small-data benchmarks favour it. The Swin-T and DINOv3 runs confirmed the plateau.
