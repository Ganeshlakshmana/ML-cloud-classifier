# ML-cloud-classifier

Cloud-type classification from 180° all-sky camera images (TU Berlin ML Hackathon, 12 Dec 2026).
7 classes, scored by macro-F1.

## Approach

1. **Obstruction cleaning** (`cloudkit/skyprep.py`). The lightning rod, camera housing and a dark spot are fixed in every
   frame. The mask (`cloudkit/assets/obstruction_mask_256.png`) is found from pixels whose edges never change across
   500 images. Masked pixels are filled from the nearest real sky pixel, so the model cannot use them as shortcuts.
2. **Colour-safe augmentation** (`--aug sky`). Geometry plus mild brightness/contrast only. Hue, grayscale and
   glare effects are left out because the red/blue colour cue separates thin cirrus from clear sky.
3. **Models**
   - ConvNeXt-Tiny (in12k), fine-tuned at 288 px, 12 epochs, label smoothing, test-time flips.
   - Frozen DINOv2 features fused with hand-crafted sky physics features (red/blue ratio, texture, sun
     region) in a logistic regression (`cloudkit/handcrafted.py`).
   - Swin-T transformer (ImageNet-22k) and ConvNeXt with DINOv3 pretraining, trained on a Nebius H100 with the same
     pipeline (`common.py` sets the Swin window to img/32 so 288 px tiles exactly).
4. **Ensemble** (`cloudkit/ensemble.py`): a plain probability average, chosen because averaging scored
   at least as well as tuned weights when both were tested on held-out folds.

## Evaluation

- One fixed grouped 5-fold split for every experiment, giving out-of-fold (OOF) predictions for every training image.
- 95% bootstrap confidence intervals.
- Paired comparisons (`cloudkit/compare.py`): a change counts only if its CI excludes 0.
- Imbalance audit (`cloudkit/imbalance.py`): per-class over-prediction, plus logit-adjustment and class-bias
  corrections fitted on nested folds.

| Model | OOF macro-F1 |
|---|---|
| ConvNeXt, raw images | 0.895 |
| ConvNeXt, cleaned + colour-safe aug | 0.923 (gain over raw is statistically real: +0.028, CI [+0.014, +0.043]) |
| DINOv2 + sky features, cleaned | 0.912 |
| Swin-T transformer (2 seeds, Nebius) | 0.918 / 0.924 |
| Ensemble (2 ConvNeXt seeds + sky features) | 0.935 |
| **Ensemble + Swin-T (best upload, validation LB 0.96)** | **0.938** |

The first uploaded ensemble scored OOF 0.928 and validation leaderboard 0.93, so the cross-validation estimate held on
the leaderboard.

## Layout

- `notebooks/skyclass_experiments.ipynb` - **start here**: the approach and every experiment with its measured result
- `experiments/all_runs.csv` - all runs (local Mac and Nebius H100): held-out macro-F1, CI, worst/best fold
- `cloudkit/` - data prep, training (`cv.py`), feature probes, ensembling, comparison, prediction, submission checks
- `cloudkit/xai.py`, `notebooks/explainability_demo.ipynb` - Grad-CAM, SHAP and LIME explanations
- `skyops/` - n8n "SkyOps" operations loop (`live.py`, workflow exports in `skyops/n8n/`) and dashboard CSVs (`skyops/exports/`)
- `SUBMISSION.md` - partner usage (Nebius, n8n, Claude, Dashtera) and the dashboard build recipe
- `docs/` - figures (cleaning before/after, obstruction mask, confident errors)

## Reproduce

```bash
pip install -r cloudkit/requirements.txt
python cloudkit/prep_skyclass.py data/skyclass   # converts the hackathon data, builds leak-safe groups
python cloudkit/cv.py --model convnext_tiny.in12k_ft_in1k --img-size 288 --epochs 12 --tta 4 \
    --clean cloudkit/assets/obstruction_mask_256.png --aug sky  <data args>
python cloudkit/ensemble.py runs/<model runs...> --name final
```

Data, model weights and run outputs are not in the repo.
