# cloudkit: game-day cheat sheet

Goal: **every test image gets a prediction**, and bad images (night, glare, rain,
corrupt files, odd formats) don't sink the score.

## 0. Setup (done already on this Mac; redo only on a new machine or moved folder)
```bash
cd cloudkit
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python download_weights.py        # do this at home, not on venue Wi-Fi
```
At the venue, every command below runs with: `source .venv/bin/activate && export HF_HUB_OFFLINE=1`

## 1. 13:00–13:20: understand the data (before any model!)
```bash
python audit.py DATA/train
python audit.py DATA/test
```
Look at `audit_*/flagged_contact_sheet.jpg`. Ask the organisers:
- Test set = random frames or **held-out days**?
- Metric = accuracy or **macro-F1**?
- Label format in the submission: **names or numbers**? Sample submission file?
- Night images? Timestamps? Weather data?

Audit says... | Do this
---|---
"probably NOT fisheye" | add `--no-mask` to train
many unreadable files | fine: predict.py gives them a fallback label; tell organisers
many night / glare images | keep robust augs on (default); check stress test
imbalance > 3x | class weights already on; watch macro-F1
no dates, near-duplicates | split is by filename blocks (assumes names sort by time)

## 2. 13:30: first submission within 45 min
```bash
# folder-per-class data:
python train.py --data DATA/train --model efficientnet_b0 --epochs 8
# or CSV labels:
python train.py --csv DATA/train.csv --img-dir DATA/images --model efficientnet_b0 --epochs 8

python predict.py --ckpt runs/efficientnet_b0_224/best.pt --test-dir DATA/test \
                  --sample-sub DATA/sample_submission.csv --out sub1.csv
```
predict.py ends with **RESULT: PASS** or **FAIL**. Never upload a FAIL.
If labels must be numbers: add `--label-as index`.

## 3. 14:15–17:30: improve
1. `python stress.py --ckpt runs/.../best.pt` shows the **WEAK SPOT** rows. Raise that
   augmentation's `p=` in `common.build_transforms`, retrain, re-run.
2. Bigger model: `--model convnext_tiny --img-size 288` (slower, usually +1–3 points).
3. Open `sub1_debug.csv` and sort by `conf`. Low-confidence rows = the hard images. Look at them.
4. Ensemble 2–3 models: `predict.py --ckpt runs/a/best.pt --ckpt runs/b/best.pt ...`
5. Final model: retrain on all data with the best epoch count:
   `python train.py ... --val-frac 0 --epochs N --out runs/final_effb0`

Model | Speed (M-series Mac) | When
---|---|---
`efficientnet_b0` | fast | first submission, ensembles
`convnext_tiny` | medium | best single model, usually
`resnet50` | medium | the papers' baseline
`vit_small_patch14_dinov2 --freeze` | fast | 5-min frozen baseline

## 4. 18:00: freeze. Last upload by 18:15.
Upload the best **validated** file, not the newest one.

## Why each safety net exists
- **Unreadable/empty/missing file**: gets the most common class (fallback), never skipped.
- **16-bit, CMYK, grayscale, transparent, .tif, .webp, .npy, no extension, uppercase .JPG, sub-folders**: auto-converted.
- **Truncated JPEG**: loads what is there.
- **Model crash on the Apple GPU**: that batch retries on CPU.
- **Night / overexposed / sun glare / raindrops / blur / low-res / JPEG artefacts / noise**: simulated during training.
- **Rotation**: a zenith sky has no "up", so training rotates 360° and prediction averages 8 rotated/flipped views (TTA).
- **Leaky validation**: split by day, so your score predicts the leaderboard.

## Dry run on fake broken data (works now, 2 minutes)
```bash
python make_fake_data.py /tmp/fake
python audit.py /tmp/fake/test
python train.py --data /tmp/fake/train --epochs 4 --img-size 160 --out /tmp/fake/run
python predict.py --ckpt /tmp/fake/run/best.pt --test-dir /tmp/fake/test --sample-sub /tmp/fake/sample_submission.csv --out /tmp/fake/sub.csv
python stress.py --ckpt /tmp/fake/run/best.pt
```

## Pitch material it produces
- `runs/.../confusion_matrix.png`: where the model fails (match it to cloud pairs experts also confuse)
- `runs/.../stress.csv`: "our model holds up at night / under glare": a robustness slide
- Day-split score vs `--split random` score: the leakage gap (see the research report)
