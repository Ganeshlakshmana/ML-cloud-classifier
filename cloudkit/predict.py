"""Predict EVERY test image. No image is ever skipped.

    python predict.py --ckpt runs/efficientnet_b0_224/best.pt --test-dir data/test \
                      --sample-sub data/sample_submission.csv --out submission.csv
    # ensemble: repeat --ckpt
    python predict.py --ckpt runs/a/best.pt --ckpt runs/b/best.pt --test-dir data/test

Guarantees:
  * one output row per expected ID (sample submission order if given, else every file in --test-dir)
  * unreadable / missing / corrupt images get a fallback label (most common training class)
    and are listed in <out>_debug.csv with the reason
  * a model crash on one batch (e.g. Apple GPU op) retries on CPU, then falls back - never aborts
  * the finished file is validated by check_submission.py automatically
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import (FileIndex, ID_COL_GUESSES, LABEL_COL_GUESSES, build_transforms, create_model,
                    guess_col, load_image, pick_device)

TTA_VIEWS = [(0, False), (1, False), (2, False), (3, False), (0, True), (1, True), (2, True), (3, True)]


def load_models(ckpt_paths, device):
    models = []
    for p in ckpt_paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = create_model(ck["model_name"], len(ck["classes"]), ck["img_size"], pretrained=False)
        m.load_state_dict(ck["state_dict"]); m.eval().to(device)
        tf = build_transforms(ck["img_size"], ck["mean"], ck["std"], ck["mask"], ck["mask_ratio"],
                              ck["crop"], train=False, clean=ck.get("clean"), zoom=ck.get("zoom"))
        models.append((m, tf, ck))
        print(f"[info] loaded {p}: {ck['model_name']} @ {ck['img_size']}px, epoch {ck.get('epoch')}, "
              f"split: {ck.get('split', '?')}")
    classes = models[0][2]["classes"]
    for _, _, ck in models[1:]:
        if ck["classes"] != classes:
            raise SystemExit(f"Checkpoints disagree on classes: {classes} vs {ck['classes']}")
    return models, classes


def run_batch(model, x, n_tta, device):
    out = 0
    for k, flip in TTA_VIEWS[:max(1, n_tta)]:
        v = torch.rot90(x, k, dims=(2, 3))
        if flip:
            v = torch.flip(v, dims=(3,))
        out = out + model(v.to(device)).float().softmax(-1).cpu()
    return out / max(1, n_tta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--sample-sub", default=None, help="organisers' sample submission (defines IDs + format)")
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--id-format", choices=["name", "stem", "relpath"], default="name",
                    help="without --sample-sub: write IDs as file name (a.jpg), stem (a) or relative path")
    ap.add_argument("--label-as", choices=["name", "index"], default="name")
    ap.add_argument("--tta", type=int, default=8, help="test-time views: 1 = off, 4 = rotations, 8 = +flips")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()

    device = pick_device(args.device)
    models, classes = load_models(args.ckpt, device)
    prior = np.array(models[0][2].get("class_counts") or [1] * len(classes), float)
    prior = prior / prior.sum()
    fallback_idx = int(prior.argmax())

    # ---- expected IDs ------------------------------------------------------------------------
    test_dir = Path(args.test_dir)
    index = FileIndex(test_dir)
    if args.sample_sub:
        ss = pd.read_csv(args.sample_sub, dtype=str, keep_default_na=False)
        id_col = args.id_col or guess_col(ss.columns, ID_COL_GUESSES) or ss.columns[0]
        label_col = args.label_col or guess_col(ss.columns, LABEL_COL_GUESSES, exclude=(id_col,)) or \
            ([c for c in ss.columns if c != id_col] or ["label"])[0]
        ids = ss[id_col].tolist()
        files = [index.find(i) for i in ids]
        sample_vals = [v for v in ss.get(label_col, pd.Series(dtype=str)).tolist() if v != ""]
        if sample_vals and all(v.lstrip("-").isdigit() for v in sample_vals[:50]) and \
                not all(c.isdigit() for c in classes) and args.label_as == "name":
            print("\n[WARN] sample submission labels look NUMERIC but your classes are names "
                  f"{classes}. If the organisers want numbers, re-run with --label-as index "
                  "(index = position in the sorted class list above).\n")
        n_unmatched_files = len(set(index.files) - set(f for f in files if f))
        if n_unmatched_files:
            print(f"[info] {n_unmatched_files} files in --test-dir are not in the sample submission (ignored)")
    else:
        id_col, label_col = args.id_col or "id", args.label_col or "label"
        files = index.files
        ids = [p.name if args.id_format == "name" else p.stem if args.id_format == "stem"
               else str(p.relative_to(test_dir)) for p in files]
    print(f"[info] {len(ids)} IDs to predict; {sum(f is None for f in files)} have no matching file")

    # ---- predict -------------------------------------------------------------------------
    probs = np.zeros((len(ids), len(classes)), np.float32)
    status = ["pending"] * len(ids)
    pool = ThreadPoolExecutor(8)
    for start in range(0, len(ids), args.batch):
        idx = list(range(start, min(start + args.batch, len(ids))))
        loaded = list(pool.map(lambda i: load_image(files[i]) if files[i] else (None, "error: no file matches this ID"), idx))
        good = [(i, img) for i, (img, st) in zip(idx, loaded) if img is not None]
        for i, (img, st) in zip(idx, loaded):
            if img is None:
                status[i] = "FALLBACK " + st
                probs[i] = prior
        if not good:
            continue
        acc = np.zeros((len(good), len(classes)), np.float32)
        ok_models = 0
        for model, tf, _ in models:
            try:
                x = torch.stack([tf(img) for _, img in good])
            except Exception as e:      # a transform choked on one image -> do them one by one
                x = None
                print(f"[warn] batch transform failed ({e}); per-image mode")
            for dev in (device, torch.device("cpu")):
                try:
                    with torch.no_grad():
                        if x is not None:
                            p = run_batch(model.to(dev), x, args.tta, dev)
                        else:
                            p = torch.cat([run_batch(model.to(dev), tf(img)[None], args.tta, dev) for _, img in good])
                    acc += p.numpy(); ok_models += 1
                    break
                except Exception as e:
                    print(f"[warn] inference failed on {dev} ({type(e).__name__}: {str(e)[:100]})"
                          + (" -> retrying on CPU" if dev.type != "cpu" else ""))
            model.to(device)
        for j, (i, _) in enumerate(good):
            if ok_models == 0 or not np.isfinite(acc[j]).all():
                probs[i], status[i] = prior, "FALLBACK model error / NaN"
            else:
                probs[i], status[i] = acc[j] / ok_models, "ok"
        done = idx[-1] + 1
        if done % (args.batch * 10) < args.batch or done == len(ids):
            print(f"  {done}/{len(ids)}", flush=True)

    pred = probs.argmax(1)
    top2 = np.argsort(-probs, 1)[:, :2]
    labels = [str(p) if args.label_as == "index" else classes[p] for p in pred]
    sub = pd.DataFrame({id_col: ids, label_col: labels})
    sub.to_csv(args.out, index=False)
    dbg = pd.DataFrame({
        "id": ids, "file": [str(f) if f else "" for f in files], "status": status,
        "pred": [classes[p] for p in pred], "conf": probs.max(1).round(4),
        "second": [classes[t[1]] if len(classes) > 1 else "" for t in top2],
        "second_conf": [round(float(probs[i, t[1]]), 4) if len(classes) > 1 else 0 for i, t in enumerate(top2)],
    })
    dbg_path = str(Path(args.out).with_suffix("")) + "_debug.csv"
    dbg.to_csv(dbg_path, index=False)

    n_fb = sum(s != "ok" for s in status)
    print(f"\n== Wrote {args.out}: {len(sub)} rows ({len(sub) - n_fb} predicted, {n_fb} fallback) ==")
    if n_fb:
        print(f"   fallback label = '{classes[fallback_idx]}' (most common training class). Reasons:")
        print(dbg[dbg.status != "ok"].status.value_counts().head(10).to_string())
    low = (dbg.conf < 0.5) & (dbg.status == "ok")
    print(f"   low-confidence (<0.5) predictions: {int(low.sum())} -> look at these in {dbg_path}")
    dist = pd.Series([classes[p] for p in pred]).value_counts(normalize=True).round(3)
    print("   predicted class mix:  " + ", ".join(f"{k}={v}" for k, v in dist.items()))
    if dist.iloc[0] > 0.8 and len(classes) > 2:
        print("   [WARN] >80% of predictions are one class - check preprocessing / label format!")

    from check_submission import check
    allowed = [str(i) for i in range(len(classes))] if args.label_as == "index" else classes
    check(args.out, args.sample_sub, allowed, None if args.sample_sub else args.test_dir)


if __name__ == "__main__":
    main()
