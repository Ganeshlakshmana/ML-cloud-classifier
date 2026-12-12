"""How badly does the model break on worst-case images? Run after training.

    python stress.py --ckpt runs/efficientnet_b0_224/best.pt
    python stress.py --ckpt runs/x/best.pt --val-csv runs/x/val_split.csv --limit 300

Uses the validation split saved by train.py, damages every image in 12 ways and
prints accuracy / macro-F1 per damage type. Big drops = what to fix next
(more of that augmentation, or a special rule). Great slide for the pitch, too.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

from common import LensDirt, SunGlare, load_image, pick_device
from predict import load_models, run_batch


def _gamma(img, g, gain):
    a = np.asarray(img).astype(np.float32) / 255
    return Image.fromarray((np.clip(a ** g * gain, 0, 1) * 255).astype(np.uint8))


def _jpeg(img, q):
    b = io.BytesIO(); img.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")


def _noise(img, s):
    a = np.asarray(img).astype(np.float32) / 255
    a = a + np.random.default_rng(0).normal(0, s, a.shape)
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def _cast(img):
    a = np.asarray(img).astype(np.float32) * np.array([1.25, 1.0, 0.75])
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _zoom(img, f=0.6):
    w, h = img.size
    return img.crop((int(w * (1 - f) / 2), int(h * (1 - f) / 2), int(w * (1 + f) / 2), int(h * (1 + f) / 2)))


def _lowres(img, f=0.12):
    w, h = img.size
    return img.resize((max(8, int(w * f)), max(8, int(h * f)))).resize((w, h))


CORRUPTIONS = {
    "clean": lambda im: im,
    "night/dark": lambda im: _gamma(im, 2.5, 0.35),
    "overexposed": lambda im: _gamma(im, 0.4, 1.3),
    "sun_glare": lambda im: SunGlare(1.0)(im),
    "lens_dirt/rain": lambda im: LensDirt(1.0)(im),
    "blur": lambda im: im.filter(ImageFilter.GaussianBlur(3 * min(im.size) / 224)),
    "low_res": _lowres,
    "jpeg_q10": lambda im: _jpeg(im, 10),
    "noise": lambda im: _noise(im, 0.08),
    "grayscale": lambda im: im.convert("L").convert("RGB"),
    "colour_cast": _cast,
    "zoomed_crop": _zoom,
    "rotated_90": lambda im: im.rotate(90, expand=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-csv", default=None, help="default: val_split.csv next to the checkpoint")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    random.seed(0); np.random.seed(0)

    val_csv = args.val_csv or str(Path(args.ckpt).parent / "val_split.csv")
    df = pd.read_csv(val_csv)
    if len(df) == 0:
        raise SystemExit("validation split is empty (trained with --val-frac 0?) - pass --val-csv")
    if len(df) > args.limit:
        df = df.sample(args.limit, random_state=0)
    device = pick_device(args.device)
    models, classes = load_models([args.ckpt], device)
    model, tf, ck = models[0]
    cidx = {c: i for i, c in enumerate(classes)}

    imgs, ys = [], []
    for f, l in zip(df["file"], df["label"].astype(str)):
        img, _ = load_image(f)
        if img is not None and l in cidx:
            img.thumbnail((ck["img_size"] * 2, ck["img_size"] * 2))
            imgs.append(img); ys.append(cidx[l])
    ys = np.array(ys)
    print(f"[info] stress-testing on {len(imgs)} validation images\n")

    from sklearn.metrics import accuracy_score, f1_score
    rows, clean = [], None
    for name, fn in CORRUPTIONS.items():
        preds = []
        for s in range(0, len(imgs), 32):
            batch = []
            for im in imgs[s:s + 32]:
                random.seed(hash((name, s, len(batch))) & 0xFFFF)
                try:
                    batch.append(tf(fn(im)))
                except Exception:
                    batch.append(tf(im))
            with torch.no_grad():
                preds.append(run_batch(model, torch.stack(batch), args.tta, device).argmax(-1).numpy())
        preds = np.concatenate(preds)
        acc = accuracy_score(ys, preds)
        f1 = f1_score(ys, preds, average="macro", labels=list(range(len(classes))), zero_division=0)
        clean = clean if clean is not None else f1
        rows.append({"damage": name, "accuracy": round(acc, 3), "macro_f1": round(f1, 3),
                     "f1_drop": round(clean - f1, 3)})
        flag = "  <-- WEAK SPOT" if clean - f1 > 0.10 else ""
        print(f"  {name:16s} acc={acc:.3f}  macroF1={f1:.3f}  drop={clean - f1:+.3f}{flag}", flush=True)
    out = Path(args.ckpt).parent / "stress.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out}. Fix weak spots: raise that augmentation's probability in common.build_transforms, "
          "retrain, re-run this.")


if __name__ == "__main__":
    main()
