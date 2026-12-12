"""Build the data behind the SkyOps loop (LightningChart control room + n8n uncertainty router).

Frames come from ONE held-out cross-validation fold, so every prediction is out-of-fold (honest) and the
true label is known: the demo can show that the router's "unsure" frames really are the risky ones.
Hidden leaderboard images are never used here.

    python skyops/build_feeds.py --fold 3 --n 60

Writes skyops/data/:
  day.json      frames in replay order: probs, confidence, trust, solar impact, sun position,
                polar sky-dome grids (red/blue cloud ratio + Grad-CAM attention), small JPEG for the n8n form
  galaxy.json   3D PCA of cleaned DINOv2 features for all training skies (+ the replay frames)
  router.json   measured reliability of the 0.6 trust threshold on ALL out-of-fold predictions
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cloudkit"))
from explain import gradcam  # noqa: E402
from xai import FoldModels, sky_disc  # noqa: E402

CLASSES = ["Clear sky", "Cumulonimbus/Nimbostratus", "Cumulus", "Stratocumulus/Altostratus",
           "Stratus", "Cirrostratus/Cirrus", "Altocumulus/Cirrocumulus"]
# Solar-PV meaning of each sky regime: expected output level, ramp (variability) risk 0-3, operator action.
IMPACT = {
    0: ("high, stable", 0, "no action - maximum yield expected"),
    1: ("very low, storm", 3, "storm protocol: curtail, protect equipment, lightning watch"),
    2: ("high but broken", 3, "fast ramps (up to +/-50% in minutes): pre-charge battery, enable ramp-rate control"),
    3: ("reduced, variable", 2, "lower the intraday forecast, keep spinning reserve"),
    4: ("low, flat (diffuse)", 1, "re-forecast lower, low variability - schedule maintenance now"),
    5: ("slightly reduced", 1, "thin high cloud: small diffuse loss, watch for thickening"),
    6: ("moderate, patchy", 2, "patchy shading: moderate ramps, keep battery headroom"),
}
TRUST = 0.6
SECTORS, ANNULI = 72, 30          # 5 deg azimuth x 3 deg zenith


def polar_grid(field, disc_r, sectors=SECTORS, annuli=ANNULI):
    """Resample a square fisheye field (equidistant projection, zenith at centre) into sectors x annuli means."""
    S = field.shape[0]
    c = (S - 1) / 2
    yy, xx = np.mgrid[0:S, 0:S]
    dx, dy = xx - c, c - yy
    r = np.hypot(dx, dy) / disc_r                       # 0 at zenith, 1 at horizon
    az = (np.degrees(np.arctan2(dx, dy)) + 360) % 360   # image azimuth, clockwise from image-up
    ok = r < 1
    si = np.minimum((az / 360 * sectors).astype(int), sectors - 1)
    ai = np.minimum((r * annuli).astype(int), annuli - 1)
    out = np.zeros((sectors, annuli))
    cnt = np.zeros((sectors, annuli))
    np.add.at(out, (si[ok], ai[ok]), field[ok])
    np.add.at(cnt, (si[ok], ai[ok]), 1)
    return np.divide(out, cnt, out=np.full_like(out, np.nan), where=cnt > 0)


def sun_position(arr, disc):
    """Brightest smoothed blob; returns (azimuth deg, zenith deg) or None when the sun is hidden."""
    from scipy.ndimage import gaussian_filter
    lum = gaussian_filter(arr.mean(-1) * disc, 4)
    if lum.max() < 245:
        return None
    y, x = np.unravel_index(lum.argmax(), lum.shape)
    S = arr.shape[0]
    c = (S - 1) / 2
    dx, dy = x - c, c - y
    return float((np.degrees(np.arctan2(dx, dy)) + 360) % 360), float(min(np.hypot(dx, dy) / (S / 2 * 0.98), 1) * 90)


def thumb(arr, size=200):
    im = Image.fromarray(arr.astype(np.uint8)).resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens", default=str(ROOT / "runs/ens_2seed_hc"), help="ensemble run with oof.csv (decisions)")
    ap.add_argument("--cnn", default=str(ROOT / "runs/cv_convnext_tiny.in12k_ft_in1k_288_e12_sky_augsky"),
                    help="cleaned ConvNeXt run with fold checkpoints (Grad-CAM)")
    ap.add_argument("--feats", default=str(ROOT / "runs/feats/vit_small_patch14_dinov2_224_m1_c1_t1_cleana1021f.npz"))
    ap.add_argument("--fold", type=int, default=3)
    ap.add_argument("--n", type=int, default=60, help="frames in the replay day")
    ap.add_argument("--out", default=str(ROOT / "skyops/data"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    o = pd.read_csv(Path(a.ens) / "oof.csv")
    P = o[[f"p_{k}" for k in range(7)]].to_numpy()
    o["pred"], o["conf"] = P.argmax(1), P.max(1)
    o["ok"] = o.pred == o.y

    # measured reliability of the trust threshold, on every out-of-fold prediction
    t = o.conf >= TRUST
    router = dict(threshold=TRUST, n=int(len(o)), trusted_share=float(t.mean()),
                  trusted_accuracy=float(o.ok[t].mean()), unsure_share=float((~t).mean()),
                  unsure_error_rate=float(1 - o.ok[~t].mean()), overall_accuracy=float(o.ok.mean()))
    (out / "router.json").write_text(json.dumps(router, indent=1))
    print("[router]", {k: round(v, 3) if isinstance(v, float) else v for k, v in router.items()})

    # replay day: every unsure frame of the fold (the interesting ones) + a stratified sample of trusted ones
    f = o[o.fold == a.fold]
    uns = f[f.conf < TRUST]
    tr = f[f.conf >= TRUST]
    rest = pd.concat([d.sample(min(len(d), max(2, (a.n - len(uns)) * len(d) // len(f))), random_state=0)
                      for _, d in tr.groupby("y")])
    day = pd.concat([uns, rest]).head(a.n) if len(uns) < a.n else uns.sample(a.n, random_state=0)

    fm = FoldModels(a.cnn, device=torch.device("cpu"))
    model, tf, ck = fm.get(a.fold)
    clean = tf.transforms[1] if len(tf.transforms) > 1 and type(tf.transforms[1]).__name__ == "SkyClean" else None
    frames = []
    for _, r in day.iterrows():
        img = Image.open(r.file).convert("RGB")
        disp = tf.transforms[0](img)
        if clean is not None:
            disp = clean(disp)
        arr = np.asarray(disp).astype(np.float32)
        S = arr.shape[0]
        disc = sky_disc(S, ck.get("mask_ratio", 0.98))
        rb = arr[..., 0] / (arr[..., 2] + 1.0)              # red/blue: ~0.5-0.7 blue sky, ~0.9-1.0 cloud
        x = tf(img).unsqueeze(0)
        cam = gradcam(model, x, int(r.pred))
        sun = sun_position(arr, disc)
        p = [round(float(v), 4) for v in P[r.name]]
        top2 = [int(i) for i in np.argsort(-P[r.name])[:2]]
        lvl, risk, act = IMPACT[int(r.pred)]
        frames.append(dict(
            id=Path(r.file).stem, true=int(r.y), true_name=CLASSES[int(r.y)], pred=int(r.pred),
            pred_name=CLASSES[int(r.pred)], conf=round(float(r.conf), 4), probs=p, top2=top2,
            top2_names=[CLASSES[i] for i in top2], trusted=bool(r.conf >= TRUST), correct=bool(r.ok),
            pv_output=lvl, ramp_risk=risk, action=act,
            cloud_cover=round(float(((rb > 0.85) & disc).sum() / disc.sum()), 3),
            sun_az=None if sun is None else round(sun[0], 1), sun_zen=None if sun is None else round(sun[1], 1),
            rb_polar=np.round(np.nan_to_num(polar_grid(rb, S / 2 * 0.98), nan=0.0), 3).tolist(),
            cam_polar=np.round(np.nan_to_num(polar_grid(cam, S / 2 * 0.98), nan=0.0), 3).tolist(),
            jpeg_b64=thumb(arr)))
        print(f"  {frames[-1]['id']}  pred={frames[-1]['pred_name'][:14]:14s} conf={r.conf:.2f} "
              f"{'TRUST' if r.conf >= TRUST else 'UNSURE'} {'ok' if r.ok else 'WRONG'}")
    # replay order: follow the sun across the sky where it is visible (a pseudo time-of-day), the rest interleaved
    sunny = sorted([d for d in frames if d["sun_az"] is not None], key=lambda d: d["sun_az"])
    cloudy = [d for d in frames if d["sun_az"] is None]
    # spread the sun-less frames evenly between the sun-ordered ones
    slots = {round((k + 0.5) * len(frames) / max(len(cloudy), 1)): d for k, d in enumerate(cloudy)}
    order, si = [], iter(sunny)
    for i in range(len(frames)):
        d = slots.pop(i, None) or next(si, None)
        if d is not None:
            order.append(d)
    order += list(slots.values()) + list(si)
    for i, d in enumerate(order):
        d["t"] = i
    (out / "day.json").write_text(json.dumps(dict(fold=a.fold, classes=CLASSES, trust=TRUST, sectors=SECTORS,
                                                  annuli=ANNULI, frames=order)))

    # cloud galaxy: 3D PCA of cleaned DINOv2 features
    z = np.load(a.feats, allow_pickle=True)
    X = z["Xtr"].astype(np.float32)
    files = [str(s) for s in z["train_files"]]
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    C = (X - mu) @ Vt[:3].T
    C /= np.abs(C).max(0)
    ymap = dict(zip(o.file, o.y))
    pts = [dict(id=Path(fl).stem, x=round(float(c[0]), 4), y=round(float(c[1]), 4), z=round(float(c[2]), 4),
                label=int(ymap[fl])) for fl, c in zip(files, C) if fl in ymap]
    (out / "galaxy.json").write_text(json.dumps(dict(classes=CLASSES, points=pts)))
    print(f"[done] {len(order)} replay frames ({sum(not d['trusted'] for d in order)} unsure), "
          f"{len(pts)} galaxy points -> {out}")


if __name__ == "__main__":
    main()
