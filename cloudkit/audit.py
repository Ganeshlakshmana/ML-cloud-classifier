"""Run this FIRST on whatever data you get. Finds the images that will bite you.

    python audit.py data/train            # folder-per-class or flat folder
    python audit.py data/test --out audit_test

Writes <out>/audit.csv (one row per file) and <out>/flagged_contact_sheet.jpg
(thumbnails of the weird ones), and prints a summary with recommendations.
"""
import argparse
import collections
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import date_from_name, list_images, load_image


def ahash(img, n=16):
    g = np.asarray(img.convert("L").resize((n, n), Image.BILINEAR), dtype=np.float32)
    return "".join("1" if v else "0" for v in (g > g.mean()).flatten())


def inspect(path):
    row = {"file": str(path), "ext": path.suffix.lower() or "(none)",
           "bytes": path.stat().st_size if path.exists() else -1}
    try:
        with Image.open(path) as im:
            row["mode"], row["fmt"] = im.mode, im.format
    except Exception:
        row["mode"], row["fmt"] = "?", "?"
    img, status = load_image(path)
    row["status"] = status
    if img is None:
        return row
    w, h = img.size
    row.update(w=w, h=h, aspect=round(w / h, 3))
    small = img.copy(); small.thumbnail((256, 256))
    a = np.asarray(small, dtype=np.float32)
    gray = a.mean(-1)
    sh, sw = gray.shape
    c = max(2, min(sh, sw) // 10)
    corners = np.concatenate([gray[:c, :c].ravel(), gray[:c, -c:].ravel(),
                              gray[-c:, :c].ravel(), gray[-c:, -c:].ravel()])
    center = gray[sh // 4: 3 * sh // 4, sw // 4: 3 * sw // 4]
    row.update(
        brightness=round(float(gray.mean()), 1),
        contrast=round(float(gray.std()), 1),
        saturated_frac=round(float((gray > 250).mean()), 3),
        dark_frac=round(float((gray < 15).mean()), 3),
        corner_brightness=round(float(corners.mean()), 1),
        center_brightness=round(float(center.mean()), 1),
        colorfulness=round(float(np.abs(a[..., 0] - a[..., 2]).mean()), 1),
        ahash=ahash(small),
        date=date_from_name(str(path)),
    )
    flags = []
    if min(w, h) < 64: flags.append("tiny")
    if gray.mean() < 30: flags.append("very_dark/night")
    if (gray > 250).mean() > 0.25: flags.append("overexposed/glare")
    if gray.std() < 8: flags.append("flat/no_contrast")
    if row["colorfulness"] < 2: flags.append("colourless(gray/overcast)")
    if not 0.5 < w / h < 2.0: flags.append("odd_aspect")
    row["flags"] = ",".join(flags)
    return row


def contact_sheet(rows, out_path, n=48, thumb=128):
    rows = rows[:n]
    if not rows:
        return
    cols = 8
    sheet = Image.new("RGB", (cols * thumb, ((len(rows) + cols - 1) // cols) * (thumb + 14)), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        img, _ = load_image(r["file"])
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 14)
        if img is None:
            d.rectangle((x, y, x + thumb - 2, y + thumb - 2), fill=(120, 0, 0))
            d.text((x + 4, y + thumb // 2), "UNREADABLE", fill=(255, 255, 255))
        else:
            img.thumbnail((thumb - 2, thumb - 2)); sheet.paste(img, (x, y))
        label = (r.get("flags") or r["status"])[:22]
        d.text((x + 2, y + thumb), label, fill=(255, 220, 0))
    sheet.save(out_path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    root = Path(args.folder)
    out = Path(args.out or f"audit_{root.name}")
    out.mkdir(parents=True, exist_ok=True)

    files = list_images(root, include_all=True)
    print(f"\n== Auditing {len(files)} files in {root} ==")
    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(inspect, files))

    import pandas as pd
    df = pd.DataFrame(rows)
    # class = first sub-folder (if folder-per-class)
    depth = [len(Path(f).relative_to(root).parts) for f in df["file"]]
    is_class_layout = len(df) and all(d > 1 for d in depth) and \
        len({Path(f).relative_to(root).parts[0] for f in df["file"]}) >= 2
    df["class"] = [Path(f).relative_to(root).parts[0] if is_class_layout else "" for f in df["file"]]
    df.to_csv(out / "audit.csv", index=False)

    ok = df[df["status"] == "ok"]
    bad = df[df["status"] != "ok"]
    print("\n-- File types --")
    print(df["ext"].value_counts().to_string())
    print("\n-- PIL modes (anything not RGB is converted automatically) --")
    print(df["mode"].value_counts().to_string())
    print(f"\n-- Readable: {len(ok)}/{len(df)} --")
    if len(bad):
        print(f"!! {len(bad)} UNREADABLE files (predict.py will still output a fallback label for these):")
        for _, r in bad.head(15).iterrows():
            print(f"   {r['file']}  ->  {r['status']}")
    if len(ok):
        print("\n-- Image sizes (top 5) --")
        print(ok.groupby(["w", "h"]).size().sort_values(ascending=False).head(5).to_string())
        flag_counts = collections.Counter(f for fl in ok["flags"].fillna("") for f in fl.split(",") if f)
        print("\n-- Worst-case image flags --")
        for k, v in flag_counts.most_common():
            print(f"   {k:20s} {v:6d}  ({100 * v / len(ok):.1f}%)")
        if not flag_counts:
            print("   none")
        fisheye = (ok["corner_brightness"] < 20).mean()
        print(f"\n-- Fisheye check: {100 * fisheye:.0f}% of images have black corners "
              f"-> {'USE --mask (default)' if fisheye > 0.6 else 'probably NOT fisheye: try --no-mask'}")
        dup = ok.groupby("ahash").size()
        n_dup = int((dup[dup > 1] - 1).sum())
        print(f"-- Near-duplicates (same 16x16 hash): {n_dup} images "
              f"{'-> consecutive frames: split by day/time, NOT randomly!' if n_dup > 0.05 * len(ok) else ''}")
        dates = ok["date"].dropna()
        print(f"-- Dates in filenames: {len(dates)}/{len(ok)} images, {dates.nunique()} distinct days")
        if (df["class"] != "").any():
            print("\n-- Class balance --")
            vc = df["class"].value_counts()
            print(vc.to_string())
            if vc.max() > 3 * vc.min():
                print(f"   imbalance {vc.max() / vc.min():.1f}x -> class weights are on by default in train.py")
        print("\n-- Brightness by class (night/glare skew per class?) --" if (df["class"] != "").any() else "")
        if (df["class"] != "").any():
            print(ok.groupby("class")[["brightness", "saturated_frac", "contrast"]].mean().round(1).to_string())

    flagged = [r for r in rows if r.get("status") != "ok"] + \
              [r for r in rows if r.get("status") == "ok" and r.get("flags")]
    contact_sheet(flagged, out / "flagged_contact_sheet.jpg")
    print(f"\nWrote {out / 'audit.csv'} and {out / 'flagged_contact_sheet.jpg'} ({len(flagged)} flagged)\n")


if __name__ == "__main__":
    main()
