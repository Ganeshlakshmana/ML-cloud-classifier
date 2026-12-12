"""Self-test: generate a fake fisheye sky dataset PLUS a test folder full of nasty
files (corrupt, empty, 16-bit, CMYK, tiny, huge, no extension, .npy, ...) so you
can dry-run the whole pipeline before the real data arrives.

    python make_fake_data.py /tmp/fake
    python audit.py /tmp/fake/train
    python train.py --data /tmp/fake/train --epochs 3 --img-size 160
    python predict.py --ckpt runs/efficientnet_b0_160/best.pt --test-dir /tmp/fake/test \
                      --sample-sub /tmp/fake/sample_submission.csv
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

rng = np.random.default_rng(0)
CLASSES = ["clear", "cumulus", "overcast", "cirrus"]


def sky(cls, size=384):
    yy, xx = np.mgrid[0:size, 0:size] / size
    r = np.sqrt((xx - .5) ** 2 + (yy - .5) ** 2)
    base = np.stack([0.25 + 0.4 * r, 0.45 + 0.35 * r, 0.85 + 0.1 * r], -1)  # blue, paler at horizon
    if cls == "cumulus":
        for _ in range(rng.integers(4, 10)):
            cx, cy, s = rng.uniform(.2, .8), rng.uniform(.2, .8), rng.uniform(.04, .1)
            blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / s ** 2))[..., None]
            base = base * (1 - blob) + blob * rng.uniform(.85, 1.0)
    elif cls == "overcast":
        g = 0.55 + 0.1 * rng.standard_normal((8, 8))
        g = np.array(Image.fromarray((g * 255).clip(0, 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) / 255
        base = np.stack([g, g, g * 1.02], -1)
    elif cls == "cirrus":
        ang = rng.uniform(0, np.pi)
        for _ in range(rng.integers(3, 7)):
            off = rng.uniform(-.3, .3)
            d = np.abs((xx - .5) * np.sin(ang) - (yy - .5) * np.cos(ang) - off)
            streak = (np.exp(-(d / .012) ** 2) * 0.6)[..., None]
            base = base * (1 - streak) + streak
    base = np.clip(base + rng.normal(0, .02, base.shape), 0, 1)
    img = (base * 255).astype(np.uint8)
    img[r > 0.48] = 0                                            # fisheye black corners
    ring = (r > 0.43) & (r <= 0.48)
    img[ring] = (img[ring] * 0.3 + np.array([20, 50, 20]) * 0.7).astype(np.uint8)  # trees at the horizon
    return Image.fromarray(img)


HARD = "--hard" in sys.argv


def harden(img, cls, day):
    """--hard: mixed skies, day-dependent colour cast, 10% wrong labels -> realistic, imperfect scores."""
    a = np.asarray(img).astype(np.float32)
    if rng.random() < 0.35:                                  # second cloud type in the same sky
        other = np.asarray(sky(CLASSES[rng.integers(0, 4)])).astype(np.float32)
        a = a * 0.6 + other * 0.4
    tint = np.array([1 + 0.15 * np.sin(day), 1.0, 1 - 0.15 * np.sin(day)])   # camera/day colour cast
    a = np.clip(a * tint * rng.uniform(0.6, 1.2), 0, 255)
    label = cls if rng.random() > 0.10 else CLASSES[rng.integers(0, 4)]
    return Image.fromarray(a.astype(np.uint8)), label


def main(out):
    out = Path(out)
    for split, n in (("train", 60),):
        for c in CLASSES:
            (out / split / c).mkdir(parents=True, exist_ok=True)
        for c in CLASSES:
            for i in range(n):
                day = 1 + i % 8
                img, lab = sky(c), c
                if HARD:
                    img, lab = harden(img, c, day)
                img.save(out / split / lab / f"sky_202611{day:02d}_{10 + i // 8:02d}{i:02d}00_{c}.jpg", quality=90)
    v = out / "val"; v.mkdir(parents=True, exist_ok=True)          # public-leaderboard images (no labels)
    for i in range(40):
        sky(CLASSES[i % 4]).save(v / f"val_{i:03d}.jpg", quality=90)
    t = out / "test"; (t / "subdir").mkdir(parents=True, exist_ok=True)
    truth = {}
    for i in range(40):
        c = CLASSES[i % 4]; name = f"test_{i:03d}"
        sky(c).save(t / f"{name}.jpg", quality=90); truth[name] = c
    # ---- the nasty ones ----
    good = sky("cumulus")
    b = (t / "test_000.jpg").read_bytes()
    (t / "nasty_truncated.jpg").write_bytes(b[: len(b) // 3])                  # half-downloaded
    (t / "nasty_empty.jpg").write_bytes(b"")                                     # 0 bytes
    (t / "nasty_textfile.jpg").write_text("<html>404 not found</html>")          # not an image at all
    good.convert("L").save(t / "nasty_grayscale.png")
    good.convert("RGBA").save(t / "nasty_rgba.png")
    Image.fromarray((np.asarray(good.convert("L")).astype(np.uint16) * 257)).save(t / "nasty_16bit.png")
    good.resize((8, 8)).save(t / "nasty_tiny.jpg")
    good.resize((3000, 2250)).save(t / "nasty_huge.jpg")
    Image.new("RGB", (384, 384), (3, 3, 5)).save(t / "nasty_night_black.jpg")
    Image.new("RGB", (384, 384), (255, 255, 255)).save(t / "nasty_overexposed_white.jpg")
    good.save(t / "nasty_UPPERCASE.JPG")
    good.save(t / "nasty_tiff.tif")
    np.save(t / "nasty_array.npy", np.asarray(good).transpose(2, 0, 1).astype(np.float32) / 255)
    good.save(t / "nasty_noext", format="PNG")
    good.save(t / "nasty_webp.webp")
    good.convert("CMYK").save(t / "nasty_cmyk.jpg")
    good.convert("P").save(t / "nasty_palette.gif")
    good.save(t / "subdir" / "nasty_in_subfolder.jpg")
    for name, c in (("nasty_grayscale", "cumulus"),):
        truth[name] = c
    ids = sorted(p.stem for p in t.rglob("*") if p.is_file()) + ["nasty_missing_file"]
    with open(out / "sample_submission.csv", "w") as f:
        f.write("image_id,cloud_type\n" + "".join(f"{i},clear\n" for i in ids))
    print(f"fake data in {out}: train={60 * len(CLASSES)} images, test={len(ids)} IDs "
          f"(incl. {sum('nasty' in i for i in ids)} nasty ones)")


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(args[0] if args else "fake_data")
