"""Classic hand-crafted all-sky-camera features (colour / red-blue ratio / texture /
radial profiles), computed only inside the fisheye circle (alpha mask), scored
out-of-fold on the SAME grouped folds as every other experiment.

    python handcrafted.py --csv .../train_labels.csv --img-dir .../images --id-col image_id \
        --label-col label --pred-dir .../images --sample-sub .../sample_submission.csv \
        --sub-id-col image_id --sub-label-col prediction

Variants (each -> runs/hc_<variant>/, compatible with compare.py / ensemble.py):
    hgb       HistGradientBoosting on hand-crafted features (balanced class weights)
    lr        StandardScaler + logistic regression on hand-crafted features
    dino_lr   StandardScaler + logistic regression on [DINOv2 cached feats + hand-crafted]

Features cached in runs/feats/handcrafted_v1.npz (Xtr, oktr, Xpr, okpr, train_files, pred_files,
feature_names; rbr = R/B ratio, nbr = (B-R)/(B+R), rings zenith/mid/horizon). CPU only, <= 4 workers.
Hyper-parameters are picked on the OOF score of the labelled set only (tiny grid,
reported in full); hidden images are never used for any choice.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")       # HGB threads: leave CPU for the GPU job's loaders
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

S = 256            # working resolution
PCT = (5, 25, 50, 75, 95)
FEAT_VERSION = "handcrafted_v1"


# ----------------------------------------------------------------------------- features
def _stats(x, prefix):
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return {f"{prefix}_{k}": 0.0 for k in ["mean", "std"] + [f"p{p}" for p in PCT]}
    d = {f"{prefix}_mean": x.mean(), f"{prefix}_std": x.std()}
    for p, v in zip(PCT, np.percentile(x, PCT)):
        d[f"{prefix}_p{p}"] = v
    return d


def _hist(x, lo, hi, n, prefix):
    h, _ = np.histogram(np.clip(x, lo, hi - 1e-9), bins=n, range=(lo, hi))
    h = h / max(len(x), 1)
    e = np.linspace(lo, hi, n + 1)
    return {f"{prefix}_hist_{e[i]:.2f}_to_{e[i+1]:.2f}": v for i, v in enumerate(h)}


def _skew(x):
    x = np.asarray(x, np.float64)
    s = x.std()
    return float(((x - x.mean()) ** 3).mean() / (s ** 3 + 1e-12))


def _local_std(img, w):
    from scipy.ndimage import uniform_filter
    m = uniform_filter(img, w, mode="reflect")
    m2 = uniform_filter(img * img, w, mode="reflect")
    return np.sqrt(np.maximum(m2 - m * m, 0))


def _fft_bands(img, prefix, edges=(1, 3, 6, 12, 24, 64)):
    n = img.shape[0]
    x = img - img.mean()
    win = np.outer(np.hanning(n), np.hanning(n))
    P = np.abs(np.fft.fftshift(np.fft.fft2(x * win))) ** 2
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - n // 2, xx - n // 2)
    tot = P[(r >= edges[0]) & (r < edges[-1])].sum() + 1e-12
    d = {f"{prefix}_log_power": np.log(tot)}
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        d[f"{prefix}_power_frac_{a}to{b}cyc"] = P[(r >= a) & (r < b)].sum() / tot
    return d


def features_one(path):
    """-> (dict name->value) or None if unreadable. Never raises."""
    try:
        from scipy.ndimage import binary_dilation, binary_erosion, sobel
        with Image.open(path) as im:
            im = im.convert("RGBA").resize((S, S), Image.BOX)
            a = np.asarray(im, np.float32)
        rgb, alpha = a[..., :3], a[..., 3]
        yy, xx = np.indices((S, S))
        m = alpha >= 254
        if m.mean() < 0.3 or m.mean() > 0.99:            # no usable alpha -> inscribed circle
            m = np.hypot(yy - (S - 1) / 2, xx - (S - 1) / 2) < 0.98 * S / 2
        cy, cx = yy[m].mean(), xx[m].mean()
        Rad = np.sqrt(m.sum() / np.pi)
        rn = np.hypot(yy - cy, xx - cx) / Rad
        R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        gray = 0.299 * R + 0.587 * G + 0.114 * B
        rb = R / (B + 1.0)
        nbr = (B - R) / (B + R + 1.0)
        mx, mn = rgb.max(-1), rgb.min(-1)
        V = mx / 255.0
        Sat = (mx - mn) / (mx + 1e-6)
        sat_px = mn >= 250
        d = {}
        for name, ch in (("red", R), ("green", G), ("blue", B)):
            d.update(_stats(ch[m], name))
        d.update(_stats(rb[m], "rbr")); d.update(_stats(nbr[m], "nbr"))
        d.update(_hist(nbr[m], -0.2, 0.6, 10, "nbr")); d.update(_hist(rb[m], 0.4, 1.4, 10, "rbr"))
        for t in (0.05, 0.10, 0.15, 0.20, 0.25):
            d[f"cloud_cover_nbr_below_{t:.2f}"] = float((nbr[m] < t).mean())
        d.update(_stats(V[m], "brightness")); d.update(_stats(Sat[m], "saturation"))
        d.update(_hist(V[m], 0, 1, 8, "brightness")); d.update(_hist(Sat[m], 0, 1, 8, "saturation"))
        d["frac_overexposed_sun_glare"] = float(sat_px[m].mean())
        d["frac_bright240"] = float((gray[m] >= 240).mean())
        d["frac_dark40"] = float((gray[m] < 40).mean())
        bg = (B - G) / (B + G + 1.0)
        d["nbg_blue_green_mean"], d["nbg_blue_green_std"] = float(bg[m].mean()), float(bg[m].std())
        d["gray_skew"], d["nbr_skew"] = _skew(gray[m]), _skew(nbr[m])

        # texture (eroded mask so filter windows never touch the black outside)
        me = binary_erosion(m, iterations=9)
        gm = np.hypot(sobel(gray, 0), sobel(gray, 1))
        gn = np.hypot(sobel(nbr, 0), sobel(nbr, 1))
        for name, x in (("grad_mag_gray", gm), ("grad_mag_nbr", gn)):
            v = x[me]
            q = np.percentile(v, (50, 90, 99))
            d.update({f"{name}_mean": v.mean(), f"{name}_std": v.std(),
                      f"{name}_p50": q[0], f"{name}_p90": q[1], f"{name}_p99": q[2]})
        for w in (3, 7, 15):
            for name, x in (("gray", gray), ("nbr", nbr)):
                v = _local_std(x, w)[me]
                q = np.percentile(v, (50, 90))
                d.update({f"local_std{w}px_{name}_mean": v.mean(), f"local_std{w}px_{name}_p50": q[0],
                          f"local_std{w}px_{name}_p90": q[1]})
        # radial FFT power in a central (zenith) square fully inside the circle
        c0y, c0x, h = int(round(cy)), int(round(cx)), 64
        d.update(_fft_bands(gray[c0y - h:c0y + h, c0x - h:c0x + h], "fft_zenith_gray"))
        d.update(_fft_bands(nbr[c0y - h:c0y + h, c0x - h:c0x + h] * 255.0, "fft_zenith_nbr"))

        # radial profile: zenith / mid / horizon rings
        rings = ((0.0, 0.35), (0.35, 0.70), (0.70, 1.01))
        for rname, (lo, hi) in zip(("zenith", "mid", "horizon"), rings):
            r = m & (rn >= lo) & (rn < hi)
            re_ = me & r
            d[f"gray_mean_{rname}"] = gray[r].mean(); d[f"gray_std_{rname}"] = gray[r].std()
            d[f"nbr_mean_{rname}"] = nbr[r].mean(); d[f"nbr_std_{rname}"] = nbr[r].std()
            d[f"rbr_mean_{rname}"] = rb[r].mean()
            d[f"frac_overexposed_{rname}"] = sat_px[r].mean()
            d[f"cloud_cover_{rname}"] = (nbr[r] < 0.15).mean()
            d[f"grad_mag_gray_mean_{rname}"] = gm[re_].mean() if re_.any() else 0.0
        d["gray_horizon_minus_zenith"] = d["gray_mean_horizon"] - d["gray_mean_zenith"]
        d["nbr_horizon_minus_zenith"] = d["nbr_mean_horizon"] - d["nbr_mean_zenith"]

        # sun-excluded sky colour (saturated blob dilated) - thin cirrus vs clear
        sun = binary_dilation(sat_px & m, iterations=10)
        ns = m & ~sun
        v = nbr[ns] if ns.sum() > 100 else nbr[m]
        q = np.percentile(v, (10, 50, 90))
        d.update({"nbr_mean_excl_sun": v.mean(), "nbr_std_excl_sun": v.std(), "nbr_p10_excl_sun": q[0],
                  "nbr_p50_excl_sun": q[1], "nbr_p90_excl_sun": q[2], "cloud_cover_excl_sun": (v < 0.15).mean(),
                  "sun_glare_area_frac": float(sun[m].mean())})
        # sun position (radius) if a saturated blob exists
        if sat_px[m].sum() > 20:
            d["sun_radial_pos"] = float(rn[sat_px & m].mean())
        else:
            d["sun_radial_pos"] = -1.0
        return {k: float(v) for k, v in d.items()}
    except Exception as e:  # noqa: BLE001
        print(f"[warn] features failed for {path}: {type(e).__name__}: {e}", flush=True)
        return None


def extract_all(files, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    out = [None] * len(files)
    todo = [i for i, f in enumerate(files) if f]
    with ProcessPoolExecutor(max_workers=min(4, workers)) as ex:
        for n, (i, r) in enumerate(zip(todo, ex.map(features_one, [files[i] for i in todo], chunksize=8))):
            out[i] = r
            if n % 300 == 0:
                print(f"  hc features {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    names = next((list(r) for r in out if r is not None), None)
    X = np.full((len(files), len(names)), np.nan, np.float32)
    ok = np.zeros(len(files), bool)
    for i, r in enumerate(out):
        if r is not None:
            X[i] = [r[k] for k in names]; ok[i] = np.isfinite(X[i]).all()
    print(f"[hc] {len(files)} images, {len(names)} features in {time.time() - t0:.0f}s")
    return X, ok, names


def get_hc_features(train_files, pred_files, runs, workers=4):
    cache = runs / "feats" / f"{FEAT_VERSION}.npz"
    tr = [str(p) for p in train_files]; pr = [str(p) if p else "" for p in pred_files]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["train_files"]) == tr and list(z["pred_files"]) == pr:
            print(f"[feats] cached {cache}")
            return z["Xtr"], z["oktr"], z["Xpr"], z["okpr"], list(z["feature_names"])
    X, ok, names = extract_all(tr + pr, workers)
    Xtr, oktr, Xpr, okpr = X[:len(tr)], ok[:len(tr)], X[len(tr):], ok[len(tr):]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, Xtr=Xtr, oktr=oktr, Xpr=Xpr, okpr=okpr, train_files=np.array(tr),
             pred_files=np.array(pr), feature_names=np.array(names))
    return Xtr, oktr, Xpr, okpr, names


# ----------------------------------------------------------------------------- models
def make_model(kind, param):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "hgb":
        return HistGradientBoostingClassifier(learning_rate=param, max_iter=300, max_leaf_nodes=15,
                                              min_samples_leaf=10, l2_regularization=1.0,
                                              class_weight="balanced", early_stopping=False, random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=param, class_weight="balanced", max_iter=5000))


def oof_probs(kind, param, X, y, folds, k):
    oof = np.zeros((len(y), k))
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        clf = make_model(kind, param).fit(X[tr], y[tr])
        oof[np.ix_(va, clf.classes_)] = clf.predict_proba(X[va])
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--csv"); ap.add_argument("--img-dir")
    ap.add_argument("--id-col"); ap.add_argument("--label-col")
    ap.add_argument("--pred-dir", action="append", default=[])
    ap.add_argument("--sample-sub"); ap.add_argument("--sub-id-col"); ap.add_argument("--sub-label-col")
    ap.add_argument("--label-as", choices=["name", "index"], default="name")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--metric", default="macro", choices=["macro", "weighted", "micro"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dino", default="vit_small_patch14_dinov2_224_m1_c1_t1")
    ap.add_argument("--variants", default="hgb,lr,dino_lr")
    a = ap.parse_args()

    from common import discover_labeled, make_groups
    from evalkit import RUNS, expected_ids, f1, full_report, get_folds, save_oof, save_test, write_submission
    from train import readable_filter

    paths, labels, df = discover_labeled(a.data, a.csv, a.img_dir, a.id_col, a.label_col)
    keep = readable_filter(paths, labels, workers=4)
    paths, labels = [paths[i] for i in keep], [labels[i] for i in keep]
    df = df.iloc[keep].reset_index(drop=True) if df is not None else None
    classes = sorted(set(labels)); cidx = {c: i for i, c in enumerate(classes)}
    y = np.array([cidx[l] for l in labels]); k = len(classes)
    groups, how = make_groups(paths, df)
    print(f"[split] {how}")
    folds = get_folds(paths, labels, groups, a.folds)
    ids, pfiles, id_col, label_col = expected_ids(a.pred_dir, a.sample_sub, a.sub_id_col, a.sub_label_col) \
        if a.pred_dir else ([], [], "id", "label")

    Htr, hoktr, Hpr, hokpr, names = get_hc_features(paths, pfiles, RUNS, a.workers)
    print(f"[hc] {len(names)} features; train ok {hoktr.sum()}/{len(hoktr)}, pred ok {hokpr.sum()}/{len(hokpr)}")
    med = np.nanmedian(Htr, 0)                      # impute any failed image with train medians
    Htr = np.where(np.isfinite(Htr), Htr, med); Hpr = np.where(np.isfinite(Hpr), Hpr, med)

    feats = {"hc": (Htr, hoktr, Hpr, hokpr)}
    if "dino_lr" in a.variants:
        z = np.load(RUNS / "feats" / f"{a.dino}.npz", allow_pickle=True)
        assert list(z["train_files"]) == [str(p) for p in paths], "DINOv2 train file order differs"
        assert list(z["pred_files"]) == [str(p) if p else "" for p in pfiles], "DINOv2 pred file order differs"
        feats["dino+hc"] = (np.hstack([z["Xtr"], Htr]), z["oktr"] & hoktr,
                            np.hstack([z["Xpr"], Hpr]), z["okpr"] & hokpr)

    # tiny grids, selected on labelled OOF only
    spec = {"hgb": ("hc", "hgb", [0.05, 0.1]),
            "lr": ("hc", "lr", [0.1, 1.0]),
            "dino_lr": ("dino+hc", "lr", [0.1, 0.5])}
    summary = {}
    for v in [s.strip() for s in a.variants.split(",") if s.strip()]:
        fkey, kind, grid = spec[v]
        Xtr, oktr, Xpr, okpr = feats[fkey]
        tried = {}
        for p in grid:
            t0 = time.time()
            oof = oof_probs(kind, p, Xtr, y, folds, k)
            tried[p] = (f1(y, oof.argmax(1), k, a.metric), oof)
            print(f"[{v}] param={p}: OOF {a.metric}-F1 {tried[p][0]:.4f} ({time.time() - t0:.0f}s)", flush=True)
        best = max(tried, key=lambda p: tried[p][0])
        oof = tried[best][1]
        name = f"hc_{v}"
        out = RUNS / name; out.mkdir(parents=True, exist_ok=True)
        save_oof(out, paths, y, groups, folds, oof, classes)
        res = full_report(name, y, oof, groups, folds, classes, out, a.metric,
                          extra=dict(model=f"handcrafted:{v}", img=S, kind=f"{fkey}+{kind}", folds=a.folds,
                                     param=best, grid=str({p: round(s[0], 4) for p, s in tried.items()})))
        summary[v] = res
        if len(pfiles):
            prior = np.bincount(y, minlength=k) / len(y)
            clf = make_model(kind, best).fit(Xtr, y)
            P = np.tile(prior, (len(pfiles), 1))
            good = okpr & np.isfinite(Xpr).all(1)
            if good.any():
                P[good] = 0
                P[np.ix_(good, clf.classes_)] = clf.predict_proba(Xpr[good])
            status = ["ok" if g else "FALLBACK unreadable/missing" for g in good]
            save_test(out, ids, pfiles, status, P, classes)
            write_submission(ids, P, classes, out / "submission.csv", id_col, label_col, a.label_as,
                             a.sample_sub, status)
    print("\n==== summary ====")
    for v, r in summary.items():
        print(f"hc_{v}: OOF {r['oof_f1']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  param={r['param']}  grid={r['grid']}")


if __name__ == "__main__":
    main()
