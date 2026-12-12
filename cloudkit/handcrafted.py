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


def features_one(path, obs=None, return_ctx=False):
    """-> (dict name->value) or None if unreadable. Never raises.
    obs (bool SxS, v2 only): fixed-obstruction mask; those pixels are excluded from every statistic
    and inpainted from the nearest sky pixel before texture filters. obs=None -> exact v1 behaviour."""
    try:
        from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, sobel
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
        circ = m
        if obs is not None:
            m = circ & ~binary_dilation(obs, iterations=2)
            _, (iy, ix) = distance_transform_edt(~m, return_indices=True)
            rgb = rgb[iy, ix]                              # nearest-sky inpaint (also fills the black outside)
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
        me = binary_erosion(circ, iterations=9)
        if obs is not None:
            me &= ~binary_dilation(obs, iterations=8)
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
        d = {k: float(v) for k, v in d.items()}
        if return_ctx:
            return d, dict(rgb=rgb, m=m, rn=rn, cy=cy, cx=cx, gray=gray, rb=rb, nbr=nbr, Sat=Sat)
        return d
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


# ----------------------------------------------------------------------------- v2 (solar all-sky-imager features)
FEAT_V2 = "handcrafted_v2"
NZB, NSB = 16, 18                  # clear-sky template bins: zenith 5 deg (0-80) x sun angle 10 deg (0-180)
RESID_NAMES = ["clear_residual_rbr_mean", "clear_residual_rbr_p50", "clear_residual_rbr_p75",
               "clear_residual_rbr_p90", "clear_residual_rbr_p95", "clear_residual_rbr_frac_above_0.02",
               "clear_residual_rbr_frac_above_0.05", "clear_residual_rbr_frac_above_0.10",
               "clear_residual_rbr_mean_zenith_0_30deg", "clear_residual_rbr_mean_zenith_30_60deg",
               "clear_residual_rbr_mean_zenith_60_80deg"]
_OBS = {}


def _obs_mask(mask_path):
    if mask_path not in _OBS:
        mm = Image.open(mask_path).convert("L").resize((S, S), Image.NEAREST)
        _OBS[mask_path] = np.asarray(mm) > 127
    return _OBS[mask_path]


def _stats5(x, name, suffix):
    x = np.asarray(x, np.float64)
    if x.size < 5:
        return {f"{name}_{k}_{suffix}": np.nan for k in ("mean", "std", "skew", "p10", "p90")}
    q = np.percentile(x, (10, 90))
    return {f"{name}_mean_{suffix}": x.mean(), f"{name}_std_{suffix}": x.std(), f"{name}_skew_{suffix}": _skew(x),
            f"{name}_p10_{suffix}": q[0], f"{name}_p90_{suffix}": q[1]}


def features_v2(args):
    """-> (static dict, pixel rbr f16, zenith bin u8, sun-angle bin u8 (255 = no sun),
           per-bin median R/B [NZB*NSB], per-zenith-bin median R/B [NZB]) or None."""
    path, mask_path = args
    try:
        from scipy.ndimage import label
        obs = _obs_mask(mask_path)
        r = features_one(path, obs=obs, return_ctx=True)
        if r is None:
            return None
        d, c = r
        m, rn, cy, cx = c["m"], c["rn"], c["cy"], c["cx"]
        rgb, gray, rb, nbr, Sat = c["rgb"], c["gray"], c["rb"], c["nbr"], c["Sat"]
        yy, xx = np.indices((S, S))
        zen = np.clip(rn, 0, 1) * 90.0                    # equidistant fisheye: radius fraction ~ zenith/90
        az = np.arctan2(yy - cy, xx - cx)
        nm = max(m.sum(), 1)

        # --- sun: largest blob of near-saturated pixels (mean RGB >= 245)
        near = (rgb.mean(-1) >= 245) & m
        lab, n = label(near)
        sun_found, gamma = 0.0, None
        d["sun_saturated_area_frac"] = near.sum() / nm
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            big = np.argmax(sizes) + 1
            if sizes[big - 1] >= 8:
                sun_found = 1.0
                sy, sx = yy[lab == big].mean(), xx[lab == big].mean()
                th_s = float(np.clip(rn[int(round(sy)), int(round(sx))], 0, 1) * 90.0)
                ph_s = np.arctan2(sy - cy, sx - cx)
                t, ts = np.deg2rad(zen), np.deg2rad(th_s)
                cg = np.cos(t) * np.cos(ts) + np.sin(t) * np.sin(ts) * np.cos(az - ph_s)
                gamma = np.rad2deg(np.arccos(np.clip(cg, -1, 1)))
                d["sun_blob_area_frac"] = sizes[big - 1] / nm
                d["sun_zenith_deg"] = th_s
        d["sun_found"] = sun_found
        if gamma is None:
            d["sun_blob_area_frac"] = 0.0; d["sun_zenith_deg"] = 100.0   # sentinel: no visible sun
        # circumsolar sharpness: brightness falloff 0-15 deg from the sun
        V = gray / 255.0
        if gamma is not None:
            edges = np.arange(0, 15.01, 2.5)
            cen, mu = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                k = m & (gamma >= lo) & (gamma < hi)
                if k.sum() >= 3:
                    cen.append((lo + hi) / 2); mu.append(V[k].mean())
            d["circumsolar_brightness_slope_0_15deg"] = np.polyfit(cen, mu, 1)[0] if len(cen) >= 3 else np.nan
            def ann(lo, hi):
                k = m & (gamma >= lo) & (gamma < hi)
                return V[k].mean() if k.sum() >= 3 else np.nan
            d["circumsolar_contrast_0_5_vs_10_15deg"] = ann(0, 5) - ann(10, 15)
            # glare edge = first 2.5-deg annulus whose mean brightness < 0.95; slope over the next 15 deg
            prof = [(g + 1.25, ann(g, g + 2.5)) for g in np.arange(0, 90, 2.5)]
            prof = [(g, v) for g, v in prof if np.isfinite(v)]
            edge = next((g for g, v in prof if v < 0.95), prof[-1][0] if prof else 0.0)
            d["sun_glare_radius_deg"] = edge
            seg = [(g, v) for g, v in prof if edge <= g <= edge + 15]
            d["circumsolar_slope_15deg_beyond_glare_edge"] = (np.polyfit(*zip(*seg), 1)[0] if len(seg) >= 3
                                                             else np.nan)
            d["aureole_brightness_15_30deg_minus_beyond_45deg"] = ann(15, 30) - ann(45, 180)
            d["aureole_rbr_15_30deg_minus_beyond_45deg"] = (
                rb[m & (gamma >= 15) & (gamma < 30)].mean() - rb[m & (gamma >= 45)].mean()
                if (m & (gamma >= 15) & (gamma < 30)).sum() >= 3 and (m & (gamma >= 45)).sum() >= 3 else np.nan)
        else:
            d["circumsolar_brightness_slope_0_15deg"] = 0.0
            d["circumsolar_contrast_0_5_vs_10_15deg"] = 0.0
            d["sun_glare_radius_deg"] = 0.0
            d["circumsolar_slope_15deg_beyond_glare_edge"] = 0.0
            d["aureole_brightness_15_30deg_minus_beyond_45deg"] = 0.0
            d["aureole_rbr_15_30deg_minus_beyond_45deg"] = 0.0

        # --- colour stats in zenith rings and outside the circumsolar disc
        cols = (("nbrr", nbr), ("rbr", rb), ("saturation", Sat))
        for lo, hi in ((0, 30), (30, 60), (60, 80)):
            k = m & (zen >= lo) & (zen < hi)
            for nmv, x in cols:
                d.update(_stats5(x[k], nmv, f"zenith_{lo}_{hi}deg"))
        k = m & (zen < 80) & ((gamma > 15) if gamma is not None else True)
        for nmv, x in cols:
            d.update(_stats5(x[k], nmv, "excl_sun_disc_15deg"))

        # --- pixels for the clear-sky R/B template residual (stride 2, zenith < 80 deg)
        sel = m & (zen < 80) & (yy % 2 == 0) & (xx % 2 == 0)
        zb = np.clip((zen[sel] // 5).astype(np.int16), 0, NZB - 1).astype(np.uint8)
        sb = (np.clip((gamma[sel] // 10).astype(np.int16), 0, NSB - 1).astype(np.uint8) if gamma is not None
              else np.full(sel.sum(), 255, np.uint8))
        rv = rb[sel].astype(np.float32)
        med2 = np.full(NZB * NSB, np.nan, np.float32); med1 = np.full(NZB, np.nan, np.float32)
        for z in range(NZB):
            kz = zb == z
            if kz.sum() >= 3:
                med1[z] = np.median(rv[kz])
                if gamma is not None:
                    for b in np.unique(sb[kz]):
                        kb = kz & (sb == b)
                        if kb.sum() >= 3:
                            med2[z * NSB + int(b)] = np.median(rv[kb])
        return {k: float(v) for k, v in d.items()}, rv.astype(np.float16), zb, sb, med2, med1
    except Exception as e:  # noqa: BLE001
        print(f"[warn] v2 features failed for {path}: {type(e).__name__}: {e}", flush=True)
        return None


def get_hc2_features(train_files, pred_files, runs, mask_path, workers=4):
    cache = runs / "feats" / f"{FEAT_V2}.npz"
    tr = [str(p) for p in train_files]; pr = [str(p) if p else "" for p in pred_files]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["train_files"]) == tr and list(z["pred_files"]) == pr and str(z["mask_path"]) == str(mask_path):
            print(f"[feats] cached {cache}")
            return {k: z[k] for k in z.files}
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    files = tr + pr
    out = [None] * len(files)
    todo = [i for i, f in enumerate(files) if f]
    with ProcessPoolExecutor(max_workers=min(4, workers)) as ex:
        for n, (i, r) in enumerate(zip(todo, ex.map(features_v2, [(files[i], str(mask_path)) for i in todo],
                                                     chunksize=8))):
            out[i] = r
            if n % 300 == 0:
                print(f"  hc2 features {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    names = next(list(r[0]) for r in out if r is not None)
    X = np.full((len(files), len(names)), np.nan, np.float32)
    ok = np.zeros(len(files), bool)
    med2 = np.full((len(files), NZB * NSB), np.nan, np.float32); med1 = np.full((len(files), NZB), np.nan, np.float32)
    rbr, zb, sb, off = [], [], [], [0]
    for i, r in enumerate(out):
        if r is not None:
            X[i] = [r[0][k] for k in names]; ok[i] = True
            med2[i], med1[i] = r[4], r[5]
            rbr.append(r[1]); zb.append(r[2]); sb.append(r[3])
        off.append(off[-1] + (len(r[1]) if r is not None else 0))
    res = dict(Xtr=X[:len(tr)], oktr=ok[:len(tr)], Xpr=X[len(tr):], okpr=ok[len(tr):],
               train_files=np.array(tr), pred_files=np.array(pr), feature_names=np.array(names),
               residual_feature_names=np.array(RESID_NAMES), mask_path=np.array(str(mask_path)),
               pix_rbr=np.concatenate(rbr), pix_zbin=np.concatenate(zb), pix_sunbin=np.concatenate(sb),
               pix_off=np.array(off, np.int64), binmed_zen_sun=med2, binmed_zen=med1)
    print(f"[hc2] {len(files)} images, {len(names)} static features in {time.time() - t0:.0f}s "
          f"(+{len(RESID_NAMES)} fold-dependent clear-sky residual features)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


def clear_template(F, idx):
    """Median R/B per (zenith, sun-angle) bin over the given CLEAR-sky images (rows of the combined array)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t2 = np.nanmedian(F["binmed_zen_sun"][idx], 0)
        sup = np.isfinite(F["binmed_zen_sun"][idx]).sum(0)
        t1 = np.nanmedian(F["binmed_zen"][idx], 0)
    t2 = np.where(sup >= 5, t2, np.nan)
    t1 = np.where(np.isfinite(t1), t1, np.nanmedian(t1))
    return t2, t1


def residual_features(F, rows, tmpl):
    t2, t1 = tmpl
    out = np.zeros((len(rows), len(RESID_NAMES)), np.float32)
    off = F["pix_off"]
    for j, i in enumerate(rows):
        a, b = off[i], off[i + 1]
        if b - a < 10:
            out[j] = np.nan; continue
        r = F["pix_rbr"][a:b].astype(np.float32); zb = F["pix_zbin"][a:b].astype(int); sb = F["pix_sunbin"][a:b]
        t = np.full(len(r), np.nan, np.float32)
        has = sb != 255
        t[has] = t2[zb[has] * NSB + sb[has]]
        miss = ~np.isfinite(t); t[miss] = t1[zb[miss]]
        dd = r - t
        q = np.percentile(dd, (50, 75, 90, 95))
        zr = [dd[(zb >= lo // 5) & (zb < hi // 5)] for lo, hi in ((0, 30), (30, 60), (60, 80))]
        out[j] = [dd.mean(), *q, (dd > 0.02).mean(), (dd > 0.05).mean(), (dd > 0.10).mean(),
                  *[x.mean() if x.size else np.nan for x in zr]]
    return out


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
    ap.add_argument("--dino", default=None, help="cached DINOv2 key in runs/feats (v1 default: raw, v2: _clean)")
    ap.add_argument("--variants", default=None, help="v1 default hgb,lr,dino_lr; v2 default lr,dino_lr")
    ap.add_argument("--feat-version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--mask", default=None, help="v2 obstruction mask (default runs/prep/obstruction_mask_256.png)")
    a = ap.parse_args()
    base_dino = "vit_small_patch14_dinov2_224_m1_c1_t1"
    a.dino = a.dino or (base_dino + "_clean" if a.feat_version == "v2" else base_dino)
    a.variants = a.variants or ("lr,dino_lr" if a.feat_version == "v2" else "hgb,lr,dino_lr")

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

    if a.feat_version == "v2":
        return run_v2(a, paths, y, classes, cidx, groups, folds, ids, pfiles, id_col, label_col)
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


def run_v2(a, paths, y, classes, cidx, groups, folds, ids, pfiles, id_col, label_col):
    """v2: obstruction-masked v1 stats + sun / zenith-ring / circumsolar features (static) + clear-sky
    R/B residuals whose template is rebuilt INSIDE each fold from that fold's training clear images."""
    from evalkit import RUNS, f1, full_report, save_oof, save_test, write_submission
    k, ntr = len(classes), len(paths)
    mask_path = Path(a.mask or RUNS / "prep" / "obstruction_mask_256.png")
    F = get_hc2_features(paths, pfiles, RUNS, mask_path, a.workers)
    Str, Spr = F["Xtr"].astype(np.float64), F["Xpr"].astype(np.float64)
    print(f"[hc2] {Str.shape[1]} static + {len(RESID_NAMES)} residual features; train ok {F['oktr'].sum()}/{ntr}, "
          f"pred ok {F['okpr'].sum()}/{len(pfiles)}; mask {mask_path}")
    clear = cidx.get("0", 0)
    t0 = time.time()
    Rf = {f: residual_features(F, np.arange(ntr), clear_template(F, np.where((folds != f) & (y == clear))[0]))
          for f in np.unique(folds)}
    tmpl_all = clear_template(F, np.where(y == clear)[0])
    Rtr_all = residual_features(F, np.arange(ntr), tmpl_all)
    Rpr_all = residual_features(F, ntr + np.arange(len(pfiles)), tmpl_all)
    print(f"[hc2] clear-sky templates (5 folds + all-train) and residuals in {time.time() - t0:.0f}s")
    names = list(F["feature_names"]) + RESID_NAMES
    np.savez(RUNS / "feats" / f"{FEAT_V2}_full.npz", Xtr=np.hstack([Str, Rtr_all]).astype(np.float32),
             Xpr=np.hstack([Spr, Rpr_all]).astype(np.float32), feature_names=np.array(names),
             train_files=F["train_files"], pred_files=F["pred_files"], oktr=F["oktr"], okpr=F["okpr"],
             note=np.array("residual columns use the ALL-train clear-sky template (in-sample for train rows); "
                           "OOF models used per-fold templates"))
    med = np.nanmedian(np.hstack([Str, Rtr_all]), 0); med = np.where(np.isfinite(med), med, 0)

    z = None
    if "dino" in a.variants:
        z = np.load(RUNS / "feats" / f"{a.dino}.npz", allow_pickle=True)
        assert list(z["train_files"]) == [str(p) for p in paths], "DINOv2 train file order differs"
        assert list(z["pred_files"]) == [str(p) if p else "" for p in pfiles], "DINOv2 pred file order differs"

    def build(dino, S_, R_, resid=True):
        X = np.hstack([S_, R_]) if resid else S_
        mm = med if resid else med[:S_.shape[1]]
        X = np.where(np.isfinite(X), X, mm)
        return np.hstack([z["Xtr"] if S_ is Str else z["Xpr"], X]) if dino else X

    def oof_v2(dino, C, resid=True):
        oof = np.zeros((ntr, k))
        for f in np.unique(folds):
            tr, va = folds != f, folds == f
            X = build(dino, Str, Rf[f], resid)
            clf = make_model("lr", C).fit(X[tr], y[tr])
            oof[np.ix_(va, clf.classes_)] = clf.predict_proba(X[va])
        return oof

    summary = {}
    for v in [s_.strip() for s_ in a.variants.split(",") if s_.strip()]:
        dino = v == "dino_lr"
        tried = {}
        for C in (0.1, 0.5):
            oof = oof_v2(dino, C)
            tried[C] = (f1(y, oof.argmax(1), k, a.metric), oof)
            print(f"[hc2_{v}] C={C}: OOF {a.metric}-F1 {tried[C][0]:.4f}", flush=True)
        best = max(tried, key=lambda c: tried[c][0])
        abl = f1(y, oof_v2(dino, best, resid=False).argmax(1), k, a.metric)
        print(f"[hc2_{v}] ablation without clear-sky residual features (C={best}): {abl:.4f}", flush=True)
        oof = tried[best][1]
        name = f"hc2_{v}"
        out = RUNS / name; out.mkdir(parents=True, exist_ok=True)
        save_oof(out, paths, y, groups, folds, oof, classes)
        res = full_report(name, y, oof, groups, folds, classes, out, a.metric,
                          extra=dict(model=f"handcrafted_v2:{v}", img=S, kind=("dino_clean+" if dino else "") +
                                     "hc2+lr", folds=a.folds, param=best,
                                     grid=str({c: round(s_[0], 4) for c, s_ in tried.items()}),
                                     ablation_no_resid=round(abl, 4)))
        summary[v] = res
        if len(pfiles):
            prior = np.bincount(y, minlength=k) / len(y)
            Xtr, Xpr = build(dino, Str, Rtr_all), build(dino, Spr, Rpr_all)
            clf = make_model("lr", best).fit(Xtr, y)
            good = F["okpr"] & np.isfinite(Xpr).all(1) & (z["okpr"] if dino else True)
            P = np.tile(prior, (len(pfiles), 1))
            if good.any():
                P[good] = 0
                P[np.ix_(good, clf.classes_)] = clf.predict_proba(Xpr[good])
            status = ["ok" if g else "FALLBACK unreadable/missing" for g in good]
            save_test(out, ids, pfiles, status, P, classes)
            write_submission(ids, P, classes, out / "submission.csv", id_col, label_col, a.label_as,
                             a.sample_sub, status)
    print("\n==== summary (v2) ====")
    for v, r in summary.items():
        print(f"hc2_{v}: OOF {r['oof_f1']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  C={r['param']}  "
              f"grid={r['grid']}  no-resid={r['ablation_no_resid']}")


if __name__ == "__main__":
    main()
