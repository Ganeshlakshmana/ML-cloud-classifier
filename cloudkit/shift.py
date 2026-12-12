"""Do val/test images look like train? (If not, our CV score is too optimistic.)

    python shift.py --data DATA/train --pred-dir DATA/val --pred-dir DATA/test
    python shift.py ... --exp runs/cv_best        # + score on the most test-like train images & per day

1. Distribution plots per set (train / val / test): brightness, contrast, glare, darkness,
   colour ratio, raw AND normalised (min-max -> logit, as in the hosts' preprocessing slide).
   KS distance (non-parametric, no normality assumed) per feature.
2. Adversarial validation: can a classifier tell train from val/test from frozen features?
   AUC ~0.5 = same distribution; >0.75 = strong shift.
3. With --exp: F1 on the 20% most test-like training images and F1 per day.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import discover_labeled, list_images, load_image, make_groups, pick_device
from evalkit import RUNS, f1, load_exp, probs_of

FEATS = ["brightness", "contrast", "saturated_frac", "dark_frac", "red_blue_ratio", "colourfulness"]
BOUNDED = {"saturated_frac", "dark_frac"}


def stats(path):
    img, _ = load_image(path)
    if img is None:
        return None
    img.thumbnail((192, 192))
    a = np.asarray(img, np.float32)
    g = a.mean(-1)
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    inside = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) < (0.45 * min(h, w)) ** 2   # ignore fisheye border
    gi, ai = g[inside], a[inside]
    return dict(brightness=gi.mean(), contrast=gi.std(), saturated_frac=(gi > 250).mean(), dark_frac=(gi < 20).mean(),
                red_blue_ratio=(ai[:, 0].mean() + 1) / (ai[:, 2].mean() + 1),
                colourfulness=np.abs(ai[:, 0] - ai[:, 2]).mean())


def logit01(x, eps=1e-3):
    lo, hi = np.nanmin(x), np.nanmax(x)
    x = (x - lo) / (hi - lo + 1e-12)
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--csv"); ap.add_argument("--img-dir")
    ap.add_argument("--id-col"); ap.add_argument("--label-col")
    ap.add_argument("--pred-dir", action="append", default=[])
    ap.add_argument("--max-per-set", type=int, default=1500)
    ap.add_argument("--model", default="vit_small_patch14_dinov2", help="features for adversarial validation")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--device")
    a = ap.parse_args()
    out = RUNS / "shift"; out.mkdir(parents=True, exist_ok=True)

    paths, labels, df = discover_labeled(a.data, a.csv, a.img_dir, a.id_col, a.label_col)
    sets = {"train": [str(p) for p in paths]}
    for d in a.pred_dir:
        sets[Path(d).name] = [str(p) for p in list_images(d)]
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for s, files in sets.items():
            sample = files if len(files) <= a.max_per_set else random.Random(0).sample(files, a.max_per_set)
            for f, r in zip(sample, ex.map(stats, sample)):
                if r:
                    rows.append({"set": s, "file": f, **r})
    st = pd.DataFrame(rows)
    st.to_csv(out / "image_stats.csv", index=False)

    # ---- 1. distributions
    from scipy.stats import ks_2samp
    print("\n== 1. Image-statistics shift (KS distance: 0 = identical, >0.2 = clearly different) ==")
    tr = st[st.set == "train"]
    for s in sets:
        if s == "train":
            continue
        o = st[st.set == s]
        ks = {fe: ks_2samp(tr[fe], o[fe]).statistic for fe in FEATS}
        print(f"  train vs {s:10s} " + "  ".join(f"{fe}={v:.2f}{'!' if v > 0.2 else ''}" for fe, v in ks.items()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(FEATS), figsize=(3 * len(FEATS), 5.5))
    for j, fe in enumerate(FEATS):
        for s in sets:
            v = st.loc[st.set == s, fe].to_numpy()
            axes[0, j].hist(v, bins=40, alpha=.45, density=True, label=s)
            vv = logit01(st[fe].to_numpy())[st.set.to_numpy() == s] if fe in BOUNDED else np.log1p(v - st[fe].min())
            axes[1, j].hist(vv, bins=40, alpha=.45, density=True, label=s)
        axes[0, j].set_title(fe, fontsize=9)
        axes[1, j].set_title(("logit(min-max) " if fe in BOUNDED else "log ") + fe, fontsize=8)
    axes[0, 0].legend(fontsize=7); axes[0, 0].set_ylabel("raw"); axes[1, 0].set_ylabel("normalised")
    fig.suptitle("Train vs val/test distributions (top raw, bottom normalised)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "distributions.png", dpi=130); plt.close(fig)
    print(f"  plot: {out / 'distributions.png'}")

    # ---- 2. adversarial validation
    if a.pred_dir:
        from probe import get_features
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        pred_files = [Path(f) for s, fs in sets.items() if s != "train" for f in fs]
        Xtr, oktr, Xpr, okpr, _ = get_features(a.model, a.img_size, True, True, paths, pred_files, pick_device(a.device))
        X = np.vstack([Xtr[oktr], Xpr[okpr]]); t = np.r_[np.zeros(oktr.sum()), np.ones(okpr.sum())]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
        p = cross_val_predict(clf, X, t, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        auc = roc_auc_score(t, p)
        verdict = "no meaningful shift" if auc < 0.6 else "MILD shift" if auc < 0.75 else "STRONG shift: CV is optimistic"
        print(f"\n== 2. Adversarial validation AUC = {auc:.3f} -> {verdict} ==")
        adv = pd.DataFrame({"file": [str(paths[i]) for i in np.where(oktr)[0]], "test_likeness": p[: oktr.sum()]})
        adv.to_csv(out / "adv_scores.csv", index=False)

        # ---- 3. score on test-like subset
        if a.exp:
            classes, oof, _ = load_exp(a.exp)
            m = oof.merge(adv, on="file")
            k = len(classes)
            yy, pp = m["y"].to_numpy(), probs_of(m, classes).argmax(1)
            top = m["test_likeness"] >= m["test_likeness"].quantile(0.8)
            print(f"\n== 3. {Path(a.exp).name}: OOF F1 all={f1(yy, pp, k):.4f}  "
                  f"most test-like 20%={f1(yy[top], pp[top], k):.4f}  (expect the leaderboard nearer the second)")
    if a.exp:
        classes, oof, _ = load_exp(a.exp)
        k = len(classes)
        per = oof.groupby("group").apply(lambda g: pd.Series({
            "n": len(g), "f1": f1(g["y"].to_numpy(), probs_of(g, classes).argmax(1), k)}), include_groups=False)
        print("\n== per day / time block (hardest first) ==")
        print(per.sort_values("f1").head(10).round(3).to_string())


if __name__ == "__main__":
    main()
