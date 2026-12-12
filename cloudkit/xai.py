"""XAI helpers for notebooks/explainability_demo.ipynb (Grad-CAM, SHAP, LIME, deletion test, tabular SHAP).

Honesty rule: every out-of-fold (OOF) image is explained by the fold model that did NOT train on it.
Colour convention in all local plots: red = evidence FOR a class, blue = evidence AGAINST it
(Grad-CAM only has "where it looked", shown as a heat map).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import circle_mask, load_image, pick_device  # noqa: E402
from explain import gradcam  # noqa: E402  (reuse the team's Grad-CAM)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="IProgress not found")

RED, BLUE = "#d62728", "#1f77b4"
METHOD_COLORS = {"SHAP": "#9467bd", "LIME": "#2ca02c", "Grad-CAM": "#ff7f0e", "random": "#7f7f7f"}


# ----------------------------------------------------------------------------- data + models
def class_names(run_dir, data_dir):
    """Human-readable names in the model's class order (label "k" -> classes.json[k] of the dataset)."""
    model_classes = json.load(open(Path(run_dir) / "classes.json"))
    names = json.load(open(Path(data_dir) / "classes.json"))
    return model_classes, [names[int(c)] for c in model_classes]


def load_oof(run_dir, names):
    oof = pd.read_csv(Path(run_dir) / "oof.csv")
    model_classes = json.load(open(Path(run_dir) / "classes.json"))
    P = oof[[f"p_{c}" for c in model_classes]].to_numpy(np.float64)
    oof["pred"] = P.argmax(1)
    oof["conf"] = P.max(1)
    oof["true_name"] = [names[i] for i in oof["y"]]
    oof["pred_name"] = [names[i] for i in oof["pred"]]
    oof["image_id"] = [Path(f).stem for f in oof["file"]]
    return oof, P


def pick_examples(oof, names):
    """4 demo cases: confident correct Cumulus/Clear sky, confident correct Stratus,
    Cirrus->Clear-sky error, Stratocumulus->Stratus error (fallback: most confident other errors)."""
    ix = {n: k for k, n in enumerate(names)}
    y, pr, cf = oof["y"].to_numpy(), oof["pred"].to_numpy(), oof["conf"].to_numpy()
    chosen, rows = [], []

    def take(mask, kind):
        cand = np.where(mask & ~np.isin(np.arange(len(y)), chosen))[0]
        if len(cand) == 0:
            return False
        k = int(cand[np.argmax(cf[cand])])
        chosen.append(k)
        rows.append((k, kind))
        return True

    ok = y == pr
    take(ok & (y == ix["Cumulus"]), "confident & correct") or take(ok & (y == ix["Clear sky"]), "confident & correct")
    take(ok & (y == ix["Stratus"]), "confident & correct")
    take((y == ix["Cirrostratus / Cirrus"]) & (pr == ix["Clear sky"]), "mistake") or take(~ok, "mistake (fallback)")
    take((y == ix["Stratocumulus / Altostratus"]) & (pr == ix["Stratus"]), "mistake") or take(~ok, "mistake (fallback)")
    out = oof.iloc[[k for k, _ in rows]].copy()
    out["kind"] = [kd for _, kd in rows]
    return out.reset_index(drop=True)


class FoldModels:
    """Lazy cache: fold -> (model, tf, ck). Asserts the checkpoint really belongs to that fold."""

    def __init__(self, run_dir, device=None, seed=0):
        self.run_dir, self.seed = Path(run_dir), seed
        self.device = device or pick_device()
        self.cache = {}

    def get(self, fold):
        fold = int(fold)
        if fold not in self.cache:
            import contextlib
            import io
            from predict import load_models
            path = self.run_dir / f"model_s{self.seed}_f{fold}.pt"
            with contextlib.redirect_stdout(io.StringIO()):
                (models, _) = load_models([str(path)], self.device)
            model, tf, ck = models[0]
            assert int(ck.get("fold", fold)) == fold, f"{path} is not the fold-{fold} model"
            self.cache[fold] = (model, tf, ck)
        return self.cache[fold]


def make_predict(model, ck, device, batch=32):
    """numpy (N,H,W,3) 0..255 -> softmax probs (N,C). Re-applies the fisheye mask like training did."""
    S = ck["img_size"]
    circ = sky_disc(S, ck.get("mask_ratio", 0.98)).astype(np.float32)
    circ_t = torch.from_numpy(circ)[None, None]
    mean = torch.tensor(ck["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(ck["std"]).view(1, 3, 1, 1)

    def f(arr):
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None]
        out = []
        for s in range(0, len(arr), batch):
            xb = torch.from_numpy(np.ascontiguousarray(arr[s:s + batch])).permute(0, 3, 1, 2) / 255.0
            xb = ((xb * circ_t - mean) / std).to(device)
            with torch.no_grad():
                out.append(model(xb).float().softmax(-1).cpu().numpy())
        return np.concatenate(out)

    return f


def sky_disc(size, ratio=0.98):
    from PIL import Image
    return np.asarray(circle_mask(Image.new("RGB", (size, size), (255, 255, 255)), ratio))[..., 0] > 0


def sky_blur(arr, disc, sigma=12.0):
    """Blur only inside the sky disc (normalised, so the black border does not bleed in)."""
    from scipy.ndimage import gaussian_filter
    m = disc.astype(np.float32)
    a = arr.astype(np.float32) * m[..., None]
    num = np.stack([gaussian_filter(a[..., c], sigma) for c in range(3)], -1)
    den = gaussian_filter(m, sigma)[..., None] + 1e-6
    return np.where(disc[..., None], num / den, 0).astype(np.float32)


def superpixels(arr, disc, n_segments=60):
    """SLIC superpixels inside the sky disc (0 = outside the disc)."""
    from skimage.segmentation import slic
    return slic(arr, n_segments=n_segments, compactness=10, sigma=1, start_label=1, mask=disc, channel_axis=-1)


# ----------------------------------------------------------------------------- explain one image
def explain_image(row, fm: FoldModels, names, shap_evals=500, lime_samples=500, seed=0, contrast=True):
    """Grad-CAM + SHAP + LIME for one OOF image, using the fold model that never saw it.
    contrast=False skips the second (true / runner-up) class -> about 2x faster (used by the benchmark)."""
    import shap
    from lime import lime_image
    lime_image.tqdm = lambda it, **kw: it                # no progress bars in the notebook

    model, tf, ck = fm.get(row["fold"])
    img, status = load_image(row["file"])
    if img is None:
        raise RuntimeError(f"{row['file']}: {status}")
    disp = tf.transforms[0](img)                        # crop / resize / fisheye mask -> PIL (288 px)
    arr = np.asarray(disp).astype(np.float32)
    S = arr.shape[0]
    disc = sky_disc(S, ck.get("mask_ratio", 0.98))
    f = make_predict(model, ck, fm.device)
    p = f(arr)[0]
    pred, true = int(p.argmax()), int(row["y"])
    second = int(np.argsort(-p)[1])
    other = true if true != pred else second            # contrast class for SHAP/LIME
    x = tf(img).unsqueeze(0).to(fm.device)

    # Grad-CAM (gradient heat map on the last ConvNeXt stage)
    cam_pred = gradcam(model, x, pred)
    cam_other = gradcam(model, x, other) if contrast else None
    outs = [pred, other] if contrast else [pred]

    # SHAP (Owen/Partition values over a hierarchy of image regions; hidden regions are blurred)
    blurred = sky_blur(arr, disc)
    masker = shap.maskers.Image(blurred, shape=arr.shape)
    explainer = shap.Explainer(f, masker, output_names=list(names))
    sv = explainer(arr[None], max_evals=shap_evals, batch_size=32, outputs=np.array(outs), silent=True)
    shap_px = sv.values[0].sum(axis=2)                  # (H, W, 2): sum over RGB
    shap_px = shap_px * disc[..., None]

    # LIME (local linear surrogate over SLIC superpixels; hidden superpixels -> their mean colour)
    segs = superpixels(arr.astype(np.uint8), disc)
    lexp = lime_image.LimeImageExplainer(random_state=seed)
    labels = (other, pred) if (contrast and other != pred) else (pred,)
    le = lexp.explain_instance(arr.astype(np.float64), f, labels=labels, top_labels=None, hide_color=None,
                               num_samples=lime_samples, batch_size=32, segmentation_fn=lambda _: segs,
                               random_seed=seed)
    lime_w = {lab: dict(le.local_exp[lab]) for lab in labels}

    return dict(row=row, arr=arr, disc=disc, segs=segs, blurred=blurred, probs=p, pred=pred, true=true,
                other=other, cam_pred=cam_pred, cam_other=cam_other, shap_pred=shap_px[..., 0],
                shap_other=shap_px[..., 1] if contrast else None, shap_base=np.asarray(sv.base_values[0]), lime=lime_w,
                lime_r2=float(le.score), f=f, names=list(names))


def pct(p):
    return f"{100 * p:.0f}%"


def verdict(r):
    n = r["names"]
    ok = r["pred"] == r["true"]
    return (f"True: {n[r['true']]}  |  Model: {n[r['pred']]} ({pct(r['probs'][r['pred']])} sure)  |  "
            + ("CORRECT" if ok else "WRONG"))


def _overlay_signed(ax, arr, val, disc, vmax, title):
    import matplotlib.pyplot as plt
    gray = arr.mean(-1) / 255.0
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
    rgba = np.zeros(val.shape + (4,), np.float32)
    rgba[..., :3] = np.where(val[..., None] > 0, (0.84, 0.10, 0.12), (0.10, 0.30, 0.85))
    rgba[..., 3] = np.clip(np.abs(val) / vmax, 0, 1) ** 0.8 * 0.85 * disc     # opacity = strength
    ax.imshow(rgba)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def lime_overlay(ax, arr, segs, weights, title, top=10):
    from skimage.segmentation import find_boundaries
    rgba = np.zeros(arr.shape[:2] + (4,), np.float32)
    ranked = sorted(weights.items(), key=lambda kv: -abs(kv[1]))[:top]
    for s, w in ranked:
        m = segs == s
        col = (0.84, 0.15, 0.16) if w > 0 else (0.12, 0.47, 0.71)
        rgba[m] = (*col, 0.5)
    ax.imshow(arr.astype(np.uint8))
    ax.imshow(rgba)
    b = find_boundaries(segs, mode="thin") & (segs > 0)
    edge = np.zeros(arr.shape[:2] + (4,), np.float32)
    edge[b] = (1, 1, 0, 0.35)
    ax.imshow(edge)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def plot_local(r, path=None):
    """2x3 panel per image: sky | Grad-CAM | probabilities  /  SHAP pred | SHAP true (or runner-up) | LIME pred."""
    import matplotlib.pyplot as plt
    n = r["names"]
    pred, other = r["pred"], r["other"]
    other_lbl = "TRUE class" if other == r["true"] else "runner-up class"
    fig, axs = plt.subplots(2, 3, figsize=(15, 11))
    ax = axs.ravel()
    arr, disc = r["arr"], r["disc"]
    ax[0].imshow(arr.astype(np.uint8)); ax[0].set_title("1. Sky image (as the model sees it)", fontsize=12)
    ax[0].axis("off")
    ax[1].imshow(arr.astype(np.uint8))
    ax[1].imshow(np.ma.masked_where(~disc, r["cam_pred"]), cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax[1].set_title(f"2. Grad-CAM: where it looked for\n'{n[pred]}' (red = strongest)", fontsize=12)
    ax[1].axis("off")
    p = r["probs"]
    order = np.argsort(p)
    cols = ["#2ca02c" if k == r["true"] else ("#d62728" if k == pred else "#bbbbbb") for k in order]
    ax[2].barh([n[k] for k in order], p[order], color=cols)
    for i, k in enumerate(order):
        ax[2].text(min(p[k] + 0.02, 0.88), i, pct(p[k]), va="center", fontsize=11)
    ax[2].set_xlim(0, 1); ax[2].set_title("3. Model probabilities (green = true class,\nred = wrong prediction)",
                                          fontsize=12)
    ax[2].tick_params(labelsize=10.5)
    ax[2].set_box_aspect(1)
    for s in ("top", "right"):
        ax[2].spines[s].set_visible(False)
    vmax = np.percentile(np.abs(np.concatenate([r["shap_pred"][disc], r["shap_other"][disc]])), 99.5) + 1e-9
    _overlay_signed(ax[3], arr, r["shap_pred"], disc, vmax, f"4. SHAP for the PREDICTED class\n'{n[pred]}'")
    _overlay_signed(ax[4], arr, r["shap_other"], disc, vmax, f"5. SHAP for the {other_lbl}\n'{n[other]}'")
    lime_overlay(ax[5], arr, r["segs"], r["lime"][pred],
                 f"6. LIME for the PREDICTED class '{n[pred]}'\n(10 most influential superpixels)")
    for a in ax[3:]:
        a.title.set_fontsize(12)
    ok = r["pred"] == r["true"]
    fig.suptitle(verdict(r) + f"\nimage {r['row']['image_id']}, explained by the fold-{int(r['row']['fold'])} model "
                 "that never saw it during training", fontsize=14, color="#1a7f37" if ok else "#b42318")
    fig.text(0.5, 0.01, "SHAP and LIME: red = evidence FOR the class, blue = evidence AGAINST it.   "
             "Grad-CAM: red/yellow = regions that drive the predicted class.", ha="center", fontsize=11.5,
             color="#333")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------- region scores + faithfulness
def region_scores(r):
    """Importance of each SLIC superpixel for the PREDICTED class, according to each method."""
    segs = r["segs"]
    ids = np.unique(segs[segs > 0])
    flat = segs.ravel()
    def per_seg(v):
        return np.bincount(flat, weights=v.ravel(), minlength=ids.max() + 1)[ids]
    lw = r["lime"][r["pred"]]
    return ids, {"SHAP": per_seg(r["shap_pred"]), "LIME": np.array([lw.get(int(s), 0.0) for s in ids]),
                 "Grad-CAM": per_seg(r["cam_pred"])}


def agreement(r):
    """Spearman rank correlation of superpixel importance between methods (+ overlap of top-5 regions)."""
    from scipy.stats import spearmanr
    _, sc = region_scores(r)
    rows = []
    for a, b in [("SHAP", "LIME"), ("SHAP", "Grad-CAM"), ("LIME", "Grad-CAM")]:
        rho = spearmanr(sc[a], sc[b]).statistic
        ta, tb = set(np.argsort(-sc[a])[:5]), set(np.argsort(-sc[b])[:5])
        rows.append(dict(pair=f"{a} vs {b}", spearman=round(float(rho), 2), top5_overlap=f"{len(ta & tb)}/5"))
    return pd.DataFrame(rows)


def deletion_test(r, steps=11, n_random=10, seed=0):
    """Blur the k most important superpixels (by each method) and track P(predicted class).
    A faithful explanation makes the probability fall faster than removing random superpixels."""
    ids, sc = region_scores(r)
    segs, arr, blurred, f, c = r["segs"], r["arr"], r["blurred"], r["f"], r["pred"]
    n = len(ids)
    ks = np.unique(np.round(np.linspace(0, n, steps)).astype(int))
    frac = ks / n
    rng = np.random.default_rng(seed)
    orders = {m: ids[np.argsort(-s)] for m, s in sc.items()}
    rand = [ids[rng.permutation(n)] for _ in range(n_random)]

    def curve(order):
        imgs = []
        for k in ks:
            im = arr.copy()
            m = np.isin(segs, order[:k])
            im[m] = blurred[m]
            imgs.append(im)
        return f(np.stack(imgs))[:, c]

    curves = {m: curve(o) for m, o in orders.items()}
    R = np.stack([curve(o) for o in rand])
    curves["random"] = R.mean(0)
    auc = {m: float(np.trapezoid(v, frac)) for m, v in curves.items()}
    return dict(frac=frac, curves=curves, random_std=R.std(0), auc=auc, p0=float(curves["random"][0]))


def deletion_sentence(r, d):
    n = r["names"]
    i20 = int(np.argmin(np.abs(d["frac"] - 0.2)))
    best = min((m for m in d["auc"] if m != "random"), key=lambda m: d["auc"][m])
    ranking = " < ".join(f"{m} {d['auc'][m]:.2f}" for m in sorted(d["auc"], key=d["auc"].get))
    return (f"{r['row']['image_id']} ({n[r['true']]} -> predicted {n[r['pred']]}): blurring the top "
            f"{100 * d['frac'][i20]:.0f}% of superpixels chosen by {best} drops P({n[r['pred']]}) from "
            f"{d['p0']:.2f} to {d['curves'][best][i20]:.2f}, random regions only to {d['curves']['random'][i20]:.2f}. "
            f"Area under curve (lower = more faithful): {ranking}.")


def plot_deletion(results, dels, path=None):
    import matplotlib.pyplot as plt
    k = len(results)
    fig, axes = plt.subplots(1, k, figsize=(5.2 * k, 4.2), squeeze=False)
    for ax, r, d in zip(axes[0], results, dels):
        n = r["names"]
        for m in ("SHAP", "LIME", "Grad-CAM", "random"):
            ax.plot(d["frac"], d["curves"][m], "-o" if m != "random" else "--", ms=3, lw=2,
                    color=METHOD_COLORS[m], label=f"{m} (AUC {d['auc'][m]:.2f})")
        ax.fill_between(d["frac"], d["curves"]["random"] - d["random_std"], d["curves"]["random"] + d["random_std"],
                        color=METHOD_COLORS["random"], alpha=0.15)
        ax.set_ylim(0, 1); ax.set_xlim(0, 1)
        ax.set_xlabel("fraction of sky superpixels blurred (most important first)")
        ax.set_ylabel(f"P({n[r['pred']]})")
        tag = "correct" if r["pred"] == r["true"] else "wrong"
        ax.set_title(f"{r['row']['image_id']}: true {n[r['true']]}\npredicted {n[r['pred']]} ({tag})", fontsize=10)
        ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.3)
    fig.suptitle("Deletion test: does removing the 'important' regions really change the decision?  "
                 "(faster drop than random = faithful explanation)", fontsize=12)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


def deletion_benchmark(oof, fm: FoldModels, names, per_class=3, seed=0, shap_evals=500, lime_samples=500,
                       exclude=()):
    """Deletion test on a stratified random sample of OOF images (per_class per true class)."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(len(names)):
        idx = np.where((oof["y"].to_numpy() == k) & ~oof["image_id"].isin(list(exclude)).to_numpy())[0]
        for i in rng.choice(idx, min(per_class, len(idx)), replace=False):
            row = oof.iloc[i]
            r = explain_image(row, fm, names, shap_evals=shap_evals, lime_samples=lime_samples, seed=seed,
                              contrast=False)
            d = deletion_test(r, seed=seed)
            rows.append(dict(image_id=row["image_id"], true=names[r["true"]], pred=names[r["pred"]],
                             correct=r["pred"] == r["true"], p0=d["p0"],
                             **{f"AUC {m}": d["auc"][m] for m in ("SHAP", "LIME", "Grad-CAM", "random")}))
    return pd.DataFrame(rows)


def plot_benchmark(bench, path=None):
    import matplotlib.pyplot as plt
    methods = ["SHAP", "LIME", "Grad-CAM", "random"]
    # normalise by the starting probability so confident and unsure images are comparable
    A = np.stack([bench[f"AUC {m}"] / bench["p0"] for m in methods], 1)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    rng = np.random.default_rng(0)
    for j, m in enumerate(methods):
        ax[0].scatter(j + rng.uniform(-0.12, 0.12, len(A)), A[:, j], s=18, color=METHOD_COLORS[m], alpha=0.7)
        ax[0].plot([j - 0.3, j + 0.3], [np.median(A[:, j])] * 2, color="k", lw=2.5)
    for i in range(len(A)):
        ax[0].plot(range(4), A[i], color="#cccccc", lw=0.6, zorder=0)
    ax[0].set_xticks(range(4), methods); ax[0].set_ylabel("deletion AUC / starting probability\n(lower = more faithful)")
    ax[0].set_title(f"{len(A)} random out-of-fold images (black bar = median)", fontsize=11)
    ax[0].grid(axis="y", alpha=0.3)
    win = [(A[:, j] < A[:, 3]).mean() for j in range(3)]
    ax[1].bar(methods[:3], win, color=[METHOD_COLORS[m] for m in methods[:3]])
    for j, w in enumerate(win):
        ax[1].text(j, w + 0.02, f"{w:.0%}", ha="center", fontsize=11)
    ax[1].axhline(0.5, ls="--", color="gray"); ax[1].text(-0.45, 0.52, "coin flip", color="gray", ha="left")
    ax[1].set_ylim(0, 1.1); ax[1].set_ylabel("share of images where the method\nbeats random deletion")
    ax[1].set_title("How often is the explanation more faithful than random?", fontsize=11)
    for s in ("top", "right"):
        ax[1].spines[s].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig, dict(zip(methods, np.median(A, 0))), dict(zip(methods[:3], win))


# ----------------------------------------------------------------------------- global view
def plot_global(oof, names, path=None):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, f1_score
    y, pr = oof["y"].to_numpy(), oof["pred"].to_numpy()
    K = len(names)
    cm = confusion_matrix(y, pr, labels=range(K))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    f1 = f1_score(y, pr, labels=range(K), average=None)
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            if cm[i, j]:
                ax[0].text(j, i, f"{cmn[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=8.5,
                           color="white" if cmn[i, j] > 0.55 else "black")
    ax[0].set_xticks(range(K), names, rotation=35, ha="right", fontsize=9)
    ax[0].set_yticks(range(K), names, fontsize=9)
    ax[0].set_xlabel("predicted class"); ax[0].set_ylabel("true class")
    ax[0].set_title("Out-of-fold confusion matrix (row % = recall, count in brackets)", fontsize=11)
    order = np.argsort(f1)
    sup = np.bincount(y, minlength=K)
    ax[1].barh([names[k] for k in order], f1[order], color="#4c72b0")
    for i, k in enumerate(order):
        ax[1].text(f1[k] + 0.01, i, f"{f1[k]:.2f}  (n={sup[k]})", va="center", fontsize=9)
    ax[1].set_xlim(0, 1.15); ax[1].set_xlabel("F1 score (out-of-fold)")
    mf1 = f1_score(y, pr, average="macro")
    ax[1].set_title(f"Per-class F1  |  macro-F1 {mf1:.3f}, accuracy {(y == pr).mean():.3f}", fontsize=11)
    for s in ("top", "right"):
        ax[1].spines[s].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig, dict(macro_f1=float(mf1), acc=float((y == pr).mean()), f1=dict(zip(names, np.round(f1, 3))))


def rim_heat(oof, fm: FoldModels, names, per_class=10, seed=0):
    """Average Grad-CAM per class over a sample of OOF images + share of heat on the outer rim
    (r > 0.8 of the radius: horizon, trees, buildings, fisheye border)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, name in enumerate(names):
        idx = np.where(oof["y"].to_numpy() == k)[0]
        idx = rng.choice(idx, min(per_class, len(idx)), replace=False)
        cams = []
        for i in idx:
            row = oof.iloc[i]
            model, tf, ck = fm.get(row["fold"])
            img, _ = load_image(row["file"])
            if img is None:
                continue
            x = tf(img).unsqueeze(0).to(fm.device)
            with torch.no_grad():
                pred = int(model(x).argmax(-1))
            cams.append(gradcam(model, x, pred))
        out[name] = np.mean(cams, 0)
    S = next(iter(out.values())).shape[0]
    yy, xx = np.mgrid[0:S, 0:S]
    rr = np.sqrt((xx - S / 2) ** 2 + (yy - S / 2) ** 2) / (S / 2)
    disc = rr <= 0.98
    rim = (rr > 0.8) & disc
    area = rim.sum() / disc.sum()
    stats = {n: float(c[rim].sum() / (c[disc].sum() + 1e-8)) for n, c in out.items()}
    return out, stats, float(area)


def plot_rim(cams, stats, area, path=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(cams), figsize=(2.9 * len(cams), 3.8))
    for a, (n, c) in zip(ax, cams.items()):
        S = c.shape[0]
        disc = sky_disc(S)
        a.imshow(np.ma.masked_where(~disc, c / (c.max() + 1e-8)), cmap="jet", vmin=0, vmax=1)
        a.add_patch(plt.Circle((S / 2, S / 2), 0.8 * S / 2, fill=False, ls="--", color="white", lw=1))
        a.set_title(f"{n}\nrim share {stats[n]:.0%}", fontsize=9)
        a.axis("off")
    fig.suptitle(f"Average Grad-CAM per true class (outside the dashed circle = horizon/trees rim, "
                 f"{area:.0%} of the sky area)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------- tabular SHAP
def load_handcrafted(npz_path, labels_csv, folds_csv=None):
    d = np.load(npz_path, allow_pickle=True)
    X = np.asarray(d["Xtr"], dtype=np.float64)
    fn = [str(s) for s in d["feature_names"]] if "feature_names" in d.files else [f"f{i}" for i in range(X.shape[1])]
    lab = pd.read_csv(labels_csv, dtype=str)
    lab_map = dict(zip(lab["image_id"].astype(str), lab["label"].astype(int)))
    if "train_files" in d.files:
        stems = [Path(str(s)).stem for s in d["train_files"]]
    else:
        stems = lab["image_id"].astype(str).tolist()
    assert len(stems) == len(X), f"{len(stems)} files vs {len(X)} feature rows"
    y = np.array([lab_map[s] for s in stems])
    folds = None
    if folds_csv and Path(folds_csv).exists():
        fd = pd.read_csv(folds_csv)
        fmap = dict(zip([Path(f).stem for f in fd["file"]], fd["fold"]))
        if all(s in fmap for s in stems):
            folds = np.array([fmap[s] for s in stems])
    return X, y, fn, stems, folds


def tabular_shap(X, y, fn, names, folds=None, n_explain=400, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score
    import shap

    def make():
        return HistGradientBoostingClassifier(class_weight="balanced", max_iter=200, learning_rate=0.08,
                                              max_leaf_nodes=15, l2_regularization=1.0, random_state=seed)
    cv_f1 = None
    if folds is not None:
        pred = np.zeros(len(y), int)
        for fo in np.unique(folds):
            tr, va = folds != fo, folds == fo
            pred[va] = make().fit(X[tr], y[tr]).predict(X[va])
        cv_f1 = float(f1_score(y, pred, average="macro"))
    clf = make().fit(X, y)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_explain, len(X)), replace=False)
    Xs = X[idx]
    how = "TreeExplainer (exact, log-odds units)"
    try:
        sv = shap.TreeExplainer(clf)(Xs)
        vals = np.asarray(sv.values)
        if vals.ndim != 3 or vals.shape[2] != len(names):
            raise ValueError(f"unexpected TreeExplainer shape {vals.shape}")
    except Exception as e:  # noqa: BLE001
        how = f"Permutation explainer on predict_proba (TreeExplainer unavailable: {type(e).__name__})"
        bg = shap.maskers.Independent(X[rng.choice(len(X), min(100, len(X)), replace=False)])
        ex = shap.Explainer(clf.predict_proba, bg, algorithm="permutation", feature_names=fn)
        sv = ex(Xs, max_evals=max(500, 2 * X.shape[1] + 2), silent=True)
        vals = np.asarray(sv.values)
    return dict(clf=clf, vals=vals, Xs=Xs, fn=fn, how=how, cv_f1=cv_f1)


def plot_tab_global(t, names, top=15, path=None):
    import matplotlib.pyplot as plt
    imp = np.abs(t["vals"]).mean(0)                     # (F, C)
    order = np.argsort(-imp.sum(1))[:top][::-1]
    fig, ax = plt.subplots(figsize=(12, 0.42 * top + 1.6))
    left = np.zeros(len(order))
    cmap = plt.get_cmap("tab10")
    for c in range(len(names)):
        ax.barh([plain_feature(t["fn"][i]) for i in order], imp[order, c], left=left, color=cmap(c), label=names[c])
        left += imp[order, c]
    ax.set_xlabel("mean |SHAP value| (stacked by class)")
    ax.set_title("Which hand-crafted sky features drive the tabular model (global SHAP importance)", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


def plot_tab_beeswarm(t, names, cls_name, path=None, top=12):
    import matplotlib.pyplot as plt
    import shap
    k = names.index(cls_name)
    e = shap.Explanation(values=t["vals"][:, :, k], data=t["Xs"], feature_names=[plain_feature(f) for f in t["fn"]])
    plt.figure()
    shap.plots.beeswarm(e, max_display=top, show=False, plot_size=(10, 0.4 * top + 1.5))
    fig = plt.gcf()
    fig.suptitle(f"SHAP beeswarm for class '{cls_name}': each dot = one image; red = high feature value; "
                 "right = pushes towards this class", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------- plain-language feature names
_QTY = {"gray": "brightness", "nbr": "blueness (B-R)/(B+R)", "rbr": "red/blue ratio", "saturation": "saturation",
        "brightness": "brightness", "red": "red channel", "green": "green channel", "blue": "blue channel"}
_REG = {"zenith": "overhead", "mid": "mid-sky", "horizon": "near horizon", "excl_sun": "excl. sun"}


def plain_feature(name):
    """Hand-crafted feature id -> short plain-language label (raw id kept in brackets)."""
    import re
    s = name
    m = re.match(r"fft_zenith_(gray|nbr)_power_frac_(\d+)to(\d+)cyc", s)
    if m:
        a = int(m.group(2))
        scale = "large-scale" if a < 6 else ("medium-scale" if a < 24 else "fine-grain")
        return f"{scale} texture overhead, {_QTY[m.group(1)].split(' ')[0]} [{s}]"
    m = re.match(r"local_std(\d+)px_(gray|nbr)_(\w+)", s)
    if m:
        return f"local contrast ({m.group(1)}px), {_QTY[m.group(2)].split(' ')[0]} {m.group(3)} [{s}]"
    m = re.match(r"grad_mag_(gray|nbr)_(\w+)", s)
    if m:
        return f"edge sharpness, {_QTY[m.group(1)].split(' ')[0]} {m.group(2)} [{s}]"
    m = re.match(r"(gray|nbr)_horizon_minus_zenith", s)
    if m:
        return f"{_QTY[m.group(1)].split(' ')[0]}: horizon minus overhead [{s}]"
    m = re.match(r"(gray|nbr|rbr)_(mean|std)_(zenith|mid|horizon)", s)
    if m:
        return f"{_QTY[m.group(1)].split(' ')[0]} {'average' if m.group(2) == 'mean' else 'variation'} {_REG[m.group(3)]} [{s}]"
    m = re.match(r"(\w+?)_hist_([\d.\-]+)_to_([\d.\-]+)", s)
    if m and m.group(1) in _QTY:
        return f"share of pixels with {_QTY[m.group(1)].split(' ')[0]} {m.group(2)}-{m.group(3)} [{s}]"
    m = re.match(r"cloud_cover_(.+)", s)
    if m:
        where = {"zenith": "overhead", "mid": "mid-sky", "horizon": "near horizon", "excl_sun": "excl. sun"}
        return f"cloud cover ({where.get(m.group(1), 'blueness < ' + m.group(1).split('_')[-1])}) [{s}]"
    if s.startswith("nbg_blue_green"):
        return f"blue-vs-green balance {s.rsplit('_', 1)[-1]} [{s}]"
    if s.startswith("frac_dark"):
        return f"share of dark pixels [{s}]"
    if s.startswith("frac_overexposed") or s.startswith("frac_bright"):
        return f"share of over-exposed pixels [{s}]"
    if s.startswith("sun_"):
        return f"sun glare [{s}]"
    m = re.match(r"(gray|nbr|rbr|saturation|brightness|red|green|blue)_(skew|mean|std|p\d+)$", s)
    if m:
        st = {"skew": "skewness", "mean": "average", "std": "variation"}.get(m.group(2), m.group(2)[1:] + "th percentile")
        return f"{_QTY[m.group(1)].split(' ')[0]} {st} [{s}]"
    return s


# ----------------------------------------------------------------------------- follow-up: fixed objects (mast, housing)
def fixed_object_mask(oof, names, size=288, n=80, thr=8.0, r_max=0.955):
    """Find static dark objects (lightning mast, camera housing) from the median of overcast (Stratus) images:
    pixels clearly darker than their smoothed surroundings. The thin vignetting ring at the very edge is excluded."""
    from scipy.ndimage import binary_dilation, gaussian_filter
    from common import Preprocess
    pre = Preprocess(size, True, 0.98, True)
    idx = np.where(oof["y"].to_numpy() == names.index("Stratus"))[0][:n]
    A = np.stack([np.asarray(pre(load_image(oof["file"].iloc[i])[0])).astype(np.float32).mean(-1) for i in idx])
    M = np.median(A, 0)
    disc = sky_disc(size)
    m = disc.astype(np.float32)
    B = gaussian_filter(M * m, 8) / (gaussian_filter(m, 8) + 1e-6)
    yy, xx = np.mgrid[0:size, 0:size]
    rr = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2)
    mask = ((B - M) > thr) & disc & (rr < r_max)
    return binary_dilation(mask, iterations=2) & disc, M


def _inpaint(arr, hole, disc, sigma=6.0):
    """Fill `hole` with a smooth estimate from the surrounding sky (normalised blur that ignores the hole)."""
    from scipy.ndimage import gaussian_filter
    keep = (disc & ~hole).astype(np.float32)
    num = np.stack([gaussian_filter(arr[..., c] * keep, sigma) for c in range(3)], -1)
    den = gaussian_filter(keep, sigma)[..., None] + 1e-6
    out = arr.copy()
    out[hole] = (num / den)[hole]
    return out


def fixed_object_test(oof, fm: FoldModels, names, hole, per_class=25, seed=0):
    """Paint out the mast/housing (vs. the same-shaped region rotated by 180 deg as a control) and measure
    how much the out-of-fold prediction changes. Big change only for the real objects = shortcut."""
    rng = np.random.default_rng(seed)
    disc = sky_disc(hole.shape[0])
    ctrl = np.rot90(hole, 2) & disc & ~hole
    rows = []
    for k, name in enumerate(names):
        idx = np.where(oof["y"].to_numpy() == k)[0]
        for i in rng.choice(idx, min(per_class, len(idx)), replace=False):
            row = oof.iloc[i]
            model, tf, ck = fm.get(row["fold"])
            img, _ = load_image(row["file"])
            if img is None:
                continue
            arr = np.asarray(tf.transforms[0](img)).astype(np.float32)
            p = make_predict(model, ck, fm.device)(np.stack([arr, _inpaint(arr, hole, disc), _inpaint(arr, ctrl, disc)]))
            rows.append(dict(true=name, y=k, p_orig=p[0, k], p_mast_removed=p[1, k], p_control=p[2, k],
                             ok_orig=p[0].argmax() == k, ok_mast_removed=p[1].argmax() == k,
                             ok_control=p[2].argmax() == k))
    df = pd.DataFrame(rows)
    summ = df.groupby("true", sort=False).agg(
        n=("y", "size"), acc_original=("ok_orig", "mean"), acc_mast_removed=("ok_mast_removed", "mean"),
        acc_control=("ok_control", "mean"), p_true_original=("p_orig", "mean"),
        p_true_mast_removed=("p_mast_removed", "mean"), p_true_control=("p_control", "mean"))
    summ.loc["ALL"] = [len(df), df.ok_orig.mean(), df.ok_mast_removed.mean(), df.ok_control.mean(),
                       df.p_orig.mean(), df.p_mast_removed.mean(), df.p_control.mean()]
    return df, summ


def plot_fixed_objects(M, hole, example_arr, path=None):
    import matplotlib.pyplot as plt
    disc = sky_disc(hole.shape[0])
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    ax[0].imshow(M, cmap="gray"); ax[0].set_title("Median of 80 overcast images:\nonly fixed objects stay sharp", fontsize=11)
    ov = np.zeros(hole.shape + (4,), np.float32); ov[hole] = (1, 0.2, 0.1, 0.9)
    ax[1].imshow(M, cmap="gray"); ax[1].imshow(ov)
    ax[1].set_title("Detected mast + camera housing (red)\ncontrol region = same shape rotated 180°", fontsize=11)
    ax[2].imshow(_inpaint(example_arr, hole, disc).astype(np.uint8))
    ax[2].set_title("Example with the objects painted out", fontsize=11)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig
