"""Trust-nothing evaluation shared by probe.py, cv.py, ensemble.py, compare.py.

* Fixed grouped folds (by day/time block) shared by ALL experiments -> paired comparisons are fair
* Leaderboard metric = F1 (macro by default; --metric weighted/micro if organisers say so)
* Group (block) bootstrap CIs: resample whole days, no normal-distribution assumption
* Paired bootstrap for "is B really better than A?"
* Calibration (ECE), confusion matrix, per-class P/R/F1
* EM label-shift prior estimation (Saerens et al. 2002)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

RUNS = Path(os.environ.get("CLOUDKIT_RUNS", "runs"))


# ----------------------------------------------------------------------------- metrics
def f1(y, pred, k, metric="macro"):
    return f1_score(y, pred, average=metric, labels=list(range(k)), zero_division=0)


def group_bootstrap(y, pred, groups, k, metric="macro", n=1000, seed=0):
    """CI by resampling whole groups (days). Neighbouring frames are correlated, so
    resampling single images would make the CI falsely narrow."""
    rng = np.random.default_rng(seed)
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups).astype(str)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        vals.append(f1(y[idx], pred[idx], k, metric))
    vals = np.array(vals)
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap(y, pred_a, pred_b, groups, k, metric="macro", n=2000, seed=0):
    """delta = F1(B) - F1(A) on the SAME resampled days. Returns mean, lo, hi, P(delta>0)."""
    rng = np.random.default_rng(seed)
    y, pa, pb, groups = map(np.asarray, (y, pred_a, pred_b, groups))
    groups = groups.astype(str)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(n):
        idx = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug), replace=True)])
        d.append(f1(y[idx], pb[idx], k, metric) - f1(y[idx], pa[idx], k, metric))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def em_prior_shift(probs, train_prior, iters=200, tol=1e-6):
    """Estimate class priors of an unlabeled set + re-weighted posteriors (Saerens 2002)."""
    p0 = np.asarray(train_prior, float); p0 = p0 / p0.sum()
    pt = p0.copy()
    for _ in range(iters):
        adj = probs * (pt / p0)
        adj = adj / adj.sum(1, keepdims=True)
        new = adj.mean(0)
        if np.abs(new - pt).max() < tol:
            pt = new; break
        pt = new
    adj = probs * (pt / p0)
    return pt, adj / adj.sum(1, keepdims=True)


# ----------------------------------------------------------------------------- plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def confusion_png(y, pred, classes, path, title=""):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    plt = _plt()
    k = len(classes)
    fig, ax = plt.subplots(figsize=(1.2 + 0.75 * k, 1.0 + 0.65 * k))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k), classes, rotation=45, ha="right"); ax.set_yticks(range(k), classes)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return cm


def reliability_png(probs, y, path, bins=10):
    plt = _plt()
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    xs, accs, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean()); accs.append((pred[m] == y[m]).mean()); ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.plot(xs, accs, "o-", label=f"model (ECE={ece(probs, y):.3f})")
    ax.set_xlabel("confidence"); ax.set_ylabel("actual accuracy"); ax.legend(fontsize=8)
    ax.set_title("Calibration: below the line = overconfident", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- folds
def get_folds(paths, labels, groups, n_folds=5, fold_seed=42, cache=None):
    """Same folds for every experiment (cached in runs/folds_<n>.csv) so experiments
    can be compared image-by-image."""
    from sklearn.model_selection import StratifiedGroupKFold
    cache = Path(cache or RUNS / f"folds_{n_folds}.csv")
    files = [str(p) for p in paths]
    if cache.exists():
        df = pd.read_csv(cache)
        m = dict(zip(df.file, df.fold))
        if set(files) <= set(m):
            print(f"[folds] reusing {cache}")
            return np.array([m[f] for f in files])
        print(f"[folds] {cache} does not cover this file set -> rebuilding")
    y = np.array(labels)
    folds = np.full(len(files), -1)
    sgkf = StratifiedGroupKFold(n_folds, shuffle=True, random_state=fold_seed)
    for k, (_, va) in enumerate(sgkf.split(files, y, np.asarray(groups).astype(str))):
        folds[va] = k
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"file": files, "fold": folds, "label": labels, "group": groups}).to_csv(cache, index=False)
    sizes = np.bincount(folds, minlength=n_folds)
    print(f"[folds] built {n_folds} grouped folds, sizes {sizes.tolist()} -> {cache}")
    return folds


# ----------------------------------------------------------------------------- report
def full_report(name, y, probs, groups, folds, classes, out_dir, metric="macro", extra=None, seed_probs=None):
    """Prints and saves everything needed to *trust* (or distrust) a score."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    k = len(classes)
    y = np.asarray(y); pred = probs.argmax(1)
    score = f1(y, pred, k, metric)
    bm, lo, hi = group_bootstrap(y, pred, groups, k, metric)
    fold_scores = [f1(y[folds == f], pred[folds == f], k, metric) for f in np.unique(folds) if f >= 0]
    seed_scores = [f1(y, sp.argmax(1), k, metric) for sp in (seed_probs or [])]
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(k)), zero_division=0)
    per_class = pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f, "support": s}).round(3)
    acc = accuracy_score(y, pred)
    cal = ece(probs, y)
    confusion_png(y, pred, classes, out_dir / "confusion_oof.png",
                  f"{name}: OOF {metric}-F1={score:.3f} [{lo:.3f}, {hi:.3f}]")
    reliability_png(probs, y, out_dir / "calibration.png")
    res = dict(name=name, metric=f"{metric}_f1", oof_f1=round(score, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
               fold_mean=round(float(np.mean(fold_scores)), 4), fold_min=round(float(np.min(fold_scores)), 4),
               fold_max=round(float(np.max(fold_scores)), 4),
               seed_min=round(min(seed_scores), 4) if seed_scores else None,
               seed_max=round(max(seed_scores), 4) if seed_scores else None,
               accuracy=round(acc, 4), weighted_f1=round(f1(y, pred, k, "weighted"), 4), ece=round(cal, 4),
               n=len(y), time=time.strftime("%H:%M"), **(extra or {}))
    json.dump({**res, "per_class": per_class.to_dict("records"), "fold_scores": fold_scores,
               "seed_scores": seed_scores}, open(out_dir / "metrics.json", "w"), indent=1)

    print(f"\n================ {name} ================")
    print(f"OOF {metric}-F1 = {score:.4f}   95% CI (day-bootstrap) [{lo:.4f}, {hi:.4f}]")
    print(f"per-fold {metric}-F1: " + "  ".join(f"{s:.3f}" for s in fold_scores) +
          f"   (spread {min(fold_scores):.3f}-{max(fold_scores):.3f})")
    if seed_scores:
        print("per-seed: " + "  ".join(f"{s:.3f}" for s in seed_scores))
    print(f"accuracy {acc:.4f} (for reference only)   weighted-F1 {res['weighted_f1']:.4f}   ECE {cal:.3f}"
          + ("  <- OVERCONFIDENT" if cal > 0.08 else ""))
    print(per_class.to_string(index=False))
    weak = per_class[per_class.f1 < per_class.f1.mean() - 0.1]
    if len(weak):
        print(f"weak classes: {', '.join(weak['class'])} -> see confusion_oof.png")
    if max(fold_scores) - min(fold_scores) > 0.1:
        print("[WARN] fold scores differ by >0.10: score depends a lot on WHICH days are held out")
    append_experiment(res)
    return res


def append_experiment(row, path=None):
    path = Path(path or RUNS / "experiments.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)
    cols = [c for c in ["name", "oof_f1", "ci_lo", "ci_hi", "fold_min", "fold_max", "ece", "time"] if c in df]
    print(f"\n-- leaderboard of OUR experiments ({path}) --")
    print(df[cols].sort_values("oof_f1", ascending=False).head(12).to_string(index=False))


# ----------------------------------------------------------------------------- io
def save_oof(out_dir, files, y, groups, folds, probs, classes):
    df = pd.DataFrame({"file": [str(f) for f in files], "label": [classes[i] for i in y], "y": y,
                       "group": groups, "fold": folds})
    for i, c in enumerate(classes):
        df[f"p_{c}"] = probs[:, i]
    df.to_csv(Path(out_dir) / "oof.csv", index=False)
    json.dump(classes, open(Path(out_dir) / "classes.json", "w"))


def save_test(out_dir, ids, files, status, probs, classes):
    df = pd.DataFrame({"id": ids, "file": [str(f) if f else "" for f in files], "status": status})
    for i, c in enumerate(classes):
        df[f"p_{c}"] = probs[:, i]
    df.to_csv(Path(out_dir) / "test_probs.csv", index=False)


def load_exp(exp_dir):
    exp_dir = Path(exp_dir)
    classes = json.load(open(exp_dir / "classes.json"))
    oof = pd.read_csv(exp_dir / "oof.csv")
    test = pd.read_csv(exp_dir / "test_probs.csv") if (exp_dir / "test_probs.csv").exists() else None
    return classes, oof, test


def probs_of(df, classes):
    return df[[f"p_{c}" for c in classes]].to_numpy(np.float64)


# ----------------------------------------------------------------------------- prediction set
def expected_ids(pred_dirs, sample_sub=None, id_col=None, label_col=None, id_format="name"):
    """IDs to predict: sample submission order if given, else every file in the
    prediction folders (val + test). Returns ids, files, id_col, label_col."""
    from common import FileIndex, ID_COL_GUESSES, LABEL_COL_GUESSES, guess_col
    indexes = [FileIndex(d) for d in pred_dirs]
    if sample_sub:
        ss = pd.read_csv(sample_sub, dtype=str, keep_default_na=False)
        id_col = id_col or guess_col(ss.columns, ID_COL_GUESSES) or ss.columns[0]
        label_col = label_col or guess_col(ss.columns, LABEL_COL_GUESSES, exclude=(id_col,)) or \
            ([c for c in ss.columns if c != id_col] or ["label"])[0]
        ids = ss[id_col].tolist()
        files = []
        for i in ids:
            hit = None
            for ix in indexes:
                hit = ix.find(i)
                if hit:
                    break
            files.append(hit)
        return ids, files, id_col, label_col
    ids, files = [], []
    for d, ix in zip(pred_dirs, indexes):
        for p in ix.files:
            files.append(p)
            ids.append(p.name if id_format == "name" else p.stem if id_format == "stem"
                       else str(p.relative_to(d)))
    return ids, files, id_col or "id", label_col or "label"


def write_submission(ids, probs, classes, out, id_col="id", label_col="label", label_as="name",
                     sample_sub=None, status=None):
    from check_submission import check
    pred = probs.argmax(1)
    labels = [str(p) if label_as == "index" else classes[p] for p in pred]
    pd.DataFrame({id_col: ids, label_col: labels}).to_csv(out, index=False)
    n_fb = sum(s != "ok" for s in status) if status is not None else 0
    print(f"[submission] wrote {out}: {len(ids)} rows ({n_fb} fallback)")
    allowed = [str(i) for i in range(len(classes))] if label_as == "index" else classes
    return check(out, sample_sub, allowed, None)


def predict_files(models_tfs, files, tta, device, prior, batch=32):
    """Average softmax over models (list of (model, tf)) and TTA views. Unreadable or
    missing files get `prior` and status FALLBACK. Never raises."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from common import load_image
    views = [(0, False), (1, False), (2, False), (3, False), (0, True), (1, True), (2, True), (3, True)][:max(1, tta)]
    probs = np.tile(np.asarray(prior, np.float32), (len(files), 1))
    status = ["FALLBACK no file"] * len(files)
    pool = ThreadPoolExecutor(8)
    for s in range(0, len(files), batch):
        idx = list(range(s, min(s + batch, len(files))))
        loaded = list(pool.map(lambda i: load_image(files[i]) if files[i] else (None, "no file"), idx))
        good = [(i, im) for i, (im, st) in zip(idx, loaded) if im is not None]
        for i, (im, st) in zip(idx, loaded):
            if im is None:
                status[i] = "FALLBACK " + st
        if not good:
            continue
        acc = np.zeros((len(good), probs.shape[1]), np.float32); n_ok = 0
        for model, tf in models_tfs:
            for dev in (device, torch.device("cpu")):
                try:
                    x = torch.stack([tf(im) for _, im in good])
                    with torch.no_grad():
                        out = 0
                        for k, fl in views:
                            v = torch.rot90(x, k, dims=(2, 3))
                            v = torch.flip(v, dims=(3,)) if fl else v
                            out = out + model.to(dev)(v.to(dev)).float().softmax(-1).cpu()
                    acc += (out / len(views)).numpy(); n_ok += 1
                    break
                except Exception as e:
                    print(f"[warn] inference failed on {dev}: {type(e).__name__}: {str(e)[:80]}")
            model.to(device)
        if n_ok:
            for j, (i, _) in enumerate(good):
                if np.isfinite(acc[j]).all():
                    probs[i], status[i] = acc[j] / n_ok, "ok"
    return probs, status
