"""E1: frozen pretrained features + logistic regression. A trustworthy floor score
in minutes, and the FIRST upload (checks the submission format early).

    python probe.py --data DATA/train --pred-dir DATA/val --pred-dir DATA/test \
                    --sample-sub DATA/sample_submission.csv
    python probe.py ... --model convnext_tiny          # other backbone
    python probe.py ... --tta 4                         # rotation-averaged features (slower, steadier)

Features are cached in runs/feats/ (shift.py reuses them for adversarial validation).
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import time
from pathlib import Path

import numpy as np

from common import build_transforms, create_model, discover_labeled, load_image, make_groups, pick_device
from evalkit import RUNS, expected_ids, full_report, get_folds, save_oof, save_test, write_submission


def extract(model, tf, files, device, tta=1, batch=64):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    feats, ok = None, np.zeros(len(files), bool)
    pool = ThreadPoolExecutor(8)
    for s in range(0, len(files), batch):
        idx = list(range(s, min(s + batch, len(files))))
        loaded = list(pool.map(lambda i: load_image(files[i])[0] if files[i] else None, idx))
        good = [(i, im) for i, im in zip(idx, loaded) if im is not None]
        if not good:
            continue
        x = torch.stack([tf(im) for _, im in good]).to(device)
        with torch.no_grad():
            f = 0
            for k in range(max(1, tta)):
                f = f + model(torch.rot90(x, k, dims=(2, 3))).float().cpu().numpy()
            f = f / max(1, tta)
        if feats is None:
            feats = np.full((len(files), f.shape[1]), np.nan, np.float32)
        for j, (i, _) in enumerate(good):
            feats[i] = f[j]; ok[i] = True
        if (s // batch) % 20 == 0:
            print(f"  features {min(s + batch, len(files))}/{len(files)}", flush=True)
    return feats, ok


def _file_hash(path, n=6):
    """content hash so a changed mask invalidates cached features (the name alone would not)"""
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:n]


def get_features(model_name, img_size, mask, crop, train_files, pred_files, device, tta=1, clean=None, pool=None, zoom=None):
    import timm
    key = f"{model_name}_{img_size}_m{int(mask)}_c{int(crop)}_t{tta}" + (f"_clean{_file_hash(clean)}" if clean else "") + (f"_{pool}" if pool else "") + (f"_zoom{zoom}" if zoom else "")
    cache = RUNS / "feats" / f"{key}.npz"
    tr = [str(p) for p in train_files]; pr = [str(p) if p else "" for p in pred_files]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["train_files"]) == tr and list(z["pred_files"]) == pr:
            print(f"[feats] cached {cache}")
            return z["Xtr"], z["oktr"], z["Xpr"], z["okpr"], key
    model = create_model(model_name, 0, img_size, pretrained=True, **({'global_pool': pool, 'fc_norm': False} if pool == 'avg' else {'global_pool': pool} if pool else {})).eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    tf = build_transforms(img_size, list(cfg["mean"]), list(cfg["std"]), mask, 0.98, crop, train=False, clean=clean, zoom=zoom)
    t0 = time.time()
    Xtr, oktr = extract(model, tf, tr, device, tta)
    Xpr, okpr = extract(model, tf, [p or None for p in pr], device, tta) if pr else (np.zeros((0, Xtr.shape[1])), np.zeros(0, bool))
    if Xpr is None:
        Xpr = np.full((len(pr), Xtr.shape[1]), np.nan, np.float32)
    print(f"[feats] {len(tr) + len(pr)} images in {time.time() - t0:.0f}s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, Xtr=Xtr, oktr=oktr, Xpr=Xpr, okpr=okpr, train_files=np.array(tr), pred_files=np.array(pr))
    return Xtr, oktr, Xpr, okpr, key


def make_clf(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--csv"); ap.add_argument("--img-dir")
    ap.add_argument("--id-col"); ap.add_argument("--label-col")
    ap.add_argument("--pred-dir", action="append", default=[], help="val and/or test image folders")
    ap.add_argument("--sample-sub"); ap.add_argument("--sub-id-col"); ap.add_argument("--sub-label-col")
    ap.add_argument("--label-as", choices=["name", "index"], default="name")
    ap.add_argument("--model", default="vit_small_patch14_dinov2")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--no-mask", action="store_true"); ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--metric", default="macro", choices=["macro", "weighted", "micro"])
    ap.add_argument("--C", type=float, default=0.5)
    ap.add_argument("--device"); ap.add_argument("--name")
    ap.add_argument("--clean", default=None, help="obstruction mask png (skyprep.SkyClean)")
    ap.add_argument("--zoom", type=float, default=None, help="zenith zoom fraction (skyprep.ZenithZoom)")
    ap.add_argument("--pool", default=None, help="timm global_pool, e.g. avg (mean of patch tokens) / token")
    a = ap.parse_args()

    from train import readable_filter
    device = pick_device(a.device)
    paths, labels, df = discover_labeled(a.data, a.csv, a.img_dir, a.id_col, a.label_col)
    keep = readable_filter(paths, labels)
    paths, labels = [paths[i] for i in keep], [labels[i] for i in keep]
    df = df.iloc[keep].reset_index(drop=True) if df is not None else None
    classes = sorted(set(labels)); cidx = {c: i for i, c in enumerate(classes)}
    y = np.array([cidx[l] for l in labels])
    groups, how = make_groups(paths, df)
    print(f"[split] {how}")
    folds = get_folds(paths, labels, groups, a.folds)

    ids, pfiles, id_col, label_col = expected_ids(a.pred_dir, a.sample_sub, a.sub_id_col, a.sub_label_col) \
        if a.pred_dir else ([], [], "id", "label")
    mask, crop = not a.no_mask, not a.no_crop
    Xtr, oktr, Xpr, okpr, key = get_features(a.model, a.img_size, mask, crop, paths, pfiles, device, a.tta, clean=a.clean, pool=a.pool, zoom=a.zoom)
    name = a.name or f"probe_{key}"
    out = RUNS / name; out.mkdir(parents=True, exist_ok=True)

    oof = np.zeros((len(y), len(classes)))
    for f in range(a.folds):
        tr, va = folds != f, folds == f
        clf = make_clf(a.C).fit(Xtr[tr], y[tr])
        p = np.zeros((va.sum(), len(classes)))
        p[:, clf.classes_] = clf.predict_proba(Xtr[va])
        oof[va] = p
    save_oof(out, paths, y, groups, folds, oof, classes)
    full_report(name, y, oof, groups, folds, classes, out, a.metric,
                extra=dict(model=a.model, img=a.img_size, kind="frozen+logreg", folds=a.folds))

    if len(pfiles):
        prior = np.bincount(y, minlength=len(classes)) / len(y)
        clf = make_clf(a.C).fit(Xtr, y)
        P = np.tile(prior, (len(pfiles), 1))
        good = okpr & np.isfinite(Xpr).all(1)
        if good.any():
            P[good] = 0
            P[np.ix_(good, clf.classes_)] = clf.predict_proba(Xpr[good])
        status = ["ok" if g else "FALLBACK unreadable/missing" for g in good]
        save_test(out, ids, pfiles, status, P, classes)
        write_submission(ids, P, classes, out / "submission.csv", id_col, label_col, a.label_as, a.sample_sub, status)
        print(f"\nUpload candidate: {out / 'submission.csv'}  (log it: python log_submission.py {out / 'submission.csv'})")


if __name__ == "__main__":
    main()
