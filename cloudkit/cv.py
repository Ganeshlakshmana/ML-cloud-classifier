"""Grouped K-fold fine-tuning: an honest score for every image (out-of-fold), fold
models averaged for val/test, everything logged to runs/experiments.csv.

    # screening (fast): 3 of 5 folds, 1 seed
    python cv.py --data DATA/train --pred-dir DATA/val --pred-dir DATA/test --model efficientnet_b0 \
                 --epochs 6 --only-folds 0,1,2
    # finalist: all 5 folds, 2 seeds
    python cv.py ... --model convnext_tiny --img-size 288 --epochs 10 --seeds 0,1
    # + pseudo labels (training folds only, never in validation)
    python cv.py ... --extra-csv runs/pseudo.csv

Design choices (all against fooling ourselves):
  * folds are FIXED for all experiments (runs/folds_5.csv) -> compare.py can pair them
  * no early stopping on the validation fold by default (--select last): the OOF score
    is not cherry-picked. Cosine LR makes the last epoch the intended one.
  * per-epoch train/val curves saved -> overfitting is visible (curves.png)
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import (build_transforms, create_model, discover_labeled, make_groups, pick_device,
                    seed_everything)
from evalkit import (RUNS, expected_ids, f1, full_report, get_folds, predict_files, save_oof, save_test,
                     write_submission)
from train import ImgDS, readable_filter


def fit_fold(a, tr_paths, tr_y, va_paths, va_y, n_cls, device, seed, log):
    import timm
    seed_everything(seed)
    model = create_model(a.model, n_cls, a.img_size, pretrained=True)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = list(cfg["mean"]), list(cfg["std"])
    mask, crop = not a.no_mask, not a.no_crop
    tf_tr = build_transforms(a.img_size, mean, std, mask, 0.98, crop, train=True, robust=not a.no_robust,
                             clean=a.clean, aug=a.aug, zoom=a.zoom)
    tf_va = build_transforms(a.img_size, mean, std, mask, 0.98, crop, train=False, clean=a.clean, zoom=a.zoom)
    model.to(device)
    kw = dict(batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0)
    dl_tr = DataLoader(ImgDS(tr_paths, tr_y, tf_tr), shuffle=True, drop_last=len(tr_y) > a.batch, **kw)
    dl_va = DataLoader(ImgDS(va_paths, va_y, tf_va), shuffle=False, **kw)
    cnt = np.bincount(tr_y, minlength=n_cls).astype(float) + 1
    w = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32); w = (w / w.mean()).to(device)
    crit = nn.CrossEntropyLoss(weight=None if a.no_class_weights else w, label_smoothing=a.label_smoothing)
    mix = None
    if a.mixup:   # blend pairs of skies + their (smoothed) labels: regularises, fits mixed-cloud scenes
        from timm.data import Mixup
        from timm.loss import SoftTargetCrossEntropy
        mix = Mixup(mixup_alpha=a.mixup, cutmix_alpha=0.0, prob=a.mixup_prob,
                    label_smoothing=a.label_smoothing, num_classes=n_cls)
        crit_mix = SoftTargetCrossEntropy()
    if a.layer_decay:   # differential LR: head at a.lr, each earlier block x layer_decay (timm grouping)
        from timm.optim import create_optimizer_v2
        opt = create_optimizer_v2(model, opt="adamw", lr=a.lr, weight_decay=a.wd, layer_decay=a.layer_decay)
        for g in opt.param_groups:
            g["lr"] = a.lr * g.get("lr_scale", 1.0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(dl_tr); warm = max(1, len(dl_tr) // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, best_state = -1, None
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tl, n, correct = 0.0, 0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            if mix is not None and len(y) % 2 == 0:
                xm, ym = mix(x, y); out = model(xm); loss = crit_mix(out, ym)
            else:
                out = model(x); loss = crit(out, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(y); n += len(y); correct += (out.argmax(1) == y).sum().item()
        model.eval(); vp = []
        with torch.no_grad():
            for x, _ in dl_va:
                vp.append(model(x.to(device)).float().softmax(-1).cpu())
        vp = torch.cat(vp).numpy()
        vf1 = f1(np.array(va_y), vp.argmax(1), n_cls, a.metric)
        log.append(dict(epoch=ep, train_loss=tl / max(n, 1), train_acc=correct / max(n, 1), val_f1=vf1))
        print(f"    ep{ep:02d} loss={tl / max(n, 1):.3f} train_acc={correct / max(n, 1):.3f} "
              f"val_{a.metric}F1={vf1:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if a.select == "best" and vf1 > best:
            best, best_state = vf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    meta = dict(model_name=a.model, img_size=a.img_size, mask=mask, mask_ratio=0.98, crop=crop, mean=mean, std=std,
                clean=a.clean, aug=a.aug, zoom=a.zoom)
    return model, tf_va, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--csv"); ap.add_argument("--img-dir")
    ap.add_argument("--id-col"); ap.add_argument("--label-col")
    ap.add_argument("--pred-dir", action="append", default=[])
    ap.add_argument("--sample-sub"); ap.add_argument("--sub-id-col"); ap.add_argument("--sub-label-col")
    ap.add_argument("--label-as", choices=["name", "index"], default="name")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-mask", action="store_true"); ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--no-robust", action="store_true"); ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-folds", default=None, help="e.g. 0,1,2 for fast screening")
    ap.add_argument("--seeds", default="0", help="e.g. 0,1")
    ap.add_argument("--select", choices=["last", "best"], default="last")
    ap.add_argument("--extra-csv", default=None, help="pseudo labels file,label: added to TRAIN folds only")
    ap.add_argument("--drop-csv", default=None, help="column 'file' (e.g. explain.py drop_candidates.csv): removed "
                    "from TRAIN folds only, still scored in OOF so the comparison stays fair")
    ap.add_argument("--metric", default="macro", choices=["macro", "weighted", "micro"])
    ap.add_argument("--tta", type=int, default=4)
    ap.add_argument("--clean", default=None, help="obstruction mask png (skyprep.SkyClean)")
    ap.add_argument("--aug", default=None, choices=["robust", "none", "sky"], help="augmentation set")
    ap.add_argument("--tag", default="", help="suffix for the run name")
    ap.add_argument("--mixup", type=float, default=None, help="mixup alpha, e.g. 0.2 (soft-target loss, no class weights)")
    ap.add_argument("--mixup-prob", type=float, default=0.8)
    ap.add_argument("--layer-decay", type=float, default=None, help="layer-wise LR decay (differential LR), e.g. 0.85")
    ap.add_argument("--zoom", type=float, default=None, help="zenith zoom: keep this central fraction of the disc (e.g. 0.62)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-models", action="store_true", default=True)
    ap.add_argument("--device"); ap.add_argument("--name"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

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
    run_folds = [int(f) for f in a.only_folds.split(",")] if a.only_folds else list(range(a.folds))
    seeds = [int(s) for s in a.seeds.split(",")]
    extra_p, extra_y = [], []
    if a.extra_csv:
        ex = pd.read_csv(a.extra_csv)
        ex = ex[ex["label"].astype(str).isin(cidx)]
        extra_p, extra_y = ex["file"].tolist(), [cidx[str(l)] for l in ex["label"]]
        print(f"[pseudo] +{len(extra_p)} pseudo-labelled images in every training fold (never in validation)")
    drop = set()
    if a.drop_csv:
        drop = {str(Path(f)) for f in pd.read_csv(a.drop_csv)["file"]}
        print(f"[drop] {sum(str(p) in drop for p in paths)} suspected-mislabelled images left out of TRAINING folds")

    tag = f"{a.model}_{a.img_size}_e{a.epochs}" + ("_nomask" if a.no_mask else "") + \
          ("_norobust" if a.no_robust else "") + ("_pseudo" if a.extra_csv else "") + ("_dropnoisy" if a.drop_csv else "") + \
          ("_sky" if a.clean else "") + (f"_zoom{a.zoom}" if a.zoom else "") + (f"_ld{a.layer_decay}_lr{a.lr:g}" if a.layer_decay else "") + (f"_mix{a.mixup:g}" if a.mixup else "") + (f"_aug{a.aug}" if a.aug else "") + (f"_{a.tag}" if a.tag else "") + \
          (f"_f{''.join(map(str, run_folds))}" if a.only_folds else "") + (f"_s{len(seeds)}" if len(seeds) > 1 else "")
    name = a.name or f"cv_{tag}"
    out = RUNS / name; out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)

    ids, pfiles, id_col, label_col = expected_ids(a.pred_dir, a.sample_sub, a.sub_id_col, a.sub_label_col) \
        if a.pred_dir else ([], [], "id", "label")
    prior = np.bincount(y, minlength=len(classes)) / len(y)
    oof_seeds = {s: np.full((len(y), len(classes)), np.nan) for s in seeds}
    test_acc, n_models, curves = np.zeros((len(pfiles), len(classes))), 0, []
    test_status = None
    t_start = time.time()
    for s in seeds:
        for f in run_folds:
            tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
            if drop:
                tr = np.array([i for i in tr if str(paths[i]) not in drop])
            print(f"\n[seed {s} | fold {f}] train {len(tr)} (+{len(extra_p)} pseudo) / val {len(va)}  "
                  f"elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)
            log = []
            model, tf_va, meta = fit_fold(a, [paths[i] for i in tr] + extra_p, [int(y[i]) for i in tr] + extra_y,
                                          [paths[i] for i in va], [int(y[i]) for i in va],
                                          len(classes), device, s, log)
            curves += [dict(seed=s, fold=f, **r) for r in log]
            model.eval()
            vp, _ = predict_files([(model, tf_va)], [paths[i] for i in va], a.tta, device, prior)
            oof_seeds[s][va] = vp
            print(f"  fold {f} OOF {a.metric}-F1 (TTA {a.tta}) = {f1(y[va], vp.argmax(1), len(classes), a.metric):.4f}")
            if len(pfiles):
                tp, test_status = predict_files([(model, tf_va)], pfiles, a.tta, device, prior)
                test_acc += tp; n_models += 1
            if a.save_models:
                torch.save({**meta, "classes": classes, "class_counts": np.bincount(y, minlength=len(classes)).tolist(),
                            "state_dict": model.state_dict(), "fold": f, "seed": s, "split": how,
                            "epoch": a.epochs}, out / f"model_s{s}_f{f}.pt")
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
    pd.DataFrame(curves).to_csv(out / "curves.csv", index=False)
    plot_curves(pd.DataFrame(curves), out / "curves.png")

    sel = np.isin(folds, run_folds)
    oof = np.nanmean(np.stack([oof_seeds[s] for s in seeds]), 0)
    save_oof(out, [paths[i] for i in np.where(sel)[0]], y[sel], np.asarray(groups)[sel], folds[sel], oof[sel], classes)
    full_report(name, y[sel], oof[sel], np.asarray(groups)[sel], folds[sel], classes, out, a.metric,
                extra=dict(model=a.model, img=a.img_size, epochs=a.epochs, folds=",".join(map(str, run_folds)),
                           seeds=a.seeds, minutes=round((time.time() - t_start) / 60, 1),
                           pseudo=bool(a.extra_csv), mask=not a.no_mask, robust=not a.no_robust),
                seed_probs=[oof_seeds[s][sel] for s in seeds] if len(seeds) > 1 else None)
    if len(pfiles):
        P = test_acc / max(n_models, 1)
        save_test(out, ids, pfiles, test_status, P, classes)
        write_submission(ids, P, classes, out / "submission.csv", id_col, label_col, a.label_as, a.sample_sub, test_status)
        print(f"\nUpload candidate: {out / 'submission.csv'}  (average of {n_models} fold models, TTA {a.tta})")
    print(f"Overfitting check: {out / 'curves.png'}   calibration: {out / 'calibration.png'}")


def plot_curves(df, path):
    if df.empty:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for (s, f), g in df.groupby(["seed", "fold"]):
        ax[0].plot(g.epoch, g.train_loss, alpha=.6, label=f"s{s}f{f}")
        ax[1].plot(g.epoch, g.train_acc, "--", alpha=.4, color="gray")
        ax[1].plot(g.epoch, g.val_f1, alpha=.8, label=f"s{s}f{f}")
    ax[0].set_title("train loss"); ax[1].set_title("val F1 (solid) vs train acc (dashed): gap = overfitting")
    ax[1].legend(fontsize=6, ncol=2); [x.set_xlabel("epoch") for x in ax]
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
