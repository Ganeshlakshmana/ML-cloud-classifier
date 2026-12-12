"""Fine-tune a pretrained image model on sky images, robust to worst-case images.

    # folder-per-class
    python train.py --data data/train --model efficientnet_b0 --epochs 10
    # CSV labels
    python train.py --csv data/train.csv --img-dir data/images --model convnext_tiny
    # 5-minute baseline: freeze backbone, train only the last layer
    python train.py --data data/train --freeze --epochs 5
    # final model for submission: train on ALL labelled data (no validation)
    python train.py --data data/train --val-frac 0 --epochs <best epoch from before>

Validation is split by DAY (or time block) so near-identical neighbouring frames
never sit on both sides. Best checkpoint is chosen by macro-F1, not accuracy.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # unsupported MPS ops fall back to CPU

import argparse
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common import (build_transforms, create_model, discover_labeled, load_image, make_groups,
                    pick_device, seed_everything)


class ImgDS(Dataset):
    def __init__(self, paths, targets, tf):
        self.paths, self.targets, self.tf = [str(p) for p in paths], list(targets), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        for _ in range(10):  # an image that breaks mid-training is swapped, never crashes the run
            img, _ = load_image(self.paths[i])
            if img is not None:
                return self.tf(img), self.targets[i]
            i = random.randrange(len(self.paths))
        raise RuntimeError("10 unreadable images in a row - check the data folder")


def readable_filter(paths, labels, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        status = list(ex.map(lambda p: load_image(p)[1], paths))
    bad = [(p, s) for p, s in zip(paths, status) if s != "ok"]
    if bad:
        print(f"[warn] dropping {len(bad)} unreadable training images:")
        for p, s in bad[:10]:
            print(f"       {p}: {s}")
    keep = [i for i, s in enumerate(status) if s == "ok"]
    return keep


def split_indices(labels, groups, val_frac, seed, mode):
    if val_frac <= 0:
        return list(range(len(labels))), []
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    n_splits = max(2, round(1 / val_frac))
    y = np.array(labels)
    if mode == "random" or groups is None:
        it = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(y, y)
    else:
        it = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(y, y, groups)
    tr, va = next(iter(it))
    return tr.tolist(), va.tolist()


def evaluate(model, loader, device, n_classes):
    model.eval()
    preds, ys, probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            p = model(x.to(device)).float().softmax(-1).cpu()
            probs.append(p); preds.append(p.argmax(-1)); ys.append(y)
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    from sklearn.metrics import accuracy_score, f1_score
    return {"acc": accuracy_score(ys, preds),
            "macro_f1": f1_score(ys, preds, average="macro", labels=list(range(n_classes)), zero_division=0),
            "preds": preds, "ys": ys}


def save_confusion(ys, preds, classes, path):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(ys, preds, labels=list(range(len(classes))))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(classes), 0.8 + 0.6 * len(classes)))
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    except Exception as e:
        print(f"[warn] could not draw confusion matrix: {e}")
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="folder with one sub-folder per class (or image folder for --csv)")
    ap.add_argument("--csv", default=None, help="CSV with image id + label columns")
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--model", default="efficientnet_b0", help="any timm model name")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default 3e-4 (fine-tune) / 1e-3 (--freeze)")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--freeze", action="store_true", help="train only the classifier head (fast baseline)")
    ap.add_argument("--no-mask", action="store_true", help="disable fisheye circle mask")
    ap.add_argument("--mask-ratio", type=float, default=0.98)
    ap.add_argument("--no-crop", action="store_true", help="disable centre square crop")
    ap.add_argument("--no-robust", action="store_true", help="disable worst-case augmentations")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.2, help="0 = train on everything")
    ap.add_argument("--split", choices=["auto", "random"], default="auto", help="auto = by day/time block")
    ap.add_argument("--patience", type=int, default=4, help="early stop after N epochs w/o macro-F1 gain")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N images")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.data and not args.csv:
        ap.error("give --data (folder per class) or --csv + --img-dir")

    seed_everything(args.seed)
    device = pick_device(args.device)
    out = Path(args.out or f"runs/{args.model}{'_frozen' if args.freeze else ''}_{args.img_size}")
    out.mkdir(parents=True, exist_ok=True)

    paths, labels, df = discover_labeled(args.data, args.csv, args.img_dir, args.id_col, args.label_col)
    if args.limit:
        sel = sorted(random.sample(range(len(paths)), min(args.limit, len(paths))))
        paths, labels = [paths[i] for i in sel], [labels[i] for i in sel]
        df = df.iloc[sel].reset_index(drop=True) if df is not None else None
    keep = readable_filter(paths, labels)
    paths, labels = [paths[i] for i in keep], [labels[i] for i in keep]
    df = df.iloc[keep].reset_index(drop=True) if df is not None else None

    classes = sorted(set(labels))
    cidx = {c: i for i, c in enumerate(classes)}
    targets = [cidx[l] for l in labels]
    counts = Counter(targets)
    print(f"[info] {len(paths)} images, {len(classes)} classes: " +
          ", ".join(f"{c}={counts[i]}" for i, c in enumerate(classes)))

    groups, how = make_groups(paths, df)
    if args.split == "random":
        how = "RANDOM (optimistic: neighbouring frames leak!)"
    print(f"[info] validation split: {how}")
    tr_idx, va_idx = split_indices(targets, groups, args.val_frac, args.seed, args.split)
    print(f"[info] train {len(tr_idx)} / val {len(va_idx)}")
    for name, idx in (("train_split.csv", tr_idx), ("val_split.csv", va_idx)):
        with open(out / name, "w") as f:
            f.write("file,label\n" + "".join(f"\"{paths[i]}\",{labels[i]}\n" for i in idx))

    import timm
    try:
        model = create_model(args.model, len(classes), args.img_size, pretrained=True)
    except Exception as e:
        print(f"[WARN] pretrained weights unavailable ({type(e).__name__}: {e}) -> RANDOM init. "
              "Accuracy will be much worse; run download_weights.py while online.")
        model = create_model(args.model, len(classes), args.img_size, pretrained=False)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = list(cfg["mean"]), list(cfg["std"])
    if args.freeze:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    model.to(device)

    mask, crop = not args.no_mask, not args.no_crop
    tf_tr = build_transforms(args.img_size, mean, std, mask, args.mask_ratio, crop, train=True,
                             robust=not args.no_robust)
    tf_va = build_transforms(args.img_size, mean, std, mask, args.mask_ratio, crop, train=False)
    dl_kw = dict(batch_size=args.batch, num_workers=args.workers,
                 persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")
    dl_tr = DataLoader(ImgDS([paths[i] for i in tr_idx], [targets[i] for i in tr_idx], tf_tr),
                       shuffle=True, drop_last=len(tr_idx) > args.batch, **dl_kw)
    dl_va = DataLoader(ImgDS([paths[i] for i in va_idx], [targets[i] for i in va_idx], tf_va),
                       shuffle=False, **dl_kw) if va_idx else None

    cnt = np.array([max(1, sum(1 for i in tr_idx if targets[i] == k)) for k in range(len(classes))], float)
    w = None if args.no_class_weights else torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32)
    if w is not None:
        w = (w / w.mean()).to(device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)
    lr = args.lr or (1e-3 if args.freeze else 3e-4)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=args.wd)
    total = args.epochs * max(1, len(dl_tr)); warm = max(1, len(dl_tr) // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    meta = dict(model_name=args.model, classes=classes, img_size=args.img_size, mask=mask,
                mask_ratio=args.mask_ratio, crop=crop, mean=mean, std=std,
                class_counts=[int(counts[i]) for i in range(len(classes))], split=how)
    best, best_ep, history, bad_epochs = -1.0, -1, [], 0
    for ep in range(1, args.epochs + 1):
        model.train()
        if args.freeze:
            model.eval(); model.get_classifier().train()   # keep frozen BatchNorm stats fixed
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            run_loss += loss.item() * len(y); n += len(y)
        rec = {"epoch": ep, "train_loss": round(run_loss / max(n, 1), 4), "sec": round(time.time() - t0, 1)}
        if dl_va:
            ev = evaluate(model, dl_va, device, len(classes))
            rec.update(val_acc=round(ev["acc"], 4), val_macro_f1=round(ev["macro_f1"], 4))
            score = ev["macro_f1"] + 1e-3 * ev["acc"]
            if score > best:
                best, best_ep, bad_epochs = score, ep, 0
                torch.save({**meta, "state_dict": model.state_dict(), "epoch": ep}, out / "best.pt")
                save_confusion(ev["ys"], ev["preds"], classes, out / "confusion_matrix.png")
                best_ev = ev
            else:
                bad_epochs += 1
        history.append(rec)
        print(" ".join(f"{k}={v}" for k, v in rec.items()) + ("  *best*" if best_ep == ep else ""), flush=True)
        if dl_va and bad_epochs >= args.patience:
            print(f"[info] early stop: no macro-F1 gain for {args.patience} epochs")
            break
    if not dl_va:
        torch.save({**meta, "state_dict": model.state_dict(), "epoch": args.epochs}, out / "best.pt")
    json.dump(history, open(out / "history.json", "w"), indent=1)

    if dl_va:
        from sklearn.metrics import classification_report
        print(f"\n== Best epoch {best_ep}: per-class results on the day-split validation ==")
        print(classification_report(best_ev["ys"], best_ev["preds"], labels=list(range(len(classes))),
                                    target_names=classes, digits=3, zero_division=0))
        print(f"Re-train on everything for the final submission with:\n"
              f"  python train.py ... --val-frac 0 --epochs {best_ep}")
    print(f"\nSaved {out / 'best.pt'}" + (f" and {out / 'confusion_matrix.png'}" if dl_va else ""))


if __name__ == "__main__":
    main()
