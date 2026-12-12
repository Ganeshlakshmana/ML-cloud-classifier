"""Pseudo-labels from confident val/test predictions (ONLY if organisers allow using
unlabeled val/test images). Feed to cv.py --extra-csv; they go into training folds only.

    python pseudo.py runs/ens_best --thr 0.9
    python cv.py ... --extra-csv runs/pseudo_ens_best.csv

Caveat (say it in the pitch): the labels come from models that saw all training folds,
so the OOF gain is slightly optimistic. Confirm with ONE public-leaderboard upload.
"""
import argparse
from pathlib import Path

import numpy as np

from evalkit import RUNS, load_exp, probs_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--max-ratio", type=float, default=2.0,
                    help="cap each class at max_ratio x the median per-class count (no class flood)")
    a = ap.parse_args()
    classes, oof, test = load_exp(a.exp)
    if test is None:
        raise SystemExit("experiment has no test_probs.csv (run it with --pred-dir)")
    P = probs_of(test, classes)
    ok = (test["status"] == "ok").to_numpy()
    conf, pred = P.max(1), P.argmax(1)
    sel = ok & (conf >= a.thr)
    counts = np.bincount(pred[sel], minlength=len(classes))
    cap = int(max(1, np.median(counts[counts > 0]) * a.max_ratio)) if counts.any() else 0
    keep = []
    for c in range(len(classes)):
        idx = np.where(sel & (pred == c))[0]
        keep += list(idx[np.argsort(-conf[idx])][:cap])
    out = test.iloc[keep][["file"]].copy()
    out["label"] = [classes[pred[i]] for i in keep]
    out["conf"] = conf[keep].round(4)
    path = RUNS / f"pseudo_{Path(a.exp).name}.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)}/{ok.sum()} val/test images with confidence >= {a.thr} (cap {cap}/class):")
    print(out["label"].value_counts().to_string())
    print(f"-> {path}\n   python cv.py ... --extra-csv {path}")


if __name__ == "__main__":
    main()
