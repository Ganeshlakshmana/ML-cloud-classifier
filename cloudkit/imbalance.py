"""Class-imbalance audit on out-of-fold predictions (honest: every correction is tuned on the OTHER folds).

    python imbalance.py runs/A [runs/B ...]

For each run: per-class precision / recall / over-prediction ratio (pred/true > 1 = false-positive magnet),
then three corrections compared with paired group bootstrap against the model as trained:
  * logit adjustment (Menon et al., ICLR 2021): log p - tau * log prior, tau picked on the other folds
  * per-class bias (coordinate ascent on macro-F1, other folds)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

TAUS = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25]  # <0 undoes over-weighting


def mf1(y, p):
    return f1_score(y, p, average="macro")


def nested(P, y, folds, fit):
    out = np.zeros(len(y), int)
    for f in np.unique(folds):
        tr = folds != f
        out[~tr] = fit(P[tr], y[tr])(P[~tr])
    return out


def fit_logit_adjust(P, y):
    prior = np.bincount(y, minlength=P.shape[1]) / len(y)
    L = np.log(P + 1e-9)
    tau = max(TAUS, key=lambda t: mf1(y, (L - t * np.log(prior)).argmax(1)))
    return lambda Q: (np.log(Q + 1e-9) - tau * np.log(prior)).argmax(1)


def fit_bias(P, y, grid=np.linspace(-1.5, 1.5, 31)):
    L = np.log(P + 1e-9); b = np.zeros(P.shape[1])
    for _ in range(2):
        for c in range(P.shape[1]):
            scores = []
            for g in grid:
                bb = b.copy(); bb[c] = g; scores.append(mf1(y, (L + bb).argmax(1)))
            b[c] = grid[int(np.argmax(scores))]
    return lambda Q: (np.log(Q + 1e-9) + b).argmax(1)


def boot(y, a, b, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}; d = []
    for _ in range(n):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        d.append(mf1(y[s], b[s]) - mf1(y[s], a[s]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return lo, hi, "REAL gain" if lo > 0 else "REAL drop" if hi < 0 else "noise"


def main():
    for run in sys.argv[1:]:
        o = pd.read_csv(Path(run) / "oof.csv"); P = o.filter(like="p_").to_numpy(); y = o.y.to_numpy()
        folds, groups = o.fold.to_numpy(), o.group.astype(str).to_numpy()
        a = P.argmax(1)
        pr, rc, f, _ = precision_recall_fscore_support(y, a, labels=range(P.shape[1]), zero_division=0)
        print(f"\n== {run}   macro-F1 as trained {mf1(y, a):.4f}")
        print("   class    n   pred  ratio  precision  recall    F1")
        for c in range(P.shape[1]):
            flag = "  <- false-positive magnet" if np.sum(a == c) / np.sum(y == c) > 1.15 else ""
            print(f"   {c:>5} {np.sum(y == c):4d} {np.sum(a == c):5d}  {np.sum(a == c) / np.sum(y == c):5.2f}   "
                  f"{pr[c]:.3f}    {rc[c]:.3f}  {f[c]:.3f}{flag}")
        for name, fit in [("logit adjustment", fit_logit_adjust), ("per-class bias", fit_bias)]:
            b = nested(P, y, folds, fit); lo, hi, v = boot(y, a, b, groups)
            print(f"   {name:17s} {mf1(y, b):.4f}  delta {mf1(y, b) - mf1(y, a):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  {v}")


if __name__ == "__main__":
    main()
