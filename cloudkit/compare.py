"""Is B REALLY better than A, or is it noise? Paired day-bootstrap on the same images.

    python compare.py runs/cv_A runs/cv_B            # B vs A
    python compare.py runs/base runs/x runs/y runs/z  # each vs the first (baseline)

Verdict rule: REAL only if the 95% CI of the F1 difference excludes 0.
"""
import argparse
import sys

import numpy as np

from evalkit import f1, load_exp, paired_bootstrap, probs_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--metric", default="macro", choices=["macro", "weighted", "micro"])
    a = ap.parse_args()
    if len(a.exps) < 2:
        sys.exit("give at least two experiment folders")
    ca, oa, _ = load_exp(a.exps[0])
    print(f"baseline A = {a.exps[0]}")
    for e in a.exps[1:]:
        cb, ob, _ = load_exp(e)
        if cb != ca:
            print(f"  {e}: different class list, skipped"); continue
        m = oa.merge(ob, on="file", suffixes=("_a", "_b"))
        if len(m) < 0.9 * min(len(oa), len(ob)):
            print(f"  [warn] only {len(m)} shared images (different folds/subsets?)")
        y = m["y_a"].to_numpy()
        pa = m[[f"p_{c}_a" for c in ca]].to_numpy().argmax(1)
        pb = m[[f"p_{c}_b" for c in ca]].to_numpy().argmax(1)
        k = len(ca)
        fa, fb = f1(y, pa, k, a.metric), f1(y, pb, k, a.metric)
        d, lo, hi, pgt = paired_bootstrap(y, pa, pb, m["group_a"], k, a.metric)
        verdict = "REAL improvement" if lo > 0 else "REAL drop" if hi < 0 else "NOISE (CI includes 0)"
        print(f"\nB = {e}\n  A {a.metric}-F1 {fa:.4f}   B {fb:.4f}   delta {fb - fa:+.4f}  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]  P(B>A)={pgt:.2f}  ->  {verdict}")
        both_wrong = ((pa != y) & (pb != y)).mean()
        print(f"  disagreement {np.mean(pa != pb):.1%} of images, both wrong {both_wrong:.1%} "
              f"(low overlap of errors = good ensemble partners)")
        from sklearn.metrics import f1_score
        fa_c = f1_score(y, pa, average=None, labels=list(range(k)), zero_division=0)
        fb_c = f1_score(y, pb, average=None, labels=list(range(k)), zero_division=0)
        print("  per-class F1 delta: " + ", ".join(f"{c} {d_:+.3f}" for c, d_ in zip(ca, fb_c - fa_c)))


if __name__ == "__main__":
    main()
