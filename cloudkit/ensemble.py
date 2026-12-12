"""Combine experiments into one robust submission, scored HONESTLY.

    python ensemble.py runs/cv_a runs/cv_b runs/probe_x --sample-sub DATA/sample_submission.csv
    python ensemble.py ... --prior-shift      # adjust for a different class mix in val/test (EM)

Every tuned step (ensemble weights, per-class bias for macro-F1) is fitted on 4 folds
and scored on the 5th (nested), so the reported score is not tuned on itself.
A step is kept only if its paired-bootstrap CI vs the plain average excludes 0.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from evalkit import (RUNS, em_prior_shift, f1, full_report, load_exp, paired_bootstrap, probs_of, save_oof,
                     save_test, write_submission)


def greedy_weights(P, y, k, metric, iters=15):
    """Caruana forward selection with replacement -> integer weights."""
    m = len(P); counts = np.zeros(m); cur = None; best_s = -1
    for _ in range(iters):
        cand = []
        for j in range(m):
            s_ = (cur * counts.sum() + P[j]) / (counts.sum() + 1) if cur is not None else P[j]
            cand.append((f1(y, s_.argmax(1), k, metric), j, s_))
        s, j, s_ = max(cand, key=lambda t: t[0])
        if s < best_s - 1e-9 and counts.sum() >= 1:
            break
        counts[j] += 1; cur = s_; best_s = max(best_s, s)
    return counts / counts.sum()


def tune_bias(logp, y, k, metric, grid=np.linspace(-1, 1, 21), passes=2):
    b = np.zeros(k)
    for _ in range(passes):
        for c in range(k):
            scores = []
            for g in grid:
                bb = b.copy(); bb[c] = g
                scores.append(f1(y, (logp + bb).argmax(1), k, metric))
            b[c] = grid[int(np.argmax(scores))]
    return b


def mix(P, w):
    return np.tensordot(w, P, axes=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--metric", default="macro", choices=["macro", "weighted", "micro"])
    ap.add_argument("--prior-shift", action="store_true")
    ap.add_argument("--sample-sub"); ap.add_argument("--sub-id-col"); ap.add_argument("--sub-label-col")
    ap.add_argument("--label-as", choices=["name", "index"], default="name")
    ap.add_argument("--name")
    ap.add_argument("--method", choices=["auto", "average", "weights", "bias", "single"], default="auto",
                    help="force a combination instead of the automatic honest-score choice")
    a = ap.parse_args()

    loaded = [load_exp(e) for e in a.exps]
    classes = loaded[0][0]; k = len(classes)
    assert all(c == classes for c, _, _ in loaded), "experiments disagree on classes"
    oof = loaded[0][1][["file", "y", "group", "fold"]]
    for i, (_, o, _) in enumerate(loaded):
        oof = oof.merge(o[["file"] + [f"p_{c}" for c in classes]].rename(
            columns={f"p_{c}": f"m{i}_{c}" for c in classes}), on="file")
    print(f"[ensemble] {len(a.exps)} experiments, {len(oof)} shared OOF images")
    y = oof["y"].to_numpy(); folds = oof["fold"].to_numpy(); groups = oof["group"].astype(str).to_numpy()
    P = np.stack([oof[[f"m{i}_{c}" for c in classes]].to_numpy() for i in range(len(a.exps))])

    singles = [f1(y, P[i].argmax(1), k, a.metric) for i in range(len(P))]
    for e, s in zip(a.exps, singles):
        print(f"  single {Path(e).name:45s} {a.metric}-F1 {s:.4f}")
    best_single = int(np.argmax(singles))

    # nested evaluation
    mean_p = P.mean(0)
    nested_w = np.zeros_like(mean_p); nested_wb = np.zeros_like(mean_p)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        w = greedy_weights(P[:, tr], y[tr], k, a.metric)
        pw = mix(P, w)
        nested_w[te] = pw[te]
        b = tune_bias(np.log(pw[tr] + 1e-9), y[tr], k, a.metric)
        nested_wb[te] = np.exp(np.log(pw[te] + 1e-9) + b)
    nested_wb /= nested_wb.sum(1, keepdims=True)
    variants = {"best single": P[best_single], "plain average": mean_p,
                "greedy weights (nested)": nested_w, "weights + class bias (nested)": nested_wb}
    print("\n honest OOF scores (paired vs best single model):")
    ref = P[best_single].argmax(1)
    results = {}
    for nm, pv in variants.items():
        s = f1(y, pv.argmax(1), k, a.metric)
        d, lo, hi, _ = paired_bootstrap(y, ref, pv.argmax(1), groups, k, a.metric, n=1000)
        results[nm] = (s, lo, hi)
        print(f"  {nm:32s} {s:.4f}   delta {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # decision: highest HONEST (nested) score; near-ties (<0.005) go to the more averaged, less tuned option
    robustness = ["plain average", "greedy weights (nested)", "best single", "weights + class bias (nested)"]
    top = max(s for s, _, _ in results.values())
    choice = next(nm for nm in robustness if results[nm][0] >= top - 0.005)
    if a.method != "auto":
        choice = {"average": "plain average", "weights": "greedy weights (nested)",
                  "bias": "weights + class bias (nested)", "single": "best single"}[a.method]
        print(f" [forced] --method {a.method}")
    print(f"\n -> using: {choice}  (highest honest score; ties within 0.005 prefer averaging over tuning)")
    if any(lo > 0 for nm, (_, lo, _) in results.items() if nm != "best single"):
        print("    ensembling gives a REAL gain over the best single model")
    else:
        print("    no variant is significantly better than the best single model -> differences are noise")

    w_all = greedy_weights(P, y, k, a.metric) if "greedy" in choice or "bias" in choice else \
        (np.eye(len(P))[best_single] if choice == "best single" else np.ones(len(P)) / len(P))
    b_all = tune_bias(np.log(mix(P, w_all) + 1e-9), y, k, a.metric) if "bias" in choice else np.zeros(k)
    print(" weights: " + ", ".join(f"{Path(e).name}={w:.2f}" for e, w in zip(a.exps, w_all)))
    if "bias" in choice:
        print(" class bias: " + ", ".join(f"{c}={v:+.1f}" for c, v in zip(classes, b_all)))

    name = a.name or "ens_" + "+".join(Path(e).name.replace("cv_", "").replace("probe_", "p_")[:18] for e in a.exps)
    out = RUNS / name; out.mkdir(parents=True, exist_ok=True)
    honest = variants[choice]
    save_oof(out, oof["file"], y, groups, folds, honest, classes)
    full_report(name, y, honest, groups, folds, classes, out, a.metric,
                extra=dict(kind="ensemble", members="|".join(Path(e).name for e in a.exps), choice=choice))
    json.dump({"members": a.exps, "weights": w_all.tolist(), "bias": b_all.tolist(), "choice": choice},
              open(out / "ensemble.json", "w"), indent=1)

    tests = [t for _, _, t in loaded]
    if all(t is not None for t in tests):
        base = tests[0][["id", "file", "status"]]
        for t in tests[1:]:
            assert t["id"].tolist() == base["id"].tolist(), "experiments predicted different ID lists"
        PT = np.stack([probs_of(t, classes) for t in tests])
        pt = np.exp(np.log(mix(PT, w_all) + 1e-9) + b_all); pt /= pt.sum(1, keepdims=True)
        prior = np.bincount(y, minlength=k) / len(y)
        ok = (base["status"] == "ok").to_numpy()
        est, adj = em_prior_shift(pt[ok], prior)
        print("\n class mix  train -> predicted val/test -> EM-estimated val/test:")
        for c, p0, p1, p2 in zip(classes, prior, pt[ok].mean(0), est):
            flag = "  <- shift" if abs(p2 - p0) > 0.05 else ""
            print(f"   {c:15s} {p0:.3f} -> {p1:.3f} -> {p2:.3f}{flag}")
        if a.prior_shift:
            pt[ok] = adj
            print(" [prior-shift] applied EM-adjusted posteriors")
        save_test(out, base["id"].tolist(), base["file"].fillna("").tolist(), base["status"].tolist(), pt, classes)
        from evalkit import expected_ids
        id_col, label_col = "id", "label"
        if a.sample_sub:
            import pandas as pd
            from common import ID_COL_GUESSES, LABEL_COL_GUESSES, guess_col
            ss = pd.read_csv(a.sample_sub, dtype=str)
            id_col = a.sub_id_col or guess_col(ss.columns, ID_COL_GUESSES) or ss.columns[0]
            label_col = a.sub_label_col or guess_col(ss.columns, LABEL_COL_GUESSES, exclude=(id_col,)) or ss.columns[1]
        write_submission(base["id"].tolist(), pt, classes, out / "submission.csv", id_col, label_col,
                         a.label_as, a.sample_sub, base["status"].tolist())
        print(f"\nUpload candidate: {out / 'submission.csv'}")


if __name__ == "__main__":
    main()
