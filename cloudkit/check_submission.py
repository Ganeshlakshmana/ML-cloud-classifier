"""Validate a submission file BEFORE uploading it.

    python check_submission.py submission.csv --sample-sub data/sample_submission.csv --ckpt runs/x/best.pt
    python check_submission.py submission.csv --test-dir data/test --classes clear,cumulus,overcast

Exit code 0 = PASS, 1 = FAIL.
"""
import argparse
import sys

import pandas as pd

from common import FileIndex, ID_COL_GUESSES, guess_col


def check(sub_path, sample_sub=None, allowed=None, test_dir=None):
    problems, warnings = [], []
    try:
        sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    except Exception as e:
        print(f"FAIL: cannot read {sub_path}: {e}")
        return False
    if sub.shape[1] < 2:
        problems.append(f"only {sub.shape[1]} column(s): {list(sub.columns)}")
    id_col = sub.columns[0]
    label_col = sub.columns[1] if sub.shape[1] > 1 else None

    if sub[id_col].duplicated().any():
        problems.append(f"{int(sub[id_col].duplicated().sum())} duplicate IDs, e.g. "
                        f"{sub[id_col][sub[id_col].duplicated()].head(3).tolist()}")
    if label_col is not None:
        empty = (sub[label_col].str.strip() == "").sum()
        if empty:
            problems.append(f"{int(empty)} empty labels")
        if allowed:
            bad = sorted(set(sub[label_col]) - set(map(str, allowed)))
            if bad:
                problems.append(f"labels not in the allowed set {list(allowed)}: {bad[:10]}")

    if sample_sub:
        ss = pd.read_csv(sample_sub, dtype=str, keep_default_na=False)
        if list(ss.columns) != list(sub.columns):
            problems.append(f"columns {list(sub.columns)} != sample {list(ss.columns)}")
        s_id = guess_col(ss.columns, ID_COL_GUESSES) or ss.columns[0]
        want, have = ss[s_id].tolist(), sub[id_col].tolist()
        if len(want) != len(have):
            problems.append(f"{len(have)} rows but sample has {len(want)}")
        missing, extra = set(want) - set(have), set(have) - set(want)
        if missing:
            problems.append(f"{len(missing)} IDs missing, e.g. {sorted(missing)[:5]}")
        if extra:
            problems.append(f"{len(extra)} unexpected IDs, e.g. {sorted(extra)[:5]}")
        if not missing and not extra and want != have:
            warnings.append("row order differs from sample submission (usually fine, but some graders care)")
        if label_col and s_id in ss.columns:
            s_lab = [c for c in ss.columns if c != s_id]
            if s_lab:
                sv = [v for v in ss[s_lab[0]].tolist() if v]
                hv = sub[label_col].tolist()
                if sv and hv and sv[0].lstrip("-").isdigit() != hv[0].lstrip("-").isdigit():
                    warnings.append(f"label type differs: sample has '{sv[0]}', you have '{hv[0]}'")
    elif test_dir:
        idx = FileIndex(test_dir)
        covered = {idx.find(i) for i in sub[id_col]}
        uncovered = [f for f in idx.files if f not in covered]
        if uncovered:
            problems.append(f"{len(uncovered)} test files have no row, e.g. {[str(u) for u in uncovered[:3]]}")

    print("\n== Submission check:", sub_path, "==")
    print(f"   rows={len(sub)} columns={list(sub.columns)}")
    if label_col:
        print("   label counts: " + ", ".join(f"{k}={v}" for k, v in sub[label_col].value_counts().items()))
    for w in warnings:
        print("   WARN:", w)
    for p in problems:
        print("   FAIL:", p)
    print("   RESULT:", "PASS - safe to upload" if not problems else "FAIL - fix before uploading")
    return not problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--sample-sub", default=None)
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--classes", default=None, help="comma-separated allowed labels")
    ap.add_argument("--ckpt", default=None, help="read allowed labels from a checkpoint")
    a = ap.parse_args()
    allowed = a.classes.split(",") if a.classes else None
    if a.ckpt:
        import torch
        allowed = torch.load(a.ckpt, map_location="cpu", weights_only=False)["classes"]
    sys.exit(0 if check(a.submission, a.sample_sub, allowed, a.test_dir) else 1)


if __name__ == "__main__":
    main()
