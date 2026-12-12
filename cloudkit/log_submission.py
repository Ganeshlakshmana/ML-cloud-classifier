"""Upload log that guards the "best of the LAST 10 submissions" rule.

    python log_submission.py runs/cv_x/submission.csv --note "convnext 288"   # BEFORE uploading
    python log_submission.py --lb 4 0.812     # after upload: public LB score of submission #4
    python log_submission.py                   # show the log + last-10 window

Warns when: the file was already uploaded (same content), the next upload would push
your best candidate out of the last-10 window, or CV and public LB disagree.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from evalkit import RUNS

LOG = RUNS / "submissions.csv"
COLS = ["n", "time", "file", "experiment", "oof_f1", "ci_lo", "ci_hi", "public_lb", "md5", "note"]


def load():
    return pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=COLS)


def show(df):
    if df.empty:
        print("no submissions logged yet"); return
    df = df.copy()
    df["window"] = ""
    df.loc[df.index[-10:], "window"] = "IN"
    print(df[["n", "time", "experiment", "oof_f1", "ci_lo", "ci_hi", "public_lb", "window", "note"]].to_string(index=False))
    win = df.tail(10)
    best_all = df.loc[df.oof_f1.astype(float).idxmax()]
    best_win = win.loc[win.oof_f1.astype(float).idxmax()]
    print(f"\nlast-10 window: #{int(win.n.min())}..#{int(win.n.max())}  ({10 - len(win)} free slots before anything drops out)")
    print(f"best CV in window: #{int(best_win.n)} {best_win.experiment} ({best_win.oof_f1})")
    if int(best_all.n) != int(best_win.n):
        print(f"!! your best-CV submission #{int(best_all.n)} is OUTSIDE the window -> re-upload it")
    if len(df) >= 10:
        print(f"!! next upload pushes #{int(df.iloc[-10].n)} ({df.iloc[-10].experiment}) out of the window")
    lb = df.dropna(subset=["public_lb"])
    if len(lb) >= 3:
        c = lb.oof_f1.astype(float).corr(lb.public_lb.astype(float))
        gap = (lb.public_lb.astype(float) - lb.oof_f1.astype(float)).mean()
        print(f"CV vs public LB: correlation {c:.2f}, mean gap {gap:+.3f} "
              + ("(CV tracks LB, good)" if c > 0.5 else "(CV and LB disagree: public LB may be small/noisy, TRUST CV)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--note", default="")
    ap.add_argument("--lb", nargs=2, metavar=("N", "SCORE"))
    ap.add_argument("--force", action="store_true", help="log a re-upload of identical content")
    a = ap.parse_args()
    df = load()
    if a.lb:
        df.loc[df.n == int(a.lb[0]), "public_lb"] = float(a.lb[1])
        df.to_csv(LOG, index=False)
    elif a.file:
        f = Path(a.file)
        md5 = hashlib.md5(f.read_bytes()).hexdigest()
        if md5 in set(df.md5) and not a.force:
            print(f"!! identical content already logged as #{int(df[df.md5 == md5].n.iloc[0])} - uploading it again "
                  "wastes a slot. Not logged (use --force if you really re-upload it on purpose).")
            show(df)
            return
        exp = f.parent
        m = json.load(open(exp / "metrics.json")) if (exp / "metrics.json").exists() else {}
        row = dict(n=len(df) + 1, time=time.strftime("%H:%M"), file=str(f), experiment=exp.name,
                   oof_f1=m.get("oof_f1"), ci_lo=m.get("ci_lo"), ci_hi=m.get("ci_hi"), public_lb=None, md5=md5,
                   note=a.note)
        if len(df) and m.get("oof_f1") is not None and m["oof_f1"] < df.oof_f1.astype(float).max() - 0.01 \
                and time.strftime("%H:%M") >= "17:00":
            print("!! after 17:00 and this is >0.01 below your best CV: every late upload should be a finalist")
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(LOG, index=False)
        print(f"logged as submission #{row['n']}. After uploading: python log_submission.py --lb {row['n']} <score>")
    show(df)


if __name__ == "__main__":
    main()
