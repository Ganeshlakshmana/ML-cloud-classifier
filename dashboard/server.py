"""Live training dashboard: parses runs/log_*.txt + experiment folders, serves a page on :8765.

    cloudkit/.venv/bin/python dashboard/server.py        # then open http://localhost:8765

Read-only: it never touches training. Any cv.py run whose output is piped to runs/log_<name>.txt shows up.
"""
import json
import os
import re
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("CLOUDKIT_RUNS", HERE.parent / "runs")).resolve()
PORT = int(os.environ.get("PORT", 8765))

FOLD_RE = re.compile(r"^\[seed (\d+) \| fold (\d+)\].*elapsed ([\d.]+) min")
EP_RE = re.compile(r"ep(\d+) loss=([\d.]+) train_acc=([\d.]+) val_macroF1=([\d.]+) \((\d+)s\)")
OOF_RE = re.compile(r"fold (\d+) OOF macro-F1 \(TTA \d+\) = ([\d.]+)")
FINAL_RE = re.compile(r"^OOF macro-F1 = ([\d.]+)\s+95% CI .*\[([\d.]+), ([\d.]+)\]")
_fold_cache = {}


def run_dir_for(log, born):
    best, gap = None, 1e9
    for a in RUNS.glob("cv_*/args.json"):
        g = abs(a.stat().st_mtime - born)
        if g < gap:
            best, gap = a.parent, g
    return best if gap < 600 else None


def parse_log(path):
    st = path.stat()
    born = getattr(st, "st_birthtime", st.st_ctime)
    folds, cur, final = [], None, None
    for line in path.read_text(errors="replace").splitlines():
        if m := FOLD_RE.search(line):
            cur = dict(seed=int(m[1]), fold=int(m[2]), start_min=float(m[3]), epochs=[], oof=None)
            folds.append(cur)
        elif (m := EP_RE.search(line)) and cur is not None:
            cur["epochs"].append(dict(ep=int(m[1]), loss=float(m[2]), acc=float(m[3]), val=float(m[4]), sec=int(m[5])))
        elif (m := OOF_RE.search(line)) and cur is not None:
            cur["oof"] = float(m[2])
        elif m := FINAL_RE.search(line.strip()):
            final = dict(oof=float(m[1]), lo=float(m[2]), hi=float(m[3]))
    rd = run_dir_for(path, born)
    args = json.load(open(rd / "args.json")) if rd and (rd / "args.json").exists() else {}
    n_ep = int(args.get("epochs", max((len(f["epochs"]) for f in folds), default=0)))
    fold_ids = [int(x) for x in args["only_folds"].split(",")] if args.get("only_folds") else list(range(int(args.get("folds", 5))))
    n_total = len(fold_ids) * len(str(args.get("seeds", "0")).split(","))
    now_min = (time.time() - born) / 60
    idle = time.time() - st.st_mtime
    status = "finished" if final else ("running" if idle < 180 else "stopped")
    done = sum(f["oof"] is not None for f in folds)
    secs = [e["sec"] for f in folds for e in f["epochs"][1:]]
    per_ep = float(np.median(secs)) if secs else 35.0
    durs = [b["start_min"] - a["start_min"] for a, b in zip(folds, folds[1:])]
    fold_min = float(np.median(durs)) if durs else (n_ep * per_ep + 90) / 60
    eta_min = None
    if status == "running" and folds:
        in_cur = now_min - folds[-1]["start_min"]
        eta_min = max(0.5, (n_total - done - (0 if folds[-1]["oof"] is not None else 1)) * fold_min + max(0.0, fold_min - in_cur))
    return dict(log=path.name, run=rd.name if rd else path.stem, status=status, model=args.get("model"),
                img_size=args.get("img_size"), epochs=n_ep, n_total=n_total, done=done, folds=folds, final=final,
                started=time.strftime("%H:%M", time.localtime(born)), elapsed_min=round(now_min, 1),
                eta_min=None if eta_min is None else round(eta_min, 1),
                eta_clock=None if eta_min is None else time.strftime("%H:%M", time.localtime(time.time() + eta_min * 60)),
                idle_s=int(idle))


def per_fold_scores(d):
    f = d / "oof.csv"
    if not f.exists():
        return None
    key = (str(f), f.stat().st_mtime)
    if key not in _fold_cache:
        o = pd.read_csv(f)
        classes = json.load(open(d / "classes.json"))
        P = o[[f"p_{c}" for c in classes]].to_numpy()
        ok = ~np.isnan(P).any(1)
        o, P = o[ok], P[ok]
        res = {}
        for k, g in o.groupby("fold"):
            idx = g.index.map(o.index.get_loc)
            res[int(k)] = round(float(f1_score(g["y"], P[idx].argmax(1), average="macro",
                                               labels=list(range(len(classes))), zero_division=0)), 4)
        _fold_cache[key] = res
    return _fold_cache[key]


def state():
    logs = sorted(RUNS.glob("log_*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    runs = []
    for p in logs:
        try:
            runs.append(parse_log(p))
        except Exception as e:  # noqa: BLE001 - a half-written log must not kill the page
            runs.append(dict(log=p.name, run=p.stem, status=f"unreadable: {e}", folds=[]))
    exps = []
    if (RUNS / "experiments.csv").exists():
        df = pd.read_csv(RUNS / "experiments.csv").drop_duplicates("name", keep="last")
        for _, r in df.sort_values("oof_f1", ascending=False).iterrows():
            d = RUNS / r["name"]
            exps.append(dict(name=r["name"], kind=str(r.get("kind", "")), oof=r["oof_f1"], lo=r["ci_lo"], hi=r["ci_hi"],
                             fmin=r["fold_min"], fmax=r["fold_max"], ece=r["ece"], time=str(r.get("time", "")),
                             per_fold=per_fold_scores(d) if d.is_dir() else None))
    return dict(now=time.strftime("%H:%M:%S"), runs=runs, experiments=exps)


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(HERE), **k)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/api/state"):
            body = json.dumps(state(), default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o))
            body = body.replace("NaN", "null").encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()


if __name__ == "__main__":
    print(f"training dashboard on http://localhost:{PORT}  (runs: {RUNS})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
