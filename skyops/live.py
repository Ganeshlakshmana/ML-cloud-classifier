"""SkyOps station: replays a held-out "day" of sky frames through the n8n trust router.

    python skyops/live.py --router-url https://<you>.app.n8n.cloud/webhook/skyops-frame \
                          --form-url   https://<you>.app.n8n.cloud/form/skyops-review
    python skyops/live.py --offline          # same decisions computed locally, no n8n / Claude (rehearsal)

* every frame -> n8n: trusted + regime change = Claude operator briefing (macOS notification),
  trusted + same regime = log, unsure (< 0.6) = Claude explains the doubt + expert review page opens
* the expert labels the frame in the n8n Form; n8n redirects the browser to http://localhost:8766/label,
  which records it (and shows whether expert or model matched the held-out ground truth)
* n8n requests a retrain after every few expert labels -> the station launches a Nebius GPU job (--retrain),
  or prints the exact command (default, dry run)
* live state for the LightningChart control room: skyops/data/live_state.json
"""
import argparse
import base64
import csv
import html
import json
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "skyops/data"
PORT = 8766
RETRAIN_EVERY = 3            # must match the n8n router's RETRAIN_EVERY
TOOLS = Path("/private/tmp/claude-501/s/404978499482/scratchpad/tools")   # key-only ssh wrapper for Nebius
IMPACT = {"Clear sky": ("high, stable", 0), "Cumulonimbus/Nimbostratus": ("very low, storm", 3),
          "Cumulus": ("high but broken", 3), "Stratocumulus/Altostratus": ("reduced, variable", 2),
          "Stratus": ("low, flat (diffuse)", 1), "Cirrostratus/Cirrus": ("slightly reduced", 1),
          "Altocumulus/Cirrocumulus": ("moderate, patchy", 2)}

day = json.loads((DATA / "day.json").read_text())
FR = {f["id"]: f for f in day["frames"]}
state = dict(started=time.time(), processed=[], events=[], labels=[], labels_since_retrain=0, retrains=[],
             router=json.loads((DATA / "router.json").read_text()), mode="")
lock = threading.Lock()


def save_state():
    with lock:
        (DATA / "live_state.json").write_text(json.dumps(state))


def event(kind, text, **kw):
    with lock:
        state["events"].append(dict(t=time.strftime("%H:%M:%S"), kind=kind, text=text, **kw))
    print(f"[{time.strftime('%H:%M:%S')}] {kind.upper():7s} {text}")


def notify(title, text):
    subprocess.run(["osascript", "-e", f'display notification {json.dumps(text[:220])} with title {json.dumps(title)}'],
                   capture_output=True)


PAGE = """<!doctype html><meta charset=utf-8><title>{title}</title>
<style>body{{font:15px -apple-system,system-ui;margin:28px;max-width:860px;color:#1d1d1f}}
img{{border-radius:50%;width:300px;height:300px;float:left;margin:0 24px 12px 0}}
.k{{color:#6e6e73}} a.b{{display:inline-block;margin-top:14px;padding:10px 16px;background:#0b57d0;color:#fff;
border-radius:8px;text-decoration:none}} pre{{white-space:pre-wrap;font:inherit}}</style>{body}"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="text/html; charset=utf-8"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        if u.path.startswith("/frames/"):
            fid = u.path.split("/")[-1].removesuffix(".jpg")
            return self.send(200, base64.b64decode(FR[fid]["jpeg_b64"]), "image/jpeg") if fid in FR else self.send(404, "")
        if u.path.startswith("/review/"):
            fid = u.path.split("/")[-1]
            rv = next((p for p in reversed(state["processed"]) if p["id"] == fid), None)
            if rv is None:
                return self.send(404, "unknown frame")
            f = FR[fid]
            body = (f"<h2>Expert review needed: {fid}</h2><img src='/frames/{fid}.jpg'>"
                    f"<p class=k>The model is unsure: <b>{html.escape(f['top2_names'][0])}</b> "
                    f"({f['probs'][f['top2'][0]]:.0%}) vs <b>{html.escape(f['top2_names'][1])}</b> "
                    f"({f['probs'][f['top2'][1]]:.0%}). Below 60% confidence it is wrong 37% of the time.</p>"
                    f"<p><b>Claude's take</b></p><pre>{html.escape(rv.get('reasoning') or '(offline mode)')}</pre>"
                    f"<a class=b href='{html.escape(rv.get('review_form') or '#')}'>Label it in the n8n expert form</a>")
            return self.send(200, PAGE.format(title="SkyOps review", body=body))
        if u.path == "/label":
            fid, lab = q.get("id", ""), q.get("label", "")
            f = FR.get(fid)
            if f is None:
                return self.send(404, "unknown frame")
            rec = dict(id=fid, label=lab, model_guess=f["pred_name"], truth=f["true_name"], sure=q.get("sure", ""),
                       expert_right=lab == f["true_name"], model_right=f["pred_name"] == f["true_name"])
            with lock:
                state["labels"].append(rec)
                state["labels_since_retrain"] += 1
            with open(DATA / "expert_labels.csv", "a", newline="") as fh:
                csv.writer(fh).writerow([fid, lab, f["pred_name"], f["true_name"], rec["sure"]])
            event("label", f"{fid}: expert says {lab} (model said {f['pred_name']}; held-out truth {f['true_name']})")
            save_state()
            verdict = ("You matched the held-out label." if rec["expert_right"] else
                       f"Held-out label was {f['true_name']}: this sky is genuinely ambiguous.")
            body = (f"<h2>Label recorded</h2><img src='/frames/{fid}.jpg'><p>You: <b>{html.escape(lab)}</b><br>"
                    f"Model: {html.escape(f['pred_name'])} ({f['conf']:.0%})<br>{verdict}</p>"
                    f"<p class=k>n8n counts expert labels and requests a retrain on Nebius every few labels.</p>")
            return self.send(200, PAGE.format(title="SkyOps label", body=body))
        if u.path == "/state.json":
            with lock:
                return self.send(200, json.dumps(state), "application/json")
        if u.path == "/":
            with lock:
                ev = "".join(f"<tr><td>{e['t']}</td><td>{e['kind']}</td><td>{html.escape(e['text'])}</td></tr>"
                             for e in reversed(state["events"][-60:]))
            body = f"<meta http-equiv=refresh content=3><h2>SkyOps station</h2><table>{ev}</table>"
            return self.send(200, PAGE.format(title="SkyOps", body=body))
        self.send(404, "")


def offline_router(p):
    """Same decision logic as the n8n Code node, for rehearsals without n8n (no Claude text)."""
    trusted = p["conf"] >= 0.6
    route = "review" if not trusted else ("alert" if p["pred_name"] != p["prev_regime"] and p["pred_name"] == p["last_trusted"] else "log")
    return dict(id=p["id"], route=route, retrain=p["labels_since_retrain"] >= RETRAIN_EVERY, briefing="(offline: no Claude)",
                reasoning="(offline: no Claude)", review_form=f"http://localhost:{PORT}/label?id={p['id']}"
                f"&label={urllib.parse.quote(p['pred_name'])}&sure=offline")


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode() or "{}")


def launch_retrain(go):
    """n8n asked for a retrain -> upload the expert labels to Nebius and queue a short fine-tune that starts
    as soon as the GPU slice is free (expert-labelled hard skies are added to the training folds via
    --extra-csv). Dry run (prints the plan) unless --retrain."""
    srv = "/home/nebius2/skyclass"
    names = day["classes"]
    labs = [l for l in state["labels"] if l["label"] in names]
    rows = "file,label\n" + "".join(f"{srv}/data/skyclass/images/{l['id']}.png,{names.index(l['label'])}\n" for l in labs)
    tag = "skyops_retrain_" + time.strftime("%H%M%S")
    job = (f"while pgrep -f '[c]loudkit/cv.py' >/dev/null; do sleep 20; done; cd {srv} && ~/hackathon/bin/python -u "
           f"cloudkit/cv.py --csv {srv}/data/skyclass/train_labels.csv --img-dir {srv}/data/skyclass/images "
           f"--id-col image_id --label-col label --model convnext_tiny.in12k_ft_in1k --img-size 288 --epochs 3 "
           f"--only-folds 0 --clean cloudkit/assets/obstruction_mask_256.png --aug sky "
           f"--extra-csv runs/{tag}_labels.csv --tag {tag}")
    n = state["labels_since_retrain"]
    if go and (TOOLS / "r").exists():
        up = subprocess.run([str(TOOLS / "r"), f"cat > {srv}/runs/{tag}_labels.csv"], input=rows, text=True,
                            capture_output=True, timeout=60)
        r = subprocess.run([str(TOOLS / "r"), f"nohup bash -c {json.dumps(job)} > {srv}/runs/log_{tag}.txt 2>&1 &"],
                           capture_output=True, text=True, timeout=60)
        ok = up.returncode == 0 and r.returncode == 0
        event("retrain", f"n8n requested a retrain after {n} expert labels -> {len(labs)} labels uploaded, Nebius GPU "
              f"job '{tag}' queued ({'ok' if ok else 'FAILED ' + (up.stderr + r.stderr)[-120:]})")
    else:
        event("retrain", f"n8n requested a retrain after {n} expert labels -> Nebius job '{tag}' (dry run; add --retrain)")
    with lock:
        state["retrains"].append(dict(t=time.strftime("%H:%M:%S"), ts=time.time(), labels=n, launched=bool(go), tag=tag))
        state["labels_since_retrain"] = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router-url", default=None)
    ap.add_argument("--form-url", default=None)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--interval", type=float, default=4.0, help="seconds between frames")
    ap.add_argument("--open-reviews", type=int, default=0, help="review pages to pop open in the browser")
    ap.add_argument("--retrain", action="store_true", help="really launch the Nebius job (default: dry run)")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if not a.offline and not (a.router_url and a.form_url):
        ap.error("give --router-url and --form-url (n8n production URLs), or --offline")
    state["mode"] = "offline" if a.offline else "n8n"
    (DATA / "expert_labels.csv").write_text("id,label,model_guess,truth,sure\n")
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"SkyOps station on http://localhost:{PORT}  ({state['mode']} mode, {len(day['frames'])} frames)")
    prev, last_trusted, opened = None, None, 0
    for f in day["frames"][: a.limit]:
        p = dict(id=f["id"], pred_name=f["pred_name"], conf=f["conf"], top2_names=f["top2_names"],
                 top2_probs=[f["probs"][i] for i in f["top2"]], cloud_cover=f["cloud_cover"], sun_az=f["sun_az"],
                 sun_zen=f["sun_zen"], prev_regime=prev, last_trusted=last_trusted, labels_since_retrain=state["labels_since_retrain"],
                 form_url=a.form_url, **({"image_b64": f["jpeg_b64"]} if f["conf"] < 0.6 else {}))
        try:
            r = offline_router(p) if a.offline else post(a.router_url, p)
        except Exception as e:  # keep the day running if one call fails
            event("error", f"{f['id']}: {e}")
            time.sleep(a.interval)
            continue
        pv, risk = IMPACT.get(f["pred_name"], ("?", 1))
        rec = dict(t=f["t"], id=f["id"], route=r.get("route"), pred=f["pred"], pred_name=f["pred_name"], conf=f["conf"],
                   probs=f["probs"], correct=f["correct"], true=f["true"], ramp_risk=risk, pv_output=pv,
                   briefing=r.get("briefing"), reasoning=r.get("reasoning"), review_form=r.get("review_form"),
                   wall=time.strftime("%H:%M:%S"))
        with lock:
            state["processed"].append(rec)
        if f["conf"] >= 0.6:
            last_trusted = f["pred_name"]
        if rec["route"] == "alert":
            prev = f["pred_name"]
            event("alert", f"{f['id']} -> {f['pred_name']} ({f['conf']:.0%}): {r.get('briefing')}")
            notify(f"SkyOps: {f['pred_name']}", r.get("briefing") or "")
        elif rec["route"] == "review":
            vl = r.get("vision_label")
            event("review", f"{f['id']} unsure: {' vs '.join(f['top2_names'])} ({f['conf']:.0%}) -> Claude vision says "
                  f"{vl} ({'matches' if vl == f['true_name'] else 'differs from'} held-out truth {f['true_name']}): "
                  f"{(r.get('vision_cue') or '')[:140]}")
            # Claude vision alone is LESS accurate than the CNN on these frames (measured), so it is a gate, not a
            # labeller: agreement -> auto-confirmed hard example for retraining; disagreement -> flagged, not trained on.
            if vl in day["classes"] and vl != f["pred_name"]:
                event("dispute", f"{f['id']} Claude vision ({vl}) disagrees with the CNN ({f['pred_name']}) -> flagged, kept out of training")
            # measured over a full day: Claude vision 10/20 right vs CNN 12/20, and only 7/10 when both agree, so these
            # frames are never auto-labelled; they wait for a human (form link in the event log) or are skipped.
            if opened < a.open_reviews:
                webbrowser.open(f"http://localhost:{PORT}/review/{f['id']}")
                opened += 1
        else:
            event("log", f"{f['id']} {f['pred_name']} ({f['conf']:.0%}) - regime unchanged")
        if f["conf"] >= 0.8:                  # self-label: ensemble confidence >= 0.8 is 98.7% correct on held-out folds
            with lock:
                state["labels"].append(dict(id=f["id"], label=f["pred_name"], model_guess=f["pred_name"], truth=f["true_name"],
                                            sure="self-label>=0.8", expert_right=f["pred_name"] == f["true_name"],
                                            model_right=f["pred_name"] == f["true_name"]))
                state["labels_since_retrain"] += 1
        if r.get("retrain") and state["labels_since_retrain"] > 0:
            if state["retrains"] and time.time() - state["retrains"][-1]["ts"] < 900:   # one queued job at a time
                state["labels_since_retrain"] = 0
            else:
                launch_retrain(a.retrain)
        save_state()
        time.sleep(a.interval)
    event("done", f"day replayed: {len(state['processed'])} frames, {len(state['labels'])} expert labels")
    save_state()
    print("station stays up for expert labels and the control room; Ctrl-C to stop")
    while True:
        time.sleep(1)
        if state["labels_since_retrain"] >= RETRAIN_EVERY:
            launch_retrain(a.retrain)
            save_state()


if __name__ == "__main__":
    main()
