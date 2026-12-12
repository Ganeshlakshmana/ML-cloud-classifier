"""SkyOps control room, rendered with LightningChart Python (GPU charts, live updates).

    echo 'YOUR_KEY' > ~/.lightningchart_key        # once
    python skyops/control_room.py                   # follows skyops/data/live_state.json written by live.py

Panels
  Sky dome (polar)   the fisheye frame IS a polar plot: azimuth x zenith. Red/blue ratio = cloud physics
                     (blue sky low, cloud ~1), sun marked where visible.
  Model attention    Grad-CAM of the cleaned ConvNeXt in the same azimuth x zenith grid: where it looked.
  Cloud galaxy (3D)  1,381 training skies, DINOv2 embedding (PCA), one colour per class; the current frame
                     glows in its neighbourhood - Stratocumulus/Stratus overlap is the data's ceiling.
  Live day           model confidence per frame vs the 0.6 trust threshold; alerts and expert reviews marked.
  Router             running counts: trusted alerts / logs / expert reviews / labels / retrains.
"""
import json
import time
from pathlib import Path

import lightningchart as lc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "skyops/data"
COLORS = ["#4fc3f7", "#7e57c2", "#ffca28", "#90a4ae", "#8d6e63", "#e0f7fa", "#ef5350"]
CLASSES = ["Clear sky", "Cb/Ns", "Cumulus", "Sc/As", "Stratus", "Ci/Cs", "Ac/Cc"]


def licence():
    key = Path.home() / ".lightningchart_key"
    if not key.exists():
        raise SystemExit("Put your LightningChart licence key in ~/.lightningchart_key first.")
    lc.set_license(key.read_text().strip(),
                   license_information={"appTitle": "LightningChart Python Trial", "company": "LightningChart Ltd."})


def main():
    licence()
    day = json.loads((DATA / "day.json").read_text())
    frames = {f["id"]: f for f in day["frames"]}
    gal = json.loads((DATA / "galaxy.json").read_text())
    gpos = {p["id"]: p for p in gal["points"]}
    S, A = day["sectors"], day["annuli"]

    dash = lc.Dashboard(columns=3, rows=2, theme=lc.Themes.Dark)

    dome = dash.PolarChart(column_index=0, row_index=0, title="Sky dome - cloud physics (red/blue ratio)")
    rb = dome.add_heatmap_series(sectors=S, annuli=A, data_order="sectors", amplitude_start=0, amplitude_end=90)
    rb.set_palette_coloring(steps=[{"value": 0.45, "color": "#0b3d91"}, {"value": 0.7, "color": "#4f8fe6"},
                                   {"value": 0.85, "color": "#c9d6e8"}, {"value": 1.0, "color": "#ffffff"}])
    sun = dome.add_point_series()
    sun.set_point_color("#ffd54f")
    sun.set_point_size(18)

    att = dash.PolarChart(column_index=1, row_index=0, title="Where the model looked (Grad-CAM)")
    cam = att.add_heatmap_series(sectors=S, annuli=A, data_order="sectors", amplitude_start=0, amplitude_end=90)
    cam.set_palette_coloring(steps=[{"value": 0.0, "color": "#000010"}, {"value": 0.35, "color": "#5e1f8c"},
                                    {"value": 0.7, "color": "#f57c00"}, {"value": 1.0, "color": "#fff176"}])

    g3 = dash.Chart3D(column_index=2, row_index=0, title="Cloud galaxy - 1,381 training skies (DINOv2)")
    for k in range(7):
        s = g3.add_point_series(legend={"text": CLASSES[k]})
        s.set_point_color(COLORS[k])
        s.set_point_size(3)
        s.add([{"x": p["x"], "y": p["y"], "z": p["z"]} for p in gal["points"] if p["label"] == k])
    now3d = g3.add_point_series(legend={"text": "current frame"})
    now3d.set_point_color("#ffffff")
    now3d.set_point_size(16)

    live = dash.ChartXY(column_index=0, row_index=1, column_span=2, title="Live day - model confidence vs trust threshold")
    live.get_default_x_axis().set_title("frame")
    live.get_default_y_axis().set_title("confidence").set_interval(0, 1)
    conf = live.add_line_series(legend={"text": "confidence"})
    conf.set_line_color("#90caf9")
    thr = live.add_line_series(legend={"text": "trust threshold 0.6"})
    thr.set_line_color("#ef5350")
    thr.add([0, len(day["frames"])], [0.6, 0.6])
    alerts = live.add_point_series(legend={"text": "operator alert (Claude briefing)"})
    alerts.set_point_color("#ffd54f")
    alerts.set_point_size(12)
    reviews = live.add_point_series(legend={"text": "expert review (n8n form)"})
    reviews.set_point_color("#ff5252")
    reviews.set_point_size(12)
    wrong = live.add_point_series(legend={"text": "model actually wrong (held-out truth)"})
    wrong.set_point_color("#ffffff")
    wrong.set_point_size(5)

    bars = dash.BarChart(column_index=2, row_index=1, title="n8n router - live")
    r = json.loads((DATA / "router.json").read_text())

    dash.open(live=True)
    seen = 0
    print("control room open; following live_state.json (Ctrl-C to stop)")
    while True:
        try:
            st = json.loads((DATA / "live_state.json").read_text())
        except Exception:
            time.sleep(1)
            continue
        proc = st["processed"]
        for p in proc[seen:]:
            f = frames[p["id"]]
            i = len([q for q in proc[: proc.index(p) + 1]])
            conf.add([i], [p["conf"]])
            if p["route"] == "alert":
                alerts.add([i], [p["conf"]])
            elif p["route"] == "review":
                reviews.add([i], [p["conf"]])
            if not p["correct"]:
                wrong.add([i], [p["conf"]])
            rb.invalidate_intensity_values(f["rb_polar"])
            cam.invalidate_intensity_values(f["cam_polar"])
            sun.set_data([] if f["sun_az"] is None else [{"angle": f["sun_az"], "amplitude": f["sun_zen"]}])
            if p["id"] in gpos:
                g = gpos[p["id"]]
                now3d.clear()
                now3d.add([{"x": g["x"], "y": g["y"], "z": g["z"]}])
            tag = {"alert": "ALERT", "review": "EXPERT REVIEW", "log": "log"}.get(p["route"], p["route"])
            dome.set_title(f"Sky dome - {p['id']}: {CLASSES[p['pred']]} {p['conf']:.0%} [{tag}]")
            att.set_title(f"Model looked here for '{CLASSES[p['pred']]}' (truth: {CLASSES[p['true']]})")
        if len(proc) > seen:
            seen = len(proc)
            n = {k: sum(q["route"] == k for q in proc) for k in ("alert", "log", "review")}
            bars.set_data([
                {"category": "alerts", "value": n["alert"]}, {"category": "quiet logs", "value": n["log"]},
                {"category": "expert reviews", "value": n["review"]},
                {"category": "expert labels", "value": len(st["labels"])},
                {"category": "retrains (Nebius)", "value": len(st["retrains"])}])
            bars.set_title(f"n8n router - trusted {r['trusted_accuracy']:.0%} correct, "
                           f"unsure {r['unsure_error_rate']:.0%} wrong (measured)")
        time.sleep(1)


if __name__ == "__main__":
    main()
