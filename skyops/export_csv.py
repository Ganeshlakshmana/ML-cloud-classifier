"""Flat CSVs for a no-code dashboard (upload a CSV, pick the chart). Writes skyops/exports/.

    python skyops/export_csv.py

  1_live_day.csv           one row per replayed frame: confidence, trust, n8n route, solar ramp risk, correct?
                           -> line chart (confidence over frames) + colour by route
  2_trust_reliability.csv  confidence bin vs measured accuracy on all 1,381 held-out predictions
                           -> bar/line chart: why 0.6 is the trust threshold
  3_per_class.csv          precision / recall / F1 per cloud class (final ensemble, held-out)
                           -> grouped bar chart
  4_model_journey.csv      every model we tested: held-out macro-F1 with 95% CI, verdict
                           -> bar chart with error bars (what helped, what was noise)
  5_cloud_galaxy_3d.csv    x, y, z, class for 1,381 training skies (DINOv2 embedding, PCA)
                           -> 3D scatter coloured by class
  6_sky_dome_polar.csv     azimuth, zenith, red/blue cloud ratio, model attention for one frame
                           -> polar heatmap
  7_confusion.csv          true class x predicted class counts (final ensemble)
                           -> heatmap
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, RUNS = ROOT / "skyops/data", ROOT / "skyops/exports", ROOT / "runs"
NAMES = ["Clear sky", "Cumulonimbus/Nimbostratus", "Cumulus", "Stratocumulus/Altostratus", "Stratus",
         "Cirrostratus/Cirrus", "Altocumulus/Cirrocumulus"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    day = json.loads((DATA / "day.json").read_text())
    live = json.loads((DATA / "live_state.json").read_text()) if (DATA / "live_state.json").exists() else {}
    route = {p["id"]: p["route"] for p in live.get("processed", [])}
    rows = [dict(frame=f["t"] + 1, replay_second=f["t"] * 4, image=f["id"], predicted=f["pred_name"], confidence=f["conf"],
                 trusted=f["trusted"], n8n_route=route.get(f["id"], "alert/log" if f["trusted"] else "review"),
                 pv_output=f["pv_output"], ramp_risk_0to3=f["ramp_risk"], cloud_cover=f["cloud_cover"],
                 true_class=f["true_name"], model_correct=f["correct"], trust_threshold=day["trust"])
            for f in day["frames"]]
    pd.DataFrame(rows).to_csv(OUT / "1_live_day.csv", index=False)

    o = pd.read_csv(RUNS / "final_B/oof.csv")   # the uploaded best: Ensemble v2 + Swin-T
    P = o[[f"p_{k}" for k in range(7)]].to_numpy()
    pred, conf, y = P.argmax(1), P.max(1), o.y.to_numpy()
    bins = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    rel = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            rel.append(dict(confidence_bin=f"{lo:.1f}-{min(hi, 1):.1f}", frames=int(m.sum()),
                            accuracy=round(float((pred[m] == y[m]).mean()), 3),
                            error_rate=round(float((pred[m] != y[m]).mean()), 3),
                            n8n_route="expert review" if hi <= 0.6 else "trusted"))
    pd.DataFrame(rel).to_csv(OUT / "2_trust_reliability.csv", index=False)

    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    p, r, f1, n = precision_recall_fscore_support(y, pred, labels=range(7), zero_division=0)
    pd.DataFrame(dict(cloud_class=NAMES, precision=p.round(3), recall=r.round(3), f1=f1.round(3), images=n)) \
        .to_csv(OUT / "3_per_class.csv", index=False)
    cm = confusion_matrix(y, pred, labels=range(7))
    pd.DataFrame([dict(true_class=NAMES[i], predicted_class=NAMES[j], count=int(cm[i, j]))
                  for i in range(7) for j in range(7)]).to_csv(OUT / "7_confusion.csv", index=False)

    exp = pd.read_csv(RUNS / "experiments.csv").drop_duplicates("name", keep="last")
    pick = {"probe_vit_small_patch14_dinov2_224_m1_c1_t1": "DINOv2 frozen, raw images", "probe_dino224_sky": "DINOv2 frozen + obstruction cleaning",
            "cv_convnext_tiny.in12k_ft_in1k_288_e12": "ConvNeXt, raw images",
            "cv_convnext_tiny.in12k_ft_in1k_288_e12_sky_augsky": "ConvNeXt + cleaning + colour-safe aug",
            "cv_convnext_tiny.in12k_ft_in1k_288_e12_sky_augsky_nocw": "... without class weights",
            "nebius_cv_convnext_tiny.in12k_ft_in1k_288_e12_sky_augsky_seed1": "... seed 1 (Nebius H100)",
            "nebius_cv_convnext_tiny.in12k_ft_in1k_288_e12_sky_ld0.85_lr0.001_augsky": "... layer-wise LR decay (Nebius)",
            "hc_dino_lr_sky": "DINOv2 + sky physics features",
            "nebius_cv_convnext_tiny.in12k_ft_in1k_384_e12_sky_augsky": "... 384 px images (Nebius)",
            "nebius_cv_swin_tiny_patch4_window7_224.ms_in22k_ft_in1k_288_e12_sky_augsky": "Swin-T transformer, seed 0 (Nebius)",
            "nebius_cv_swin_tiny_patch4_window7_224.ms_in22k_ft_in1k_288_e12_sky_augsky_seed1": "Swin-T transformer, seed 1 (Nebius)",
            "nebius_cv_convnext_tiny.dinov3_lvd1689m_288_e12_sky_ld0.75_lr0.0003_augsky": "ConvNeXt, DINOv3 pretraining (Nebius)",
            "ens_cnx_hcdinosky_avg": "Ensemble v1 (uploaded, LB 0.93)", "ens_2seed_hc": "Ensemble v2 (2 seeds + physics)",
            "final_B": "Ensemble v2 + Swin-T (uploaded, best)", "final_E": "Ensemble v2 + DINOv3-ConvNeXt", "final_F": "Ensemble v2 + Swin-T + DINOv3"}
    have = set(exp.name)
    extra = []
    for k in pick:                                   # runs trained on Nebius log on the server: read their metrics
        mf = RUNS / k / "metrics.json"
        if k not in have and mf.exists():
            m = json.loads(mf.read_text())
            fs = m.get("fold_scores") or [None]
            extra.append({"oof_f1": m.get("oof_f1"), "ci_lo": m.get("ci_lo"), "ci_hi": m.get("ci_hi"), "name": k,
                          "fold_min": m.get("fold_min", min(fs) if fs[0] is not None else None),
                          "fold_max": m.get("fold_max", max(fs) if fs[0] is not None else None)})
    exp = pd.concat([exp, pd.DataFrame(extra)], ignore_index=True)
    j = exp[exp.name.isin(pick)].copy()
    j["model"] = j.name.map(pick)
    j["order"] = j.name.map({k: i for i, k in enumerate(pick)})
    j.sort_values("order")[["model", "oof_f1", "ci_lo", "ci_hi", "fold_min", "fold_max"]].rename(
        columns={"oof_f1": "heldout_macro_f1", "ci_lo": "ci_low", "ci_hi": "ci_high", "fold_min": "worst_fold",
                 "fold_max": "best_fold"}).to_csv(OUT / "4_model_journey.csv", index=False)

    gal = json.loads((DATA / "galaxy.json").read_text())
    pd.DataFrame([dict(x=g["x"], y=g["y"], z=g["z"], cloud_class=NAMES[g["label"]]) for g in gal["points"]]) \
        .to_csv(OUT / "5_cloud_galaxy_3d.csv", index=False)

    f = max(day["frames"], key=lambda d: (d["sun_az"] is not None) * d["cloud_cover"] * (d["cloud_cover"] < 0.7))
    S, A = day["sectors"], day["annuli"]
    pd.DataFrame([dict(azimuth_deg=s * 360 / S + 360 / S / 2, zenith_deg=a * 90 / A + 90 / A / 2,
                       red_blue_ratio=f["rb_polar"][s][a], model_attention=f["cam_polar"][s][a])
                  for s in range(S) for a in range(A)]).to_csv(OUT / "6_sky_dome_polar.csv", index=False)
    print(f"wrote {len(list(OUT.glob('*.csv')))} CSVs to {OUT} (sky dome frame: {f['id']}, {f['pred_name']})")


if __name__ == "__main__":
    main()
