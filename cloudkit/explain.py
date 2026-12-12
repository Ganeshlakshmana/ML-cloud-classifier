"""Explainability (XAI) for the pitch + Claude as a second opinion.

    python explain.py runs/cv_best                      # Grad-CAM: confidently wrong / unsure / right (OOF)
    python explain.py runs/cv_best --test 8             # + the 8 least confident val/test images
    python explain.py runs/cv_best --claude             # + Claude explains each case (JSON)
    python explain.py runs/cv_best --audit 200          # Claude label-noise audit of the 200 most suspicious labels
    python explain.py runs/cv_best --audit 200 --dry-run   # build requests, show cost, send nothing

Honesty rules built in:
  * every OOF image is explained by the fold model that did NOT train on it
  * the audit also sends random "control" images the model gets right: if Claude disagrees with
    those a lot, its judgement does not match this label scheme -> do not trust the audit
  * audit output never changes validation labels; drop_candidates.csv only feeds
    cv.py --drop-csv (training folds only), then compare.py decides if it is a REAL gain

Credentials: ant auth login   # or set ANTHROPIC_API_KEY (hackathon credits)
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import base64
import io
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import load_image, pick_device
from evalkit import load_exp, probs_of

QUALITY = ["none", "sun_glare", "lens_dirt_or_drops", "over_exposed", "under_exposed", "night_or_dark",
           "blur", "obstruction", "other"]


# ----------------------------------------------------------------------------- Grad-CAM
def load_ckpt(path, device):
    from predict import load_models
    models, _ = load_models([path], device)
    return models[0]


def gradcam(model, x, target):
    """Grad-CAM on the last feature map; works for timm CNNs (NCHW / NHWC) and ViTs (tokens)."""
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        feats = model.forward_features(x)
        feats.retain_grad()
        logits = model.forward_head(feats)
        logits[0, target].backward()
    a, g = feats[0].detach().float(), feats.grad[0].float()
    if a.ndim == 2:                                       # ViT tokens (N, C)
        npre = getattr(model, "num_prefix_tokens", 1)
        a, g = a[npre:], g[npre:]
        s = int(len(a) ** 0.5)
        a, g = a[: s * s].T.reshape(-1, s, s), g[: s * s].T.reshape(-1, s, s)
    elif a.shape[0] == a.shape[1] and a.shape[2] > a.shape[0]:   # NHWC
        a, g = a.permute(2, 0, 1), g.permute(2, 0, 1)
    cam = torch.relu((g.mean((1, 2))[:, None, None] * a).sum(0))
    cam = cam / (cam.max() + 1e-8)
    return F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


def panel(disp, cam, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.4))
    ax[0].imshow(disp); ax[0].set_title("input (as the model sees it)", fontsize=8)
    ax[1].imshow(disp); ax[1].imshow(cam, cmap="jet", alpha=0.45); ax[1].set_title("Grad-CAM: where it looked", fontsize=8)
    for a_ in ax:
        a_.axis("off")
    fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run_cam(item, model, tf, classes, device, out_dir):
    img, status = load_image(item["file"])
    if img is None:
        return None
    disp = tf.transforms[0](img)                       # Preprocess (crop / resize / mask) -> PIL
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        p = model(x).float().softmax(-1)[0].cpu().numpy()
    top = np.argsort(-p)
    cam = gradcam(model, x, int(top[0]))
    truth = f"true {item['true']} | " if item.get("true") else ""
    title = f"[{item['kind']}] {truth}pred {classes[top[0]]} {p[top[0]]:.2f}, 2nd {classes[top[1]]} {p[top[1]]:.2f}"
    path = out_dir / f"{item['kind']}_{Path(item['file']).stem}.png"
    panel(np.asarray(disp), cam, title, path)
    return {**item, "panel": str(path), "pred": classes[top[0]], "p1": float(p[top[0]]),
            "second": classes[top[1]], "p2": float(p[top[1]]), "cam_peak_off_centre": float(cam_offcentre(cam))}


def cam_offcentre(cam):
    """Share of heat in the outer ring (horizon/fisheye border/mask): high = model may use artefacts."""
    h, w = cam.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (min(h, w) / 2)
    return cam[r > 0.8].sum() / (cam.sum() + 1e-8)


def grid(results, path, per_row):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    kinds = [k for k in ("wrong", "unsure", "right", "test") if any(r["kind"] == k for r in results)]
    fig, axes = plt.subplots(len(kinds), per_row, figsize=(3.2 * per_row, 1.8 * len(kinds)), squeeze=False)
    for i, k in enumerate(kinds):
        rs = [r for r in results if r["kind"] == k][:per_row]
        for j in range(per_row):
            axes[i, j].axis("off")
            if j < len(rs):
                axes[i, j].imshow(Image.open(rs[j]["panel"]))
        axes[i, 0].set_title(k.upper(), loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- Claude
def b64_jpeg(path_or_img, max_side=768):
    from PIL import Image
    img = path_or_img if isinstance(path_or_img, Image.Image) else load_image(path_or_img)[0]
    img = img.convert("RGB"); img.thumbnail((max_side, max_side))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def system_prompt(classes, class_desc):
    lines = "\n".join(f"- {c}: {class_desc.get(c, '(dataset label; no description given)')}" for c in classes)
    return ("You are a meteorologist reviewing a cloud-type classifier. The images come from a 180-degree "
            "fisheye all-sky camera pointing straight up: the centre is the zenith, the circular edge is the "
            "horizon, and the black area outside the circle is not sky. The sun, lens drops, dirt and "
            "over-exposure are common artefacts and are not clouds.\n\n"
            f"The dataset's classes are:\n{lines}\n\n"
            "Judge only what is visible. If the image does not let you decide, say 'unclear' rather than guess. "
            "Write for a non-expert audience: short, concrete sentences.")


def explain_schema(classes):
    return {"type": "object", "additionalProperties": False,
            "required": ["claude_label", "agrees_with_model", "confidence", "visible_evidence",
                         "model_focus_assessment", "plain_explanation", "solar_impact", "image_quality_issue"],
            "properties": {
                "claude_label": {"type": "string", "enum": classes + ["unclear"]},
                "agrees_with_model": {"type": "boolean"},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "visible_evidence": {"type": "array", "items": {"type": "string"}},
                "model_focus_assessment": {"type": "string",
                                           "description": "Does the heat map sit on clouds, or on sun / border / artefacts?"},
                "plain_explanation": {"type": "string"},
                "solar_impact": {"type": "string",
                                 "description": "What this sky means for solar power output in the next hour"},
                "image_quality_issue": {"type": "string", "enum": QUALITY}}}


def audit_schema(classes):
    return {"type": "object", "additionalProperties": False,
            "required": ["best_label", "given_label_plausible", "confidence", "reason", "image_quality_issue"],
            "properties": {
                "best_label": {"type": "string", "enum": classes + ["unclear"]},
                "given_label_plausible": {"type": "boolean"},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "reason": {"type": "string"},
                "image_quality_issue": {"type": "string", "enum": QUALITY}}}


class Claude:
    def __init__(self, model, effort, system, dry_run=False):
        self.model, self.effort, self.system, self.dry_run = model, effort, system, dry_run
        self.use_fallbacks = True
        if not dry_run:
            import anthropic
            self.anthropic = anthropic
            self.client = anthropic.Anthropic(max_retries=4)

    def ask(self, content, schema):
        req = dict(model=self.model, max_tokens=16000,
                   system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
                   messages=[{"role": "user", "content": content}],
                   output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}})
        if self.dry_run:
            return {"_dry_run": True, "_n_images": sum(c["type"] == "image" for c in content)}, req
        A = self.anthropic
        try:
            if self.use_fallbacks:
                r = self.client.beta.messages.create(**req, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            else:
                r = self.client.messages.create(**req)
        except A.BadRequestError as e:
            if self.use_fallbacks and "fallback" in str(e).lower():
                self.use_fallbacks = False
                return self.ask(content, schema)
            return {"_error": f"bad request: {e.message}"}, None
        except A.AuthenticationError:
            sys.exit("Claude: no valid credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.")
        except A.RateLimitError:
            return {"_error": "rate limited after retries"}, None
        except A.APIStatusError as e:
            return {"_error": f"API {e.status_code}: {e.message}"}, None
        except A.APIConnectionError:
            return {"_error": "network error"}, None
        if r.stop_reason == "refusal":
            return {"_error": f"refused ({getattr(r.stop_details, 'category', None)})"}, None
        if r.stop_reason == "max_tokens":
            return {"_error": "hit max_tokens"}, None
        text = next((b.text for b in r.content if b.type == "text"), None)
        if text is None:
            return {"_error": "no text block"}, None
        out = json.loads(text)
        out["_tokens_in"], out["_tokens_out"] = r.usage.input_tokens, r.usage.output_tokens
        return out, None


def cost_guard(n_req, imgs_per_req, model, yes, dry_run):
    price = {"claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.1, 0.5)}.get(model, (4, 20))
    tin, tout = n_req * (imgs_per_req * 800 + 700), n_req * 1200
    usd = tin / 1e6 * price[0] + tout / 1e6 * price[1]
    print(f"[claude] {n_req} requests to {model}, ~{tin / 1e3:.0f}k input / ~{tout / 1e3:.0f}k output tokens "
          f"-> roughly ${usd:.2f} (rough estimate)")
    if dry_run or yes:
        return
    if sys.stdin.isatty():
        if input("send? [y/N] ").strip().lower() != "y":
            sys.exit("cancelled")
    else:
        sys.exit("non-interactive: add --yes to confirm the spend")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", help="a cv_* experiment folder (needs model_s*_f*.pt)")
    ap.add_argument("--n", type=int, default=6, help="images per category (wrong / unsure / right)")
    ap.add_argument("--test", type=int, default=0, help="also explain the N least confident val/test images")
    ap.add_argument("--claude", action="store_true")
    ap.add_argument("--audit", type=int, default=0, help="label-noise audit of the N most suspicious training labels")
    ap.add_argument("--audit-control", type=int, default=None, help="random confident-correct controls (default N/10, min 10)")
    ap.add_argument("--class-desc", help="JSON {class: description} from the organisers' label definitions")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default=None,
                    help="default: medium for --claude, low for --audit")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="build the requests and show the cost, send nothing")
    ap.add_argument("--yes", action="store_true", help="skip the spend confirmation")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    exp = Path(a.exp)
    classes, oof, test = load_exp(exp)
    ckpts = sorted(exp.glob("model_s*_f*.pt"))
    out = exp / "explain"; out.mkdir(exist_ok=True)
    rng = random.Random(a.seed)
    P = probs_of(oof, classes); y = oof["y"].to_numpy(); pred = P.argmax(1); conf = P.max(1)
    class_desc = json.load(open(a.class_desc)) if a.class_desc else {}
    system = system_prompt(classes, class_desc)

    # ---------- Grad-CAM
    results = []
    if ckpts and (a.n or a.test):
        device = pick_device(a.device)
        by_fold = {}
        for c in ckpts:
            s, f = c.stem.split("_")[1:]
            by_fold.setdefault(int(f[1:]), c)               # first seed per fold
        wrong = np.where(pred != y)[0]; wrong = wrong[np.argsort(-conf[wrong])][: a.n]
        right_all = np.where(pred == y)[0]
        unsure = right_all[np.argsort(conf[right_all])][: a.n]
        right = np.array(rng.sample(list(right_all[conf[right_all] > 0.8]), min(a.n, int((conf[right_all] > 0.8).sum()))))
        items = [dict(kind=k, file=oof.file.iloc[i], true=classes[y[i]], fold=int(oof.fold.iloc[i]))
                 for k, idx in (("wrong", wrong), ("unsure", unsure), ("right", right)) for i in idx]
        if a.test and test is not None:
            ok = test[test.status == "ok"]
            pt = probs_of(ok, classes).max(1)
            items += [dict(kind="test", file=ok.file.iloc[i], true=None, fold=min(by_fold))
                      for i in np.argsort(pt)[: a.test]]
        cache = {}
        for it in sorted(items, key=lambda t: t["fold"]):      # one model load per fold
            f = it["fold"] if it["fold"] in by_fold else min(by_fold)
            if f not in cache:
                cache.clear()
                cache[f] = load_ckpt(by_fold[f], device)
            m, tf, _ = cache[f]
            r = run_cam(it, m, tf, classes, device, out)
            if r:
                results.append(r)
        order = {"wrong": 0, "unsure": 1, "right": 2, "test": 3}
        results.sort(key=lambda r: order[r["kind"]])
        grid(results, out / "gradcam_grid.png", max(a.n, a.test, 1))
        off = np.mean([r["cam_peak_off_centre"] for r in results]) if results else 0
        print(f"[grad-cam] {len(results)} panels -> {out}/   grid: {out / 'gradcam_grid.png'}")
        print(f"  average heat on the outer ring (horizon/border): {off:.0%}"
              + ("  <- model may rely on border artefacts, check the mask" if off > 0.35 else ""))
    elif not ckpts:
        print(f"[grad-cam] skipped: no model_s*_f*.pt in {exp} (only cv.py experiments save models)")

    # ---------- Claude explanations
    if a.claude and results:
        cl = Claude(a.model, a.effort or "medium", system, a.dry_run)
        cost_guard(len(results), 2, a.model, a.yes, a.dry_run)
        from PIL import Image

        def job(r):
            truth = f"The dataset label is '{r['true']}'. " if r.get("true") else "This image has no label (unseen data). "
            content = [b64_jpeg(r["file"]), b64_jpeg(Image.open(r["panel"]), 1024),
                       {"type": "text", "text": truth + f"The classifier predicted '{r['pred']}' ({r['p1']:.0%}), second "
                        f"choice '{r['second']}' ({r['p2']:.0%}). Image 1 is the original photo, image 2 shows the "
                        "model input and its Grad-CAM heat map (red = regions that drove the prediction). "
                        "Explain this case."}]
            res, req = cl.ask(content, explain_schema(classes))
            return {**{k: r[k] for k in ("kind", "file", "true", "pred", "p1", "second", "p2", "panel")}, **res}, req
        with ThreadPoolExecutor(a.workers) as ex:
            done = list(ex.map(job, results))
        if a.dry_run:
            json.dump(done[0][1], open(out / "example_request.json", "w"), indent=1, default=str)
            print(f"[dry-run] example request (image data included) -> {out / 'example_request.json'}")
        else:
            rows = [d for d, _ in done]
            with open(out / "explanations.jsonl", "w") as fh:
                for d in rows:
                    fh.write(json.dumps(d) + "\n")
            write_md(rows, out / "explanations.md")
            ok = [d for d in rows if "_error" not in d]
            if ok:
                agree = np.mean([d["agrees_with_model"] for d in ok])
                print(f"[claude] {len(ok)}/{len(rows)} explained; Claude agrees with the model on {agree:.0%}  "
                      f"-> {out / 'explanations.md'}")
                for k in ("wrong", "unsure", "right", "test"):
                    sub = [d for d in ok if d["kind"] == k and d.get("true")]
                    if sub:
                        print(f"   {k:7s}: Claude picks the dataset label on "
                              f"{np.mean([d['claude_label'] == d['true'] for d in sub]):.0%} of {len(sub)}")

    # ---------- label-noise audit
    if a.audit:
        p_given = P[np.arange(len(y)), y]
        sus = np.argsort(p_given)[: a.audit]
        n_ctrl = a.audit_control if a.audit_control is not None else max(10, a.audit // 10)
        pool = [i for i in np.where((pred == y) & (conf > 0.9))[0] if i not in set(sus)]
        ctrl = rng.sample(pool, min(n_ctrl, len(pool)))
        todo = [(int(i), "suspect") for i in sus] + [(int(i), "control") for i in ctrl]
        cl = Claude(a.model, a.effort or "low", system, a.dry_run)
        cost_guard(len(todo), 1, a.model, a.yes, a.dry_run)

        def job(t):
            i, role = t
            content = [b64_jpeg(oof.file.iloc[i]),
                       {"type": "text", "text": f"The dataset label for this image is '{classes[y[i]]}'. Is that label "
                        "plausible? Which class fits best?"}]       # model prediction NOT shown: no anchoring
            res, req = cl.ask(content, audit_schema(classes))
            return {"file": oof.file.iloc[i], "role": role, "given": classes[y[i]], "model_pred": classes[pred[i]],
                    "p_given": round(float(p_given[i]), 4), **res}, req
        with ThreadPoolExecutor(a.workers) as ex:
            done = list(ex.map(job, todo))
        if a.dry_run:
            json.dump(done[0][1], open(out / "example_audit_request.json", "w"), indent=1, default=str)
            print(f"[dry-run] {len(todo)} requests built ({len(sus)} suspects + {len(ctrl)} controls); "
                  f"example -> {out / 'example_audit_request.json'}")
            return
        df = pd.DataFrame([d for d, _ in done])
        d = (df[df["_error"].isna()] if "_error" in df else df).copy()
        d["verdict"] = np.where(d.given_label_plausible, "label_ok",
                                np.where((d.confidence == "high") & (d.best_label != d.given) & (d.best_label != "unclear"),
                                         "likely_mislabeled", "ambiguous"))
        df = df.merge(d[["file", "verdict"]], on="file", how="left")
        df.to_csv(out / "audit.csv", index=False)
        c = d[d.role == "control"]; s = d[d.role == "suspect"]
        ctrl_dis = (c.verdict != "label_ok").mean() if len(c) else float("nan")
        print(f"\n== label audit ({len(d)}/{len(df)} answered) ==")
        print(f"  controls (model confident & right): Claude disputes {ctrl_dis:.0%} of {len(c)}  <- Claude's own noise floor")
        print(f"  suspects (model disagrees with label): " + ", ".join(f"{k} {v}" for k, v in s.verdict.value_counts().items()))
        if len(c) and ctrl_dis > 0.2:
            print("  !! Claude disputes >20% of clean controls: its idea of the classes differs from the dataset's. "
                  "Do NOT drop labels based on this audit (use it only as pitch material).")
        drop = s[s.verdict == "likely_mislabeled"][["file", "given", "best_label"]]
        drop.to_csv(out / "drop_candidates.csv", index=False)
        print("  likely mislabelled per given class: " + ", ".join(f"{k} {v}" for k, v in drop.given.value_counts().items()))
        print(f"  -> {out / 'audit.csv'}\n  -> {out / 'drop_candidates.csv'}  ({len(drop)} files)\n"
              f"  next: python cv.py <same args> --drop-csv {out / 'drop_candidates.csv'}   then compare.py old vs new")


def write_md(rows, path):
    with open(path, "w") as fh:
        fh.write("# Model explanations (Grad-CAM + Claude second opinion)\n\n")
        for d in rows:
            fh.write(f"## [{d['kind']}] {Path(d['file']).name}\n\n![panel]({Path(d['panel']).name})\n\n")
            if "_error" in d:
                fh.write(f"_Claude error: {d['_error']}_\n\n"); continue
            truth = f"label **{d['true']}**, " if d.get("true") else ""
            fh.write(f"{truth}model **{d['pred']}** ({d['p1']:.0%}), Claude **{d['claude_label']}** "
                     f"({d['confidence']} confidence, {'agrees' if d['agrees_with_model'] else 'disagrees'})\n\n"
                     f"- Evidence: {'; '.join(d['visible_evidence'])}\n- Model focus: {d['model_focus_assessment']}\n"
                     f"- Explanation: {d['plain_explanation']}\n- Solar impact: {d['solar_impact']}\n"
                     f"- Image quality: {d['image_quality_issue']}\n\n")


if __name__ == "__main__":
    main()
