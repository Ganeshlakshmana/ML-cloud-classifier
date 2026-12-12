"""Snapshot of the REAL fold-0 ConvNeXt for dashboard/network.html (CPU only, < 2 min).

    cloudkit/.venv/bin/python dashboard/network_snapshot.py

What it computes (honest, nothing decorative):
  * N held-out images = fold-0 validation images from runs/folds_5.csv (the fold-0 model
    never trained on them), stratified sample.
  * forward hooks on model.stem and model.stages[0..3] -> spatially mean-pooled channel
    activations; model.forward_head(pre_logits=True) -> pooled 768-d features; softmax output
    (single view, no TTA).
  * per hidden layer: the 8 channels with the highest mean activation over the N images.
  * edges between consecutive hidden layers: Pearson r of those nodes' activations across the
    N images (strongest |r| kept); pooled -> output: the real head.fc.weight[class, channel].
  * a handful of showcase images (several classes, incl. misclassified ones) with thumbnails,
    probabilities and per-layer node activations normalised 0-1 within each layer.
Writes dashboard/data/network_snapshot.json
"""
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cloudkit"))
from common import load_image  # noqa: E402
from predict import load_models  # noqa: E402

RUN = ROOT / "runs" / "cv_convnext_tiny.in12k_ft_in1k_288_e12"
CKPT = RUN / "model_s0_f0.pt"
FOLDS = ROOT / "runs" / "folds_5.csv"
CLASSES_JSON = ROOT / "data" / "skyclass" / "classes.json"
OUT = Path(__file__).resolve().parent / "data" / "network_snapshot.json"
N_IMAGES = 96
K_NODES = 8
K_EDGES = 20
SEED = 0


def stratified_sample(df, n, seed):
    rng = np.random.default_rng(seed)
    counts = df.label.value_counts()
    quota = {c: max(2, int(round(n * k / len(df)))) for c, k in counts.items()}
    while sum(quota.values()) > n:                       # trim the largest class first
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[max(counts.index, key=lambda c: counts[c] - quota[c])] += 1
    parts = [g.iloc[rng.permutation(len(g))[:min(quota[c], len(g))]] for c, g in df.groupby("label")]
    return pd.concat(parts).sort_values("file").reset_index(drop=True)


def thumb_b64(pil, size=200):
    im = pil.copy()
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    t0 = time.time()
    torch.set_num_threads(4)                                 # leave cores for the training job
    dev = torch.device("cpu")
    models, ck_classes = load_models([str(CKPT)], dev)
    model, tf, ck = models[0]
    names = json.loads(CLASSES_JSON.read_text())
    cls_names = [names[int(c)] if str(c).isdigit() and int(c) < len(names) else str(c) for c in ck_classes]
    cls_idx = {str(c): i for i, c in enumerate(ck_classes)}

    folds = pd.read_csv(FOLDS)
    fold_id = int(ck.get("fold", 0))
    va = folds[folds.fold == fold_id].copy()
    va["label"] = va.label.astype(str)
    sample = stratified_sample(va, N_IMAGES, SEED)

    # ---- hooks -------------------------------------------------------------------------
    taps = {}
    hook_mods = [("stem", model.stem)] + [(f"stage{i + 1}", model.stages[i]) for i in range(4)]
    for key, mod in hook_mods:
        mod.register_forward_hook(lambda m, i, o, key=key: taps.__setitem__(key, o.float().mean((2, 3))))

    acts = {k: [] for k, _ in hook_mods}
    acts["pooled"] = []
    probs, thumbs, ok_rows = [], [], []
    batch_x, batch_rows = [], []

    def flush():
        if not batch_x:
            return
        with torch.no_grad():
            x = torch.stack(batch_x).to(dev)
            feats = model.forward_features(x)
            pooled = model.forward_head(feats, pre_logits=True)
            logits = model.head.fc(pooled)
        for k, _ in hook_mods:
            acts[k].append(taps[k].cpu().numpy())
        acts["pooled"].append(pooled.float().cpu().numpy())
        probs.append(logits.float().softmax(-1).cpu().numpy())
        ok_rows.extend(batch_rows)
        batch_x.clear(); batch_rows.clear()

    for i, r in sample.iterrows():
        img, status = load_image(r.file)
        if img is None:
            print(f"[skip] {r.file}: {status}")
            continue
        batch_x.append(tf(img))
        batch_rows.append(i)
        thumbs.append(tf.transforms[0](img))
        if len(batch_x) == 16:
            flush()
    flush()
    acts = {k: np.concatenate(v) for k, v in acts.items()}
    probs = np.concatenate(probs)
    sample = sample.loc[ok_rows].reset_index(drop=True)
    n = len(sample)
    y = np.array([cls_idx[l] for l in sample.label])
    pred = probs.argmax(1)
    print(f"[fwd] {n} images in {time.time() - t0:.1f}s, single-view acc {np.mean(pred == y):.3f}")

    # ---- layers / nodes ----------------------------------------------------------------
    layer_keys = ["stem", "stage1", "stage2", "stage3", "stage4", "pooled"]
    meta = {
        "stem": ("Stem", "conv 4x4 stride 4", "model.stem (conv + LayerNorm)"),
        "stage1": ("Stage 1", "GELU", "model.stages[0] · 3 ConvNeXt blocks"),
        "stage2": ("Stage 2", "GELU", "model.stages[1] · 3 blocks"),
        "stage3": ("Stage 3", "GELU", "model.stages[2] · 9 blocks"),
        "stage4": ("Stage 4", "GELU", "model.stages[3] · 3 blocks"),
        "pooled": ("Pooled", "avg pool", "global avg pool + LayerNorm"),
    }
    sel, vals = {}, {}
    layers = []
    for k in layer_keys:
        a = acts[k]                                         # (n, C)
        sd = a.std(0)
        live = sd >= 0.1 * np.median(sd)                    # skip (near-)constant channels
        order = [c for c in np.argsort(-a.mean(0)) if live[c]]
        top = np.array(order[:K_NODES])
        sel[k] = top
        v = a[:, top]                                       # (n, 8)
        vals[k] = v
        lo, hi = np.percentile(v, 2, axis=0), np.percentile(v, 98, axis=0)   # per-channel range
        title, chip, desc = meta[k]
        layers.append(dict(key=k, title=title, chip=chip, desc=desc, channels=int(a.shape[1]),
                           nodes=[int(c) for c in top], mean=[round(float(m), 4) for m in v.mean(0)],
                           std=[round(float(x), 4) for x in v.std(0)],
                           lo=[round(float(x), 5) for x in lo], hi=[round(float(x), 5) for x in hi],
                           skipped_constant=int((~live).sum())))
    rng_of = {L["key"]: (np.array(L["lo"]), np.array(L["hi"])) for L in layers}

    def norm01(k, v):
        """Activation relative to that channel's own range over the N held-out images (p2..p98)."""
        lo, hi = rng_of[k]
        return np.clip((v - lo) / np.maximum(hi - lo, 1e-8), 0, 1)

    def norm_layer(v):
        """Plain min-max across the 8 shown nodes of one layer for one image."""
        return (v - v.min()) / max(v.max() - v.min(), 1e-8)

    # ---- edges -------------------------------------------------------------------------
    edges = []
    for a_key, b_key in zip(layer_keys[:-1], layer_keys[1:]):
        A, B = vals[a_key], vals[b_key]
        Az = (A - A.mean(0)) / (A.std(0) + 1e-8)
        Bz = (B - B.mean(0)) / (B.std(0) + 1e-8)
        R = Az.T @ Bz / len(A)                              # (8, 8) Pearson r
        flat = np.argsort(-np.abs(R).ravel())[:K_EDGES]
        es = [dict(s=int(f // K_NODES), t=int(f % K_NODES), w=round(float(R.ravel()[f]), 4)) for f in flat]
        edges.append(dict(src=a_key, dst=b_key, kind="corr", edges=es))
    W = model.head.fc.weight.detach().float().cpu().numpy()   # (7, 768)
    bias = model.head.fc.bias.detach().float().cpu().numpy()
    es = [dict(s=j, t=c, w=round(float(W[c, sel["pooled"][j]]), 5)) for j in range(K_NODES) for c in range(len(cls_names))]
    edges.append(dict(src="pooled", dst="output", kind="weight", edges=es))

    # ---- showcase ----------------------------------------------------------------------
    conf = probs[np.arange(n), pred]
    chosen = []
    for c in range(len(cls_names)):                          # one confident correct per class
        idx = np.where((y == c) & (pred == c))[0]
        if len(idx):
            chosen.append(int(idx[np.argmax(conf[idx])]))
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-conf[wrong])]                  # most confident mistakes first
    mist, seen_pairs = [], set()
    for i in wrong:
        if (y[i], pred[i]) in seen_pairs:
            continue
        seen_pairs.add((y[i], pred[i]))
        mist.append(int(i))
        if len(mist) == 2:
            break
    order = list(chosen)                                     # interleave mistakes (not first / last)
    for j, m in enumerate(mist):
        order.insert(min(len(order), 3 + j * 4), m)

    showcase = []
    for i in order:
        pooled_raw = vals["pooled"][i]
        contrib = [[round(float(W[c, sel["pooled"][j]] * pooled_raw[j]), 4) for c in range(len(cls_names))]
                   for j in range(K_NODES)]
        showcase.append(dict(
            image_id=Path(sample.file[i]).stem, group=str(sample.group[i]),
            thumb=thumb_b64(thumbs[i]),
            true=int(y[i]), pred=int(pred[i]), correct=bool(y[i] == pred[i]),
            probs=[round(float(p), 4) for p in probs[i]],
            acts={k: [round(float(x), 4) for x in norm01(k, vals[k][i])] for k in layer_keys},
            acts_layer={k: [round(float(x), 4) for x in norm_layer(vals[k][i])] for k in layer_keys},
            raw={k: [round(float(x), 4) for x in vals[k][i]] for k in layer_keys},
            contrib=contrib,
        ))

    out = dict(
        generated=time.strftime("%Y-%m-%d %H:%M:%S"),
        model=ck.get("model_name"), img_size=int(ck.get("img_size", 288)), checkpoint=str(CKPT.relative_to(ROOT)),
        fold=fold_id, ckpt_epoch=ck.get("epoch"), n_images=int(n), n_correct=int(np.sum(pred == y)),
        k_nodes=K_NODES, k_edges=K_EDGES, classes=cls_names, class_ids=[str(c) for c in ck_classes],
        fc_bias=[round(float(b), 4) for b in bias],
        layers=layers, edges=edges, showcase=showcase,
        notes=("Nodes = 8 channels with highest mean (spatially pooled) activation over the held-out images "
               "(constant channels skipped); node glow (acts) = activation relative to that channel's p2..p98 "
               "range over the same images (acts_layer = min-max within the layer's 8 nodes); "
               "hidden edges = Pearson correlation of node activations across those images; output edges = "
               "real head.fc weights. Probabilities are single-view softmax (no TTA)."),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"[done] {OUT} ({OUT.stat().st_size / 1024:.0f} KB) showcase={len(showcase)} "
          f"({sum(not s['correct'] for s in showcase)} misclassified) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
