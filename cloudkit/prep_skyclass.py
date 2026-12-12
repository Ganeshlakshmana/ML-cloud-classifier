"""SkyClass (TU Berlin hackathon 2026) -> cloudkit format + leak-safe pseudo-day groups.

    python prep_skyclass.py DATA_DIR          # DATA_DIR has manifest.csv, classes.json, images/

The organisers split val/test BY DAY, but image IDs are anonymous and shuffled, so we cannot
group by day directly. Pseudo-days: two training images are linked if they are more similar
(DINOv2 cosine) than almost any training image is to the val/test images, which come from OTHER
days by construction. Connected components of those links = images that must stay in one fold.
Writes DATA_DIR/train_labels.csv (image_id, label, group). Labels stay as integer strings "0".."6"
so sorted class order == the organisers' class IDs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import discover_labeled, pick_device
from evalkit import expected_ids
from probe import get_features


def main():
    d = Path(sys.argv[1])
    q = float(sys.argv[2]) if len(sys.argv) > 2 else 0.99
    man = pd.read_csv(d / "manifest.csv")
    tr = man[man.split == "train"][["image_id", "label"]].copy()
    tr["label"] = tr.label.astype(int).astype(str)
    tr.to_csv(d / "train_labels.csv", index=False)
    paths, labels, df = discover_labeled(None, str(d / "train_labels.csv"), str(d / "images"), "image_id", "label")
    ids, pfiles, _, _ = expected_ids([str(d / "images")], str(d / "sample_submission.csv"), "image_id", "prediction")
    Xtr, oktr, Xpr, okpr, _ = get_features("vit_small_patch14_dinov2", 224, True, True, paths, pfiles, pick_device(None))
    A = Xtr / np.linalg.norm(Xtr, axis=1, keepdims=True); B = Xpr / np.linalg.norm(Xpr, axis=1, keepdims=True)
    S = A @ A.T; np.fill_diagonal(S, -1)
    nn_tt = S.max(1)                          # train -> nearest OTHER train image
    nn_ht = (B @ A.T).max(1)                  # val/test -> nearest train image (always a different day)
    thr = float(np.quantile(nn_ht, q))
    print(f"nearest-neighbour cosine  train->train median {np.median(nn_tt):.3f} | val/test->train median "
          f"{np.median(nn_ht):.3f}, {q:.0%} quantile {thr:.3f}")
    print(f"train images with a neighbour closer than any cross-day pair: {(nn_tt > thr).mean():.0%} "
          f"(these would LEAK in a random split)")
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    n, comp = connected_components(csr_matrix(S > thr), directed=False)
    sizes = np.bincount(comp)
    print(f"pseudo-days: {n} groups, largest {sizes.max()} images, singletons {(sizes == 1).sum()}")
    y = np.array(labels)
    big = np.argsort(-sizes)[:8]
    for g in big:
        vc = pd.Series(y[comp == g]).value_counts()
        print(f"  group {g}: {sizes[g]} imgs, labels {dict(vc)}")
    df = df.copy(); df["group"] = [f"g{c}" for c in comp]
    df[["image_id", "label", "group"]].to_csv(d / "train_labels.csv", index=False)
    print(f"-> {d / 'train_labels.csv'}")


if __name__ == "__main__":
    main()
