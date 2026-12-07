"""Audit label/image registration and detect mirrored annotation exports.

Part of the corpus was annotated on horizontally mirrored exports: the CSV
landmark x is in the mirrored frame, so the correct raw-image coordinate is
``W - x`` (ticket 21 found the same pattern for the 60-1 z-stacks).  For every
frame this script scores the landmark cluster on the image gradient map under
the identity and the x-mirror hypothesis and stores the winner.  Frames where
neither scores well are flagged as bad labels (genuine misannotation).

Output: ``<experiments>/heatmap_oracle/label_audit.csv``.
"""

from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

from experiments.heatmap_oracle import data as D

ROOT = D.ROOT


def maps(im: np.ndarray) -> np.ndarray:
    im = im.astype(np.float32).mean(axis=2)
    gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2)


def score(g: np.ndarray, pts: np.ndarray) -> float:
    h, w = g.shape
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return float(g[yi, xi].mean() / max(float(np.median(g)), 1e-6))


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(D.OUT, "label_audit.csv"))
    args = p.parse_args(argv)

    sys.path.insert(0, ROOT)
    from experiments.loader import load_frame_rgb

    frames, split, gt = D.load_manifest()
    rows = []
    keys = [k for k in split if k in gt and frames[k]["status"] == "usable"]
    keys.sort()
    for n, key in enumerate(keys):
        fr = frames[key]
        im = load_frame_rgb(
            os.path.join(ROOT, fr["source_lif"]),
            fr["frame_name"],
            projection=fr["projection"] or None,
            flip_x=fr["flip_x"] == "True",
        )
        g = maps(im)
        w = im.shape[1]
        pts = np.asarray(gt[key], dtype=np.float32)
        s_id = score(g, pts)
        s_mx = score(g, np.c_[w - pts[:, 0], pts[:, 1]])
        use_mirror = s_mx > s_id * 1.5 and s_mx > 2.5
        rows.append(
            {
                "frame_key": key,
                "view": split[key]["view"],
                "fish_id": split[key]["fish_id"],
                "split": split[key]["split"],
                "score_identity": f"{s_id:.3f}",
                "score_mirror": f"{s_mx:.3f}",
                "mirror": int(use_mirror),
                "best_score": f"{max(s_id, s_mx):.3f}",
                "bad": int(max(s_id, s_mx) < 2.5),
            }
        )
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(keys)}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    for view in ("s", "f"):
        sub = [r for r in rows if r["view"] == view]
        print(
            f"{view}: {len(sub)} frames, mirror {sum(r['mirror'] for r in sub)}, "
            f"bad {sum(r['bad'] for r in sub)}"
        )
        for split_name in ("train", "holdout"):
            ss = [r for r in sub if r["split"] == split_name]
            print(
                f"  {split_name}: {len(ss)} frames, mirror {sum(r['mirror'] for r in ss)}, "
                f"bad {sum(r['bad'] for r in ss)}"
            )
    return rows


if __name__ == "__main__":
    main()
