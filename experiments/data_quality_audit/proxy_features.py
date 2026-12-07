"""Image-support features for already-excluded (misregistered) frames.

The 239 ``label_quality=misregistered`` frames are the only *labelled* gross
label-error examples in the corpus.  They are not in the split/cache, so this
script rebuilds the same GT-bbox+20 % crop from the LIF with the canonical
loader and computes the per-landmark features used by ``audit.py``.  They serve
as a supervised proxy for validating a detector; they are never used to set a
threshold (thresholds are calibrated on clean train quantiles).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from experiments.heatmap_oracle import data as D  # noqa: E402
from experiments.data_quality_audit.landmark_features import (  # noqa: E402
    FIELDS,
    gradient_map,
    structure_coherence,
)

SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
OUT = os.path.join(SCRATCH, "experiments", "data_quality_audit")
SIZE = 384


def load_all_landmarks():
    pts: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(SCRATCH, "data", "landmarks.csv"))):
        pts[r["frame_key"]][int(r["landmark_index"])] = (
            float(r["x"]),
            float(r["y"]),
        )
    return pts


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(OUT, "misregistered_features.csv"))
    args = p.parse_args(argv)
    from experiments.loader import load_frame_rgb

    frames = {r["frame_key"]: r for r in D.read_csv(os.path.join(SCRATCH, "data", "frames.csv"))}
    keys = sorted(
        k for k, r in frames.items() if r["label_quality"] == "misregistered"
    )
    pts_all = load_all_landmarks()
    rows = []
    for n, key in enumerate(keys):
        fr = frames[key]
        arr = np.asarray(
            [pts_all[key][i] for i in sorted(pts_all[key])], dtype=np.float64
        )
        rgb = load_frame_rgb(
            os.path.join(ROOT, fr["source_lif"]),
            fr["frame_name"],
            projection=fr["projection"] or None,
            flip_x=fr["flip_x"] == "True",
        )
        left, top, side = D.crop_box(arr, D.MARGIN)
        m = D.crop_matrix(left, top, side, size=SIZE)
        crop = cv2.warpAffine(
            rgb,
            m[:2],
            (SIZE, SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pts_h = np.concatenate([arr, np.ones((len(arr), 1))], axis=1)
        pts = (m @ pts_h.T).T[:, :2]
        gray = crop.astype(np.float32).mean(axis=2)
        g = gradient_map(crop)
        coh = structure_coherence(gray)
        gmed = max(float(np.median(g)), 1e-6)
        thr = max(float(np.percentile(g, 90)), 1e-6)
        edge = (g >= thr).astype(np.uint8)
        dist = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5)
        masks = {}
        for tag, plane in (
            ("dark", 255 - crop[..., 1].astype(np.uint8)),
            ("blue", crop[..., 2].astype(np.int16) - crop[..., 1].astype(np.int16)),
        ):
            chan = np.clip(plane, 0, 255).astype(np.uint8)
            _, mask = cv2.threshold(chan, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            nm, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            if nm > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                largest = 1 + int(np.argmax(areas))
                big = {
                    i + 1 for i, a in enumerate(areas) if a >= 0.1 * areas.max()
                }
            else:
                largest, big = 0, set()
            masks[tag] = (lab, largest, big)
        sx = float(fr["scale_x_override"] or fr["scale_x"])
        sy = float(fr["scale_y_override"] or fr["scale_y"])
        upx = (side / SIZE) / max(sx, 1e-6)
        for j, (x, y) in enumerate(pts):
            xi = int(np.clip(round(x), 0, SIZE - 1))
            yi = int(np.clip(round(y), 0, SIZE - 1))
            r = 5
            patch = gray[
                max(0, yi - r):min(SIZE, yi + r + 1),
                max(0, xi - r):min(SIZE, xi + r + 1),
            ]
            rows.append(
                {
                    "frame_key": key,
                    "landmark_index": j,
                    "view": fr["view"],
                    "fish_id": fr["fish_id"],
                    "split": "misregistered",
                    "batch": fr["batch"],
                    "stage": fr["stage"],
                    "scale_x": sx,
                    "scale_y": sy,
                    "um_per_crop_px": upx,
                    "crop_px": SIZE,
                    "grad": float(g[yi, xi] / gmed),
                    "edge_dist_px": float(dist[yi, xi]),
                    "edge_dist_um": float(dist[yi, xi] * upx),
                    "patch_std": float(patch.std()),
                    "patch_contrast": float(
                        np.percentile(patch, 95) - np.percentile(patch, 5)
                    ),
                    "coherence": float(coh[yi, xi]),
                    "on_largest": int(
                        int(masks["dark"][0][yi, xi]) == masks["dark"][1]
                    ),
                    "on_big": int(
                        int(masks["dark"][0][yi, xi]) in masks["dark"][2]
                    ),
                    "on_largest_blue": int(
                        int(masks["blue"][0][yi, xi]) == masks["blue"][1]
                    ),
                    "on_big_blue": int(
                        int(masks["blue"][0][yi, xi]) in masks["blue"][2]
                    ),
                    "n_big": len(masks["blue"][2]),
                    "n_big_dark": len(masks["dark"][2]),
                }
            )
        if (n + 1) % 40 == 0:
            print(f"  misregistered {n + 1}/{len(keys)}", flush=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {args.out} ({len(rows)} landmarks, {len(keys)} frames)")


if __name__ == "__main__":
    main()
