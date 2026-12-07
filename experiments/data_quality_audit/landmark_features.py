"""Per-landmark, model-independent image-support features (ticket 37).

Reads the ticket-28/30 oracle-crop cache (GT bbox + 20 % margin, 384 px, with
the ticket-29 mirror repair already baked in) and writes one row per landmark:
local gradient support, distance to the nearest strong edge, patch contrast,
structure-tensor coherence and connected-mask support.  Geometry features are
computed separately from the canonical manifest so they can be calibrated on
the train split only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
CACHE = os.path.join(SCRATCH, "experiments", "heatmap_oracle")
OUT = os.path.join(SCRATCH, "experiments", "data_quality_audit")

FIELDS = [
    "frame_key", "landmark_index", "view", "fish_id", "split", "batch", "stage",
    "scale_x", "scale_y", "um_per_crop_px", "crop_px", "grad", "edge_dist_px",
    "edge_dist_um", "patch_std", "patch_contrast", "coherence",
    "on_largest", "on_big", "on_largest_blue", "on_big_blue", "n_big",
    "n_big_dark",
]


def gradient_map(im: np.ndarray) -> np.ndarray:
    gray = im.astype(np.float32).mean(axis=2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2)


def structure_coherence(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2)
    return np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)


def _frame_scales() -> dict[str, tuple[float, float]]:
    with open(os.path.join(SCRATCH, "data", "frames.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {
        r["frame_key"]: (
            float(r["scale_x_override"] or r["scale_x"]),
            float(r["scale_y_override"] or r["scale_y"]),
        )
        for r in rows
    }


def extract_view(view: str, scales: dict[str, tuple[float, float]]) -> list[dict]:
    crops = np.load(os.path.join(CACHE, view, "crops_fixed.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(CACHE, view, "meta_fixed.json")))["items"]
    size = int(crops.shape[1])
    rows = []
    for it in meta:
        im = np.asarray(crops[it["index"]])
        gray = im.astype(np.float32).mean(axis=2)
        g = gradient_map(im)
        coh = structure_coherence(gray)
        gmed = max(float(np.median(g)), 1e-6)
        thr = max(float(np.percentile(g, 90)), 1e-6)
        edge = (g >= thr).astype(np.uint8)
        dist = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5)
        pts = np.asarray(it["points_crop"], float)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, size - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, size - 1)
        side = float(it["side"])
        scale_x, scale_y = scales.get(it["frame_key"], (3.0, 3.0))
        um_per_px = (side / size) / max(scale_x, 1e-6)
        # Two classical masks.  The specimen is dark on a bright field (green
        # inverse-Otsu) and blue-stained relative to the background (B-G Otsu;
        # plant matter/stems are brown, i.e. B-G near zero).
        masks = {}
        for tag, plane in (
            ("dark", 255 - im[..., 1].astype(np.uint8)),
            ("blue", im[..., 2].astype(np.int16) - im[..., 1].astype(np.int16)),
        ):
            chan = np.clip(plane, 0, 255).astype(np.uint8)
            _, m = cv2.threshold(chan, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
            if n > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                largest = 1 + int(np.argmax(areas))
                big = {
                    i + 1 for i, a in enumerate(areas) if a >= 0.1 * areas.max()
                }
            else:
                largest, big = 0, set()
            masks[tag] = (lab, largest, big)
        for j, (x, y) in enumerate(zip(xi, yi)):
            r = 5
            x0, x1 = max(0, x - r), min(size, x + r + 1)
            y0, y1 = max(0, y - r), min(size, y + r + 1)
            patch = gray[y0:y1, x0:x1]
            rows.append(
                {
                    "frame_key": it["frame_key"],
                    "landmark_index": j,
                    "view": view,
                    "fish_id": it["fish_id"],
                    "split": it["split"],
                    "batch": it["batch"],
                    "stage": it["stage"],
                    "scale_x": it.get("scale_x", ""),
                    "scale_y": it.get("scale_y", ""),
                    "um_per_crop_px": um_per_px,
                    "crop_px": size,
                    "grad": float(g[y, x] / gmed),
                    "edge_dist_px": float(dist[y, x]),
                    "edge_dist_um": float(dist[y, x] * um_per_px),
                    "patch_std": float(patch.std()),
                    "patch_contrast": float(
                        np.percentile(patch, 95) - np.percentile(patch, 5)
                    ),
                    "coherence": float(coh[y, x]),
                    "on_largest": int(
                        int(masks["dark"][0][y, x]) == masks["dark"][1]
                    ),
                    "on_big": int(int(masks["dark"][0][y, x]) in masks["dark"][2]),
                    "on_largest_blue": int(
                        int(masks["blue"][0][y, x]) == masks["blue"][1]
                    ),
                    "on_big_blue": int(
                        int(masks["blue"][0][y, x]) in masks["blue"][2]
                    ),
                    "n_big": len(masks["blue"][2]),
                    "n_big_dark": len(masks["dark"][2]),
                }
            )
        if (it["index"] + 1) % 200 == 0:
            print(f"  {view}: {it['index'] + 1}/{len(meta)}", flush=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(OUT, "landmark_features.csv"))
    args = p.parse_args(argv)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    scales = _frame_scales()
    for view in ("s", "f"):
        rows += extract_view(view, scales)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {args.out} ({len(rows)} landmarks)")


if __name__ == "__main__":
    main()
