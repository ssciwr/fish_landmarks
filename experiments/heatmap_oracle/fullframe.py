"""Full-frame input path for the direct heatmap (ticket 36).

The ticket-28/30 ceiling was measured on *oracle target-fish crops* (GT bbox +
20 % margin).  This module removes that crop/selector stage entirely: it feeds
the whole 1536x1024 microscopy frame, letterboxed to a fixed square-ish canvas,
and predicts all landmarks in one shot.

Two canvases are provided:

===========  =================  ============================================
tag          input (H, W)       output heatmap (stride 2)
===========  =================  ============================================
``ff768``    512 x 768          256 x 384   (~4 frame px / cell)
``ff1024``   672 x 1024         336 x 512   (~3 frame px / cell)
===========  =================  ============================================

``ff1024`` uses 672 instead of the ticket's 683 because HRNet's stride-32
fusion requires input sides divisible by 32; 672 keeps the aspect ratio to
within 1.6 % and yields a near-square 3.0 px cell.  ``ff768`` is exact (2x).

Images are resized with ``INTER_AREA``; landmarks are scaled by the same
factors so they live in canvas pixels.  No horizontal flips (the landmarks are
an ordered left/right set, same convention as the crop pipeline).  Mirror
repair is already baked into ``landmarks.csv`` by ticket 29, so coordinates are
used verbatim.

Caches are uint8 memory maps, one per view/tag, under
``$HEATMAP_FULLFRAME_ROOT/cache`` (default
``.scratch/fish-landmark-detection/experiments/heatmap_fullframe/cache``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

from experiments.heatmap_oracle import data as D

ROOT = D.ROOT
FULL_ROOT = os.environ.get(
    "HEATMAP_FULLFRAME_ROOT",
    os.path.join(D.SCRATCH, "experiments", "heatmap_fullframe"),
)

# tag -> (canvas height, canvas width)
CANVAS = {
    "ff768": (512, 768),
    "ff1024": (672, 1024),
}
# Native frame size of the corpus (all 2,342 frames are 1536x1024).
SRC_W, SRC_H = 1536, 1024


def canvas_size(tag: str) -> tuple[int, int]:
    if tag not in CANVAS:
        raise SystemExit(f"unknown canvas {tag!r}; choose from {sorted(CANVAS)}")
    return CANVAS[tag]


def cache_paths(view: str, tag: str):
    d = os.path.join(FULL_ROOT, "cache", tag)
    os.makedirs(d, exist_ok=True)
    return d, os.path.join(d, f"{view}.npy"), os.path.join(d, f"{view}.json")


def build_cache(view: str, tag: str = "ff768", force: bool = False):
    """Write a uint8 memory map of resized full frames + canvas-pixel meta."""
    sys.path.insert(0, ROOT)
    from experiments.loader import load_frame_rgb

    h, w = canvas_size(tag)
    d, img_path, meta_path = cache_paths(view, tag)
    if os.path.exists(img_path) and os.path.exists(meta_path) and not force:
        return d

    frames, split, gt = D.load_manifest()
    keys = [
        k
        for k in split
        if split[k]["view"] == view and k in gt and frames[k]["status"] == "usable"
    ]
    keys.sort()
    n = len(keys)
    arr = np.lib.format.open_memmap(
        img_path, mode="w+", dtype=np.uint8, shape=(n, h, w, 3)
    )
    meta = []
    sx, sy = w / SRC_W, h / SRC_H
    for i, key in enumerate(keys):
        fr = frames[key]
        rgb = load_frame_rgb(
            os.path.join(ROOT, fr["source_lif"]),
            fr["frame_name"],
            projection=fr["projection"] or None,
            flip_x=fr["flip_x"] == "True",
        )
        src_h, src_w = rgb.shape[:2]
        img = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        pts = np.asarray(gt[key], dtype=np.float64)
        # Per-frame factor so a non-canonical source frame still maps exactly.
        pts_canvas = pts * np.array([w / src_w, h / src_h], dtype=np.float64)
        arr[i] = img
        meta.append(
            {
                "index": i,
                "frame_key": key,
                "fish_id": split[key]["fish_id"],
                "split": split[key]["split"],
                "batch": fr["batch"],
                "stage": fr["stage"],
                "src_w": int(src_w),
                "src_h": int(src_h),
                "canvas_w": int(w),
                "canvas_h": int(h),
                "scale_x": float(fr["scale_x"]),
                "scale_y": float(fr["scale_y"]),
                "points_canvas": np.asarray(pts_canvas, dtype=np.float64).tolist(),
            }
        )
        if (i + 1) % 100 == 0:
            print(f"  {view}/{tag}: {i + 1}/{n}", flush=True)
    arr.flush()
    with open(meta_path, "w") as fh:
        json.dump(
            {
                "view": view,
                "tag": tag,
                "canvas_h": h,
                "canvas_w": w,
                "src_w": SRC_W,
                "src_h": SRC_H,
                "n": n,
                "items": meta,
            },
            fh,
        )
    print(f"  {view}/{tag}: wrote {img_path} ({n} frames, {h}x{w})", flush=True)
    return d


def load_cache(view: str, tag: str = "ff768"):
    d, img_path, meta_path = cache_paths(view, tag)
    imgs = np.load(img_path, mmap_mode="r")
    with open(meta_path) as fh:
        meta = json.load(fh)
    return imgs, meta["items"], meta


def make_targets(pts: np.ndarray, k: int, canvas_h: int, canvas_w: int,
                 stride: int, sigma: float) -> np.ndarray:
    """Gaussian heatmap targets (K, H//stride, W//stride) for canvas points."""
    ho, wo = canvas_h // stride, canvas_w // stride
    yy, xx = np.mgrid[0:ho, 0:wo].astype(np.float32)
    out = np.zeros((len(pts), k, ho, wo), np.float32)
    for b in range(len(pts)):
        for c in range(k):
            px, py = pts[b, c, 0] / stride, pts[b, c, 1] / stride
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            out[b, c] = np.exp(-d2 / (2.0 * sigma ** 2))
    return out


class FullFrameDataset:
    """Full-frame images with the crop pipeline's geometric/photometric aug."""

    def __init__(self, imgs, items, k, train: bool, canvas_h: int, canvas_w: int,
                 aug: str = "full"):
        self.imgs = imgs
        self.items = items
        self.k = k
        self.train = train
        self.canvas_h = canvas_h
        self.canvas_w = canvas_w
        self.aug = aug
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        img = self.imgs[item["index"]].astype(np.float32)
        pts = np.asarray(item["points_canvas"], dtype=np.float32)
        if self.train:
            # Reuse the exact crop-pipeline augmentation (rotation/scale/
            # translation + gain/bias/gamma/noise/blur).  It only reads
            # ``self.rng`` and ``self.aug`` and works on rectangular images.
            img, pts = D.CropDataset._augment(self, img, pts)
        img = D.CropDataset._normalize(img)
        return img.transpose(2, 0, 1).copy(), pts


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--view", choices=["s", "f", "both"], default="both")
    p.add_argument("--tag", choices=sorted(CANVAS), default="ff768")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    views = ("s", "f") if args.view == "both" else (args.view,)
    for v in views:
        build_cache(v, args.tag, force=args.force)


if __name__ == "__main__":
    main()
