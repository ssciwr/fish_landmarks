"""Export fish-centred training crops for glue-factory homography training.

Only ``split.csv`` train rows with clean labels are used; holdout fish never
enter the export.  Each crop is square, centred on the ground-truth landmark
bounding box, with a margin, and resized to ``--size`` pixels.  LIF z-stack
projection / horizontal-flip overrides from ``frames.csv`` are applied through
the fixed loader.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.loader import load_frame_rgb  # noqa: E402

DATA = ROOT / ".scratch" / "fish-landmark-detection" / "data"
OUT = ROOT / ".scratch" / "fish-landmark-detection" / "experiments" / "lightglue_finetune" / "homography_data"


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def frame_hash(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def square_crop(rgb: np.ndarray, xy: np.ndarray, size: int, margin: float = 0.25) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half = max(x1 - x0, y1 - y0) * (0.5 + margin)
    half = max(half, 24.0)
    # clamp the square window to the image; keep the requested side length.
    left = int(round(cx - half))
    top = int(round(cy - half))
    side = int(round(2 * half))
    left = max(0, min(left, w - side)) if side <= w else 0
    top = max(0, min(top, h - side)) if side <= h else 0
    right = min(w, left + side)
    bottom = min(h, top + side)
    crop = rgb[top:bottom, left:right]
    if crop.shape[0] != crop.shape[1]:
        pad = max(crop.shape[:2])
        canvas = np.zeros((pad, pad, 3), dtype=crop.dtype)
        canvas[: crop.shape[0], : crop.shape[1]] = crop
        crop = canvas
    img = Image.fromarray(crop).resize((size, size), Image.BILINEAR)
    return np.asarray(img)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--margin", type=float, default=0.25)
    args = parser.parse_args(argv)

    frames = {r["frame_key"]: r for r in read_csv(DATA / "frames.csv")}
    split = {r["frame_key"]: r for r in read_csv(DATA / "split.csv")}
    gt: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for r in read_csv(DATA / "landmarks.csv"):
        if r["status"] == "usable":
            gt[r["frame_key"]][int(r["landmark_index"])] = (float(r["x"]), float(r["y"]))

    keys = sorted(k for k, r in split.items() if r["split"] == "train" and len(gt.get(k, {})) > 0)
    image_dir = OUT / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for key in tqdm(keys, desc="export crops"):
        fr = frames[key]
        pts = gt[key]
        xy = np.asarray([pts[i] for i in sorted(pts)], dtype=np.float64)
        rgb = load_frame_rgb(
            str(ROOT / fr["source_lif"]),
            fr["frame_name"],
            projection=fr["projection"] or None,
            flip_x=str(fr["flip_x"]).lower() == "true",
        )
        crop = square_crop(rgb, xy, args.size, args.margin)
        name = frame_hash(key) + ".png"
        Image.fromarray(crop).save(image_dir / name, optimize=False)
        names.append(name)

    list_path = OUT / "train.txt"
    list_path.write_text("\n".join(names) + "\n")
    print(f"wrote {len(names)} crops to {image_dir}")
    print(f"image list: {list_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
