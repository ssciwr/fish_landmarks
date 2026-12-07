#!/usr/bin/env python3
"""Verify the fixed LIF loader against the reference TIFF (ticket 17).

Run from the repo root:

    .venv/bin/python experiments/verify_loader.py

Writes:
    .scratch/fish-landmark-detection/overlays/loader_fixed.png
    .scratch/fish-landmark-detection/overlays/loader_frames_thumbnails.png
    .scratch/fish-landmark-detection/overlays/loader_frames/*.png
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from readlif.reader import LifFile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.loader import load_frame_rgb  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OVER = os.path.join(ROOT, ".scratch", "fish-landmark-detection", "overlays")
TIFF = os.path.join(OVER, "58-2.tiff")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# frame name, LIF path, short description
FRAMES = [
    ("58-2_5dph_32_f", "data/Images/Batch1/58-2.lif", "frontal, reference TIFF"),
    ("13-2_1dph_5_s", "data/Images/Batch3/13-2.lif", "sagittal"),
    ("72-2_1dph_5_s", "data/Images/Batch5_1/72-2.lif", "sagittal"),
    ("39-1_3dph_05_f", "data/Images/Batch6/11-1_39-1.lif", "frontal"),
    ("129-1_stage37_5_f", "data/Images/Batch2/mikk_expand_embryo_4.lif", "frontal"),
]


def stretch(rgb: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Per-channel percentile stretch to 0-255, then mean across RGB."""
    out = np.empty(rgb.shape[:2], dtype=np.float32)
    planes = []
    for c in range(rgb.shape[2]):
        a = rgb[..., c].astype(np.float32)
        lo, hi = np.percentile(a, (lo_pct, hi_pct))
        if hi <= lo:
            hi = lo + 1.0
        planes.append(np.clip((a - lo) / (hi - lo), 0, 1))
    out = np.mean(planes, axis=0)
    return (out * 255).astype(np.uint8)


def buggy_readlif(path: str, name: str) -> np.ndarray:
    image = LifFile(path).get_image_by_name(name)
    return np.stack(
        [np.asarray(image.get_frame(0, 0, c)) for c in range(image.channels)],
        axis=-1,
    )


def panel(rgb: np.ndarray, title: str, width: int = 720) -> Image.Image:
    gray = stretch(rgb)
    im = Image.fromarray(gray, "L").convert("RGB")
    h = int(im.height * width / im.width)
    im = im.resize((width, h), Image.LANCZOS)
    canvas = Image.new("RGB", (width, h + 44), (24, 24, 26))
    canvas.paste(im, (0, 44))
    d = ImageDraw.Draw(canvas)
    d.text((12, 12), title, font=ImageFont.truetype(FONT, 24), fill=(255, 255, 255))
    return canvas


def metrics(fixed: np.ndarray, ref: np.ndarray) -> dict:
    rows = {}
    for c, name in enumerate("RGB"):
        a = fixed[..., c].astype(np.float64)
        b = ref[..., c].astype(np.float64)
        rows[f"pearson_{name}"] = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        # Difference after per-channel normalisation (white balance agnostic).
        az = (a - a.mean()) / (a.std() + 1e-9)
        bz = (b - b.mean()) / (b.std() + 1e-9)
        rows[f"norm_mae_{name}"] = float(np.abs(az - bz).mean())
        # Edge (gradient magnitude) correlation: structural agreement.
        ag = np.hypot(*np.gradient(a))
        bg = np.hypot(*np.gradient(b))
        rows[f"edge_pearson_{name}"] = float(np.corrcoef(ag.ravel(), bg.ravel())[0, 1])
    rows["global_pearson"] = float(
        np.corrcoef(fixed.astype(np.float64).ravel(), ref.astype(np.float64).ravel())[0, 1]
    )
    rows["exact_equal"] = bool(np.array_equal(fixed, ref))
    return rows


def main() -> None:
    os.makedirs(OVER, exist_ok=True)
    thumbs_dir = os.path.join(OVER, "loader_frames")
    os.makedirs(thumbs_dir, exist_ok=True)

    # --- 1. Reference comparison for 58-2 ---------------------------------
    name, path, _ = FRAMES[0]
    ref = np.asarray(Image.open(TIFF).convert("RGB"))
    fixed = load_frame_rgb(os.path.join(ROOT, path), name)
    buggy = buggy_readlif(os.path.join(ROOT, path), name)
    stats = metrics(fixed, ref)

    p1 = panel(buggy, "readlif (buggy)  |  per-channel r ~ 0")
    p2 = panel(fixed, "fixed loader  |  bit-identical to TIFF")
    p3 = panel(ref, "reference TIFF")
    sheet = Image.new("RGB", (p1.width * 3 + 16, p1.height), (18, 18, 20))
    for i, p in enumerate((p1, p2, p3)):
        sheet.paste(p, (i * (p1.width + 8), 0))
    out = os.path.join(OVER, "loader_fixed.png")
    sheet.save(out, optimize=True)
    print("wrote", out)
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # --- 2. Multi-frame thumbnails ---------------------------------------
    tiles = []
    for name, path, note in FRAMES:
        full = os.path.join(ROOT, path)
        fixed = load_frame_rgb(full, name)
        buggy = buggy_readlif(full, name)
        fixed_t = panel(fixed, f"{name}  fixed ({note})", 640)
        buggy_t = panel(buggy, f"{name}  readlif (buggy)", 640)
        tile = Image.new("RGB", (fixed_t.width * 2 + 8, fixed_t.height), (18, 18, 20))
        tile.paste(buggy_t, (0, 0))
        tile.paste(fixed_t, (fixed_t.width + 8, 0))
        tile.save(os.path.join(thumbs_dir, f"{name}.png"), optimize=True)
        tiles.append(tile)
        print("wrote", os.path.join(thumbs_dir, f"{name}.png"))

    cols = 2
    tw, th = 900, 320
    pad = 8
    rows = (len(tiles) + cols - 1) // cols
    contact = Image.new(
        "RGB",
        (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad),
        (18, 18, 20),
    )
    for i, tile in enumerate(tiles):
        t = tile.resize((tw, th), Image.LANCZOS)
        c, r = i % cols, i // cols
        contact.paste(t, (pad + c * (tw + pad), pad + r * (th + pad)))
    out2 = os.path.join(OVER, "loader_frames_thumbnails.png")
    contact.save(out2, optimize=True)
    print("wrote", out2)

    # --- 3. Machine-readable metrics -------------------------------------
    metrics_path = os.path.join(OVER, "loader_metrics.csv")
    with open(metrics_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(stats))
        writer.writeheader()
        writer.writerow(stats)
    print("wrote", metrics_path)


if __name__ == "__main__":
    main()
