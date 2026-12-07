#!/usr/bin/env python3
"""DINOv2 ViT-L/14 reference matching on the fish landmark holdout (ticket 33).

For every query frame this script selects train-only references with
``ReferenceSelector`` (``nearest1`` / ``nearest3`` / ``fixed``), extracts
DINOv2 patch features from square GT-landmark crops (or from the full frame),
and transfers the reference landmarks with one of two matchers:

``10a``  per-landmark: sample the reference descriptor at each landmark, find
         the best target patch (ratio test + quadratic sub-patch refinement),
         map the target patch centre back to full-frame pixels.
``10b``  global: dense mutual patch correspondences, RANSAC a partial-affine /
         affine / homography, and apply it to all reference landmarks.

Predictions use the canonical ``label,landmark_index,x,y,confidence`` format
(full-frame input pixels) and are scored with ``experiments/evaluate.py``.

Usage (from the repo root)::

    # full holdout, oracle crops, top-3 references, per-landmark matching
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        experiments/dinov2_matcher/run.py --split holdout --crop oracle \
        --refs nearest3 --method 10a --layers 12,18,24 \
        --out-dir .scratch/fish-landmark-detection/experiments/dinov2_matcher/nearest3_10a

    # train-only validation carve-out (no holdout fish, no eval.py)
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        experiments/dinov2_matcher/tune.py

Both scripts print the metrics table to stdout.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.dinov2_matcher import matching  # noqa: E402
from experiments.dinov2_matcher.crops import (  # noqa: E402
    FULL_H,
    FULL_W,
    SQUARE_SIZE,
    apply_points,
    full_frame_matrix,
    invert,
    oracle_crop_matrix,
    warp,
)
from experiments.dinov2_matcher.model import (  # noqa: E402
    DEFAULT_WEIGHTS,
    build_model,
    extract,
)
from experiments.dinov2_matcher.refs import (  # noqa: E402
    DATA,
    OUT_ROOT,
    ReferencePool,
    holdout_keys,
    load_all,
    stratified_subset,
    validation_keys,
)
from experiments.references import ReferenceSelector  # noqa: E402

LANDMARK_COUNT = {"f": 14, "s": 9}
# Fallback threshold used by the hybrid option of the tuner.
from experiments.roma_baseline import fuse_predictions  # noqa: E402


# --------------------------------------------------------------------------- #
# Feature bank
# --------------------------------------------------------------------------- #
class FeatureBank:
    """Per-frame tile features, crops and frame->tile matrices."""

    def __init__(self, model, device, frames, gt, layers, crop, margin,
                 size=SQUARE_SIZE, cache_size=64):
        self.model = model
        self.device = device
        self.frames = frames
        self.gt = gt
        self.layers = tuple(layers)
        self.crop = crop
        self.margin = margin
        self.size = size
        self.cache_size = cache_size
        self._cache: dict[str, dict] = {}
        self._rgbs: dict[str, np.ndarray] = {}
        from experiments.loader import load_frame_rgb

        self._load_rgb = load_frame_rgb

    def _rgb(self, key):
        if key in self._rgbs:
            return self._rgbs[key]
        fr = self.frames[key]
        rgb = self._load_rgb(
            os.path.join(ROOT, fr["source_lif"])
            if not os.path.isabs(fr["source_lif"]) else fr["source_lif"],
            fr["frame_name"],
            projection=fr["projection"] or None,
            flip_x=fr["flip_x"] == "True",
        )
        if len(self._rgbs) > 16:
            self._rgbs.clear()
        self._rgbs[key] = rgb
        return rgb

    def get(self, key: str) -> dict:
        if key in self._cache:
            return self._cache[key]
        rgb = self._rgb(key)
        h, w = rgb.shape[:2]
        if self.crop == "oracle":
            left, top, side, m = oracle_crop_matrix(
                [self.gt[key][i] for i in sorted(self.gt[key])], self.margin, self.size
            )
            tile_w = tile_h = self.size
        else:
            m = full_frame_matrix(w, h, FULL_W, FULL_H)
            tile_w, tile_h = FULL_W, FULL_H
        tile = warp(rgb, m, tile_w, tile_h)
        feats = extract(self.model, tile, self.device, self.layers)
        comb = matching.combine_layers(feats, self.layers)
        entry = {
            "feat": comb,
            "m": m,
            "m_inv": invert(m),
            "tile_w": tile_w,
            "tile_h": tile_h,
            "frame_w": w,
            "frame_h": h,
        }
        if len(self._cache) >= self.cache_size:
            # simple deterministic eviction: drop the oldest insertion
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = entry
        return entry

    def tile_points(self, entry, frame_points):
        return apply_points(entry["m"], np.asarray(frame_points, np.float64))

    def to_frame(self, entry, tile_points):
        return apply_points(entry["m_inv"], np.asarray(tile_points, np.float64))


def _local_conf(corr, ref_pt, inlier_frac):
    """Confidence from the nearest dense correspondence to a reference point."""
    if len(corr["src"]) == 0:
        return 0.0
    d = np.linalg.norm(corr["src"] - np.asarray(ref_pt)[None], axis=1)
    j = int(np.argmin(d))
    if d[j] > 4.0 * matching.PATCH:
        return 0.2 * inlier_frac
    c = float(np.clip((corr["ratio"][j] - 1.0) / 0.5, 0.0, 1.0))
    return inlier_frac * max(c, 0.05)


def transfer_pair(
    bank: FeatureBank,
    ref_key: str,
    tgt_key: str,
    method: str,
    *,
    ratio_radius: int = 2,
    ratio_min: float = 1.15,
    transform: str = "affine",
    ransac_px: float = 4.0,
    score_min: float = 0.5,
    window: int = 0,
):
    """Transfer all reference landmarks onto the target frame.

    Returns ``(xy_frame, confidence, detail)`` with ``xy_frame`` in full-frame
    input pixels, in the reference landmark order.
    """
    ref = bank.get(ref_key)
    tgt = bank.get(tgt_key)
    idx = sorted(bank.gt[ref_key])
    ref_frame_pts = np.asarray([bank.gt[ref_key][i] for i in idx], np.float64)
    ref_tile_pts = bank.tile_points(ref, ref_frame_pts)

    if method == "10a":
        r = matching.match_landmarks(
            ref["feat"], ref_tile_pts, tgt["feat"], ratio_radius=ratio_radius,
            window=window,
        )
        xy_frame = bank.to_frame(tgt, r["xy"])
        return xy_frame, r["confidence"], {
            "ratio": r["ratio"].tolist(),
            "fallback": False,
        }

    corr = matching.dense_correspondences(
        ref["feat"], tgt["feat"], ratio_radius=ratio_radius,
        ratio_min=ratio_min, score_min=score_min,
    )
    fit = matching.fit_transform(corr["src"], corr["dst"], model=transform,
                                 ransac_px=ransac_px)
    fallback = fit is None
    if fallback:
        r = matching.match_landmarks(
            ref["feat"], ref_tile_pts, tgt["feat"], ratio_radius=ratio_radius,
        )
        xy_frame = bank.to_frame(tgt, r["xy"])
        return xy_frame, 0.25 * r["confidence"], {
            "fallback": True, "n_mutual": corr["n_mutual"],
            "n_inliers": 0, "inlier_frac": 0.0, "median_residual_px": None,
        }
    tgt_tile_pts = matching.apply_transform(fit["matrix"], ref_tile_pts)
    xy_frame = bank.to_frame(tgt, tgt_tile_pts)
    conf = np.asarray(
        [_local_conf(corr, p, fit["inlier_frac"]) for p in ref_tile_pts], np.float64
    )
    return xy_frame, conf, {
        "fallback": False,
        "n_mutual": corr["n_mutual"],
        "n_inliers": fit["n_inliers"],
        "inlier_frac": fit["inlier_frac"],
        "median_residual_px": fit["median_inlier_residual_px"],
    }


# --------------------------------------------------------------------------- #
# Query loop
# --------------------------------------------------------------------------- #
def select_keys(args, frames, gt, split):
    if args.split == "holdout":
        keys = holdout_keys(frames, gt, split)
        pool = ReferencePool(ReferenceSelector(args.data_dir, cache_path=args.reference_cache))
    else:
        keys = validation_keys(frames, gt, split)
        fish = {}
        from experiments.dinov2_matcher.refs import validation_fish

        fish = validation_fish(frames, split)
        pool = ReferencePool(
            ReferenceSelector(args.data_dir, cache_path=args.reference_cache),
            exclude_fish=fish,
        )
    if args.frame_keys:
        wanted = {ln.strip() for ln in open(args.frame_keys) if ln.strip()}
        keys = [k for k in keys if k in wanted]
    if args.subset:
        keys = stratified_subset(keys, frames, split, args.subset)
    if args.limit:
        keys = keys[: args.limit]
    return keys, pool


def refs_for(pool, mode, key, k=3):
    if mode == "fixed":
        # One medoid per (view, stage); falls back to nearest for missing groups.
        sel = pool.sel
        if not hasattr(pool, "_fixed"):
            pool._fixed = {
                (r["view"], r["stage"]): r for r in sel.fixed()["references"]
            }
        ref = pool._fixed.get((sel.frames[key]["view"], sel.frames[key]["stage"]))
        if ref is None:
            return pool.nearest(key, 1)
        if ref["frame_key"] not in pool.allowed_set:
            return pool.nearest(key, 1)
        return [ref]
    n = 1 if mode == "nearest1" else k
    return pool.nearest(key, n)


def run(args) -> dict:
    import torch

    frames, gt, split = load_all(args.data_dir)
    keys, pool = select_keys(args, frames, gt, split)
    if not keys:
        raise SystemExit("no query frames selected")

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    device = args.device
    model = build_model(args.weights, device)
    bank = FeatureBank(model, device, frames, gt, layers, args.crop, args.margin,
                       size=args.size)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    jsonl = os.path.join(out_dir, "predictions.jsonl")
    done = set()
    if os.path.exists(jsonl) and not args.restart:
        with open(jsonl) as fh:
            for line in fh:
                if line.strip():
                    done.add(json.loads(line)["frame_key"])
        print(f"resuming: {len(done)} frames already complete", file=sys.stderr)
    elif args.restart and os.path.exists(jsonl):
        os.remove(jsonl)

    lat_path = os.path.join(out_dir, "latency.csv")
    new_lat = not os.path.exists(lat_path) or os.path.getsize(lat_path) == 0
    lat_fh = open(lat_path, "a", newline="")
    if new_lat:
        lat_fh.write(
            "frame_key,view,stage,n_refs,seconds,peak_alloc_gib,peak_reserved_gib,"
            "n_fallback,max_inlier_frac\n"
        )
        lat_fh.flush()

    cfg = {
        "model": "dinov2_vitl14_pretrain",
        "weights": os.path.abspath(args.weights),
        "layers": layers,
        "method": args.method,
        "crop": args.crop,
        "margin": args.margin,
        "tile": args.size if args.crop == "oracle" else [FULL_W, FULL_H],
        "references": args.refs,
        "split": args.split,
        "ratio_radius": args.ratio_radius,
        "ratio_min": args.ratio_min,
        "transform": args.transform,
        "ransac_px": args.ransac_px,
        "device": device,
        "n_query_frames": len(keys),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    is_cuda = device == "cuda"
    total_t0 = time.perf_counter()
    n_done = 0
    for qi, key in enumerate(keys, 1):
        if key in done:
            continue
        view = split[key]["view"]
        refs = refs_for(pool, args.refs, key)
        per_landmark = defaultdict(list)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        n_fallback = 0
        inlier_fracs = []
        for ref in refs:
            xy, conf, detail = transfer_pair(
                bank, ref["frame_key"], key, args.method,
                ratio_radius=args.ratio_radius,
                ratio_min=args.ratio_min,
                transform=args.transform,
                ransac_px=args.ransac_px,
                window=args.window,
            )
            n_fallback += int(detail.get("fallback", False))
            inlier_fracs.append(float(detail.get("inlier_frac", 0.0)))
            for j, idx in enumerate(sorted(gt[ref["frame_key"]])):
                per_landmark[idx].append(
                    {
                        "x": float(xy[j, 0]),
                        "y": float(xy[j, 1]),
                        "conf": float(conf[j]),
                        "cert": float(conf[j]),
                        "spread": 0.0,
                    }
                )
        seconds = time.perf_counter() - t0

        with open(jsonl, "a") as fh:
            for idx in sorted(per_landmark):
                fused = fuse_predictions(per_landmark[idx])
                fh.write(json.dumps({"frame_key": key, "landmark_index": idx, **fused}) + "\n")
        alloc = torch.cuda.max_memory_allocated(device) / 1024**3 if is_cuda else 0.0
        reserved = torch.cuda.max_memory_reserved(device) / 1024**3 if is_cuda else 0.0
        lat_fh.write(
            f"{key},{view},{frames[key]['stage']},{len(refs)},{seconds:.4f},"
            f"{alloc:.3f},{reserved:.3f},{n_fallback},"
            f"{max(inlier_fracs) if inlier_fracs else 0.0:.4f}\n"
        )
        lat_fh.flush()
        n_done += 1
        if qi % 10 == 0 or qi == len(keys):
            elapsed = time.perf_counter() - total_t0
            print(f"[{qi}/{len(keys)}] {n_done} done, "
                  f"{elapsed / max(n_done, 1):.2f} s/frame", flush=True)
    lat_fh.close()

    # Deduplicate (a killed run can leave a partial frame) and write the CSV.
    rows = {}
    with open(jsonl) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[(r["frame_key"], int(r["landmark_index"]))] = r
    pred_path = os.path.join(out_dir, "predictions.csv")
    with open(pred_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["label", "landmark_index", "x", "y", "confidence"])
        w.writeheader()
        for fk, li in sorted(rows):
            r = rows[(fk, li)]
            w.writerow({"label": fk, "landmark_index": li,
                        "x": f"{r['x']:.6f}", "y": f"{r['y']:.6f}",
                        "confidence": f"{r['confidence']:.8f}"})
    print(f"wrote {pred_path} ({len(rows)} rows)")

    result = {"config": cfg, "predictions": pred_path, "n_rows": len(rows)}
    if args.evaluate:
        ev_dir = out_dir
        cmd = [
            sys.executable, os.path.join(ROOT, "experiments", "evaluate.py"),
            "--predictions", pred_path, "--out-dir", ev_dir,
            "--split-filter", "holdout", "--threshold-um", str(args.threshold_um),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        with open(os.path.join(ev_dir, "metrics.csv"), newline="") as fh:
            for r in csv.DictReader(fh):
                if r["level"] == "overall":
                    result["overall"] = r
                    break
    with open(os.path.join(out_dir, "result.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=DATA)
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--reference-cache",
                   default=os.path.join(OUT_ROOT, "..", "thumbnail_index.npz"))
    p.add_argument("--split", choices=["holdout", "val"], default="holdout")
    p.add_argument("--crop", choices=["oracle", "full"], default="oracle")
    p.add_argument("--margin", type=float, default=0.20)
    p.add_argument("--size", type=int, default=SQUARE_SIZE)
    p.add_argument("--layers", default="12,18,24")
    p.add_argument("--method", choices=["10a", "10b"], default="10a")
    p.add_argument("--refs", choices=["nearest1", "nearest3", "fixed"], default="nearest3")
    p.add_argument("--transform", choices=["partial_affine", "affine", "homography"],
                   default="affine")
    p.add_argument("--ransac-px", type=float, default=4.0)
    p.add_argument("--ratio-radius", type=int, default=2)
    p.add_argument("--ratio-min", type=float, default=1.15)
    p.add_argument("--window", type=int, default=0,
                   help="local template window radius in patches for 10a (0 = single descriptor)")
    p.add_argument("--threshold-um", type=float, default=10.0)
    p.add_argument("--subset", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--frame-keys")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--evaluate", action="store_true", default=False)
    p.add_argument("--no-evaluate", dest="evaluate", action="store_false")
    p.add_argument("--restart", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
