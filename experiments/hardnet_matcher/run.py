#!/usr/bin/env python3
"""Ticket 31: KeyNet + HardNet reference-based landmark transfer.

Run from the repository root::

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        experiments/hardnet_matcher/run.py --limit 8          # smoke
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        experiments/hardnet_matcher/run.py                    # full 332-frame holdout

Two transfer arms, both from kornia's pretrained KeyNet detector (grayscale,
32x32 patches) and HardNet descriptor (128-d, L2-normalised):

``10b`` global transform
    Detect KeyNet LAFs on the reference and target frames, describe them with
    HardNet, ``match_snn(th=0.9)`` the two descriptor sets, fit a robust
    partial-affine / affine / homography with OpenCV RANSAC, and warp every
    reference landmark into the target.

``10a`` per-landmark
    Treat each reference landmark as a LAF centre (scale = median
    nearest-neighbour landmark distance, identity rotation), extract its 32x32
    HardNet patch, and ``match_snn`` those landmark descriptors against the
    target's KeyNet descriptors.  Each landmark maps to the matched target
    keypoint.

Reference modes mirror the RoMa baseline: ``nearest`` (top-1 train frame) and
``nearest3`` (top-3 train frames, per-landmark weighted-median fusion).
References are built by ``experiments.references.ReferenceSelector`` and are
train-only (split == train, status == usable, quality == ok); the selector's
leak assertions run for every query.

Luminance
---------
All three LIF channels are loaded by ``experiments.loader.load_frame_rgb``;
HardNet is grayscale, so both reference and target use the ITU-R BT.601
luminance ``Y = 0.299 R + 0.587 G + 0.114 B`` (kornia's
``rgb_to_grayscale``) on the 8-bit RGB arrays.

Outputs (``--out-root``, default
``.scratch/fish-landmark-detection/experiments/hardnet_matcher``)::

    <mode>_<method>/predictions.csv     label,landmark_index,x,y,confidence
    <mode>_<method>/predictions.jsonl   resumable stream
    <mode>_<method>/diagnostics.csv     per-landmark match support
    <mode>_<method>/latency.csv         per-frame wall time / VRAM
    <mode>_<method>/metrics.csv ...     from experiments/evaluate.py
    references.csv                      train references used per query
    summary.md, summary.json

The ``predictions.csv`` rows are full-frame input pixels and are scored with
``experiments/evaluate.py`` (ticket 06 protocol).
"""

from __future__ import annotations

import argparse
import csv
import functools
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
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DEFAULT_DATA = os.path.join(SCRATCH, "data")
DEFAULT_OUT = os.path.join(SCRATCH, "experiments", "hardnet_matcher")
CLEAN_CACHE = os.path.join(
    SCRATCH, "experiments", "roma_clean", "thumbnail_index_clean.npz"
)

LANDMARK_COUNT = {"f": 14, "s": 9}
MODES = {"nearest": 1, "nearest3": 3}
METHODS = ("10a", "10b")


# --------------------------------------------------------------------------- #
# Manifest / references / images
# --------------------------------------------------------------------------- #
def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_holdout_keys(data_dir: str) -> list[str]:
    split = {r["frame_key"]: r for r in _read_csv(os.path.join(data_dir, "split.csv"))}
    return sorted(k for k, r in split.items() if r["split"] == "holdout")


def stratified_subset(selector, keys: list[str], n: int) -> list[str]:
    """Deterministic (view, stage)-proportional subset, min 1 per stratum."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for k in keys:
        groups[(selector.view(k), selector.frames[k]["stage"])].append(k)
    for ks in groups.values():
        ks.sort()

    total = len(keys)
    allocation = {g: 0 for g in groups}
    if n <= len(groups):
        ranked = sorted(groups, key=lambda g: (-len(groups[g]), g))
        for g in ranked[:n]:
            allocation[g] = 1
    else:
        for g, ks in groups.items():
            allocation[g] = max(1, int(round(n * len(ks) / total)))
        while sum(allocation.values()) > n:
            g = max((g for g in allocation if allocation[g] > 1),
                    key=lambda g: allocation[g])
            allocation[g] -= 1
        pool = [g for g in sorted(groups) if allocation[g] < len(groups[g])]
        while sum(allocation.values()) < n and pool:
            for g in pool:
                if sum(allocation.values()) >= n:
                    break
                if allocation[g] < len(groups[g]):
                    allocation[g] += 1

    picked = []
    for g in sorted(groups):
        ks = groups[g]
        take = allocation[g]
        if take >= len(ks):
            picked.extend(ks)
            continue
        idx = np.linspace(0, len(ks) - 1, take).round().astype(int)
        picked.extend(ks[int(i)] for i in idx)
    return sorted(set(picked))


def make_image_loader(selector, cache_size: int = 32):
    """Load a frame through the corrected loader, applying manifest overrides."""
    from experiments.loader import load_frame_rgb

    @functools.lru_cache(maxsize=cache_size)
    def load(frame_key: str) -> np.ndarray:
        fr = selector.frames[frame_key]
        return load_frame_rgb(
            fr["source_lif"],
            fr["frame_name"],
            projection=(fr.get("projection") or None),
            flip_x=(fr.get("flip_x") == "True"),
        )

    return load


def fallback_coords(ref_xy, ref_scale, tgt_scale, ref_wh, tgt_wh) -> np.ndarray:
    """Centre + scale placement used only when every reference fails."""
    ref_xy = np.asarray(ref_xy, dtype=np.float64)
    rc = np.array([(ref_wh[0] - 1) / 2.0, (ref_wh[1] - 1) / 2.0])
    tc = np.array([(tgt_wh[0] - 1) / 2.0, (tgt_wh[1] - 1) / 2.0])
    sx = tgt_scale[0] / ref_scale[0] if ref_scale[0] > 0 else 1.0
    sy = tgt_scale[1] / ref_scale[1] if ref_scale[1] > 0 else 1.0
    out = (ref_xy - rc) * np.array([sx, sy]) + tc
    out[:, 0] = np.clip(out[:, 0], 0.0, tgt_wh[0] - 1.0)
    out[:, 1] = np.clip(out[:, 1], 0.0, tgt_wh[1] - 1.0)
    return out


def refs_for(selector, key: str, mode: str) -> list[dict]:
    """Top-k clean train references (same view) for one holdout query."""
    view = selector.view(key)
    k = MODES[mode]
    # Always ask for 3 so the selector cache is shared between modes.
    near = selector.nearest(key, k=3)
    refs = [r for r in near if r["landmark_count"] == LANDMARK_COUNT.get(view, 0)]
    refs = refs[:k]
    if not refs:
        raise AssertionError(f"no full-landmark reference for {key}")
    selector.assert_no_holdout([r["frame_key"] for r in refs])
    for r in refs:
        if r["view"] != view:
            raise AssertionError(f"reference view mismatch for {key}")
    return refs


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def to_gray(rgb: np.ndarray, device):
    import torch
    from kornia.color import rgb_to_grayscale

    arr = np.ascontiguousarray(rgb)
    t = torch.as_tensor(arr, dtype=torch.float32, device=device).permute(2, 0, 1)[None]
    return rgb_to_grayscale(t / 255.0)  # ITU-R BT.601 luminance


class FeatureExtractor:
    """KeyNet detections + HardNet descriptors, cached per frame and per ref."""

    def __init__(self, selector, device, num_features: int = 1500,
                 match_th: float = 0.9, feature_cache_size: int = 320):
        from kornia.feature import HardNet, KeyNetDetector

        self.sel = selector
        self.device = device
        self.num_features = num_features
        self.match_th = match_th
        self._features: dict[str, dict] = {}
        self._landmarks: dict[str, "object"] = {}
        self._feature_order: list[str] = []
        self._cache_size = feature_cache_size

        self.load = make_image_loader(selector)
        self.kn = KeyNetDetector(
            pretrained=True, num_features=num_features, compile_model=False
        ).to(device).eval()
        self.hn = HardNet(pretrained=True).to(device).eval()

    # -- full-frame features ---------------------------------------------- #
    def features(self, frame_key: str) -> dict:
        if frame_key in self._features:
            return self._features[frame_key]
        import torch
        from kornia.feature import (
            extract_patches_from_pyramid,
            get_laf_center,
            get_laf_scale,
            laf_is_filled,
        )

        rgb = self.load(frame_key)
        gray = to_gray(rgb, self.device)
        with torch.inference_mode():
            lafs, _ = self.kn(gray)
            filled = laf_is_filled(lafs)[0]
            lafs = lafs[:, filled]
            if lafs.shape[1] == 0:
                raise RuntimeError(f"KeyNet found no valid LAFs for {frame_key}")
            patches = extract_patches_from_pyramid(gray, lafs)
            desc = self.hn(patches[0])

        feats = {
            "xy": get_laf_center(lafs)[0].detach().cpu().numpy().astype(np.float32),
            "scale": get_laf_scale(lafs)[0].detach().cpu().numpy().astype(np.float32),
            "desc": desc.detach().cpu(),
            "wh": (int(rgb.shape[1]), int(rgb.shape[0])),
        }
        self._features[frame_key] = feats
        self._feature_order.append(frame_key)
        if len(self._feature_order) > self._cache_size:
            old = self._feature_order.pop(0)
            self._features.pop(old, None)
        return feats

    # -- landmark-centred descriptors ------------------------------------- #
    def landmark_features(self, ref: dict) -> "object":
        """HardNet descriptors for the reference landmarks as upright LAFs."""
        import torch
        from kornia.feature import (
            extract_patches_from_pyramid,
            laf_from_center_scale_ori,
        )
        from scipy.spatial.distance import cdist

        key = ref["frame_key"]
        if key in self._landmarks:
            return self._landmarks[key]

        rgb = self.load(key)
        gray = to_gray(rgb, self.device)
        xy = np.asarray([[p["x"], p["y"]] for p in ref["landmarks"]], dtype=np.float32)
        if len(xy) > 1:
            d = cdist(xy, xy)
            np.fill_diagonal(d, np.inf)
            scale = float(np.median(d.min(axis=1)))
        else:
            scale = 16.0
        scale = max(scale, 1.0)

        n = len(xy)
        xy_t = torch.as_tensor(xy[None], dtype=torch.float32, device=self.device)
        scale_t = torch.full((1, n, 1, 1), scale, dtype=torch.float32,
                             device=self.device)
        ori_t = torch.zeros((1, n, 1), dtype=torch.float32, device=self.device)
        lafs = laf_from_center_scale_ori(xy_t, scale_t, ori_t)
        with torch.inference_mode():
            patches = extract_patches_from_pyramid(gray, lafs)
            desc = self.hn(patches[0])
        out = {"desc": desc.detach().cpu(), "scale": scale, "xy": xy}
        self._landmarks[key] = out
        return out


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def _warp_points(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if M.shape == (3, 3):
        ph = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
        w = ph @ M.T
        return w[:, :2] / w[:, 2:3]
    return pts @ M[:, :2].T + M[:, 2]


def _fit_transform(p0: np.ndarray, p1: np.ndarray, ransac_px: float,
                   min_inliers: int):
    """Fit partial-affine / affine / homography; return the best model."""
    import cv2

    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    if len(p0) < 3:
        return None, None, {}

    candidates = []
    specs = [
        ("partial", cv2.estimateAffinePartial2D, 1),
        ("affine", cv2.estimateAffine2D, 2),
        ("homography", cv2.findHomography, 3),
    ]
    for kind, fn, complexity in specs:
        try:
            if kind == "homography":
                M, inl = fn(p0, p1, cv2.RANSAC, ransac_px,
                            maxIters=5000, confidence=0.999)
            else:
                M, inl = fn(p0, p1, method=cv2.RANSAC,
                            ransacReprojThreshold=ransac_px,
                            maxIters=5000, confidence=0.999)
        except Exception:  # noqa: BLE001 - degenerate matches
            continue
        if M is None or inl is None:
            continue
        inl = np.asarray(inl).ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl < max(3, min_inliers):
            continue
        M = np.asarray(M, dtype=np.float64)
        lin = M[:2, :2]
        det = float(np.linalg.det(lin))
        if not math.isfinite(det) or not (0.01 < abs(det) < 100.0):
            continue
        w = _warp_points(M, p0[inl])
        if not np.isfinite(w).all():
            continue
        resid = np.linalg.norm(w - p1[inl], axis=1)
        med = float(np.median(resid))
        if not math.isfinite(med):
            continue
        # Reject a model that collapses the inlier support to a point/line.
        span = np.linalg.norm(w.max(axis=0) - w.min(axis=0))
        if span < 5.0:
            continue
        candidates.append({
            "kind": kind,
            "M": M,
            "inliers": inl,
            "n_inliers": n_inl,
            "median_residual_px": med,
            "complexity": complexity,
        })

    if not candidates:
        return None, None, {}
    candidates.sort(key=lambda c: (-c["n_inliers"], c["median_residual_px"],
                                   c["complexity"]))
    best = candidates[0]
    return best["M"], best["inliers"], {
        "kind": best["kind"],
        "n_inliers": best["n_inliers"],
        "median_residual_px": best["median_residual_px"],
        "n_candidates": len(candidates),
    }


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    if w.sum() <= 1e-12:
        return float(np.median(values))
    cw = np.cumsum(w)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1], side="left"))
    return float(v[min(idx, len(v) - 1)])


def _fuse(entries: list[dict], fallback: np.ndarray) -> tuple[float, float, float, int]:
    """Weighted-median fusion of matched per-reference predictions."""
    valid = [e for e in entries if e["matched"] and math.isfinite(e["conf"])]
    if not valid:
        return float(fallback[0]), float(fallback[1]), 0.0, 0
    if len(valid) == 1:
        e = valid[0]
        return float(e["x"]), float(e["y"]), float(max(e["conf"], 0.0)), 1

    xs = np.asarray([e["x"] for e in valid], dtype=float)
    ys = np.asarray([e["y"] for e in valid], dtype=float)
    ws = np.maximum(np.asarray([e["conf"] for e in valid], dtype=float), 1e-12)
    spread = float(max(
        math.hypot(xs[i] - xs[j], ys[i] - ys[j])
        for i in range(len(xs)) for j in range(i + 1, len(xs))
    ))
    x = _weighted_median(xs, ws)
    y = _weighted_median(ys, ws)
    conf = float(np.average(np.asarray([e["conf"] for e in valid]), weights=ws))
    conf *= math.exp(-spread / 10.0)
    return x, y, conf, len(valid)


# --------------------------------------------------------------------------- #
# Transfer arms
# --------------------------------------------------------------------------- #
def transfer_10b(ext: FeatureExtractor, ref: dict, ref_feat: dict,
                 tgt_feat: dict, ransac_px: float, min_matches: int,
                 min_inliers: int) -> dict:
    """Global keypoint match + robust transform; returns all landmark xy."""
    from kornia.feature import match_snn
    from scipy.spatial import cKDTree

    dev = ext.device
    ratio, idx = match_snn(ref_feat["desc"].to(dev), tgt_feat["desc"].to(dev),
                           th=ext.match_th)
    r = ratio[:, 0].detach().cpu().numpy() if len(ratio) else np.array([])
    ii = idx.detach().cpu().numpy() if len(idx) else np.zeros((0, 2), dtype=int)
    n_matches = len(ii)
    if n_matches < min_matches:
        return {"matched": False, "reason": f"matches {n_matches}<{min_matches}",
                "n_matches": n_matches}

    # Keep the best ratio per target keypoint (match_snn is not mutual).
    order = np.argsort(r)
    seen: set[int] = set()
    keep = []
    for j in order:
        tj = int(ii[j, 1])
        if tj in seen:
            continue
        seen.add(tj)
        keep.append(int(j))
    keep = np.asarray(keep, dtype=int)
    p0 = ref_feat["xy"][ii[keep, 0]]
    p1 = tgt_feat["xy"][ii[keep, 1]]

    M, inl, info = _fit_transform(p0, p1, ransac_px, min_inliers)
    if M is None:
        return {"matched": False, "reason": "ransac failed or too few inliers",
                "n_matches": n_matches}

    lm_xy = np.asarray([[p["x"], p["y"]] for p in ref["landmarks"]],
                       dtype=np.float64)
    warped = _warp_points(M, lm_xy)
    if not np.isfinite(warped).all():
        return {"matched": False, "reason": "non-finite warp",
                "n_matches": n_matches}

    w_tgt, h_tgt = tgt_feat["wh"]
    if ((warped[:, 0] < -w_tgt).any() or (warped[:, 0] > 2 * w_tgt).any()
            or (warped[:, 1] < -h_tgt).any() or (warped[:, 1] > 2 * h_tgt).any()):
        return {"matched": False, "reason": "warp outside image margin",
                "n_matches": n_matches}

    # Per-landmark confidence: consensus, residual, and local inlier support.
    consensus = float(info["n_inliers"]) / max(n_matches, 1)
    base = consensus * math.exp(-info["median_residual_px"] / max(ransac_px, 1e-6))
    inlier_ref = p0[inl]
    diag = math.hypot(w_tgt, h_tgt)
    if len(inlier_ref) >= 1:
        d, _ = cKDTree(inlier_ref).query(lm_xy, k=1)
        local = np.exp(-np.asarray(d) / max(0.05 * diag, 1.0))
    else:
        local = np.zeros(len(lm_xy), dtype=float)
    conf = base * local

    return {
        "matched": True,
        "xy": warped.astype(np.float32),
        "conf": conf.astype(np.float64),
        "n_matches": n_matches,
        "n_inliers": int(info["n_inliers"]),
        "median_residual_px": float(info["median_residual_px"]),
        "kind": info["kind"],
    }


def transfer_10a(ext: FeatureExtractor, ref: dict, landmark_feat: dict,
                 tgt_feat: dict) -> dict:
    """Per-landmark SNN match from landmark patches to target keypoints."""
    from kornia.feature import match_snn

    dev = ext.device
    ratio, idx = match_snn(landmark_feat["desc"].to(dev),
                           tgt_feat["desc"].to(dev), th=ext.match_th)
    n_lm = len(ref["landmarks"])
    xy = np.full((n_lm, 2), np.nan, dtype=np.float64)
    conf = np.zeros(n_lm, dtype=np.float64)
    if len(idx):
        rr = ratio[:, 0].detach().cpu().numpy()
        ii = idx.detach().cpu().numpy()
        for k in range(len(ii)):
            j = int(ii[k, 0])
            if not (0 <= j < n_lm):
                continue
            xy[j] = tgt_feat["xy"][int(ii[k, 1])]
            conf[j] = float(math.exp(-max(rr[k], 0.0) / 0.5))
    matched = np.isfinite(xy).all(axis=1)
    return {
        "matched": True,
        "xy": xy,
        "conf": conf,
        "matched_mask": matched,
        "n_matches": int(matched.sum()),
        "n_landmarks": n_lm,
        "scale_px": float(landmark_feat["scale"]),
    }


# --------------------------------------------------------------------------- #
# Output plumbing
# --------------------------------------------------------------------------- #
def read_completed(path: str) -> set[str]:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as fh:
        for line in fh:
            if line.strip():
                done.add(json.loads(line)["frame_key"])
    return done


def append_jsonl(path: str, row: dict):
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def write_predictions(jsonl_path: str, out_csv: str) -> int:
    rows = []
    with open(jsonl_path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: (r["frame_key"], r["landmark_index"]))
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["label", "landmark_index", "x", "y", "confidence"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "label": r["frame_key"],
                "landmark_index": r["landmark_index"],
                "x": f"{r['x']:.6f}",
                "y": f"{r['y']:.6f}",
                "confidence": f"{r['confidence']:.8f}",
            })
    return len(rows)


def write_diagnostics(jsonl_path: str, out_csv: str):
    fields = ["frame_key", "landmark_index", "x", "y", "confidence",
              "fallback", "n_refs_used", "match_kind"]
    rows = []
    with open(jsonl_path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: (r["frame_key"], r["landmark_index"]))
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    from scipy.stats import rankdata

    pos = labels.astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def failure_stats(pred_csv, gt, frames, threshold_um=10.0):
    errs = defaultdict(list)
    view_of = {}
    with open(pred_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            key, idx = r["label"], int(r["landmark_index"])
            if key not in gt or idx not in gt[key]:
                continue
            fr = frames[key]
            view_of[key] = fr["view"]
            gx, gy = gt[key][idx]
            e = math.hypot((float(r["x"]) - gx) / float(fr["scale_x"]),
                           (float(r["y"]) - gy) / float(fr["scale_y"]))
            errs[key].append(e)
    flat = np.asarray([e for v in errs.values() for e in v], dtype=float)
    frame_max = np.asarray([max(v) for v in errs.values()], dtype=float)
    by_view = {}
    for view in sorted(set(view_of.values())):
        keys = [k for k in errs if view_of[k] == view]
        fm = np.asarray([max(errs[k]) for k in keys], dtype=float)
        by_view[view] = {
            "n_frames": len(keys),
            "frames_max_gt_100um": int((fm > 100).sum()),
            "frames_max_gt_1000um": int((fm > 1000).sum()),
        }
    return {
        "n_landmarks": int(flat.size),
        "n_frames": int(frame_max.size),
        "landmarks_gt_100um": int((flat > 100).sum()),
        "frames_max_gt_100um": int((frame_max > 100).sum()),
        "frames_max_gt_1000um": int((frame_max > 1000).sum()),
        "frames_all_le_10um": int((frame_max <= threshold_um + 1e-9).sum()),
        "landmarks_le_10um": int((flat <= threshold_um + 1e-9).sum()),
        "by_view": by_view,
    }


def confidence_diagnostics(gt, frames, jsonl_path, threshold_um=10.0):
    confs, errs, fallbacks = [], [], []
    with open(jsonl_path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key, idx = r["frame_key"], r["landmark_index"]
            if key not in gt or idx not in gt[key]:
                continue
            x_gt, y_gt = gt[key][idx]
            fr = frames[key]
            dx = (r["x"] - x_gt) / float(fr["scale_x"])
            dy = (r["y"] - y_gt) / float(fr["scale_y"])
            confs.append(r["confidence"])
            errs.append(math.hypot(dx, dy))
            fallbacks.append(bool(r.get("fallback", False)))
    confs = np.asarray(confs, dtype=float)
    errs = np.asarray(errs, dtype=float)
    fallbacks = np.asarray(fallbacks, dtype=bool)
    if errs.size == 0:
        return {}
    ok = errs <= threshold_um + 1e-9
    order = np.argsort(-confs)
    top_n = max(1, int(math.ceil(0.8 * len(order))))
    top = order[:top_n]
    return {
        "n_landmarks": int(errs.size),
        "auroc_conf_vs_within_10um": auroc(confs, ok),
        "pck_all": float(ok.mean()),
        "top80_pck": float(ok[top].mean()),
        "top80_n": int(top_n),
        "median_confidence": float(np.median(confs)),
        "n_fallback": int(fallbacks.sum()),
        "fallback_fraction": float(fallbacks.mean()),
    }


def read_metrics(condition_dir: str) -> dict[tuple[str, str], dict]:
    path = os.path.join(condition_dir, "metrics.csv")
    if not os.path.exists(path):
        return {}
    return {(r["level"], r["view"]): r for r in csv.DictReader(open(path))}


def wrong_animal_counts(condition_dir: str) -> dict:
    """Frame medians from ``evaluate.py``'s frame_metrics.csv."""
    path = os.path.join(condition_dir, "frame_metrics.csv")
    if not os.path.exists(path):
        return {}
    med = np.asarray([float(r["median_um"]) for r in csv.DictReader(open(path))],
                     dtype=float)
    return {
        "n_frames": int(med.size),
        "frames_median_gt_100um": int((med > 100).sum()),
        "frames_median_gt_1000um": int((med > 1000).sum()),
    }


# --------------------------------------------------------------------------- #
# Main run
# --------------------------------------------------------------------------- #
def run(args) -> dict:
    import torch
    from experiments.evaluate import load_manifest
    from experiments.references import ReferenceSelector

    selector = ReferenceSelector(
        args.data_dir,
        cache_path=args.reference_cache
        or (CLEAN_CACHE if os.path.exists(CLEAN_CACHE)
            else os.path.join(args.out_root, "thumbnail_index_clean.npz")),
        verbose=True,
    )
    frames, gt, split = load_manifest(args.data_dir)
    selector.gt = gt

    keys = load_holdout_keys(args.data_dir)
    if args.frame_keys:
        wanted = {line.strip() for line in open(args.frame_keys) if line.strip()}
        keys = [k for k in keys if k in wanted]
    if args.subset:
        keys = stratified_subset(selector, keys, args.subset)
    if args.limit:
        keys = keys[: args.limit]
    if not keys:
        raise SystemExit("no holdout frames selected")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if any(m not in MODES for m in modes):
        raise SystemExit(f"unknown mode(s); choose from {list(MODES)}")
    if any(m not in METHODS for m in methods):
        raise SystemExit(f"unknown method(s); choose from {list(METHODS)}")

    configs = [f"{mode}_{method}" for mode in modes for method in methods]
    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    os.makedirs(args.out_root, exist_ok=True)
    for cfg in configs:
        os.makedirs(os.path.join(args.out_root, cfg), exist_ok=True)
    with open(os.path.join(args.out_root, "frame_keys.txt"), "w") as fh:
        fh.write("\n".join(keys) + "\n")

    config = {
        "model": "KeyNetDetector + HardNet (kornia pretrained)",
        "num_features": args.num_features,
        "match_th": args.match_th,
        "ransac_px": args.ransac_px,
        "min_matches": args.min_matches,
        "min_inliers": args.min_inliers,
        "luminance": "ITU-R BT.601, 0.299 R + 0.587 G + 0.114 B",
        "landmark_scale": "median nearest-neighbour distance (reference pixels)",
        "rotation": "identity",
        "device": str(device),
        "subset": args.subset,
        "n_frames": len(keys),
        "threshold_um": args.threshold_um,
        "reference_pool": {
            "rule": "split==train AND status==usable AND quality==ok",
            "n": len(selector.reference_keys),
            "excluded": len(selector.excluded_reference_keys),
            "split_rows": len(split),
        },
        "references": "ReferenceSelector.nearest (top-k, train-only)",
    }
    with open(os.path.join(args.out_root, "model.json"), "w") as fh:
        json.dump(config, fh, indent=2)

    done = {cfg: read_completed(os.path.join(args.out_root, cfg, "predictions.jsonl"))
            for cfg in configs}
    for cfg in configs:
        if done[cfg]:
            print(f"{cfg}: resuming, {len(done[cfg])} frames already complete")

    lat_handles = {}
    for cfg in configs:
        p = os.path.join(args.out_root, cfg, "latency.csv")
        lat_handles[cfg] = open(p, "a", newline="")
        if os.path.getsize(p) == 0:
            lat_handles[cfg].write(
                "frame_key,view,stage,n_refs,seconds,peak_alloc_gib,peak_reserved_gib\n"
            )
            lat_handles[cfg].flush()
    ref_path = os.path.join(args.out_root, "references.csv")
    ref_handle = open(ref_path, "a", newline="")
    if os.path.getsize(ref_path) == 0:
        ref_handle.write("query_frame_key,mode,method,rank,ref_frame_key,source,"
                         "view,stage,score\n")
        ref_handle.flush()

    ext = FeatureExtractor(
        selector, device, num_features=args.num_features, match_th=args.match_th,
        feature_cache_size=args.feature_cache_size,
    )
    load = ext.load

    total_t0 = time.perf_counter()
    n_done = 0
    for i, key in enumerate(keys, 1):
        pending = [c for c in configs if key not in done[c]]
        if not pending:
            continue
        tgt_rgb = load(key)
        tgt_feat = ext.features(key)
        tgt_wh = (int(tgt_rgb.shape[1]), int(tgt_rgb.shape[0]))
        tgt_scale = (float(frames[key]["scale_x"]), float(frames[key]["scale_y"]))

        for cfg in pending:
            mode, method = cfg.rsplit("_", 1)
            refs = refs_for(selector, key, mode)
            per_landmark: dict[int, list[dict]] = defaultdict(list)
            meta: dict[int, dict] = {}
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()

            for rank, r in enumerate(refs, start=1):
                ref_handle.write(
                    f"{key},{mode},{method},{rank},{r['frame_key']},"
                    f"{r.get('source', 'nearest')},{r['view']},{r['stage']},"
                    f"{r['score']:.6f}\n"
                )
                ref_xy = np.asarray([[p["x"], p["y"]] for p in r["landmarks"]],
                                    dtype=np.float64)
                ref_scale = (float(r["scale_x"]), float(r["scale_y"]))
                ref_feat = ext.features(r["frame_key"])
                fb = fallback_coords(ref_xy, ref_scale, tgt_scale,
                                     ref_feat["wh"], tgt_wh)

                if method == "10b":
                    out = transfer_10b(
                        ext, r, ref_feat, tgt_feat,
                        ransac_px=args.ransac_px,
                        min_matches=args.min_matches,
                        min_inliers=args.min_inliers,
                    )
                    if out["matched"]:
                        for j, p in enumerate(r["landmarks"]):
                            per_landmark[int(p["index"])].append({
                                "x": float(out["xy"][j, 0]),
                                "y": float(out["xy"][j, 1]),
                                "conf": float(out["conf"][j]),
                                "matched": True,
                            })
                        meta_key = f"{r['frame_key']}"
                        meta[meta_key] = {
                            "kind": out["kind"],
                            "n_matches": out["n_matches"],
                            "n_inliers": out["n_inliers"],
                            "median_residual_px": out["median_residual_px"],
                        }
                    else:
                        meta[f"{r['frame_key']}"] = {
                            "kind": "fail",
                            "n_matches": out.get("n_matches", 0),
                            "n_inliers": 0,
                            "median_residual_px": None,
                            "reason": out.get("reason", ""),
                        }
                else:
                    lm_feat = ext.landmark_features(r)
                    out = transfer_10a(ext, r, lm_feat, tgt_feat)
                    matched = out["matched_mask"]
                    for j, p in enumerate(r["landmarks"]):
                        per_landmark[int(p["index"])].append({
                            "x": float(out["xy"][j, 0]) if matched[j] else float(fb[j, 0]),
                            "y": float(out["xy"][j, 1]) if matched[j] else float(fb[j, 1]),
                            "conf": float(out["conf"][j]) if matched[j] else 0.0,
                            "matched": bool(matched[j]),
                        })
                    meta[f"{r['frame_key']}"] = {
                        "kind": "snn",
                        "n_matches": int(matched.sum()),
                        "n_inliers": int(matched.sum()),
                        "median_residual_px": None,
                        "scale_px": out["scale_px"],
                    }

            # Fallback from the first reference if every reference failed.
            first = refs[0]
            first_feat = ext.features(first["frame_key"])
            first_xy = np.asarray([[p["x"], p["y"]] for p in first["landmarks"]],
                                  dtype=np.float64)
            fb_first = fallback_coords(
                first_xy,
                (float(first["scale_x"]), float(first["scale_y"])),
                tgt_scale, first_feat["wh"], tgt_wh,
            )
            kind = "fused" if len(refs) > 1 else "single"
            for j, p in enumerate(first["landmarks"]):
                idx = int(p["index"])
                x, y, conf, n_used = _fuse(per_landmark.get(idx, []),
                                           fb_first[j])
                fallback = n_used == 0
                append_jsonl(
                    os.path.join(args.out_root, cfg, "predictions.jsonl"),
                    {
                        "frame_key": key,
                        "landmark_index": idx,
                        "x": float(x),
                        "y": float(y),
                        "confidence": float(conf),
                        "fallback": bool(fallback),
                        "n_refs_used": int(n_used),
                        "match_kind": kind,
                    },
                )
            ref_handle.flush()
            seconds = time.perf_counter() - t0
            alloc = (torch.cuda.max_memory_allocated(device) / 1024**3
                     if is_cuda else 0.0)
            reserved = (torch.cuda.max_memory_reserved(device) / 1024**3
                        if is_cuda else 0.0)
            lat_handles[cfg].write(
                f"{key},{split[key]['view']},{frames[key]['stage']},{len(refs)},"
                f"{seconds:.4f},{alloc:.3f},{reserved:.3f}\n"
            )
            lat_handles[cfg].flush()
            done[cfg].add(key)

        n_done += 1
        if i % 25 == 0 or i == len(keys):
            elapsed = time.perf_counter() - total_t0
            print(f"[{i}/{len(keys)}] {n_done} frames, "
                  f"{elapsed / max(n_done, 1):.2f} s/frame", flush=True)

    for fh in lat_handles.values():
        fh.close()
    ref_handle.close()

    # Predictions CSV + canonical evaluator for every configuration.
    summary = {"config": config, "configs": {}}
    for cfg in configs:
        d = os.path.join(args.out_root, cfg)
        jsonl = os.path.join(d, "predictions.jsonl")
        pred_csv = os.path.join(d, "predictions.csv")
        n_rows = write_predictions(jsonl, pred_csv)
        write_diagnostics(jsonl, os.path.join(d, "diagnostics.csv"))
        lat = list(csv.DictReader(open(os.path.join(d, "latency.csv"))))
        seconds = np.asarray([float(r["seconds"]) for r in lat]) if lat else np.array([])
        cmd = [
            sys.executable, os.path.join(ROOT, "experiments", "evaluate.py"),
            "--predictions", pred_csv, "--out-dir", d,
            "--threshold-um", str(args.threshold_um),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        summary["configs"][cfg] = {
            "rows": n_rows,
            "frames": len(lat),
            "mean_seconds": float(seconds.mean()) if seconds.size else None,
            "p95_seconds": float(np.percentile(seconds, 95)) if seconds.size else None,
            "total_seconds": float(seconds.sum()) if seconds.size else None,
            "peak_alloc_gib": max((float(r["peak_alloc_gib"]) for r in lat),
                                  default=0.0),
            "peak_reserved_gib": max((float(r["peak_reserved_gib"]) for r in lat),
                                     default=0.0),
            "metrics": {
                f"{lvl}|{view}": {k: v for k, v in row.items()}
                for (lvl, view), row in read_metrics(d).items()
            },
            "confidence": confidence_diagnostics(gt, frames, jsonl, args.threshold_um),
            "failures": failure_stats(pred_csv, gt, frames, args.threshold_um),
            "wrong_animal": wrong_animal_counts(d),
            "eval_stdout": proc.stdout.strip(),
            "eval_ok": proc.returncode == 0,
        }

    write_summary(os.path.join(args.out_root, "summary.md"), summary, args)
    with open(os.path.join(args.out_root, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {os.path.join(args.out_root, 'summary.md')}")
    return summary


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{float(v):.2f}"


def _overall(cfg_summary):
    return (cfg_summary.get("metrics") or {}).get("overall|")


def _view_row(cfg_summary, view):
    return (cfg_summary.get("metrics") or {}).get(f"view|{view}")


def write_summary(path: str, summary: dict, args) -> None:
    cfg = summary["config"]
    lines = [
        "# KeyNet + HardNet reference transfer on the holdout",
        "",
        f"- Model: `{cfg['model']}`, {cfg['num_features']} features, "
        f"HardNet 128-d (grayscale `{cfg['luminance']}`)",
        f"- Matching: SNN `th={cfg['match_th']}`, OpenCV RANSAC "
        f"partial-affine / affine / homography at {cfg['ransac_px']:g} px",
        f"- Device: `{cfg['device']}`",
        f"- Frames: {cfg['n_frames']}"
        + (f" (stratified subset of {cfg['subset']})" if cfg["subset"] else ""),
        f"- Threshold: PCK@{cfg['threshold_um']:g} µm",
        "",
        "## Overall",
        "",
        "| config | n | frames | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | wrong-animal (frame median >100 µm) | mean s/frame | peak alloc GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary["configs"].items():
        over = _overall(s) or {}
        fails = s.get("wrong_animal") or {}
        lines.append(
            f"| {name} | {over.get('n_landmarks', '—')} | {over.get('n_frames', '—')} | "
            f"{_fmt(over.get('median_um'))} | {_fmt(over.get('p90_um'))} | "
            f"{_fmt(over.get('p95_um'))} | {_fmt(over.get('max_um'))} | "
            f"{_fmt(over.get('pck'))} | "
            f"{over.get('n_frames_all', '—')}/{over.get('n_frames', '—')} | "
            f"{fails.get('frames_median_gt_100um', '—')}/"
            f"{fails.get('n_frames', '—')} | "
            f"{_fmt(s.get('mean_seconds'))} | {s.get('peak_alloc_gib', 0.0):.2f} |"
        )

    lines += ["", "## By view", "",
              "| config | view | n | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in summary["configs"].items():
        for view in ("f", "s"):
            r = _view_row(s, view)
            if not r:
                continue
            lines.append(
                f"| {name} | {view} | {r.get('n_landmarks', '—')} | "
                f"{_fmt(r.get('median_um'))} | {_fmt(r.get('p90_um'))} | "
                f"{_fmt(r.get('p95_um'))} | {_fmt(r.get('max_um'))} | "
                f"{_fmt(r.get('pck'))} | "
                f"{r.get('n_frames_all', '—')}/{r.get('n_frames', '—')} |"
            )

    lines += ["", "## Match support and confidence", "",
              "| config | fallback fraction | median confidence | AUROC conf | top-80% PCK |",
              "|---|---:|---:|---:|---:|"]
    for name, s in summary["configs"].items():
        c = s.get("confidence") or {}
        lines.append(
            f"| {name} | {_fmt(c.get('fallback_fraction'))} | "
            f"{_fmt(c.get('median_confidence'))} | "
            f"{_fmt(c.get('auroc_conf_vs_within_10um'))} | "
            f"{_fmt(c.get('top80_pck'))} |"
        )

    lines += ["", "## Verdict", "",
              "Acceptance (ticket 31): PCK@10 µm ≥ 0.90, p95 ≤ 10 µm, and median "
              "below RoMa's 31.1 µm (best `nearest3`/10b). "
              "See `.scratch/fish-landmark-detection/experiments/hardnet_matcher/report.md` "
              "for the interpretation.", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--out-root", default=DEFAULT_OUT)
    parser.add_argument("--reference-cache",
                        help="thumbnail descriptor cache (clean train-only pool)")
    parser.add_argument("--modes", default="nearest,nearest3")
    parser.add_argument("--methods", default="10a,10b")
    parser.add_argument("--subset", type=int, help="stratified N-frame subset")
    parser.add_argument("--limit", type=int, help="first N selected frames")
    parser.add_argument("--frame-keys", help="file of frame keys to restrict to")
    parser.add_argument("--device", default="cuda" if _cuda() else "cpu")
    parser.add_argument("--num-features", type=int, default=1500)
    parser.add_argument("--match-th", type=float, default=0.9)
    parser.add_argument("--ransac-px", type=float, default=3.0)
    parser.add_argument("--min-matches", type=int, default=12)
    parser.add_argument("--min-inliers", type=int, default=8)
    parser.add_argument("--feature-cache-size", type=int, default=320)
    parser.add_argument("--threshold-um", type=float, default=10.0)
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
