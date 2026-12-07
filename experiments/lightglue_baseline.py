#!/usr/bin/env python3
"""Ticket 07: zero-shot DISK + LightGlue landmark-transfer baseline.

Runs the zero-shot reference-based pipeline over the holdout split and scores
it with ``experiments/evaluate.py`` (ticket 06 protocol).

Two transfer arms, both using all three RGB channels (``load_frame_rgb``):

* **10a — per-landmark transfer.**  DISK dense descriptors are bilinearly
  sampled at the reference landmark pixels; ``LightGlue("disk")`` matches those
  injected keypoints against full-frame DISK keypoints on the target frame.
  Each landmark is transferred to the matched target keypoint.  ``matches0`` /
  ``matching_scores0`` give the coordinate and confidence; unmatched landmarks
  fall back to the matcher's best (dustbin-discounted) column and confidence 0.

* **10b — global transform.**  DISK keypoints are detected on both the
  reference and the target, matched with LightGlue, and a robust homography /
  affine is fitted with kornia RANSAC.  All reference landmarks are warped.
  The model with the lower median inlier residual is kept.

References come from ``experiments/references.py`` and are always from the
train split (leakage is re-asserted by the selector):

* ``fixed``    — the ``(view, stage)`` medoid atlas (8 JSON references);
* ``nearest``  — top-1 train frame by thumbnail + stage/scale prior;
* ``nearest3`` — top-3, fused per landmark by the median coordinate.

Failures (too few matches, RANSAC failure, too few inliers, unreadable frame)
are handled explicitly: the frame is still written with every landmark, the
coordinate falls back to a centre/scale placement, and confidence is 0.  The
failure reason is recorded in ``diagnostics.csv``.

Outputs, one directory per configuration::

    .scratch/fish-landmark-detection/experiments/lightglue/<mode>_<method>/
        predictions.csv      label,landmark_index,x,y,confidence
        diagnostics.csv      per-frame matches/inliers/model/latency/failure
        metrics.csv          from evaluate.py
        frame_metrics.csv    from evaluate.py
        report.md            from evaluate.py
        failures.png         from evaluate.py

Run from the repo root::

    .venv/bin/python experiments/lightglue_baseline.py              # full holdout
    .venv/bin/python experiments/lightglue_baseline.py --sample 40  # stratified smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DEFAULT_DATA = os.path.join(SCRATCH, "data")
DEFAULT_FIXED = os.path.join(SCRATCH, "experiments", "references_fixed.json")
DEFAULT_OUT_ROOT = os.path.join(SCRATCH, "experiments", "lightglue")

sys.path.insert(0, ROOT)
from experiments.loader import load_frame_rgb  # noqa: E402
from experiments.references import LANDMARK_COUNT, ReferenceSelector  # noqa: E402

METHODS = ("10a", "10b")
MODES = ("fixed", "nearest", "nearest3")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """(H,W,3) uint8 -> (1,3,H,W) float32 in [0,1]."""
    arr = np.ascontiguousarray(rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    x = torch.as_tensor(arr, dtype=torch.float32, device=device) / 255.0
    return x.permute(2, 0, 1)[None]


def sample_dense(dense: torch.Tensor, xy: torch.Tensor, wh: tuple[int, int]) -> torch.Tensor:
    """Bilinearly sample a (1,D,H,W) descriptor map at (L,2) pixel coords."""
    width, height = wh
    g = xy.clone()
    g[:, 0] = 2.0 * g[:, 0] / (width - 1) - 1.0
    g[:, 1] = 2.0 * g[:, 1] / (height - 1) - 1.0
    sampled = F.grid_sample(dense, g[None, None], align_corners=True)
    return F.normalize(sampled[0, :, 0, :].T, dim=-1)  # (L,D)


def _clamp_xy(xy: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    width, height = wh
    out = np.asarray(xy, dtype=np.float64).copy()
    out[:, 0] = np.clip(out[:, 0], 0.0, width - 1.0)
    out[:, 1] = np.clip(out[:, 1], 0.0, height - 1.0)
    return out


def fallback_coords(
    ref_xy: np.ndarray,
    ref_scale: tuple[float, float],
    tgt_scale: tuple[float, float],
    ref_wh: tuple[int, int],
    tgt_wh: tuple[int, int],
) -> np.ndarray:
    """Centre both reference and target and rescale by the µm/pixel ratio.

    Used only when a frame has no usable match.  It is deterministic and gives
    every landmark a finite coordinate so coverage stays complete; confidence
    is zero and the failure is recorded.
    """
    ref_center = np.array([(ref_wh[0] - 1) / 2.0, (ref_wh[1] - 1) / 2.0])
    tgt_center = np.array([(tgt_wh[0] - 1) / 2.0, (tgt_wh[1] - 1) / 2.0])
    sx = tgt_scale[0] / ref_scale[0] if ref_scale[0] > 0 else 1.0
    sy = tgt_scale[1] / ref_scale[1] if ref_scale[1] > 0 else 1.0
    out = (ref_xy - ref_center) * np.array([sx, sy]) + tgt_center
    return _clamp_xy(out, tgt_wh)


def warp_points(model: torch.Tensor, pts: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "homography":
        ph = torch.cat([pts, torch.ones(len(pts), 1, device=pts.device)], dim=1)
        w = ph @ model.T
        return w[:, :2] / w[:, 2:3]
    # kornia returns either 2x3 or 3x3 (last row 0,0,1) for affine.
    if model.shape[0] == 3:
        model = model[:2]
    return pts @ model[:, :2].T + model[:, 2]


# --------------------------------------------------------------------------- #
# Matcher
# --------------------------------------------------------------------------- #
class FrameFailure(RuntimeError):
    """A pair that cannot produce a trustworthy transform."""


class LightGlueBaseline:
    def __init__(
        self,
        selector: ReferenceSelector,
        device: torch.device,
        max_keypoints: int = 4096,
        ransac_px: float = 3.0,
        min_matches: int = 12,
        min_inliers: int = 8,
        model_pref: str = "both",
        seed: int = 0,
    ):
        from kornia.feature import DISK, LightGlue

        self.sel = selector
        self.device = device
        self.max_keypoints = max_keypoints
        self.ransac_px = ransac_px
        self.min_matches = min_matches
        self.min_inliers = min_inliers
        self.model_pref = model_pref

        gen = torch.Generator(device="cpu").manual_seed(seed)
        self._seed_generator = gen
        torch.manual_seed(seed)

        self.disk = DISK.from_pretrained("depth").to(device).eval()
        self.lg = (
            LightGlue(
                "disk",
                depth_confidence=-1,
                width_confidence=-1,
                filter_threshold=0.0,
            )
            .to(device)
            .eval()
        )

        self._ref_cache: dict[str, dict] = {}
        self._fixed = None

    # -- references -------------------------------------------------------- #
    def fixed_references(self) -> dict[tuple[str, str], dict]:
        if self._fixed is None:
            with open(DEFAULT_FIXED) as fh:
                payload = json.load(fh)
            refs = {}
            for r in payload["references"]:
                refs[(r["view"], r["stage"])] = r
            self._fixed = refs
        return self._fixed

    def references_for(self, frame_key: str, mode: str) -> list[dict]:
        sel = self.sel
        view = sel.view(frame_key)
        stage = sel.frames[frame_key]["stage"]
        if mode == "fixed":
            ref = self.fixed_references().get((view, stage))
            if ref is None:
                # No train-only fixed reference for this (view, stage) group.
                ref = sel.nearest(frame_key, k=1)[0]
        elif mode == "nearest":
            ref = sel.nearest(frame_key, k=1)[0]
        elif mode == "nearest3":
            refs = sel.nearest(frame_key, k=3)
            # Keep only refs that cover every landmark of the query view; a
            # degenerate reference is not usable for landmark transfer.
            want = LANDMARK_COUNT.get(view)
            refs = [r for r in refs if r["landmark_count"] == want] or refs[:1]
            return refs
        else:
            raise ValueError(f"unknown mode {mode!r}")

        want = LANDMARK_COUNT.get(view)
        if len(ref["landmarks"]) != want:
            ref = sel.nearest(frame_key, k=3)[0]

        sel.assert_no_holdout([ref["frame_key"]])
        return [ref]

    def _ref_features(self, ref: dict) -> dict:
        key = ref["frame_key"]
        if key in self._ref_cache:
            return self._ref_cache[key]

        cache = self.sel._load_frame(key)  # loader.load_frame_rgb
        tensor = to_tensor(cache, self.device)
        h, w = tensor.shape[-2:]
        indices = np.asarray([lm["index"] for lm in ref["landmarks"]], dtype=int)
        xy = np.asarray([[lm["x"], lm["y"]] for lm in ref["landmarks"]], dtype=np.float64)
        xy_t = torch.as_tensor(xy, dtype=torch.float32, device=self.device)
        if bool(((xy_t[:, 0] < 0) | (xy_t[:, 0] > w - 1) | (xy_t[:, 1] < 0) | (xy_t[:, 1] > h - 1)).any()):
            raise FrameFailure(f"reference landmark outside frame for {key}")

        with torch.inference_mode():
            _, dense = self.disk.heatmap_and_dense_descriptors(tensor)
            lm_desc = sample_dense(dense, xy_t, (w, h))
            feats = self.disk(tensor, n=self.max_keypoints, pad_if_not_divisible=True)[0]

        entry = {
            "frame_key": key,
            "indices": indices,
            "landmarks_xy": xy,
            "landmark_desc": lm_desc.cpu(),
            "kp": feats.keypoints.cpu(),
            "desc": feats.descriptors.cpu(),
            "wh": (w, h),
            "scale": (float(self.sel.frames[key]["scale_x"]), float(self.sel.frames[key]["scale_y"])),
        }
        self._ref_cache[key] = entry
        return entry

    # -- target features --------------------------------------------------- #
    def target_features(self, rgb: np.ndarray) -> dict:
        tensor = to_tensor(rgb, self.device)
        h, w = tensor.shape[-2:]
        with torch.inference_mode():
            feats = self.disk(tensor, n=self.max_keypoints, pad_if_not_divisible=True)[0]
        return {
            "kp": feats.keypoints.cpu(),
            "desc": feats.descriptors.cpu(),
            "wh": (w, h),
        }

    # -- matching ---------------------------------------------------------- #
    def _match(self, k0, d0, wh0, tgt) -> dict:
        device = self.device
        with torch.inference_mode():
            out = self.lg(
                {
                    "image0": {
                        "keypoints": k0.to(device),
                        "descriptors": d0.to(device),
                        "image_size": torch.tensor([wh0], device=device),
                    },
                    "image1": {
                        "keypoints": tgt["kp"][None].to(device),
                        "descriptors": tgt["desc"][None].to(device),
                        "image_size": torch.tensor([tgt["wh"]], device=device),
                    },
                }
            )
        return {k: v for k, v in out.items()}

    def transfer_10a(self, ref_feat: dict, tgt: dict, tgt_scale: tuple[float, float]) -> dict:
        """Per-landmark transfer; returns coords/confidence/matched flags."""
        k0 = torch.as_tensor(ref_feat["landmarks_xy"], dtype=torch.float32, device=self.device)
        d0 = ref_feat["landmark_desc"].to(self.device)
        out = self._match(k0[None], d0[None], ref_feat["wh"], tgt)

        matches0 = out["matches0"][0].cpu().numpy()
        scores0 = out["matching_scores0"][0].cpu().numpy()
        k1 = tgt["kp"].numpy()
        n = len(k0)

        xy = np.full((n, 2), np.nan)
        conf = np.zeros(n, dtype=np.float64)
        matched = np.zeros(n, dtype=bool)
        for i in range(n):
            j = int(matches0[i])
            if j >= 0:
                xy[i] = k1[j]
                conf[i] = float(scores0[i])
                matched[i] = True

        # Unmatched landmarks: best column of log_assignment (dustbin excluded)
        # is still the matcher's preferred target for that descriptor.
        log_assignment = out.get("log_assignment")
        if log_assignment is not None:
            la = log_assignment[0].cpu().numpy()
            best_j = la[:n, : k1.shape[0]].argmax(axis=1)
            for i in range(n):
                if not matched[i] and 0 <= best_j[i] < len(k1):
                    xy[i] = k1[best_j[i]]

        # Last resort: centre/scale placement for any still-missing coordinate.
        if np.isnan(xy).any():
            fb = fallback_coords(
                ref_feat["landmarks_xy"],
                ref_feat["scale"],
                tgt_scale,
                ref_feat["wh"],
                tgt["wh"],
            )
            miss = np.isnan(xy[:, 0])
            xy[miss] = fb[miss]

        return {
            "xy": xy,
            "conf": conf,
            "matched": matched,
            "matches": int((matches0 >= 0).sum()),
            "scores": scores0,
            "n_target": int(k1.shape[0]),
        }

    def transfer_10b(self, ref_feat: dict, tgt: dict) -> dict:
        """Full-frame match + robust global transform; warps all landmarks."""
        out = self._match(
            ref_feat["kp"][None], ref_feat["desc"][None], ref_feat["wh"], tgt
        )
        matches = out["matches"][0].cpu()
        n_matches = int(matches.shape[0])
        if n_matches < self.min_matches:
            raise FrameFailure(f"only {n_matches} matches (< {self.min_matches})")

        p0 = ref_feat["kp"][matches[:, 0]].to(self.device)
        p1 = tgt["kp"][matches[:, 1]].to(self.device)

        from kornia.geometry.ransac import RANSAC

        kinds = ["homography", "affine"] if self.model_pref == "both" else [self.model_pref]
        best = None
        for kind in kinds:
            try:
                model, inliers = RANSAC(
                    model_type=kind,
                    inl_th=self.ransac_px,
                    max_iter=4000,
                    confidence=0.9999,
                )(p0, p1)
            except Exception:  # noqa: BLE001 - RANSAC can fail on degenerate sets
                continue
            inl = inliers.to(torch.bool)
            n_inl = int(inl.sum())
            if n_inl < self.min_inliers:
                continue
            warped = warp_points(model, p0[inl], kind)
            resid = (warped - p1[inl]).norm(dim=1)
            med = float(resid.median())
            if not math.isfinite(med):
                continue
            score = (med, -n_inl)
            if best is None or score < best[0]:
                best = (score, kind, model, inl, n_inl, med)

        if best is None:
            raise FrameFailure(
                f"no model with >= {self.min_inliers} inliers from {n_matches} matches"
            )

        _, kind, model, inl, n_inl, med_resid = best
        pts = torch.as_tensor(ref_feat["landmarks_xy"], dtype=torch.float32, device=self.device)
        warped = warp_points(model, pts, kind).cpu().numpy()
        if not np.isfinite(warped).all():
            raise FrameFailure("non-finite warp")

        # Sanity: landmark predictions must land in a plausible neighbourhood.
        w, h = tgt["wh"]
        if (warped[:, 0] < -w).any() or (warped[:, 0] > 2 * w).any():
            raise FrameFailure("warped landmarks fall outside the image margin")
        if (warped[:, 1] < -h).any() or (warped[:, 1] > 2 * h).any():
            raise FrameFailure("warped landmarks fall outside the image margin")

        # Confidence: global inlier ratio attenuated by the distance to the
        # nearest inlier match (local support).
        inlier_xy = p0[inl].cpu().numpy()
        ratio = n_inl / max(n_matches, 1)
        d = np.sqrt(((ref_feat["landmarks_xy"][:, None, :] - inlier_xy[None, :, :]) ** 2).sum(-1))
        nearest = d.min(axis=1)
        conf = ratio * np.exp(-0.5 * (nearest / 80.0) ** 2)

        return {
            "xy": _clamp_xy(warped, tgt["wh"]),
            "conf": conf,
            "matched": np.ones(len(warped), dtype=bool),
            "matches": n_matches,
            "inliers": n_inl,
            "model": kind,
            "median_inlier_px": med_resid,
            "n_target": int(tgt["kp"].shape[0]),
        }

    # -- frame ------------------------------------------------------------- #
    def predict_frame(self, frame_key: str, mode: str, methods) -> dict:
        q = self.sel.frames[frame_key]
        tgt_scale = (float(q["scale_x"]), float(q["scale_y"]))
        rgb = load_frame_rgb(q["source_lif"], q["frame_name"])
        t0 = time.perf_counter()
        tgt = self.target_features(rgb)
        extract_ms = (time.perf_counter() - t0) * 1000.0

        refs = self.references_for(frame_key, mode)
        results: dict[str, list[dict]] = {m: [] for m in methods}
        ref_feats = []
        for ref in refs:
            try:
                ref_feats.append((ref, self._ref_features(ref)))
            except FrameFailure:
                continue
        if not ref_feats:
            ref_feats = [(refs[0], self._ref_features(refs[0]))]

        for ref, feat in ref_feats:
            if "10a" in methods:
                t = time.perf_counter()
                results["10a"].append(self.transfer_10a(feat, tgt, tgt_scale))
                results["10a"][-1]["latency_ms"] = (time.perf_counter() - t) * 1000.0
            if "10b" in methods:
                t = time.perf_counter()
                try:
                    r = self.transfer_10b(feat, tgt)
                except FrameFailure as exc:
                    r = {"failure": str(exc), "xy": None, "conf": None, "matched": None}
                r["latency_ms"] = (time.perf_counter() - t) * 1000.0
                results["10b"].append(r)

        out = {}
        for method in methods:
            rs = results[method]
            indices = ref_feats[0][0]["landmarks"]
            idx = np.asarray([lm["index"] for lm in indices], dtype=int)
            ref_xy = np.asarray([[lm["x"], lm["y"]] for lm in indices], dtype=np.float64)
            ref_wh = ref_feats[0][1]["wh"]
            ref_scale = ref_feats[0][1]["scale"]

            ok = [r for r in rs if r.get("xy") is not None]
            if ok:
                coords = np.stack([r["xy"] for r in ok])  # (k, L, 2)
                confs = np.stack([r["conf"] for r in ok])
                if method == "10a":
                    # Average coordinate over references that actually matched.
                    m = np.stack([r["matched"] for r in ok])
                    wsum = m.sum(axis=0)
                    coords_sum = np.where(m[..., None], coords, 0).sum(axis=0)
                    fusion_xy = np.where(
                        wsum[:, None] > 0,
                        coords_sum / np.maximum(wsum[:, None], 1),
                        np.median(coords, axis=0),
                    )
                    fusion_conf = np.where(wsum > 0, confs.mean(axis=0), 0.0)
                else:
                    fusion_xy = np.median(coords, axis=0)
                    fusion_conf = confs.mean(axis=0)
                fusion_xy = _clamp_xy(fusion_xy, tgt["wh"])
            else:
                fusion_xy = fallback_coords(ref_xy, ref_scale, tgt_scale, ref_wh, tgt["wh"])
                fusion_conf = np.zeros(len(idx))

            failed = [r for r in rs if r.get("xy") is None]
            if method == "10a":
                matched_all = np.stack([r["matched"] for r in ok]) if ok else None
                unmatched = int((matched_all.sum(axis=0) == 0).sum()) if ok else len(idx)
            else:
                unmatched = 0 if ok else len(idx)
            out[method] = {
                "indices": idx,
                "xy": fusion_xy,
                "conf": fusion_conf,
                "refs": [ref["frame_key"] for ref, _ in ref_feats],
                "n_ok": len(ok),
                "unmatched": unmatched,
                "failures": [r.get("failure", "") for r in failed],
                "matches": [r.get("matches", 0) for r in rs],
                "inliers": [r.get("inliers") for r in rs],
                "model": [r.get("model") for r in rs],
                "extract_ms": extract_ms,
                "latency_ms": extract_ms + sum(r.get("latency_ms", 0.0) for r in rs),
            }
        return out


# --------------------------------------------------------------------------- #
# Selection / IO
# --------------------------------------------------------------------------- #
def stratified_subset(keys: list[str], selector: ReferenceSelector, n: int, seed: int) -> list[str]:
    """Deterministic proportional sample over (view, stage)."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key in keys:
        fr = selector.frames[key]
        groups[(selector.view(key), fr["stage"])].append(key)
    rng = random.Random(seed)
    out = []
    total = len(keys)
    for group in sorted(groups):
        items = sorted(groups[group])
        take = max(1, round(n * len(items) / total))
        take = min(take, len(items))
        out.extend(rng.sample(items, take))
    return sorted(out)


def write_predictions(path: str, rows: list[dict]):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["label", "landmark_index", "x", "y", "confidence"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "label": r["label"],
                    "landmark_index": r["landmark_index"],
                    "x": f"{r['x']:.6f}",
                    "y": f"{r['y']:.6f}",
                    "confidence": f"{r['confidence']:.6f}",
                }
            )


def write_diagnostics(path: str, rows: list[dict]):
    cols = [
        "frame_key",
        "view",
        "stage",
        "method",
        "refs",
        "n_refs_ok",
        "matches",
        "inliers",
        "model",
        "unmatched",
        "extract_ms",
        "latency_ms",
        "failure",
    ]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run_config(
    args,
    selector: ReferenceSelector,
    keys: list[str],
    mode: str,
    method: str,
    out_dir: str,
):
    device = torch.device(args.device)
    out_dir = os.path.abspath(out_dir)
    pred_path = os.path.join(out_dir, "predictions.csv")
    if args.resume and os.path.exists(pred_path):
        with open(pred_path, newline="") as fh:
            labels = {r["label"] for r in csv.DictReader(fh)}
        if set(keys) <= labels:
            print(f"  resume: {pred_path} already covers {len(keys)} frames", file=sys.stderr)
            _evaluate(args, pred_path, out_dir)
            return pred_path

    pipe = LightGlueBaseline(
        selector,
        device,
        max_keypoints=args.max_keypoints,
        ransac_px=args.ransac_px,
        min_matches=args.min_matches,
        min_inliers=args.min_inliers,
        model_pref=args.model,
        seed=args.seed,
    )

    rows: list[dict] = []
    diag: list[dict] = []
    t_start = time.perf_counter()
    for i, key in enumerate(keys, 1):
        q = selector.frames[key]
        pred = pipe.predict_frame(key, mode, [method])[method]
        for idx, (x, y), c in zip(pred["indices"], pred["xy"], pred["conf"]):
            rows.append(
                {
                    "label": key,
                    "landmark_index": int(idx),
                    "x": float(x),
                    "y": float(y),
                    "confidence": float(c),
                }
            )
        diag.append(
            {
                "frame_key": key,
                "view": selector.view(key),
                "stage": q["stage"],
                "method": method,
                "refs": "|".join(pred["refs"]),
                "n_refs_ok": pred["n_ok"],
                "matches": "|".join(str(m) for m in pred["matches"]),
                "inliers": "|".join("-" if v is None else str(v) for v in pred["inliers"]),
                "model": "|".join(str(m) for m in pred["model"] if m),
                "unmatched": pred["unmatched"],
                "extract_ms": f"{pred['extract_ms']:.1f}",
                "latency_ms": f"{pred['latency_ms']:.1f}",
                "failure": "|".join(pred["failures"]),
            }
        )
        if args.verbose and (i % 25 == 0 or i == len(keys)):
            elapsed = time.perf_counter() - t_start
            print(
                f"  [{mode}/{method}] {i}/{len(keys)} frames, "
                f"{elapsed:.0f}s elapsed ({elapsed / i * 1000:.0f} ms/frame)",
                file=sys.stderr,
            )

    os.makedirs(out_dir, exist_ok=True)
    write_predictions(pred_path, rows)
    write_diagnostics(os.path.join(out_dir, "diagnostics.csv"), diag)
    _evaluate(args, pred_path, out_dir)
    return pred_path


def _evaluate(args, pred_path: str, out_dir: str):
    if args.no_eval:
        return
    cmd = [
        sys.executable,
        os.path.join(ROOT, "experiments", "evaluate.py"),
        "--predictions",
        pred_path,
        "--out-dir",
        out_dir,
    ]
    print("  " + " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)


def summarise(out_root: str, configs: list[tuple[str, str, str]]):
    """Read each config's metrics/diagnostics and write a cross-config summary."""
    rows = []
    for mode, method, out_dir in configs:
        metrics_path = os.path.join(out_dir, "metrics.csv")
        diag_path = os.path.join(out_dir, "diagnostics.csv")
        if not os.path.exists(metrics_path):
            continue
        with open(metrics_path, newline="") as fh:
            metrics = list(csv.DictReader(fh))
        with open(diag_path, newline="") as fh:
            diag = list(csv.DictReader(fh))

        failures = sum(1 for d in diag if d["failure"])
        lat = sorted(float(d["latency_ms"]) for d in diag)
        latency_med = lat[len(lat) // 2] if lat else float("nan")
        latency_p95 = lat[int(0.95 * (len(lat) - 1))] if lat else float("nan")

        for m in metrics:
            if m["level"] not in ("overall", "view"):
                continue
            rows.append(
                {
                    "config": f"{mode}/{method}",
                    "mode": mode,
                    "method": method,
                    "level": m["level"],
                    "view": m["view"] or "all",
                    "n": m["n_landmarks"],
                    "frames": m["n_frames"],
                    "median": m["median_um"],
                    "p90": m["p90_um"],
                    "p95": m["p95_um"],
                    "max": m["max_um"],
                    "pck": m["pck"],
                    "frac_all": m["frac_frames_all"],
                    "n_all": m["n_frames_all"],
                    "failures": failures,
                    "latency_med": latency_med,
                    "latency_p95": latency_p95,
                }
            )

    json_path = os.path.join(out_root, "summary.json")
    with open(json_path, "w") as fh:
        json.dump(rows, fh, indent=2)

    def fmt(v, nd=2):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return str(v)
        return "—" if math.isnan(v) else f"{v:.{nd}f}"

    lines = [
        "# Zero-shot DISK + LightGlue baseline (ticket 07)",
        "",
        "Generated by `experiments/lightglue_baseline.py`.",
        "",
        "| config | view | n | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | failures | lat med/p95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['config']} | {r['view']} | {r['n']} | {fmt(r['median'])} | "
            f"{fmt(r['p90'])} | {fmt(r['p95'])} | {fmt(r['max'])} | "
            f"{fmt(r['pck'], 4)} | {fmt(r['frac_all'], 3)} ({r['n_all']}/{r['frames']}) | "
            f"{r['failures']} | {fmt(r['latency_med'], 0)}/{fmt(r['latency_p95'], 0)} |"
        )
    with open(os.path.join(out_root, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--modes", default="fixed,nearest", help=f"comma list of {MODES}")
    parser.add_argument("--methods", default="10a,10b", help="comma list of 10a,10b")
    parser.add_argument("--sample", type=int, default=0, help="stratified subset size (0 = all holdout)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--ransac-px", type=float, default=3.0)
    parser.add_argument("--min-matches", type=int, default=12)
    parser.add_argument("--min-inliers", type=int, default=8)
    parser.add_argument("--model", choices=["both", "homography", "affine"], default="both")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip configs whose predictions already cover the holdout")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in modes:
        if m not in MODES:
            parser.error(f"unknown mode {m!r}")
    for m in methods:
        if m not in METHODS:
            parser.error(f"unknown method {m!r}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"torch {torch.__version__}, kornia {__import__('kornia').__version__}, device {args.device}")
    selector = ReferenceSelector(DEFAULT_DATA)
    keys = sorted(selector.holdout_keys)
    if args.sample and args.sample < len(keys):
        keys = stratified_subset(keys, selector, args.sample, args.seed)
        print(f"stratified subset: {len(keys)} holdout frames")
    else:
        print(f"holdout: {len(keys)} frames")

    configs = []
    for mode in modes:
        for method in methods:
            out_dir = os.path.join(args.out_root, f"{mode}_{method}")
            print(f"\n== {mode}/{method} -> {out_dir}", file=sys.stderr)
            run_config(args, selector, keys, mode, method, out_dir)
            configs.append((mode, method, out_dir))

    rows = summarise(
        args.out_root,
        [
            (mode, method, os.path.join(args.out_root, f"{mode}_{method}"))
            for mode in MODES
            for method in METHODS
            if os.path.exists(
                os.path.join(args.out_root, f"{mode}_{method}", "metrics.csv")
            )
        ],
    )
    print(f"\nwrote {os.path.join(args.out_root, 'summary.md')}")
    for r in rows:
        if r["level"] == "overall":
            print(
                f"{r['config']}: median {float(r['median']):.2f} µm, "
                f"p95 {float(r['p95']):.2f}, PCK@10 {float(r['pck']):.4f}, "
                f"frames all ≤10 {r['n_all']}/{r['frames']}, failures {r['failures']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
