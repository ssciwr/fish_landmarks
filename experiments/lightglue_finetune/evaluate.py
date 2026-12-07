"""Evaluate a fine-tuned glue-factory LightGlue on the fish holdout.

Mirrors the ticket-06/07 protocol: train-only references, per-landmark (10a)
and global-transform (10b) transfer, µm scoring through
``experiments/evaluate.py``.

Run from the repository root, e.g.::

    .venv/bin/python experiments/lightglue_finetune/evaluate.py \
        --ckpt third_party/glue-factory/outputs/training/fish_lg_homog/checkpoint_best.tar \
        --modes nearest,nearest3 --methods 10a,10b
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
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from experiments.loader import load_frame_rgb  # noqa: E402
from experiments.references import LANDMARK_COUNT, ReferenceSelector  # noqa: E402

SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DATA = os.path.join(SCRATCH, "data")
OUT_ROOT = os.path.join(SCRATCH, "experiments", "lightglue_finetune", "eval")
DEFAULT_FIXED = os.path.join(SCRATCH, "experiments", "references_fixed.json")


# --------------------------------------------------------------------------- #
# Image / feature IO
# --------------------------------------------------------------------------- #
def load_rgb(fr: dict) -> np.ndarray:
    return load_frame_rgb(
        os.path.join(ROOT, fr["source_lif"]),
        fr["frame_name"],
        projection=fr.get("projection") or None,
        flip_x=str(fr.get("flip_x", "False")).lower() == "true",
    )


def to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.ascontiguousarray(rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    x = torch.as_tensor(arr, dtype=torch.float32, device=device) / 255.0
    return x.permute(2, 0, 1)[None]


def sample_dense(dense: torch.Tensor, xy: torch.Tensor, wh: tuple[int, int]) -> torch.Tensor:
    width, height = wh
    g = xy.clone()
    g[:, 0] = 2.0 * g[:, 0] / (width - 1) - 1.0
    g[:, 1] = 2.0 * g[:, 1] / (height - 1) - 1.0
    sampled = F.grid_sample(dense, g[None, None], align_corners=True)
    return F.normalize(sampled[0, :, 0, :].T, dim=-1)


def clamp_xy(xy: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    width, height = wh
    out = np.asarray(xy, dtype=np.float64).copy()
    out[:, 0] = np.clip(out[:, 0], 0.0, width - 1.0)
    out[:, 1] = np.clip(out[:, 1], 0.0, height - 1.0)
    return out


def fallback_coords(ref_xy, ref_scale, tgt_scale, ref_wh, tgt_wh):
    ref_center = np.array([(ref_wh[0] - 1) / 2.0, (ref_wh[1] - 1) / 2.0])
    tgt_center = np.array([(tgt_wh[0] - 1) / 2.0, (tgt_wh[1] - 1) / 2.0])
    sx = tgt_scale[0] / ref_scale[0] if ref_scale[0] > 0 else 1.0
    sy = tgt_scale[1] / ref_scale[1] if ref_scale[1] > 0 else 1.0
    return clamp_xy((ref_xy - ref_center) * np.array([sx, sy]) + tgt_center, tgt_wh)


def warp_points(model: torch.Tensor, pts: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "homography":
        ph = torch.cat([pts, torch.ones(len(pts), 1, device=pts.device)], dim=1)
        w = ph @ model.T
        return w[:, :2] / w[:, 2:3]
    if model.shape[0] == 3:
        model = model[:2]
    return pts @ model[:, :2].T + model[:, 2]


class FrameFailure(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Matcher
# --------------------------------------------------------------------------- #
class FineTunedMatcher:
    def __init__(
        self,
        selector: ReferenceSelector,
        ckpt: str,
        device: torch.device,
        max_keypoints: int = 2048,
        ransac_px: float = 3.0,
        min_matches: int = 12,
        min_inliers: int = 8,
        filter_threshold: float = 0.0,
        engine: str = "gluefactory",
        seed: int = 0,
    ):
        from kornia.feature import DISK

        self.sel = selector
        self.device = device
        self.max_keypoints = max_keypoints
        self.ransac_px = ransac_px
        self.min_matches = min_matches
        self.min_inliers = min_inliers
        self.filter_threshold = filter_threshold
        self.engine = engine
        torch.manual_seed(seed)

        self.disk = DISK.from_pretrained("depth").to(device).eval()

        if engine == "gluefactory":
            from omegaconf import OmegaConf
            from gluefactory.models import get_model

            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and "model" in payload:
                state = payload["model"]
                mconf = payload.get("conf", {}).get("model", {}).get("matcher", {})
            else:
                state = payload
                mconf = {}
            # The trainer saves the whole two-view pipeline; keep only the
            # matcher parameters and drop the ``matcher.`` prefix.
            if any(k.startswith("matcher.") for k in state):
                state = {k[len("matcher.") :]: v for k, v in state.items() if k.startswith("matcher.")}
            conf = OmegaConf.create(
                {
                    "name": "matchers.lightglue",
                    "input_dim": 128,
                    "descriptor_dim": 256,
                    "n_layers": 9,
                    "num_heads": 4,
                    "flash": False,
                    "depth_confidence": -1,
                    "width_confidence": -1,
                    "filter_threshold": filter_threshold,
                    "checkpointed": True,
                    "weights": None,
                    **({k: v for k, v in mconf.items() if k != "weights"} if isinstance(mconf, dict) else {}),
                }
            )
            self.model = get_model("matchers.lightglue")(conf).to(device).eval()
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            if unexpected:
                print(f"warning: {len(unexpected)} unexpected keys", file=sys.stderr)
            self.model.eval()
        else:
            from kornia.feature import LightGlue

            self.model = (
                LightGlue("disk", depth_confidence=-1, width_confidence=-1, filter_threshold=filter_threshold)
                .to(device)
                .eval()
            )

        self._ref_cache: dict[str, dict] = {}
        self._fixed = None

    # -- references -------------------------------------------------------- #
    def fixed_references(self):
        if self._fixed is None:
            with open(DEFAULT_FIXED) as fh:
                refs = json.load(fh)["references"]
            self._fixed = {(r["view"], r["stage"]): r for r in refs}
        return self._fixed

    def references_for(self, frame_key: str, mode: str) -> list[dict]:
        sel = self.sel
        view = sel.view(frame_key)
        stage = sel.frames[frame_key]["stage"]
        if mode == "fixed":
            ref = self.fixed_references().get((view, stage))
            if ref is None:
                ref = sel.nearest(frame_key, k=1)[0]
            refs = [ref]
        elif mode == "nearest":
            refs = [sel.nearest(frame_key, k=1)[0]]
        elif mode == "nearest3":
            refs = sel.nearest(frame_key, k=3)
        else:
            raise ValueError(mode)
        want = LANDMARK_COUNT.get(view)
        refs = [r for r in refs if len(r.get("landmarks", [])) == want] or refs[:1]
        sel.assert_no_holdout([r["frame_key"] for r in refs])
        return refs

    def _features_for_ref(self, ref: dict) -> dict:
        key = ref["frame_key"]
        if key in self._ref_cache:
            return self._ref_cache[key]
        fr = self.sel.frames[key]
        rgb = load_rgb(fr)
        tensor = to_tensor(rgb, self.device)
        h, w = tensor.shape[-2:]
        lm = sorted(ref["landmarks"], key=lambda d: d["index"])
        xy = torch.as_tensor([[d["x"], d["y"]] for d in lm], dtype=torch.float32, device=self.device)
        if bool(((xy[:, 0] < 0) | (xy[:, 0] > w - 1) | (xy[:, 1] < 0) | (xy[:, 1] > h - 1)).any()):
            raise FrameFailure(f"reference landmark outside frame for {key}")
        with torch.inference_mode():
            _, dense = self.disk.heatmap_and_dense_descriptors(tensor)
            lm_desc = sample_dense(dense, xy, (w, h))
            feats = self.disk(tensor, n=self.max_keypoints, pad_if_not_divisible=True)[0]
        entry = {
            "frame_key": key,
            "indices": np.asarray([d["index"] for d in lm], dtype=int),
            "landmarks_xy": xy.cpu().numpy(),
            "landmark_desc": lm_desc.cpu(),
            "kp": feats.keypoints.cpu(),
            "desc": feats.descriptors.cpu(),
            "wh": (w, h),
            "scale": (float(fr["scale_x"]), float(fr["scale_y"])),
        }
        self._ref_cache[key] = entry
        return entry

    def target_features(self, frame_key: str) -> dict:
        fr = self.sel.frames[frame_key]
        rgb = load_rgb(fr)
        tensor = to_tensor(rgb, self.device)
        h, w = tensor.shape[-2:]
        with torch.inference_mode():
            feats = self.disk(tensor, n=self.max_keypoints, pad_if_not_divisible=True)[0]
        return {
            "kp": feats.keypoints.cpu(),
            "desc": feats.descriptors.cpu(),
            "wh": (w, h),
            "scale": (float(fr["scale_x"]), float(fr["scale_y"])),
        }

    # -- matching ---------------------------------------------------------- #
    def match(self, k0, d0, wh0, k1, d1, wh1) -> dict:
        dev = self.device
        k0 = torch.as_tensor(k0, dtype=torch.float32, device=dev)
        d0 = torch.as_tensor(d0, dtype=torch.float32, device=dev)
        k1 = torch.as_tensor(k1, dtype=torch.float32, device=dev)
        d1 = torch.as_tensor(d1, dtype=torch.float32, device=dev)
        if self.engine == "gluefactory":
            with torch.inference_mode():
                out = self.model(
                    {
                        "keypoints0": k0[None],
                        "keypoints1": k1[None],
                        "descriptors0": d0[None],
                        "descriptors1": d1[None],
                        "view0": {"image_size": torch.tensor(wh0, device=dev, dtype=torch.float32)},
                        "view1": {"image_size": torch.tensor(wh1, device=dev, dtype=torch.float32)},
                    }
                )
            return out
        with torch.inference_mode():
            out = self.model(
                {
                    "image0": {
                        "keypoints": k0[None],
                        "descriptors": d0[None],
                        "image_size": torch.tensor([wh0], device=dev),
                    },
                    "image1": {
                        "keypoints": k1[None],
                        "descriptors": d1[None],
                        "image_size": torch.tensor([wh1], device=dev),
                    },
                }
            )
        return out

    def transfer_10a(self, ref_feat: dict, tgt: dict) -> dict:
        k0 = torch.as_tensor(ref_feat["landmarks_xy"], dtype=torch.float32, device=self.device)
        d0 = ref_feat["landmark_desc"].to(self.device)
        out = self.match(
            k0.cpu().numpy(),
            d0.cpu().numpy(),
            ref_feat["wh"],
            tgt["kp"].numpy(),
            tgt["desc"].numpy(),
            tgt["wh"],
        )
        matches0 = out["matches0"][0].cpu().numpy()
        scores0 = out["matching_scores0"][0].cpu().numpy()
        k1 = tgt["kp"].numpy()
        n = len(k0)
        xy = np.full((n, 2), np.nan)
        conf = np.zeros(n)
        matched = np.zeros(n, dtype=bool)
        for i in range(n):
            j = int(matches0[i])
            if j >= 0:
                xy[i] = k1[j]
                conf[i] = float(scores0[i])
                matched[i] = True
        log_assignment = out.get("log_assignment")
        if log_assignment is not None:
            la = log_assignment[0].cpu().numpy()
            best_j = la[:n, : k1.shape[0]].argmax(axis=1)
            for i in range(n):
                if not matched[i] and 0 <= best_j[i] < len(k1):
                    xy[i] = k1[best_j[i]]
        if np.isnan(xy).any():
            fb = fallback_coords(
                ref_feat["landmarks_xy"], ref_feat["scale"], tgt["scale"], ref_feat["wh"], tgt["wh"]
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
        out = self.match(
            ref_feat["kp"].numpy(),
            ref_feat["desc"].numpy(),
            ref_feat["wh"],
            tgt["kp"].numpy(),
            tgt["desc"].numpy(),
            tgt["wh"],
        )
        matches0 = out["matches0"][0].cpu().numpy()
        keep = np.where(matches0 >= 0)[0]
        n_matches = int(len(keep))
        if n_matches < self.min_matches:
            raise FrameFailure(f"only {n_matches} matches (< {self.min_matches})")
        p0 = ref_feat["kp"][keep].to(self.device)
        p1 = tgt["kp"][matches0[keep]].to(self.device)
        from kornia.geometry.ransac import RANSAC

        best = None
        for kind in ("homography", "affine"):
            try:
                model, inliers = RANSAC(
                    model_type=kind, inl_th=self.ransac_px, max_iter=4000, confidence=0.9999
                )(p0, p1)
            except Exception:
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
            raise FrameFailure(f"no model with >= {self.min_inliers} inliers from {n_matches} matches")
        _, kind, model, inl, n_inl, med_resid = best
        pts = torch.as_tensor(ref_feat["landmarks_xy"], dtype=torch.float32, device=self.device)
        warped = warp_points(model, pts, kind).cpu().numpy()
        if not np.isfinite(warped).all():
            raise FrameFailure("non-finite warp")
        w, h = tgt["wh"]
        if (warped[:, 0] < -w).any() or (warped[:, 0] > 2 * w).any():
            raise FrameFailure("warped landmarks fall outside the image margin")
        if (warped[:, 1] < -h).any() or (warped[:, 1] > 2 * h).any():
            raise FrameFailure("warped landmarks fall outside the image margin")
        inlier_xy = p0[inl].cpu().numpy()
        ratio = n_inl / max(n_matches, 1)
        d = np.sqrt(((ref_feat["landmarks_xy"][:, None, :] - inlier_xy[None, :, :]) ** 2).sum(-1))
        nearest = d.min(axis=1)
        conf = ratio * np.exp(-0.5 * (nearest / 80.0) ** 2)
        return {
            "xy": clamp_xy(warped, tgt["wh"]),
            "conf": conf,
            "matched": np.ones(len(warped), dtype=bool),
            "matches": n_matches,
            "inliers": n_inl,
            "model": kind,
            "median_inlier_px": med_resid,
            "n_target": int(tgt["kp"].shape[0]),
        }

    def predict_frame(self, frame_key: str, mode: str, methods) -> dict:
        q = self.sel.frames[frame_key]
        t0 = time.perf_counter()
        tgt = self.target_features(frame_key)
        extract_ms = (time.perf_counter() - t0) * 1000.0
        refs = self.references_for(frame_key, mode)
        results = {m: [] for m in methods}
        ref_feats = []
        for ref in refs:
            try:
                ref_feats.append((ref, self._features_for_ref(ref)))
            except FrameFailure:
                continue
        if not ref_feats:
            ref_feats = [(refs[0], self._features_for_ref(refs[0]))]
        for ref, feat in ref_feats:
            if "10a" in methods:
                t = time.perf_counter()
                results["10a"].append(self.transfer_10a(feat, tgt))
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
                coords = np.stack([r["xy"] for r in ok])
                confs = np.stack([r["conf"] for r in ok])
                if method == "10a":
                    m = np.stack([r["matched"] for r in ok])
                    wsum = m.sum(axis=0)
                    coords_sum = np.where(m[..., None], coords, 0).sum(axis=0)
                    fusion_xy = np.where(
                        wsum[:, None] > 0, coords_sum / np.maximum(wsum[:, None], 1), np.median(coords, axis=0)
                    )
                    fusion_conf = np.where(wsum > 0, confs.mean(axis=0), 0.0)
                else:
                    fusion_xy = np.median(coords, axis=0)
                    fusion_conf = confs.mean(axis=0)
                fusion_xy = clamp_xy(fusion_xy, tgt["wh"])
            else:
                fusion_xy = fallback_coords(ref_xy, ref_scale, tgt["scale"], ref_wh, tgt["wh"])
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
# Driver
# --------------------------------------------------------------------------- #
def write_predictions(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["label", "landmark_index", "x", "y", "confidence"])
        w.writeheader()
        w.writerows(rows)


def write_diagnostics(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(selector, args, mode, method):
    matcher = FineTunedMatcher(
        selector,
        args.ckpt,
        torch.device(args.device),
        max_keypoints=args.max_keypoints,
        ransac_px=args.ransac_px,
        min_matches=args.min_matches,
        min_inliers=args.min_inliers,
        filter_threshold=args.filter_threshold,
        engine=args.engine,
        seed=args.seed,
    )
    out_dir = os.path.join(args.out_root, f"{mode}_{method}")
    pred_path = os.path.join(out_dir, "predictions.csv")
    rows, diag = [], []
    for i, key in enumerate(selector.holdout_keys, 1):
        q = selector.frames[key]
        pred = matcher.predict_frame(key, mode, [method])[method]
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
        if args.verbose and (i % 25 == 0 or i == len(selector.holdout_keys)):
            print(f"  [{mode}/{method}] {i}/{len(selector.holdout_keys)}", file=sys.stderr)
    os.makedirs(out_dir, exist_ok=True)
    write_predictions(pred_path, rows)
    write_diagnostics(os.path.join(out_dir, "diagnostics.csv"), diag)
    if not args.no_eval:
        subprocess.run(
            [
                sys.executable,
                os.path.join(ROOT, "experiments", "evaluate.py"),
                "--predictions",
                pred_path,
                "--out-dir",
                out_dir,
            ],
            check=True,
        )
    return pred_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=DATA)
    p.add_argument("--out-root", default=OUT_ROOT)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--engine", choices=["gluefactory", "kornia"], default="gluefactory")
    p.add_argument("--modes", default="nearest,nearest3")
    p.add_argument("--methods", default="10a,10b")
    p.add_argument("--max-keypoints", type=int, default=2048)
    p.add_argument("--ransac-px", type=float, default=3.0)
    p.add_argument("--min-matches", type=int, default=12)
    p.add_argument("--min-inliers", type=int, default=8)
    p.add_argument("--filter-threshold", type=float, default=0.0)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    selector = ReferenceSelector(data_dir=args.data_dir)
    selector.build_index()
    if args.sample:
        # deterministic stratified subset for smoke runs
        import random

        rng = random.Random(args.seed)
        groups = defaultdict(list)
        for k in selector.holdout_keys:
            groups[(selector.view(k), selector.frames[k]["stage"])].append(k)
        picks = []
        for g in groups.values():
            n = max(1, round(args.sample * len(g) / len(selector.holdout_keys)))
            picks += rng.sample(g, min(n, len(g)))
        selector.holdout_keys = sorted(picks)
        print(f"scoring {len(selector.holdout_keys)} holdout frames", file=sys.stderr)
    for mode in args.modes.split(","):
        for method in args.methods.split(","):
            print(f"== {mode}/{method}", file=sys.stderr)
            run(selector, args, mode, method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
