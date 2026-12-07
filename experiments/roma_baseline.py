#!/usr/bin/env python3
"""Ticket 09: dense RoMa reference transfer on the full holdout split.

For every holdout frame the script selects train-only references with
``experiments/references.py`` (``fixed`` medoid atlas and/or ``nearest``), runs
``roma_outdoor`` at 560/864 with ``symmetric=False`` on the RGB composite
produced by ``experiments/loader.load_frame_rgb``, samples the dense A->B warp
at the reference landmark pixels, and writes a predictions CSV that
``experiments/evaluate.py`` scores in microns.

Modes
-----
``fixed``      one medoid reference per (view, stage).  Frontal ``7dph`` has no
               train frames, so it falls back to the nearest train reference
               (cross-stage); this is recorded in ``references.csv``.
``nearest1``   best train reference for the query frame (thumbnail + stage/scale
               prior, top-1).
``nearest3``   top-3 train references, aggregated per landmark by a
               certainty/stability-weighted median (see below).

Landmark transfer
-----------------
``warp[..., 2:4]`` holds the normalized target coordinate of every reference
pixel and ``certainty`` the matchability.  Both are bilinearly sampled at the
normalized landmark coordinate.  Confidence combines three signals:

    stability_i = 1 / (1 + ring_spread_px_i / 2)
    conf_i      = certainty_i * stability_i

where ``ring_spread_px`` is the largest target-pixel deviation between the
landmark mapping and its four neighbours on a +/-2-output-pixel ring.

Multiple references are fused per landmark index with a **weighted median**
(weights = ``conf_i``).  The median is robust to a single bad reference, which
is the failure mode observed on this dataset; the weighted mean is reported
only for confidence.  Cross-reference agreement further damps the output
confidence:

    conf = mean(conf_i) * exp(-spread_px / 10)

with ``spread_px`` the largest pairwise distance between the per-reference
predictions for that landmark (0 for a single reference).

Outputs (``.scratch/fish-landmark-detection/experiments/roma/<mode>/``)::

    predictions.csv     label,landmark_index,x,y,confidence  (evaluate.py input)
    diagnostics.csv     raw certainty, ring spread, per-reference detail
    references.csv      which reference frames were used per query
    latency.csv         per-frame wall time and peak GPU memory
    metrics.csv, frame_metrics.csv, report.md, failures.png   (from evaluate.py)

and ``<out-root>/summary.md`` with the cross-mode comparison.

Usage::

    .venv/bin/python experiments/roma_baseline.py --subset 40      # smoke
    .venv/bin/python experiments/roma_baseline.py                  # full 375
    .venv/bin/python experiments/roma_baseline.py --modes fixed,nearest1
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DEFAULT_DATA = os.path.join(SCRATCH, "data")
DEFAULT_OUT = os.path.join(SCRATCH, "experiments", "roma")

ALL_MODES = ("fixed", "nearest1", "nearest3")
MODE_K = {"fixed": 1, "nearest1": 1, "nearest3": 3}
LANDMARK_COUNT = {"f": 14, "s": 9}


# --------------------------------------------------------------------------- #
# Manifest / references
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
        # Trim or grow deterministically so the total is exactly n.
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


class ReferenceResolver:
    """Train-only reference lists per mode, with holdout-leak assertions."""

    def __init__(self, selector):
        self.sel = selector
        self._fixed = {
            (r["view"], r["stage"]): r for r in selector.fixed()["references"]
        }
        self._nearest_cache: dict[str, list[dict]] = {}
        self.records: dict[str, list[dict]] = defaultdict(list)

    def refs_for(self, mode: str, key: str) -> list[dict]:
        view = self.sel.view(key)
        if mode == "fixed":
            ref = self._fixed.get((view, self.sel.frames[key]["stage"]))
            if ref is None:
                # e.g. frontal 7dph: no train-only fixed reference exists.
                ref = self.sel.nearest(key, k=1)[0]
                source = "nearest(cross-stage fallback)"
            else:
                source = "fixed"
        else:
            k = MODE_K[mode]
            near = self._nearest_cache.get(key)
            if near is None:
                near = self.sel.nearest(key, k=3)
                self._nearest_cache[key] = near
            ref = near[0] if mode == "nearest1" else near[:k]
            source = "nearest"
        refs = ref if isinstance(ref, list) else [ref]
        self.sel.assert_no_holdout([r["frame_key"] for r in refs])
        for r in refs:
            if r["view"] != view:
                raise AssertionError(
                    f"reference {r['frame_key']} view {r['view']} != query view {view}"
                )
            if len(r["landmarks"]) < LANDMARK_COUNT.get(view, 0):
                raise AssertionError(
                    f"reference {r['frame_key']} has {len(r['landmarks'])} landmarks"
                )
        self.records[key] = [
            {
                "frame_key": r["frame_key"],
                "source": source,
                "view": r["view"],
                "stage": r["stage"],
                "fish_id": r["fish_id"],
                "batch": r["batch"],
            }
            for r in refs
        ]
        return refs


# --------------------------------------------------------------------------- #
# Image loading / model
# --------------------------------------------------------------------------- #
def make_loader(selector, cache_size: int = 24):
    from experiments.loader import load_frame_rgb

    @functools.lru_cache(maxsize=cache_size)
    def load(frame_key: str) -> np.ndarray:
        fr = selector.frames[frame_key]
        return load_frame_rgb(fr["source_lif"], fr["frame_name"])

    return load


def build_model(args):
    import torch
    from romatch import roma_outdoor

    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    model = roma_outdoor(
        device=device,
        coarse_res=args.coarse_res,
        upsample_res=args.upsample_res,
        symmetric=False,
        upsample_preds=True,
        use_custom_corr=False,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return model, device


# --------------------------------------------------------------------------- #
# Warp sampling
# --------------------------------------------------------------------------- #
def _sample_uv(warp_ab, certainty, uv, grid_out):
    """Sample warp target coordinates and certainty at normalized ``uv``."""
    import torch.nn.functional as F

    grid = uv[None, None].to(warp_ab.device)
    uv_t = F.grid_sample(
        warp_ab.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False
    )[0, :, 0, :].T
    cert = F.grid_sample(
        certainty[None, None], grid, mode="bilinear", align_corners=False
    )[0, 0, 0, :]
    return uv_t, cert


def transfer_pair(model, device, ref_img, tgt_img, ref_xy, ring_px=2.0,
                  out_size=(864, 864)):
    """Return target xy, certainty, ring spread and per-landmark confidence."""
    import torch
    import torch.nn.functional as F

    tgt_pil = tgt_img
    ref_pil = ref_img
    with torch.inference_mode():
        warp, certainty = model.match(ref_pil, tgt_pil, device=device)
    if warp.ndim == 4:
        warp = warp[0]
    if certainty.ndim == 3:
        certainty = certainty[0]
    warp_ab = warp[..., 2:4]
    cert_map = certainty

    W_ref, H_ref = ref_pil.size
    W_tgt, H_tgt = tgt_pil.size
    xy = np.asarray(ref_xy, dtype=np.float32)
    uv = np.stack((2.0 * xy[:, 0] / W_ref - 1.0, 2.0 * xy[:, 1] / H_ref - 1.0), -1)
    uv_t = torch.as_tensor(uv, dtype=torch.float32, device=device)

    out_w, out_h = out_size
    du = 2.0 * ring_px / out_w
    dv = 2.0 * ring_px / out_h
    offsets = np.array([[0.0, 0.0], [du, 0.0], [-du, 0.0], [0.0, dv], [0.0, -dv]],
                       dtype=np.float32)
    # Sample centre + ring in one grid_sample call per point (5,N) is easier to read.
    samples = []
    certs = []
    for o in offsets:
        u, c = _sample_uv(warp_ab, cert_map, uv_t + torch.as_tensor(o, device=device),
                          (out_w, out_h))
        samples.append(u)
        certs.append(c)
    samples_xy = []
    for u in samples:
        samples_xy.append(
            torch.stack(((u[:, 0] + 1.0) * W_tgt / 2.0,
                         (u[:, 1] + 1.0) * H_tgt / 2.0), dim=-1)
        )
    samples_xy = torch.stack(samples_xy)          # (5,N,2)
    centre = samples_xy[0]
    spread = torch.linalg.norm(samples_xy[1:] - centre[None], dim=-1).max(dim=0).values
    cert = certs[0]

    spread_np = spread.detach().cpu().numpy().astype(float)
    cert_np = cert.detach().cpu().numpy().astype(float)
    xy_np = centre.detach().cpu().numpy().astype(float)
    stability = 1.0 / (1.0 + spread_np / 2.0)
    conf = cert_np * stability
    return xy_np, cert_np, spread_np, conf


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median with a deterministic midpoint for exact 0.5 mass."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    if w.sum() <= 1e-12:
        return float(np.median(values))
    cw = np.cumsum(w)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1], side="left"))
    return float(v[min(idx, len(v) - 1)])


def fuse_predictions(per_ref):
    """Fuse a list of per-reference dicts for one landmark.

    ``per_ref`` entries: x, y, conf, cert, spread.  Returns fused row plus
    reference agreement spread (px).
    """
    xs = np.asarray([r["x"] for r in per_ref], dtype=float)
    ys = np.asarray([r["y"] for r in per_ref], dtype=float)
    confs = np.asarray([r["conf"] for r in per_ref], dtype=float)
    weights = np.maximum(confs, 1e-12)

    if len(per_ref) == 1:
        return {
            "x": float(xs[0]),
            "y": float(ys[0]),
            "confidence": float(confs[0]),
            "certainty": float(per_ref[0]["cert"]),
            "ring_spread_px": float(per_ref[0]["spread"]),
            "ref_spread_px": 0.0,
        }

    spread = float(
        max(
            math.hypot(xs[i] - xs[j], ys[i] - ys[j])
            for i in range(len(xs))
            for j in range(i + 1, len(xs))
        )
    )
    fused_x = weighted_median(xs, weights)
    fused_y = weighted_median(ys, weights)
    mean_conf = float(np.average(confs, weights=weights))
    agreement = math.exp(-spread / 10.0)
    return {
        "x": fused_x,
        "y": fused_y,
        "confidence": mean_conf * agreement,
        "certainty": float(np.mean([r["cert"] for r in per_ref])),
        "ring_spread_px": float(np.mean([r["spread"] for r in per_ref])),
        "ref_spread_px": spread,
    }


# --------------------------------------------------------------------------- #
# Output helpers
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


def write_predictions(jsonl_path: str, out_csv: str):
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
            writer.writerow(
                {
                    "label": r["frame_key"],
                    "landmark_index": r["landmark_index"],
                    "x": f"{r['x']:.6f}",
                    "y": f"{r['y']:.6f}",
                    "confidence": f"{r['confidence']:.8f}",
                }
            )
    return len(rows)


def write_diagnostics(jsonl_path: str, out_csv: str):
    fields = ["frame_key", "landmark_index", "x", "y", "confidence", "certainty",
              "ring_spread_px", "ref_spread_px"]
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
    """Rank-based AUROC with ties handled by average rank."""
    from scipy.stats import rankdata

    pos = labels.astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def failure_stats(pred_csv, gt, frames, threshold_um=10.0):
    """Catastrophic-tail counts from a predictions CSV."""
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
    """AUROC and high-confidence subset PCK from the prediction sidecar."""
    confs, errs = [], []
    with open(jsonl_path) as fh:
        for line in fh:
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
    confs = np.asarray(confs, dtype=float)
    errs = np.asarray(errs, dtype=float)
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
    }


# --------------------------------------------------------------------------- #
# Main run
# --------------------------------------------------------------------------- #
def run(args) -> dict:
    import torch
    from PIL import Image
    from experiments.references import ReferenceSelector
    from experiments.evaluate import load_manifest

    selector = ReferenceSelector(
        args.data_dir,
        cache_path=args.reference_cache or
        os.path.join(args.out_root, "thumbnail_index_clean.npz"),
        verbose=True,
    )
    frames, gt, split = load_manifest(args.data_dir)
    selector.gt = gt
    keys = load_holdout_keys(args.data_dir)
    if args.frame_keys:
        wanted = [line.strip() for line in open(args.frame_keys) if line.strip()]
        keys = [k for k in keys if k in set(wanted)]
    if args.subset:
        keys = stratified_subset(selector, keys, args.subset)
    if args.limit:
        keys = keys[: args.limit]
    if not keys:
        raise SystemExit("no holdout frames selected")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in ALL_MODES]
    if bad:
        raise SystemExit(f"unknown mode(s) {bad}; choose from {ALL_MODES}")

    os.makedirs(args.out_root, exist_ok=True)
    for mode in modes:
        d = os.path.join(args.out_root, mode)
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(args.out_root, "frame_keys.txt"), "w") as fh:
        fh.write("\n".join(keys) + "\n")

    resolver = ReferenceResolver(selector)
    load = make_loader(selector)
    model, device = build_model(args)
    is_cuda = device.type == "cuda"
    model_config = {
        "model": "roma_outdoor",
        "coarse_res": args.coarse_res,
        "upsample_res": args.upsample_res,
        "symmetric": False,
        "upsample_preds": True,
        "use_custom_corr": False,
        "device": str(device),
        "ring_px": args.ring_px,
        "subset": args.subset,
        "n_frames": len(keys),
        "reference_pool": {
            "rule": "split==train AND status==usable AND quality==ok",
            "n": len(selector.reference_keys),
            "excluded": len(selector.excluded_reference_keys),
            "split_rows": len(split),
        },
    }
    with open(os.path.join(args.out_root, "model.json"), "w") as fh:
        json.dump(model_config, fh, indent=2)

    # Resume state + output streams.
    done = {m: read_completed(os.path.join(args.out_root, m, "predictions.jsonl"))
            for m in modes}
    for m in modes:
        if done[m]:
            print(f"{m}: resuming, {len(done[m])} frames already complete")

    lat_handles = {
        m: open(os.path.join(args.out_root, m, "latency.csv"), "a", newline="")
        for m in modes
    }
    for m, fh in lat_handles.items():
        if os.path.getsize(os.path.join(args.out_root, m, "latency.csv")) == 0:
            fh.write("frame_key,view,stage,n_refs,seconds,peak_alloc_gib,peak_reserved_gib\n")
            fh.flush()
    ref_handle = open(os.path.join(args.out_root, "references.csv"), "a", newline="")
    if os.path.getsize(os.path.join(args.out_root, "references.csv")) == 0:
        ref_handle.write("query_frame_key,mode,rank,ref_frame_key,source,view,stage\n")
        ref_handle.flush()

    total_t0 = time.perf_counter()
    n_done = 0
    for i, key in enumerate(keys, 1):
        pending = [m for m in modes if key not in done[m]]
        if not pending:
            continue
        tgt_rgb = load(key)
        tgt_pil = Image.fromarray(tgt_rgb)
        tgt_size = tgt_pil.size
        for mode in pending:
            refs = resolver.refs_for(mode, key)
            for rank, r in enumerate(resolver.records[key], start=1):
                ref_handle.write(
                    f"{key},{mode},{rank},{r['frame_key']},{r['source']},"
                    f"{r['view']},{r['stage']}\n"
                )
            ref_handle.flush()

            per_landmark: dict[int, list[dict]] = defaultdict(list)
            pair_seconds = 0.0
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            for r in refs:
                ref_rgb = load(r["frame_key"])
                ref_pil = Image.fromarray(ref_rgb)
                ref_xy = np.asarray(
                    [[p["x"], p["y"]] for p in r["landmarks"]], dtype=np.float32
                )
                t0 = time.perf_counter()
                xy, cert, spread, conf = transfer_pair(
                    model, device, ref_pil, tgt_pil, ref_xy,
                    ring_px=args.ring_px,
                    out_size=(args.upsample_res, args.upsample_res),
                )
                pair_seconds += time.perf_counter() - t0
                for j, p in enumerate(r["landmarks"]):
                    per_landmark[int(p["index"])].append(
                        {
                            "x": float(xy[j, 0]),
                            "y": float(xy[j, 1]),
                            "conf": float(conf[j]),
                            "cert": float(cert[j]),
                            "spread": float(spread[j]),
                        }
                    )

            for idx in sorted(per_landmark):
                fused = fuse_predictions(per_landmark[idx])
                append_jsonl(
                    os.path.join(args.out_root, mode, "predictions.jsonl"),
                    {
                        "frame_key": key,
                        "landmark_index": idx,
                        **fused,
                    },
                )
            alloc = torch.cuda.max_memory_allocated(device) / 1024**3 if is_cuda else 0.0
            reserved = torch.cuda.max_memory_reserved(device) / 1024**3 if is_cuda else 0.0
            lat_handles[mode].write(
                f"{key},{split[key]['view']},{frames[key]['stage']},{len(refs)},"
                f"{pair_seconds:.4f},{alloc:.3f},{reserved:.3f}\n"
            )
            lat_handles[mode].flush()
            done[mode].add(key)
        n_done += 1
        if i % 25 == 0 or i == len(keys):
            elapsed = time.perf_counter() - total_t0
            print(
                f"[{i}/{len(keys)}] {n_done} frames processed, "
                f"{elapsed / n_done:.2f} s/frame",
                flush=True,
            )

    for fh in lat_handles.values():
        fh.close()
    ref_handle.close()

    # CSV predictions + evaluate.py for every mode.
    summary = {"config": model_config, "modes": {}}
    for mode in modes:
        d = os.path.join(args.out_root, mode)
        jsonl = os.path.join(d, "predictions.jsonl")
        pred_csv = os.path.join(d, "predictions.csv")
        n_rows = write_predictions(jsonl, pred_csv)
        write_diagnostics(jsonl, os.path.join(d, "diagnostics.csv"))
        lat = list(csv.DictReader(open(os.path.join(d, "latency.csv"))))
        seconds = np.asarray([float(r["seconds"]) for r in lat]) if lat else np.array([])
        peak_alloc = max((float(r["peak_alloc_gib"]) for r in lat), default=0.0)
        peak_reserved = max((float(r["peak_reserved_gib"]) for r in lat), default=0.0)
        cmd = [
            sys.executable, os.path.join(ROOT, "experiments", "evaluate.py"),
            "--predictions", pred_csv, "--out-dir", d,
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        conf = confidence_diagnostics(gt, frames, jsonl, args.threshold_um)
        summary["modes"][mode] = {
            "rows": n_rows,
            "frames": len(lat),
            "mean_seconds": float(seconds.mean()) if seconds.size else None,
            "p95_seconds": float(np.percentile(seconds, 95)) if seconds.size else None,
            "total_seconds": float(seconds.sum()) if seconds.size else None,
            "peak_alloc_gib": peak_alloc,
            "peak_reserved_gib": peak_reserved,
            "confidence": conf,
            "failures": failure_stats(pred_csv, gt, frames, args.threshold_um),
            "eval_stdout": proc.stdout.strip(),
            "eval_ok": proc.returncode == 0,
        }

    summary["lightglue"] = maybe_lightglue(args, summary)
    write_summary(os.path.join(args.out_root, "summary.md"), summary, args)
    with open(os.path.join(args.out_root, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {os.path.join(args.out_root, 'summary.md')}")
    return summary


# --------------------------------------------------------------------------- #
# Comparison / summary
# --------------------------------------------------------------------------- #
def _metrics_rows(mode_dir: str):
    path = os.path.join(mode_dir, "metrics.csv")
    if not os.path.exists(path):
        return {}
    return {(r["level"], r["view"], r["batch"], r["stage"], r["landmark_index"]): r
            for r in csv.DictReader(open(path))}


def maybe_lightglue(args, summary):
    """Evaluate a LightGlue predictions CSV if one exists or was passed."""
    candidates = []
    if args.lightglue_predictions:
        candidates.append(args.lightglue_predictions)
    else:
        import glob

        patterns = [
            os.path.join(SCRATCH, "experiments", "lightglue", "**", "predictions*.csv"),
            os.path.join(SCRATCH, "experiments", "**", "lightglue*pred*.csv"),
        ]
        for pat in patterns:
            candidates.extend(glob.glob(pat, recursive=True))
    candidates = [c for c in candidates if os.path.exists(c)]
    if not candidates:
        return {"available": False, "reason": "no LightGlue holdout predictions found"}
    pred = candidates[0]
    out_dir = os.path.join(args.out_root, "lightglue")
    cmd = [sys.executable, os.path.join(ROOT, "experiments", "evaluate.py"),
           "--predictions", pred, "--out-dir", out_dir]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return {
        "available": proc.returncode == 0,
        "predictions": pred,
        "out_dir": out_dir,
        "eval_stdout": proc.stdout.strip(),
    }


def write_summary(path: str, summary: dict, args) -> None:
    cfg = summary["config"]
    lines = [
        "# RoMa baseline on the holdout",
        "",
        f"- Model: `{cfg['model']}` coarse {cfg['coarse_res']} / upsample "
        f"{cfg['upsample_res']}, `symmetric=False`, RGB composite",
        f"- Device: `{cfg['device']}`",
        f"- Frames: {cfg['n_frames']}"
        + (f" (stratified subset of {args.subset})" if config_subset(args) else ""),
        f"- Threshold: PCK@{args.threshold_um:g} µm",
        "",
        "## Metrics",
        "",
        "| mode | view | n | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | frames max>100 | frames max>1 mm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, s in summary["modes"].items():
        rows = _metrics_rows(os.path.join(args.out_root, mode))
        fails = s.get("failures") or {}
        for (level, view, batch, stage, lm), r in sorted(rows.items()):
            if level not in ("overall", "view"):
                continue
            label = "all" if level == "overall" else view
            if level == "overall":
                f100, fmm, nf = (fails.get("frames_max_gt_100um", "—"),
                                 fails.get("frames_max_gt_1000um", "—"),
                                 fails.get("n_frames", "—"))
            else:
                bv = (fails.get("by_view") or {}).get(view, {})
                f100, fmm, nf = (bv.get("frames_max_gt_100um", "—"),
                                 bv.get("frames_max_gt_1000um", "—"),
                                 bv.get("n_frames", "—"))
            lines.append(
                f"| {mode} | {label} | {r['n_landmarks']} | {float(r['median_um']):.2f} | "
                f"{float(r['p90_um']):.2f} | {float(r['p95_um']):.2f} | "
                f"{float(r['max_um']):.2f} | {float(r['pck']):.4f} | "
                f"{r['n_frames_all']}/{r['n_frames']} | "
                f"{f100}/{nf} | {fmm}/{nf} |"
            )

    lines += ["", "## Latency / memory / confidence", "",
              "| mode | mean s/frame | p95 s/frame | total s | peak alloc GiB | peak reserved GiB | AUROC conf | top-80% PCK |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, s in summary["modes"].items():
        c = s.get("confidence") or {}
        lines.append(
            f"| {mode} | {_f(s['mean_seconds'])} | {_f(s['p95_seconds'])} | "
            f"{_f(s['total_seconds'])} | {s['peak_alloc_gib']:.2f} | "
            f"{s['peak_reserved_gib']:.2f} | "
            f"{_f(c.get('auroc_conf_vs_within_10um'))} | {_f(c.get('top80_pck'))} |"
        )

    lg = summary.get("lightglue", {})
    lines += ["", "## LightGlue comparison", ""]
    if lg.get("available"):
        rows = _metrics_rows(lg["out_dir"])
        lines += [f"Predictions: `{lg['predictions']}`", "",
                  "| view | median µm | p95 µm | max µm | PCK@10 | frames all ≤10 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for (level, view, batch, stage, lm), r in sorted(rows.items()):
            if level not in ("overall", "view"):
                continue
            lines.append(
                f"| {'all' if level == 'overall' else view} | {float(r['median_um']):.2f} | "
                f"{float(r['p95_um']):.2f} | {float(r['max_um']):.2f} | "
                f"{float(r['pck']):.4f} | {r['n_frames_all']}/{r['n_frames']} |"
            )
    else:
        lines.append(lg.get("reason", "LightGlue predictions unavailable."))

    lines += ["", "## Decision", "",
              "RoMa is **not promoted** unless it clears the ticket 04 promotion gate "
              "(PCK@10 µm ≥ LightGlue + 5 points, p95 ≤ 10 µm, usable confidence, "
              "≤2 s/frame, ≤12 GiB). See the ticket 09 answer for the final call.", ""]

    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def config_subset(args) -> bool:
    return bool(args.subset)


def _f(v):
    return "—" if v is None else f"{v:.3f}"


# --------------------------------------------------------------------------- #
def summarize_only(args) -> dict:
    """Rebuild summary.md from existing per-mode outputs (no model run)."""
    from experiments.evaluate import load_manifest

    frames, gt, split = load_manifest(args.data_dir)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    config_path = os.path.join(args.out_root, "model.json")
    config = json.load(open(config_path)) if os.path.exists(config_path) else {}
    summary = {"config": config, "modes": {}}
    for mode in modes:
        d = os.path.join(args.out_root, mode)
        pred_csv = os.path.join(d, "predictions.csv")
        lat_path = os.path.join(d, "latency.csv")
        if not os.path.exists(pred_csv) or not os.path.exists(lat_path):
            continue
        lat = list(csv.DictReader(open(lat_path)))
        seconds = np.asarray([float(r["seconds"]) for r in lat]) if lat else np.array([])
        jsonl_path = os.path.join(d, "predictions.jsonl")
        if os.path.exists(jsonl_path):
            write_diagnostics(jsonl_path, os.path.join(d, "diagnostics.csv"))
        summary["modes"][mode] = {
            "rows": sum(1 for _ in open(pred_csv)) - 1,
            "frames": len(lat),
            "mean_seconds": float(seconds.mean()) if seconds.size else None,
            "p95_seconds": float(np.percentile(seconds, 95)) if seconds.size else None,
            "total_seconds": float(seconds.sum()) if seconds.size else None,
            "peak_alloc_gib": max((float(r["peak_alloc_gib"]) for r in lat), default=0.0),
            "peak_reserved_gib": max((float(r["peak_reserved_gib"]) for r in lat), default=0.0),
            "confidence": confidence_diagnostics(
                gt, frames, os.path.join(d, "predictions.jsonl"), args.threshold_um
            ),
            "failures": failure_stats(pred_csv, gt, frames, args.threshold_um),
        }
    summary["lightglue"] = maybe_lightglue(args, summary)
    write_summary(os.path.join(args.out_root, "summary.md"), summary, args)
    with open(os.path.join(args.out_root, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {os.path.join(args.out_root, 'summary.md')}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--out-root", default=DEFAULT_OUT)
    parser.add_argument("--reference-cache",
                        help="thumbnail descriptor cache for the clean reference pool")
    parser.add_argument("--modes", default="fixed,nearest1,nearest3")
    parser.add_argument("--subset", type=int, help="stratified N-frame subset")
    parser.add_argument("--limit", type=int, help="first N selected frames")
    parser.add_argument("--frame-keys", help="file of frame keys to restrict to")
    parser.add_argument("--device", default="cuda" if _cuda() else "cpu")
    parser.add_argument("--coarse-res", type=int, default=560)
    parser.add_argument("--upsample-res", type=int, default=864)
    parser.add_argument("--ring-px", type=float, default=2.0,
                        help="local warp-stability ring radius in output pixels")
    parser.add_argument("--threshold-um", type=float, default=10.0)
    parser.add_argument("--lightglue-predictions", help="optional LightGlue CSV")
    parser.add_argument("--summarize-only", action="store_true",
                        help="rebuild summary.md from existing outputs")
    args = parser.parse_args(argv)
    if args.summarize_only:
        summarize_only(args)
        return 0
    run(args)
    return 0


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    raise SystemExit(main())
