#!/usr/bin/env python3
"""Ticket 25: oracle-crop ceiling for RoMa on the holdout split.

The clean ``roma_clean/nearest3`` baseline transfers landmarks from the top-3
train references onto the *full* holdout frame.  This script asks how much of
the residual error is multi-fish ambiguity by giving the matcher an oracle
crop around the ground-truth landmarks.

Four conditions, all using the same holdout split and clean references:

``both_crop``    target cropped to its GT bbox + margin, reference cropped to
                 its own GT bbox + margin.
``target_crop``  target cropped only, reference stays full.
``ref_crop``     reference cropped only, target stays full.
``full``         no crops; reproduces the clean baseline.

Crop = landmark bounding box padded by ``max(margin_frac * bbox_size,
margin_min_px)`` on each axis, clamped to the image.  RoMa runs at 560/864
with ``symmetric=False`` on the RGB composite from
``experiments/loader.load_frame_rgb``.  Warp predictions are mapped back to
full-frame pixels before scoring, so ``experiments/evaluate.py`` scores the
same coordinates as every other experiment.

Outputs (``.scratch/fish-landmark-detection/experiments/roma_oracle_crop/``)::

    <condition>/predictions.csv     label,landmark_index,x,y,confidence
    <condition>/predictions.jsonl   resumable stream
    <condition>/diagnostics.csv     certainty/ring-spread detail
    <condition>/latency.csv         per-frame wall time
    <condition>/crops.csv           crop boxes per (frame, reference, role)
    <condition>/metrics.csv ...     from experiments/evaluate.py
    summary.md, summary.json

Usage::

    .venv/bin/python experiments/roma_oracle_crop.py --subset 60   # validate
    .venv/bin/python experiments/roma_oracle_crop.py               # full 374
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DEFAULT_DATA = os.path.join(SCRATCH, "data")
DEFAULT_OUT = os.path.join(SCRATCH, "experiments", "roma_oracle_crop")
CLEAN_CACHE = os.path.join(
    SCRATCH, "experiments", "roma_clean", "thumbnail_index_clean.npz"
)

CONDITIONS = {
    # name: (crop target?, crop reference?)
    "both_crop": (True, True),
    "target_crop": (True, False),
    "ref_crop": (False, True),
    "full": (False, False),
}


# --------------------------------------------------------------------------- #
# Crop geometry
# --------------------------------------------------------------------------- #
def landmark_box(points) -> tuple[float, float, float, float]:
    """Axis-aligned bounding box of an iterable of (x, y) points."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def crop_box(
    points,
    width: int,
    height: int,
    margin_frac: float = 0.15,
    margin_min_px: float = 40.0,
) -> tuple[int, int, int, int]:
    """Bbox + per-axis margin, clamped to ``[0, width] x [0, height]``.

    Returns integer ``(x0, y0, x1, y1)`` with ``x1 > x0`` and ``y1 > y0``.
    """
    x0, y0, x1, y1 = landmark_box(points)
    pad_x = max(margin_frac * (x1 - x0), margin_min_px)
    pad_y = max(margin_frac * (y1 - y0), margin_min_px)
    cx0 = int(max(0, math.floor(x0 - pad_x)))
    cy0 = int(max(0, math.floor(y0 - pad_y)))
    cx1 = int(min(width, math.ceil(x1 + pad_x)))
    cy1 = int(min(height, math.ceil(y1 + pad_y)))
    # Guarantee a non-degenerate crop (bounds are inclusive in pixel space).
    cx1 = max(cx1, cx0 + 2)
    cy1 = max(cy1, cy0 + 2)
    return cx0, cy0, min(cx1, width), min(cy1, height)


def apply_crop(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return rgb[y0:y1, x0:x1]


# --------------------------------------------------------------------------- #
# Summary helpers
# --------------------------------------------------------------------------- #
def write_predictions_dedup(jsonl_path: str, out_csv: str) -> int:
    """Write predictions CSV, keeping the last row per (frame, landmark).

    A killed run can leave a partially written frame in the JSONL; the frame
    is re-run on resume.  Deduplicating here keeps ``evaluate.py`` happy
    (it rejects duplicate landmark indices) without discarding completed
    frames.
    """
    rows: dict[tuple[str, int], dict] = {}
    with open(jsonl_path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[(r["frame_key"], int(r["landmark_index"]))] = r
    ordered = [rows[k] for k in sorted(rows)]
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["label", "landmark_index", "x", "y", "confidence"]
        )
        writer.writeheader()
        for r in ordered:
            writer.writerow(
                {
                    "label": r["frame_key"],
                    "landmark_index": r["landmark_index"],
                    "x": f"{r['x']:.6f}",
                    "y": f"{r['y']:.6f}",
                    "confidence": f"{r['confidence']:.8f}",
                }
            )
    return len(ordered)


def read_metrics(condition_dir: str) -> dict[tuple[str, str], dict]:
    path = os.path.join(condition_dir, "metrics.csv")
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            out[(r["level"], r["view"])] = r
    return out


def wrong_animal_counts(condition_dir: str, threshold_um: float = 10.0) -> dict:
    """Whole-frame wrong-animal proxies from ``frame_metrics.csv``.

    A frame is "wrong animal" when its median landmark error exceeds
    100 µm (the convention used in ticket 23), i.e. most landmarks have
    locked onto a different fish rather than merely being imprecise.
    """
    path = os.path.join(condition_dir, "frame_metrics.csv")
    if not os.path.exists(path):
        return {}
    rows = list(csv.DictReader(open(path)))
    medians = np.asarray([float(r["median_um"]) for r in rows], dtype=float)
    maxima = np.asarray([float(r["max_um"]) for r in rows], dtype=float)
    return {
        "n_frames": len(rows),
        "frames_median_gt_100um": int((medians > 100).sum()),
        "frames_max_gt_100um": int((maxima > 100).sum()),
        "frames_max_gt_1000um": int((maxima > 1000).sum()),
        "frames_all_le_10um": int(
            sum(r["all_le_threshold"] == "True" for r in rows)
        ),
        "threshold_um": threshold_um,
    }


def _fmt(v) -> str:
    return "—" if v is None else f"{float(v):.2f}"


def write_summary(path: str, summary: dict, args) -> None:
    cfg = summary["config"]
    lines = [
        "# Oracle-crop ceiling for RoMa",
        "",
        f"- Model: `roma_outdoor` coarse {cfg['coarse_res']} / upsample "
        f"{cfg['upsample_res']}, `symmetric=False`, RGB composite",
        f"- Device: `{cfg['device']}`",
        f"- Frames: {cfg['n_frames']}"
        + (f" (stratified subset of {cfg['subset']})" if cfg["subset"] else ""),
        f"- Crop margin: {cfg['margin_frac']:.0%} of bbox per axis, "
        f"minimum {cfg['margin_min_px']:.0f} px",
        f"- Threshold: PCK@{cfg['threshold_um']:g} µm",
        "",
        "## Overall",
        "",
        "| condition | n | frames | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | wrong-animal (frame median >100 µm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, s in summary["conditions"].items():
        r = s["overall"]
        w = s["wrong_animal"]
        lines.append(
            f"| {cond} | {r['n_landmarks']} | {r['n_frames']} | "
            f"{_fmt(r['median_um'])} | {_fmt(r['p90_um'])} | {_fmt(r['p95_um'])} | "
            f"{_fmt(r['max_um'])} | {float(r['pck']):.4f} | "
            f"{r['n_frames_all']}/{r['n_frames']} | "
            f"{w.get('frames_median_gt_100um', '—')}/{w.get('n_frames', '—')} |"
        )

    lines += ["", "## By view", "",
              "| condition | view | n | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cond, s in summary["conditions"].items():
        for view, r in sorted(s["views"].items()):
            lines.append(
                f"| {cond} | {view} | {r['n_landmarks']} | {_fmt(r['median_um'])} | "
                f"{_fmt(r['p90_um'])} | {_fmt(r['p95_um'])} | {_fmt(r['max_um'])} | "
                f"{float(r['pck']):.4f} | {r['n_frames_all']}/{r['n_frames']} |"
            )

    lines += ["", "## Latency", "",
              "| condition | mean s/frame | p95 s/frame | total s | peak alloc GiB |",
              "|---|---:|---:|---:|---:|"]
    for cond, s in summary["conditions"].items():
        lat = s["latency"]
        lines.append(
            f"| {cond} | {_fmt(lat['mean_seconds'])} | {_fmt(lat['p95_seconds'])} | "
            f"{_fmt(lat['total_seconds'])} | {lat['peak_alloc_gib']:.2f} |"
        )

    lines += ["", "## Verdict", "", summary["verdict"], ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


# --------------------------------------------------------------------------- #
# Main run
# --------------------------------------------------------------------------- #
def run(args) -> dict:
    import torch
    from PIL import Image
    from experiments.evaluate import load_manifest
    from experiments.references import ReferenceSelector
    from experiments.roma_baseline import (
        ReferenceResolver,
        append_jsonl,
        build_model,
        failure_stats,
        fuse_predictions,
        load_holdout_keys,
        make_loader,
        read_completed,
        stratified_subset,
        transfer_pair,
        write_diagnostics,
    )

    selector = ReferenceSelector(
        args.data_dir,
        cache_path=args.reference_cache
        or (CLEAN_CACHE if os.path.exists(CLEAN_CACHE) else
            os.path.join(args.out_root, "thumbnail_index_clean.npz")),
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

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"unknown condition(s) {bad}; choose from {list(CONDITIONS)}")

    os.makedirs(args.out_root, exist_ok=True)
    for cond in conditions:
        os.makedirs(os.path.join(args.out_root, cond), exist_ok=True)
    with open(os.path.join(args.out_root, "frame_keys.txt"), "w") as fh:
        fh.write("\n".join(keys) + "\n")

    resolver = ReferenceResolver(selector)
    load = make_loader(selector)
    model, device = build_model(args)
    is_cuda = device.type == "cuda"

    config = {
        "model": "roma_outdoor",
        "coarse_res": args.coarse_res,
        "upsample_res": args.upsample_res,
        "symmetric": False,
        "upsample_preds": True,
        "device": str(device),
        "ring_px": args.ring_px,
        "subset": args.subset,
        "n_frames": len(keys),
        "margin_frac": args.margin_frac,
        "margin_min_px": args.margin_min_px,
        "threshold_um": args.threshold_um,
        "references": "roma_clean/nearest3 (top-3 clean train frames, weighted median)",
        "conditions": {c: {"crop_target": CONDITIONS[c][0],
                           "crop_reference": CONDITIONS[c][1]} for c in conditions},
    }
    with open(os.path.join(args.out_root, "model.json"), "w") as fh:
        json.dump(config, fh, indent=2)

    done = {c: read_completed(os.path.join(args.out_root, c, "predictions.jsonl"))
            for c in conditions}
    for c in conditions:
        if done[c]:
            print(f"{c}: resuming, {len(done[c])} frames already complete")

    lat_handles, crop_handles = {}, {}
    for c in conditions:
        d = os.path.join(args.out_root, c)
        lat_handles[c] = open(os.path.join(d, "latency.csv"), "a", newline="")
        if os.path.getsize(os.path.join(d, "latency.csv")) == 0:
            lat_handles[c].write(
                "frame_key,view,stage,n_refs,seconds,peak_alloc_gib,peak_reserved_gib\n"
            )
            lat_handles[c].flush()
        crop_handles[c] = open(os.path.join(d, "crops.csv"), "a", newline="")
        if os.path.getsize(os.path.join(d, "crops.csv")) == 0:
            crop_handles[c].write(
                "query_frame_key,kind,frame_key,x0,y0,x1,y1,width,height\n"
            )
            crop_handles[c].flush()

    total_t0 = time.perf_counter()
    n_done = 0
    for i, key in enumerate(keys, 1):
        pending = [c for c in conditions if key not in done[c]]
        if not pending:
            continue
        tgt_rgb = load(key)
        tgt_full_h, tgt_full_w = tgt_rgb.shape[:2]
        tgt_points = [gt[key][idx] for idx in sorted(gt[key])]
        tgt_box = crop_box(tgt_points, tgt_full_w, tgt_full_h,
                           args.margin_frac, args.margin_min_px)

        refs = resolver.refs_for("nearest3", key)
        ref_data = []
        for r in refs:
            ref_rgb = load(r["frame_key"])
            ref_h, ref_w = ref_rgb.shape[:2]
            ref_points = [(p["x"], p["y"]) for p in r["landmarks"]]
            ref_box = crop_box(ref_points, ref_w, ref_h,
                               args.margin_frac, args.margin_min_px)
            ref_data.append((r, ref_rgb, ref_points, ref_box))

        for cond in pending:
            crop_tgt, crop_ref = CONDITIONS[cond]
            used_tgt_box = tgt_box if crop_tgt else (0, 0, tgt_full_w, tgt_full_h)
            if crop_tgt:
                tgt_img = apply_crop(tgt_rgb, used_tgt_box)
            else:
                tgt_img = tgt_rgb
            tgt_pil = Image.fromarray(tgt_img)
            tx0, ty0 = used_tgt_box[0], used_tgt_box[1]
            crop_handles[cond].write(
                f"{key},target,{key},{used_tgt_box[0]},{used_tgt_box[1]},"
                f"{used_tgt_box[2]},{used_tgt_box[3]},{tgt_pil.size[0]},{tgt_pil.size[1]}\n"
            )

            per_landmark: dict[int, list[dict]] = defaultdict(list)
            pair_seconds = 0.0
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            for r, ref_rgb, ref_points, ref_box in ref_data:
                used_ref_box = ref_box if crop_ref else (0, 0, ref_rgb.shape[1],
                                                         ref_rgb.shape[0])
                ref_img = apply_crop(ref_rgb, used_ref_box) if crop_ref else ref_rgb
                ref_pil = Image.fromarray(ref_img)
                rx0, ry0 = used_ref_box[0], used_ref_box[1]
                ref_xy = np.asarray(
                    [[x - rx0, y - ry0] for x, y in ref_points], dtype=np.float32
                )
                crop_handles[cond].write(
                    f"{key},reference,{r['frame_key']},{used_ref_box[0]},"
                    f"{used_ref_box[1]},{used_ref_box[2]},{used_ref_box[3]},"
                    f"{ref_pil.size[0]},{ref_pil.size[1]}\n"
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
                            "x": float(xy[j, 0] + tx0),
                            "y": float(xy[j, 1] + ty0),
                            "conf": float(conf[j]),
                            "cert": float(cert[j]),
                            "spread": float(spread[j]),
                        }
                    )

            for idx in sorted(per_landmark):
                fused = fuse_predictions(per_landmark[idx])
                append_jsonl(
                    os.path.join(args.out_root, cond, "predictions.jsonl"),
                    {"frame_key": key, "landmark_index": idx, **fused},
                )
            alloc = (torch.cuda.max_memory_allocated(device) / 1024**3
                     if is_cuda else 0.0)
            reserved = (torch.cuda.max_memory_reserved(device) / 1024**3
                        if is_cuda else 0.0)
            lat_handles[cond].write(
                f"{key},{split[key]['view']},{frames[key]['stage']},{len(refs)},"
                f"{pair_seconds:.4f},{alloc:.3f},{reserved:.3f}\n"
            )
            lat_handles[cond].flush()
            crop_handles[cond].flush()
            done[cond].add(key)

        n_done += 1
        if i % 10 == 0 or i == len(keys):
            elapsed = time.perf_counter() - total_t0
            print(f"[{i}/{len(keys)}] {n_done} frames, "
                  f"{elapsed / max(n_done, 1):.2f} s/frame", flush=True)

    for fh in lat_handles.values():
        fh.close()
    for fh in crop_handles.values():
        fh.close()

    # Score every condition with the canonical evaluator.
    summary = {"config": config, "conditions": {}}
    for cond in conditions:
        d = os.path.join(args.out_root, cond)
        jsonl = os.path.join(d, "predictions.jsonl")
        pred_csv = os.path.join(d, "predictions.csv")
        write_predictions_dedup(jsonl, pred_csv)
        write_diagnostics(jsonl, os.path.join(d, "diagnostics.csv"))
        cmd = [sys.executable, os.path.join(ROOT, "experiments", "evaluate.py"),
               "--predictions", pred_csv, "--out-dir", d,
               "--threshold-um", str(args.threshold_um)]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        m = read_metrics(d)
        lat = list(csv.DictReader(open(os.path.join(d, "latency.csv"))))
        seconds = np.asarray([float(r["seconds"]) for r in lat]) if lat else np.array([])
        summary["conditions"][cond] = {
            "overall": {k: v for k, v in m[("overall", "")].items()},
            "views": {view: m[("view", view)] for (lvl, view) in m if lvl == "view"},
            "wrong_animal": wrong_animal_counts(d, args.threshold_um),
            "failures": failure_stats(pred_csv, gt, frames, args.threshold_um),
            "latency": {
                "mean_seconds": float(seconds.mean()) if seconds.size else None,
                "p95_seconds": float(np.percentile(seconds, 95)) if seconds.size else None,
                "total_seconds": float(seconds.sum()) if seconds.size else None,
                "peak_alloc_gib": max(
                    (float(r["peak_alloc_gib"]) for r in lat), default=0.0
                ),
            },
        }

    summary["verdict"] = verdict(summary)
    write_summary(os.path.join(args.out_root, "summary.md"), summary, args)
    with open(os.path.join(args.out_root, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {os.path.join(args.out_root, 'summary.md')}")
    return summary


def verdict(summary: dict) -> str:
    """Apply ticket 25's decision rule to the best cropped condition."""
    best = None
    for cond, s in summary["conditions"].items():
        if cond == "full":
            continue
        med = float(s["overall"]["median_um"])
        if best is None or med < best[1]:
            best = (cond, med)
    if best is None:
        return "No cropped condition was scored."
    cond, med = best
    p95 = float(summary["conditions"][cond]["overall"]["p95_um"])
    if med <= 10.0:
        return (
            f"**≤10 µm reached** (`{cond}`, median {med:.2f} µm): target-fish "
            "disambiguation is the bottleneck; build a crop/selection stage."
        )
    if med > 20.0:
        return (
            f"**Still >20 µm** (`{cond}` is best at median {med:.2f} µm, p95 "
            f"{p95:.2f} µm): the residual is domain shift, not multi-fish "
            "ambiguity; prioritise fine-tuning or a direct detector."
        )
    return (
        f"**Between 10 and 20 µm** (`{cond}` best at median {med:.2f} µm, p95 "
        f"{p95:.2f} µm): cropping removes part of the multi-fish error but a "
        "crop/selection stage alone will not reach the 10 µm bar."
    )


def _cuda() -> bool:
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
                        help="thumbnail descriptor cache (clean reference pool)")
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--subset", type=int, help="stratified N-frame subset")
    parser.add_argument("--limit", type=int, help="first N selected frames")
    parser.add_argument("--frame-keys", help="file of frame keys to restrict to")
    parser.add_argument("--device", default="cuda" if _cuda() else "cpu")
    parser.add_argument("--coarse-res", type=int, default=560)
    parser.add_argument("--upsample-res", type=int, default=864)
    parser.add_argument("--ring-px", type=float, default=2.0)
    parser.add_argument("--margin-frac", type=float, default=0.15)
    parser.add_argument("--margin-min-px", type=float, default=40.0)
    parser.add_argument("--threshold-um", type=float, default=10.0)
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
