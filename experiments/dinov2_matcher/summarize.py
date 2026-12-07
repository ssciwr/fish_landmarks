#!/usr/bin/env python3
"""Collect per-condition metrics into the ticket-33 summary.

Run after ``run.py`` for each condition::

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        experiments/dinov2_matcher/summarize.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.dinov2_matcher.refs import OUT_ROOT, load_all  # noqa: E402
from experiments.roma_baseline import auroc  # noqa: E402

CONDITIONS = ["nearest3_10a", "nearest3_10b", "nearest1_10a"]
ROMA = os.path.join(ROOT, ".scratch", "fish-landmark-detection", "experiments",
                    "roma_current", "summary.json")


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def collect(d):
    metrics = read_csv(os.path.join(d, "metrics.csv"))
    overall = next(r for r in metrics if r["level"] == "overall")
    views = {r["view"]: r for r in metrics if r["level"] == "view"}
    frames = read_csv(os.path.join(d, "frame_metrics.csv"))
    lat = read_csv(os.path.join(d, "latency.csv"))
    sec = np.asarray([float(r["seconds"]) for r in lat])
    med = np.asarray([float(r["median_um"]) for r in frames])
    maxu = np.asarray([float(r["max_um"]) for r in frames])
    preds = read_csv(os.path.join(d, "predictions.csv"))

    frames_, gt, split = load_all()
    err, conf = [], []
    for r in preds:
        key, idx = r["label"], int(r["landmark_index"])
        if key not in gt or idx not in gt[key]:
            continue
        gx, gy = gt[key][idx]
        fr = frames_[key]
        err.append(math.hypot((float(r["x"]) - gx) / float(fr["scale_x"]),
                              (float(r["y"]) - gy) / float(fr["scale_y"])))
        conf.append(float(r["confidence"]))
    err = np.asarray(err)
    conf = np.asarray(conf)
    return {
        "overall": {k: float(overall[k]) for k in
                    ("median_um", "p90_um", "p95_um", "max_um", "pck")},
        "n_landmarks": int(overall["n_landmarks"]),
        "n_frames": int(overall["n_frames"]),
        "views": {v: {k: float(r[k]) for k in
                      ("n_landmarks", "median_um", "p90_um", "p95_um", "max_um",
                       "pck", "n_frames_all")} for v, r in views.items()},
        "wrong_animal": int((med > 100.0).sum()),
        "frames_all_10": int((maxu <= 10.0 + 1e-9).sum()),
        "latency": {
            "mean_s": float(sec.mean()),
            "p95_s": float(np.percentile(sec, 95)),
            "total_s": float(sec.sum()),
            "peak_alloc_gib": float(max(float(r["peak_alloc_gib"]) for r in lat)),
            "peak_reserved_gib": float(max(float(r["peak_reserved_gib"]) for r in lat)),
            "n_fallback": int(sum(int(r.get("n_fallback", 0)) for r in lat)),
        },
        "confidence": {
            "auroc": float(auroc(conf, (err <= 10.0).astype(float))),
            "pck": float((err <= 10.0).mean()),
        },
    }


def fmt(v, nd=2):
    return f"{float(v):.{nd}f}"


def main():
    out = {}
    for cond in CONDITIONS:
        d = os.path.join(OUT_ROOT, cond)
        if not os.path.exists(os.path.join(d, "metrics.csv")):
            print(f"skip missing {d}", file=sys.stderr)
            continue
        out[cond] = collect(d)
    roma = None
    roma_dir = os.path.join(ROOT, ".scratch", "fish-landmark-detection", "experiments",
                            "roma_current", "nearest3")
    if os.path.exists(os.path.join(roma_dir, "metrics.csv")):
        try:
            roma = collect(roma_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"warning: could not collect RoMa baseline: {exc}", file=sys.stderr)

    lines = [
        "# DINOv2 ViT-L/14 reference matching — summary",
        "",
        "All conditions: oracle square crop around GT landmarks (+20% margin), "
        "resized to 518 px (37x37 patches), DINOv2 layer 15, RGB composite from "
        "`experiments/loader.load_frame_rgb`, train-only references, full 332-frame "
        "fish-grouped holdout.",
        "",
        "| condition | n | frames | median µm | p90 µm | p95 µm | max µm | PCK@10 | "
        "frames all ≤10 | wrong-animal (frame median >100 µm) | mean s/frame | peak alloc GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, s in out.items():
        o = s["overall"]
        lines.append(
            f"| {cond} | {s['n_landmarks']} | {s['n_frames']} | {fmt(o['median_um'])} | "
            f"{fmt(o['p90_um'])} | {fmt(o['p95_um'])} | {fmt(o['max_um'])} | "
            f"{o['pck']:.4f} | {s['frames_all_10']}/{s['n_frames']} | "
            f"{s['wrong_animal']}/{s['n_frames']} | {s['latency']['mean_s']:.3f} | "
            f"{s['latency']['peak_alloc_gib']:.2f} |"
        )
    if roma:
        o = roma["overall"]
        la = roma["latency"]
        lines.append(
            f"| RoMa nearest3 (re-run, same split) | {roma['n_landmarks']} | "
            f"{roma['n_frames']} | {fmt(o['median_um'])} | {fmt(o['p90_um'])} | "
            f"{fmt(o['p95_um'])} | {fmt(o['max_um'])} | {o['pck']:.4f} | "
            f"{roma['frames_all_10']}/{roma['n_frames']} | "
            f"{roma['wrong_animal']}/{roma['n_frames']} | {la['mean_s']:.3f} | "
            f"{la['peak_alloc_gib']:.2f} |"
        )
    lines += ["", "## By view", "",
              "| condition | view | n | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cond, s in out.items():
        for view, r in sorted(s["views"].items()):
            lines.append(
                f"| {cond} | {view} | {int(r['n_landmarks'])} | {fmt(r['median_um'])} | "
                f"{fmt(r['p90_um'])} | {fmt(r['p95_um'])} | {fmt(r['max_um'])} | "
                f"{r['pck']:.4f} | {int(r['n_frames_all'])} |"
            )
    if roma:
        for view, r in sorted(roma["views"].items()):
            lines.append(
                f"| RoMa nearest3 | {view} | {int(r['n_landmarks'])} | {fmt(r['median_um'])} | "
                f"{fmt(r['p90_um'])} | {fmt(r['p95_um'])} | {fmt(r['max_um'])} | "
                f"{r['pck']:.4f} | {int(r['n_frames_all'])} |"
            )
    lines += ["", "## Latency / confidence", "",
              "| condition | mean s/frame | p95 s/frame | total s | peak alloc GiB | "
              "peak reserved GiB | fallback frames | AUROC conf |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cond, s in out.items():
        la = s["latency"]
        lines.append(
            f"| {cond} | {la['mean_s']:.3f} | {la['p95_s']:.3f} | {la['total_s']:.1f} | "
            f"{la['peak_alloc_gib']:.2f} | {la['peak_reserved_gib']:.2f} | "
            f"{la['n_fallback']} | {s['confidence']['auroc']:.3f} |"
        )
    if roma:
        la = roma["latency"]
        lines.append(
            f"| RoMa nearest3 | {la['mean_s']:.3f} | {la['p95_s']:.3f} | {la['total_s']:.1f} | "
            f"{la['peak_alloc_gib']:.2f} | {la['peak_reserved_gib']:.2f} | "
            f"{la['n_fallback']} | {roma['confidence']['auroc']:.3f} |"
        )
    path = os.path.join(OUT_ROOT, "summary.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT_ROOT, "summary.json"), "w") as fh:
        json.dump({"conditions": out, "roma_nearest3": roma}, fh, indent=2)
    print("\n".join(lines))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
