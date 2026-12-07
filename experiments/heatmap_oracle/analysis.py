"""Aggregate oracle-crop results: view, scale-bin and per-fish breakdowns.

Reads the combined predictions CSV and the corrected manifest written by
``score_all.py`` and reports the ticket-28 metrics.  Scale bins matter because
a fixed pixel error is a very different µm error at 0.24 vs 0.78 px/µm.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

from experiments.heatmap_oracle import data as D

ROOT = D.ROOT


def load_records(data_dir: str, predictions: str):
    sys.path.insert(0, ROOT)
    from experiments import evaluate as E

    frames, gt, split = E.load_manifest(data_dir)
    eval_keys = {k for k, r in split.items() if r["split"] == "holdout"}
    pred, _ = E.load_predictions(predictions, frames, eval_keys)
    records, coverage = E.score(frames, gt, split, eval_keys, pred)
    for r in records:
        r["scale"] = float(frames[r["frame_key"]]["scale_x"])
    return records, coverage


def stats(records, thr=10.0):
    if not records:
        return None
    err = np.array([r["err_um"] for r in records])
    by_frame = {}
    for r in records:
        by_frame.setdefault(r["frame_key"], []).append(r["err_um"])
    frame_med = {k: float(np.median(v)) for k, v in by_frame.items()}
    n_all = sum(all(e <= thr + 1e-9 for e in v) for v in by_frame.values())
    # Convention from tickets 25/31/33: a frame is a wrong-animal lock-on when
    # its own median landmark error exceeds 100 µm.
    n_wrong = sum(m > 100.0 for m in frame_med.values())
    return {
        "n_landmarks": len(err),
        "n_frames": len(by_frame),
        "median": float(np.median(err)),
        "mean": float(err.mean()),
        "p90": float(np.percentile(err, 90)),
        "p95": float(np.percentile(err, 95)),
        "max": float(err.max()),
        "pck10": float((err <= thr + 1e-9).mean()),
        "frames_all_le_10": n_all,
        "frac_frames_all_le_10": n_all / len(by_frame),
        "wrong_animal_frames": n_wrong,
        "frac_wrong_animal": n_wrong / len(by_frame),
    }


def fmt(s):
    return (
        f"n={s['n_landmarks']:4d} med={s['median']:6.2f} p90={s['p90']:6.2f} "
        f"p95={s['p95']:7.2f} max={s['max']:8.2f} PCK10={s['pck10']:.3f} "
        f"all<=10 {s['frames_all_le_10']}/{s['n_frames']}"
        f" ({100 * s['frac_frames_all_le_10']:.1f}%) wrong={s['wrong_animal_frames']}"
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--threshold-um", type=float, default=10.0)
    p.add_argument("--out", default=None,
                   help="run root produced by score_all.py "
                        "(default: experiments/heatmap_oracle)")
    args = p.parse_args(argv)
    root = args.out or D.OUT
    preds = os.path.join(root, "predictions_all.csv")
    out = {}
    for name in ("overall", "overall_clean"):
        data_dir = os.path.join(root, name, "manifest")
        records, coverage = load_records(data_dir, preds)
        print(f"\n== {name}: {coverage['frames_with_predictions']}/"
              f"{coverage['eval_frames']} frames scored")
        groups = {
            "all": records,
            **{f"view:{v}": [r for r in records if r["view"] == v] for v in "sf"},
        }
        bins = [(0.0, 0.28), (0.28, 0.32), (0.32, 0.36), (0.36, 0.45), (0.45, 10.0)]
        for lo, hi in bins:
            groups[f"scale {lo:.2f}-{hi:.2f}"] = [
                r for r in records if lo <= r["scale"] < hi
            ]
        for stage in sorted({r["stage"] for r in records}):
            rs = [r for r in records if r["stage"] == stage]
            groups[f"stage {stage}"] = rs
            for v in "sf":
                groups[f"view:{v} stage {stage}"] = [
                    r for r in rs if r["view"] == v
                ]
        for fish in sorted({r["fish_id"] for r in records}):
            groups[f"fish {fish}"] = [r for r in records if r["fish_id"] == fish]
        out[name] = {}
        for gname, rs in groups.items():
            s = stats(rs, args.threshold_um)
            if s is None:
                continue
            out[name][gname] = s
            print(f"  {gname:22s} {fmt(s)}")
    with open(os.path.join(root, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {os.path.join(root, 'summary.json')}")


if __name__ == "__main__":
    main()
