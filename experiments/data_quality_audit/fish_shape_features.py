"""Per-fish neighbour-geometry consistency (ticket 37).

The corpus images each fish at several stages, so a much tighter shape prior is
available than the global stage mean: for every frame we align it to the mean
normalised shape of the *other* frames of the same fish (same view and stage
when possible, otherwise view+stage, otherwise view) with a similarity
transform fitted on the other landmarks (leave-one-out).  A label that is out
of position relative to the same fish's other frames gives a large residual.

Priors use the canonical labels of other frames (they are model-independent and
are never derived from model predictions).  Thresholds are calibrated on the
train split only.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from experiments.data_quality_audit.geometry_features import (  # noqa: E402
    apply_sim,
    load_points,
    normalised_shape,
    similarity_fit,
)

SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
OUT = os.path.join(SCRATCH, "experiments", "data_quality_audit")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(OUT, "fish_shape_features.csv"))
    args = p.parse_args(argv)
    frames, split, pts, keys = load_points()

    by_fs = defaultdict(list)
    by_ss = defaultdict(list)
    by_view = defaultdict(list)
    for k in keys:
        fr = frames[k]
        by_fs[(fr["fish_id"], fr["view"], fr["stage"])].append(k)
        by_ss[(fr["view"], fr["stage"])].append(k)
        by_view[fr["view"]].append(k)

    def mean_shape(group, exclude=None):
        arrs = [
            normalised_shape(np.asarray([pts[k][i] for i in sorted(pts[k])]))
            for k in group
            if k != exclude
        ]
        return np.mean(arrs, axis=0) if len(arrs) >= 1 else None

    out = []
    for k in keys:
        fr = frames[k]
        arr = np.asarray([pts[k][i] for i in sorted(pts[k])], dtype=float)
        n = len(arr)
        prior = None
        source = "fish"
        if len(by_fs[(fr["fish_id"], fr["view"], fr["stage"])]) >= 4:
            prior = mean_shape(by_fs[(fr["fish_id"], fr["view"], fr["stage"])], k)
        if prior is None:
            source = "stage"
            prior = mean_shape(by_ss[(fr["view"], fr["stage"])], k)
        if prior is None:
            source = "view"
            prior = mean_shape(by_view[fr["view"]], k)
        z = arr - arr.mean(0)
        size = np.sqrt((z ** 2).sum() / n)
        scale = np.mean(
            [float(fr["scale_x_override"] or fr["scale_x"]),
             float(fr["scale_y_override"] or fr["scale_y"])]
        )
        for i in range(n):
            keep = [j for j in range(n) if j != i]
            m = similarity_fit(normalised_shape(arr[keep]), prior[keep])
            pred = apply_sim(m, normalised_shape(arr)[i:i + 1])[0]
            resid = float(np.linalg.norm(pred - prior[i]) * size * scale)
            out.append(
                {
                    "frame_key": k,
                    "landmark_index": i,
                    "view": fr["view"],
                    "fish_id": fr["fish_id"],
                    "split": split[k]["split"],
                    "batch": fr["batch"],
                    "stage": fr["stage"],
                    "fish_shape_resid_um": resid,
                    "fish_prior_source": source,
                }
            )
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {args.out} ({len(out)} landmarks)")


if __name__ == "__main__":
    main()
