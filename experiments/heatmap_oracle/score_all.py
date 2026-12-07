"""Combine per-view predictions and score them under the standard protocol.

Produces two reports:

* ``overall``       - every holdout frame, landmarks corrected for mirrored
  annotation exports (the manifest's raw coordinates are wrong for those);
* ``overall_clean`` - the same, excluding holdout frames flagged as bad labels
  (``label_audit.csv``), i.e. the actual model ceiling.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

from experiments.heatmap_oracle import data as D

ROOT = D.ROOT


def write_combined_manifest(dst: str, clean: bool):
    os.makedirs(dst, exist_ok=True)
    frames, split, gt = D.load_manifest()
    audit = D._load_audit()
    keys_all = set(split)
    keys = keys_all
    if clean:
        keys = {
            k
            for k in keys
            if split[k]["split"] != "holdout"
            or audit.get(k, {}).get("bad") != "1"
        }
    with open(os.path.join(dst, "split.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(next(iter(split.values())).keys()))
        w.writeheader()
        for k in sorted(keys):
            w.writerow(split[k])
    frows = D.read_csv(os.path.join(D.DATA, "frames.csv"))
    with open(os.path.join(dst, "frames.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(frows[0].keys()))
        w.writeheader()
        for r in frows:
            if r["frame_key"] in keys_all:
                w.writerow(r)
    # Ticket 29 already repaired mirrored labels in ``landmarks.csv``; copying
    # verbatim avoids double-flipping.
    lrows = D.read_csv(os.path.join(D.DATA, "landmarks.csv"))
    with open(os.path.join(dst, "landmarks.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lrows[0].keys()))
        w.writeheader()
        for r in lrows:
            if r["frame_key"] not in keys_all:
                continue
            w.writerow(r)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--threshold-um", type=float, default=10.0)
    p.add_argument("--out", default=None,
                   help="run root containing <view>/predictions.csv "
                        "(default: experiments/heatmap_oracle)")
    args = p.parse_args(argv)
    root = args.out or D.OUT
    os.makedirs(root, exist_ok=True)
    combined = os.path.join(root, "predictions_all.csv")
    n = 0
    with open(combined, "w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["label", "landmark_index", "x", "y", "confidence"]
        )
        w.writeheader()
        for view in ("frontal", "sagittal"):
            path = os.path.join(root, view, "predictions.csv")
            with open(path, newline="") as src:
                for r in csv.DictReader(src):
                    w.writerow({k: r[k] for k in w.fieldnames})
                    n += 1
    print(f"combined {n} rows -> {combined}")
    sys.path.insert(0, ROOT)
    from experiments import evaluate as E

    for name, clean in (("overall", False), ("overall_clean", True)):
        data_dir = os.path.join(root, name, "manifest")
        write_combined_manifest(data_dir, clean)
        E.main([
            "--predictions", combined,
            "--data-dir", data_dir,
            "--out-dir", os.path.join(root, name),
            "--threshold-um", str(args.threshold_um),
        ])


if __name__ == "__main__":
    main()
