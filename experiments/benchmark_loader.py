#!/usr/bin/env python3
"""Benchmark LIF frame loaders on 10 frames (ticket 17).

Runs whichever loaders are importable in the current environment:

    .venv/bin/python experiments/benchmark_loader.py          # readlif (fixed)
    /tmp/opencode/liffile_venv/bin/python experiments/benchmark_loader.py

The frame list is the first frame of the first 10 distinct LIFs in
``.scratch/fish-landmark-detection/data/frames.csv`` (chosen deterministically).
"""

from __future__ import annotations

import csv
import os
import statistics
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRAMES_CSV = os.path.join(
    ROOT, ".scratch", "fish-landmark-detection", "data", "frames.csv"
)


def pick_frames(limit: int = 10):
    seen = {}
    with open(FRAMES_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            seen.setdefault(row["source_lif"], row)
            if len(seen) >= limit:
                break
    return [
        (row["frame_name"], os.path.join(ROOT, row["source_lif"]))
        for row in list(seen.values())[:limit]
    ]


def bench(name, load, frames, reps=3):
    # Warm-up (also fills the OS page cache).
    for frame_name, path in frames:
        load(path, frame_name)

    per_frame = []
    for _ in range(reps):
        start = time.perf_counter()
        for frame_name, path in frames:
            load(path, frame_name)
        per_frame.append((time.perf_counter() - start) / len(frames))
    per_frame = [x * 1000 for x in per_frame]
    print(
        f"{name}: n={len(frames)} reps={reps} "
        f"median={statistics.median(per_frame):.1f} ms/frame "
        f"min={min(per_frame):.1f} max={max(per_frame):.1f}"
    )
    return per_frame


def main():
    frames = pick_frames()
    print(f"benchmarking {len(frames)} frames")
    for name, path in frames:
        print(f"  {name}  ({os.path.relpath(path, ROOT)})")

    try:
        sys.path.insert(0, ROOT)
        from experiments.loader import load_frame_rgb

        bench("readlif-fixed", load_frame_rgb, frames)
    except ImportError as exc:
        print("readlif-fixed: not available:", exc)

    try:
        import liffile

        bench("liffile.imread", lambda p, n: liffile.imread(p, image=n), frames)
    except ImportError:
        print("liffile.imread: not installed (skipped)")


if __name__ == "__main__":
    main()
