"""Manifest access, train-only reference ranking, and validation carve-out.

The standard reference pool is exactly ``ReferenceSelector.reference_keys``
(train split, ``status == usable``, ``quality == ok``).  For hyper-parameter
selection we carve out a *validation fish set* from the train split and rank
references only among the remaining train fish, so no holdout fish (and no
validation fish) is ever seen by the matcher during selection.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.evaluate import load_manifest  # noqa: E402
from experiments.references import (  # noqa: E402
    SCALE_PENALTY,
    STAGE_PENALTY,
    ReferenceSelector,
)

SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DATA = os.path.join(SCRATCH, "data")
OUT_ROOT = os.path.join(SCRATCH, "experiments", "dinov2_matcher")


def load_all(data_dir: str = DATA):
    frames, gt, split = load_manifest(data_dir)
    return frames, gt, split


def holdout_keys(frames, gt, split) -> list[str]:
    return sorted(
        k for k, r in split.items()
        if r["split"] == "holdout" and k in gt and frames[k]["status"] == "usable"
    )


def validation_fish(frames, split) -> dict[str, list[str]]:
    """Two most frequent train fish per view, deterministically chosen."""
    counts = defaultdict(lambda: defaultdict(int))
    for key, r in split.items():
        if r["split"] == "train":
            counts[r["view"]][r["fish_id"]] += 1
    out = {}
    for view, c in sorted(counts.items()):
        ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
        out[view] = sorted(fish for fish, _ in ranked[:2])
    return out


def validation_keys(frames, gt, split) -> list[str]:
    fish = validation_fish(frames, split)
    keys = []
    for key, r in split.items():
        if (
            r["split"] == "train"
            and r["fish_id"] in fish.get(r["view"], [])
            and key in gt
            and frames[key]["status"] == "usable"
        ):
            keys.append(key)
    return sorted(keys)


def stratified_subset(keys, frames, split, n: int) -> list[str]:
    groups = defaultdict(list)
    for k in keys:
        groups[(split[k]["view"], frames[k]["stage"])].append(k)
    for g in groups.values():
        g.sort()
    total = len(keys)
    alloc = {}
    if n >= len(groups) * 2:
        for g, ks in groups.items():
            alloc[g] = max(1, int(round(n * len(ks) / total)))
    else:
        ranked = sorted(groups, key=lambda g: (-len(groups[g]), g))
        alloc = {g: (1 if g in ranked[:n] else 0) for g in groups}
    # grow / trim deterministically to hit n
    while sum(alloc.values()) > n:
        g = max((g for g in alloc if alloc[g] > 1), key=lambda g: alloc[g])
        alloc[g] -= 1
    pool = [g for g in sorted(groups) if alloc[g] < len(groups[g])]
    while sum(alloc.values()) < n and pool:
        for g in pool:
            if sum(alloc.values()) >= n:
                break
            if alloc[g] < len(groups[g]):
                alloc[g] += 1
    picked = []
    for g in sorted(groups):
        ks = groups[g]
        take = alloc[g]
        if take >= len(ks):
            picked.extend(ks)
        elif take > 0:
            idx = np.linspace(0, len(ks) - 1, take).round().astype(int)
            picked.extend(ks[int(i)] for i in idx)
    return sorted(set(picked))


class ReferencePool:
    """Train-only reference ranking with an optional fish exclusion set."""

    def __init__(self, selector: ReferenceSelector, exclude_fish=None):
        self.sel = selector
        self.sel.build_index()
        self.frames = selector.frames
        self.gt = selector.gt
        self.split = selector.split
        self._row = selector._row
        self._keys = selector._keys
        self._desc = selector._desc
        exclude_fish = exclude_fish or {}
        self.allowed = [
            k for k in selector.reference_keys
            if self.split[k]["fish_id"] not in exclude_fish.get(self.split[k]["view"], [])
        ]
        self.allowed_set = set(self.allowed)
        if not self.allowed:
            raise RuntimeError("empty reference pool")
        # sanity: no holdout fish
        selector.assert_no_holdout(self.allowed)

    def nearest(self, key: str, k: int = 1) -> list[dict]:
        if key not in self.frames:
            raise KeyError(key)
        qfr = self.frames[key]
        view = qfr["view"]
        stage = qfr["stage"]
        scale_x = float(qfr["scale_x"])
        if key in self._row:
            qdesc = self._desc[self._row[key]]
        else:
            qdesc = self.sel._descriptor_for_key(key)

        cand = [k for k in self.allowed if self.split[k]["view"] == view]
        idx = np.asarray([self._row[k] for k in cand])
        thumb = 1.0 - (self._desc[idx] @ qdesc)
        penalty = np.asarray(
            [
                (0.0 if self.frames[k]["stage"] == stage else STAGE_PENALTY)
                + SCALE_PENALTY * abs(np.log(float(self.frames[k]["scale_x"]) / scale_x))
                for k in cand
            ]
        )
        score = thumb + penalty
        order = np.argsort(score, kind="stable")[:k]
        out = []
        for rank, j in enumerate(order, 1):
            rk = cand[int(j)]
            fr = self.frames[rk]
            points = self.gt.get(rk, {})
            out.append(
                {
                    "rank": rank,
                    "frame_key": rk,
                    "view": view,
                    "stage": fr["stage"],
                    "batch": fr["batch"],
                    "fish_id": fr["fish_id"],
                    "frame_name": fr["frame_name"],
                    "source_lif": fr["source_lif"],
                    "projection": fr.get("projection") or None,
                    "flip_x": fr["flip_x"] == "True",
                    "scale_x": float(fr["scale_x"]),
                    "scale_y": float(fr["scale_y"]),
                    "score": float(score[j]),
                    "landmarks": [
                        (int(i), float(x), float(y)) for i, (x, y) in sorted(points.items())
                    ],
                }
            )
        return out
