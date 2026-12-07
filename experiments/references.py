#!/usr/bin/env python3
"""Reference selection for the reference-based landmark pipeline (ticket 19).

Two selectors, both restricted to the **train** split:

* ``fixed``   — one medoid frame per ``(view, stage)`` group, chosen by a cheap
  all-channel thumbnail descriptor.  The JSON stores the frame key and the
  landmark coordinates so a matcher needs no manifest lookup.
* ``nearest`` — rank train frames for a query frame by descriptor distance plus
  a stage/scale prior and return the top-k.

No holdout fish can enter either selector: the index is built from training
frames that are `status == usable` **and** `quality == ok` only (ticket 22), and
every selected reference is re-checked with :func:`assert_no_holdout`.

CLI::

    .venv/bin/python experiments/references.py fixed
    .venv/bin/python experiments/references.py nearest --query-frame-key 'data/Images/Batch1/13-2.lif#0004' -k 3
    .venv/bin/python experiments/references.py nearest --image frame.tif --view f --stage 3dph --scale-x 0.45
    .venv/bin/python experiments/references.py validate --references <fixed.json>

Programmatic use from the baseline::

    from experiments.references import ReferenceSelector
    sel = ReferenceSelector()
    refs = sel.fixed()                 # list of reference dicts
    top = sel.nearest(frame_key, k=3)  # ranked train frames
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DEFAULT_DATA = os.path.join(SCRATCH, "data")
OUT_ROOT = os.path.join(SCRATCH, "experiments")
DEFAULT_CACHE = os.path.join(OUT_ROOT, "thumbnail_index.npz")
DEFAULT_FIXED = os.path.join(OUT_ROOT, "references_fixed.json")

LANDMARK_COUNT = {"f": 14, "s": 9}

# Stage/scale prior weights for the nearest selector.  The thumbnail distance
# is a cosine distance in [0, 2]; penalties are deliberately smaller than a
# typical same-stage/same-fish distance so ranking is driven by appearance
# first and the prior only breaks near-ties.
STAGE_PENALTY = 0.25
SCALE_PENALTY = 0.10


# --------------------------------------------------------------------------- #
# Manifest helpers
# --------------------------------------------------------------------------- #
def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_manifest(data_dir: str):
    frames = {r["frame_key"]: r for r in _read_csv(os.path.join(data_dir, "frames.csv"))}
    split = {r["frame_key"]: r for r in _read_csv(os.path.join(data_dir, "split.csv"))}
    gt: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for r in _read_csv(os.path.join(data_dir, "landmarks.csv")):
        if r["status"] != "usable":
            continue
        gt[r["frame_key"]][int(r["landmark_index"])] = (float(r["x"]), float(r["y"]))
    return frames, dict(gt), split


def thumbnail_descriptor(rgb: np.ndarray, size: int = 24) -> np.ndarray:
    """Downscaled all-channel thumbnail, per-channel z-scored, L2-normalised.

    Z-scoring each channel removes brightness / white-balance differences
    between LIF exports while keeping all three channels in the descriptor.
    """
    from PIL import Image

    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    mu = a.reshape(-1, a.shape[-1]).mean(axis=0)
    sd = a.reshape(-1, a.shape[-1]).std(axis=0)
    a = (a - mu) / np.maximum(sd, 1e-6)
    vec = a.reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


# --------------------------------------------------------------------------- #
# Selector
# --------------------------------------------------------------------------- #
class ReferenceSelector:
    def __init__(
        self,
        data_dir: str = DEFAULT_DATA,
        cache_path: str = DEFAULT_CACHE,
        descriptor_size: int = 24,
        verbose: bool = True,
    ):
        self.data_dir = os.path.abspath(data_dir)
        self.cache_path = os.path.abspath(cache_path)
        self.descriptor_size = descriptor_size
        self.verbose = verbose

        self.frames, self.gt, self.split = load_manifest(self.data_dir)
        self.train_keys = sorted(k for k, r in self.split.items() if r["split"] == "train")
        self.holdout_keys = sorted(k for k, r in self.split.items() if r["split"] == "holdout")

        # Reference candidates must be eligible training frames, not merely
        # present in the split: `usable` status and `quality == ok` (ticket 22).
        self.reference_keys = sorted(
            k for k in self.train_keys
            if self.frames[k]["status"] == "usable"
            and self.frames[k].get("quality", "ok") == "ok"
        )
        self.excluded_reference_keys = sorted(set(self.train_keys) - set(self.reference_keys))

        # (view, fish) pairs that are holdout anywhere in the split.
        self.holdout_fish: dict[str, set[str]] = defaultdict(set)
        for r in self.split.values():
            if r["split"] == "holdout":
                self.holdout_fish[r["view"]].add(r["fish_id"])
        self.holdout_fish = dict(self.holdout_fish)

        self._keys: list[str] | None = None
        self._desc: np.ndarray | None = None
        self._row: dict[str, int] = {}

    # -- descriptors ------------------------------------------------------- #
    def _load_frame(self, key: str) -> np.ndarray:
        sys.path.insert(0, ROOT)
        from experiments.loader import load_frame_rgb

        fr = self.frames[key]
        return load_frame_rgb(fr["source_lif"], fr["frame_name"])

    def _descriptor_for_key(self, key: str) -> np.ndarray:
        return thumbnail_descriptor(self._load_frame(key), self.descriptor_size)

    def build_index(self, refresh: bool = False) -> None:
        """Compute (or load) descriptors for every train frame and hold them."""
        if self._desc is not None and not refresh:
            return
        cache = self.cache_path
        if not refresh and os.path.exists(cache):
            try:
                with np.load(cache, allow_pickle=False) as z:
                    keys = [str(k) for k in z["keys"]]
                    desc = z["desc"].astype(np.float32)
                    size = int(z["descriptor_size"]) if "descriptor_size" in z else -1
                if (
                    size == self.descriptor_size
                    and keys == self.reference_keys
                    and desc.shape == (len(keys), 3 * self.descriptor_size**2)
                ):
                    self._keys, self._desc = keys, desc
                    self._row = {k: i for i, k in enumerate(keys)}
                    if self.verbose:
                        print(f"loaded thumbnail index: {cache} ({len(keys)} train frames)", file=sys.stderr)
                    return
                if self.verbose:
                    print("thumbnail cache does not match the manifest; rebuilding", file=sys.stderr)
            except (OSError, ValueError, KeyError) as exc:
                if self.verbose:
                    print(f"could not read thumbnail cache ({exc}); rebuilding", file=sys.stderr)

        desc = np.empty((len(self.reference_keys), 3 * self.descriptor_size**2), dtype=np.float32)
        for i, key in enumerate(self.reference_keys):
            desc[i] = self._descriptor_for_key(key)
            if self.verbose and (i + 1) % 200 == 0:
                print(f"  descriptors {i + 1}/{len(self.reference_keys)}", file=sys.stderr)
        self._keys, self._desc = list(self.reference_keys), desc
        self._row = {k: i for i, k in enumerate(self._keys)}

        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(
            cache,
            keys=np.asarray(self._keys, dtype=str),
            desc=desc,
            descriptor_size=np.asarray(self.descriptor_size),
        )
        if self.verbose:
            print(f"wrote thumbnail index: {cache}", file=sys.stderr)

    # -- safety ------------------------------------------------------------ #
    def fish(self, key: str) -> str:
        return self.split[key]["fish_id"]

    def view(self, key: str) -> str:
        return self.split[key]["view"]

    def assert_no_holdout(self, keys: list[str]) -> None:
        for key in keys:
            if self.split.get(key, {}).get("split") != "train":
                raise AssertionError(f"reference {key} is not in the train split")
            fr = self.frames.get(key, {})
            if fr.get("status") != "usable" or fr.get("quality", "ok") != "ok":
                raise AssertionError(
                    f"reference {key} is not a clean usable frame "
                    f"(status={fr.get('status')!r}, quality={fr.get('quality')!r})"
                )
            view, fish = self.view(key), self.fish(key)
            if fish in self.holdout_fish.get(view, set()):
                raise AssertionError(
                    f"reference {key} is fish {fish!r}, a holdout fish for view {view!r}"
                )

    # -- fixed mode -------------------------------------------------------- #
    def fixed(self) -> dict:
        """One medoid per (view, stage) over train frames."""
        self.build_index()
        desc = self._desc
        row = self._row
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for key in self.reference_keys:
            groups[(self.view(key), self.frames[key]["stage"])].append(key)

        refs = []
        for (view, stage), keys in sorted(groups.items()):
            idx = np.asarray([row[k] for k in keys])
            x = desc[idx]
            # cosine distance matrix; medoid minimises the sum to the group.
            dist = 1.0 - x @ x.T
            medoid_local = int(np.argmin(dist.sum(axis=1)))
            key = keys[medoid_local]
            self.assert_no_holdout([key])
            points = self.gt.get(key, {})
            if len(points) < LANDMARK_COUNT.get(view, 0):
                raise AssertionError(
                    f"reference {key} has {len(points)} landmarks, expected "
                    f"{LANDMARK_COUNT[view]} for view {view!r}"
                )
            fr = self.frames[key]
            refs.append(
                {
                    "view": view,
                    "stage": stage,
                    "batch": fr["batch"],
                    "fish_id": fr["fish_id"],
                    "frame_key": key,
                    "source_lif": fr["source_lif"],
                    "frame_name": fr["frame_name"],
                    "scale_x": float(fr["scale_x"]),
                    "scale_y": float(fr["scale_y"]),
                    "landmarks": [
                        {"index": i, "x": x, "y": y}
                        for i, (x, y) in sorted(points.items())
                    ],
                    "group_size": len(keys),
                    "medoid_distance_sum": float(dist[medoid_local].sum()),
                }
            )
        return {
            "mode": "fixed",
            "version": 1,
            "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "data_dir": self.data_dir,
            "split": "train",
            "descriptor": {
                "type": "per-channel z-scored thumbnail, L2-normalised",
                "thumbnail_px": self.descriptor_size,
                "channels": "RGB (all LIF channels)",
            },
            "holdout": {v: sorted(f) for v, f in sorted(self.holdout_fish.items())},
            "train_fish": {
                v: sorted({r["fish_id"] for r in self.split.values() if r["view"] == v and r["split"] == "train"})
                for v in sorted({r["view"] for r in self.split.values()})
            },
            "references": refs,
        }

    # -- nearest mode ------------------------------------------------------ #
    def nearest(
        self,
        frame_key: str | None = None,
        *,
        rgb: np.ndarray | None = None,
        view: str | None = None,
        stage: str | None = None,
        scale_x: float | None = None,
        k: int = 3,
    ) -> list[dict]:
        """Rank train references for a query, best first.

        Exactly one of ``frame_key`` or ``rgb`` is required.  For an image
        query ``view`` is required; ``stage``/``scale_x`` are optional priors.
        """
        if (frame_key is None) == (rgb is None):
            raise ValueError("pass exactly one of frame_key / rgb")
        self.build_index()

        if frame_key is not None:
            if frame_key not in self.frames:
                raise KeyError(f"unknown frame_key {frame_key!r}")
            qfr = self.frames[frame_key]
            view = view or self.view(frame_key)
            stage = stage or qfr["stage"]
            scale_x = scale_x if scale_x is not None else float(qfr["scale_x"])
            qdesc = self._descriptor_for_key(frame_key)
        else:
            if view is None:
                raise ValueError("view is required for an image query")
            qdesc = thumbnail_descriptor(rgb, self.descriptor_size)

        cand = np.asarray(
            [i for i, key in enumerate(self._keys) if self.view(key) == view], dtype=int
        )
        if cand.size == 0:
            raise ValueError(f"no train frames for view {view!r}")
        sim = self._desc[cand] @ qdesc
        thumb = 1.0 - sim
        penalty = np.zeros_like(thumb)
        stage_match = np.ones(cand.size, dtype=bool)
        if stage is not None:
            qstage = stage
            stage_match = np.asarray(
                [self.frames[self._keys[i]]["stage"] == qstage for i in cand]
            )
            penalty += np.where(stage_match, 0.0, STAGE_PENALTY)
        if scale_x is not None and scale_x > 0:
            scales = np.asarray([float(self.frames[self._keys[i]]["scale_x"]) for i in cand])
            penalty += SCALE_PENALTY * np.abs(np.log(scales / scale_x))
        score = thumb + penalty
        order = np.argsort(score, kind="stable")[: max(1, k)]

        out = []
        for j in order:
            key = self._keys[int(cand[j])]
            self.assert_no_holdout([key])
            fr = self.frames[key]
            points = self.gt.get(key, {})
            out.append(
                {
                    "rank": len(out) + 1,
                    "frame_key": key,
                    "view": self.view(key),
                    "stage": fr["stage"],
                    "batch": fr["batch"],
                    "fish_id": fr["fish_id"],
                    "frame_name": fr["frame_name"],
                    "source_lif": fr["source_lif"],
                    "scale_x": float(fr["scale_x"]),
                    "scale_y": float(fr["scale_y"]),
                    "score": float(score[j]),
                    "thumbnail_distance": float(thumb[j]),
                    "stage_match": bool(stage_match[j]),
                    "landmark_count": len(points),
                    "landmarks": [
                        {"index": i, "x": x, "y": y} for i, (x, y) in sorted(points.items())
                    ],
                }
            )
        return out


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_fixed(selector: ReferenceSelector, payload: dict) -> dict:
    refs = payload["references"]
    keys = [r["frame_key"] for r in refs]
    selector.assert_no_holdout(keys)

    groups = {(r["view"], r["stage"]) for r in refs}
    expected_groups = {
        (selector.view(k), selector.frames[k]["stage"]) for k in selector.reference_keys
    }
    missing_groups = sorted(expected_groups - groups)
    dup = len(keys) - len(set(keys))

    bad_counts = []
    for r in refs:
        want = LANDMARK_COUNT.get(r["view"])
        got = len(r.get("landmarks", []))
        if want is not None and got != want:
            bad_counts.append((r["frame_key"], got, want))
        fr = selector.frames.get(r["frame_key"])
        if fr is None:
            bad_counts.append((r["frame_key"], "missing", "manifest"))
        elif fr["frame_name"] != r["frame_name"]:
            bad_counts.append((r["frame_key"], "frame_name mismatch", fr["frame_name"]))

    return {
        "references": len(refs),
        "groups": len(groups),
        "missing_groups": missing_groups,
        "duplicate_frame_keys": dup,
        "bad_landmark_counts": bad_counts,
        "holdout_fish": {v: sorted(f) for v, f in selector.holdout_fish.items()},
        "contains_holdout": any(
            r["fish_id"] in selector.holdout_fish.get(r["view"], set()) for r in refs
        ),
        "ok": not missing_groups and dup == 0 and not bad_counts,
    }


def validate_nearest(selector: ReferenceSelector, k: int) -> dict:
    """Every holdout query must rank only train, non-holdout-fish references."""
    leaks = []
    stage_hits = 0
    total = 0
    for key in selector.holdout_keys:
        ranked = selector.nearest(key, k=k)
        for r in ranked:
            if selector.split.get(r["frame_key"], {}).get("split") != "train":
                leaks.append((key, r["frame_key"], "not train"))
            if r["fish_id"] in selector.holdout_fish.get(r["view"], set()):
                leaks.append((key, r["frame_key"], "holdout fish"))
            if r["fish_id"] == selector.fish(key):
                leaks.append((key, r["frame_key"], "same fish as query"))
        stage_hits += sum(1 for r in ranked if r["stage_match"])
        total += len(ranked)

    # A reference must be its own best match.
    self_misses = []
    for key in selector.reference_keys:
        top = selector.nearest(key, k=1)[0]["frame_key"]
        if top != key:
            self_misses.append((key, top))

    return {
        "holdout_queries": len(selector.holdout_keys),
        "k": k,
        "leaks": leaks[:20],
        "n_leaks": len(leaks),
        "stage_match_rate": (stage_hits / total) if total else float("nan"),
        "self_query_misses": self_misses[:20],
        "n_self_query_misses": len(self_misses),
        "ok": not leaks and not self_misses,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_fixed(args) -> int:
    sel = ReferenceSelector(args.data_dir, args.cache, args.descriptor_size)
    payload = sel.fixed()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    check = validate_fixed(sel, payload)
    print(
        f"wrote {args.out}: {len(payload['references'])} references "
        f"for {check['groups']} (view, stage) groups; holdout-free={not check['contains_holdout']}"
    )
    for r in payload["references"]:
        print(f"  {r['view']}/{r['stage']:7s} {r['frame_key']}  "
              f"fish={r['fish_id']} batch={r['batch']} n={len(r['landmarks'])}")
    if not check["ok"]:
        print(json.dumps(check, indent=2))
        return 1
    return 0


def cmd_nearest(args) -> int:
    sel = ReferenceSelector(args.data_dir, args.cache, args.descriptor_size)
    if args.image:
        from PIL import Image

        rgb = np.asarray(Image.open(args.image).convert("RGB"))
        ranked = sel.nearest(
            rgb=rgb, view=args.view, stage=args.stage, scale_x=args.scale_x, k=args.k
        )
        query = args.image
    else:
        ranked = sel.nearest(
            args.query_frame_key, view=args.view, stage=args.stage,
            scale_x=args.scale_x, k=args.k,
        )
        query = args.query_frame_key
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"query": query, "k": args.k, "references": ranked}, fh, indent=2)
    for r in ranked:
        print(
            f"{r['rank']}. {r['frame_key']}  score={r['score']:.4f} "
            f"thumb={r['thumbnail_distance']:.4f} stage_match={r['stage_match']} "
            f"fish={r['fish_id']} batch={r['batch']} stage={r['stage']}"
        )
    return 0


def cmd_validate(args) -> int:
    sel = ReferenceSelector(args.data_dir, args.cache, args.descriptor_size)
    report: dict = {}
    if args.references:
        with open(args.references) as fh:
            payload = json.load(fh)
        report["fixed"] = validate_fixed(sel, payload)
    if not args.skip_nearest:
        report["nearest"] = validate_nearest(sel, args.k)
    print(json.dumps(report, indent=2))
    ok = all(v.get("ok") for v in report.values())
    print("VALIDATION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--cache", default=DEFAULT_CACHE, help="thumbnail descriptor cache (.npz)")
    parser.add_argument("--descriptor-size", type=int, default=24)
    parser.add_argument("--refresh", action="store_true", help="rebuild the descriptor cache")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fixed = sub.add_parser("fixed", help="build the fixed medoid reference set")
    p_fixed.add_argument("--out", default=DEFAULT_FIXED)
    p_fixed.set_defaults(func=cmd_fixed)

    p_near = sub.add_parser("nearest", help="rank train references for a query")
    p_near.add_argument("--query-frame-key", help="manifest frame key to query")
    p_near.add_argument("--image", help="image file to query (TIFF/PNG/...)")
    p_near.add_argument("--view", choices=["f", "s"])
    p_near.add_argument("--stage")
    p_near.add_argument("--scale-x", type=float, help="query px/µm prior")
    p_near.add_argument("-k", "--k", type=int, default=3)
    p_near.add_argument("--out", help="optional JSON output")
    p_near.set_defaults(func=cmd_nearest)

    p_val = sub.add_parser("validate", help="check reference sets for holdout leakage")
    p_val.add_argument("--references", default=DEFAULT_FIXED)
    p_val.add_argument("--k", type=int, default=3)
    p_val.add_argument("--skip-nearest", action="store_true")
    p_val.set_defaults(func=cmd_validate)

    args = parser.parse_args(argv)
    if args.refresh:
        ReferenceSelector(args.data_dir, args.cache, args.descriptor_size).build_index(refresh=True)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
