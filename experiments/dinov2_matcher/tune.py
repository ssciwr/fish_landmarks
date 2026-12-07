#!/usr/bin/env python3
"""Train-only validation sweep for the DINOv2 matcher.

The validation carve-out is the two most frequent **train** fish per view
(``refs.validation_fish``); references are ranked only among the remaining
train fish.  No holdout fish is touched.  Metrics use the same µm formula as
``experiments/evaluate.py`` (in-process, no files written).

Usage::

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        experiments/dinov2_matcher/tune.py --subset 40
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.dinov2_matcher.refs import (  # noqa: E402
    DATA,
    OUT_ROOT,
    ReferencePool,
    load_all,
    stratified_subset,
    validation_keys,
)
from experiments.dinov2_matcher.run import (  # noqa: E402
    FeatureBank,
    refs_for,
    transfer_pair,
)
from experiments.dinov2_matcher.model import DEFAULT_WEIGHTS, build_model  # noqa: E402
from experiments.evaluate import score  # noqa: E402
from experiments.references import ReferenceSelector  # noqa: E402
from experiments.roma_baseline import fuse_predictions  # noqa: E402


def predict_config(cfg, keys, frames, gt, split, pool, bank):
    pred = {}
    t0 = time.perf_counter()
    for key in keys:
        refs = refs_for(pool, cfg["refs"], key)
        per_landmark = defaultdict(list)
        for ref in refs:
            xy, conf, _ = transfer_pair(
                bank, ref["frame_key"], key, cfg["method"],
                ratio_radius=cfg["ratio_radius"],
                ratio_min=cfg["ratio_min"],
                transform=cfg["transform"],
                ransac_px=cfg["ransac_px"],
            )
            for j, idx in enumerate(sorted(gt[ref["frame_key"]])):
                per_landmark[idx].append(
                    {"x": float(xy[j, 0]), "y": float(xy[j, 1]),
                     "conf": float(conf[j]), "cert": float(conf[j]), "spread": 0.0}
                )
        pred[key] = {
            idx: (f["x"], f["y"], f["confidence"])
            for idx, f in ((i, fuse_predictions(v)) for i, v in per_landmark.items())
        }
    seconds = time.perf_counter() - t0
    records, _ = score(frames, gt, split, set(keys), pred)
    err = np.asarray([r["err_um"] for r in records], float)
    by_view = {}
    for view in sorted(set(r["view"] for r in records)):
        e = np.asarray([r["err_um"] for r in records if r["view"] == view], float)
        by_view[view] = {"n": int(e.size), "median": float(np.percentile(e, 50)),
                         "p95": float(np.percentile(e, 95)),
                         "pck": float((e <= 10.0 + 1e-9).mean())}
    return {
        "n": int(err.size),
        "frames": len(keys),
        "median_um": float(np.percentile(err, 50)),
        "p90_um": float(np.percentile(err, 90)),
        "p95_um": float(np.percentile(err, 95)),
        "max_um": float(err.max()),
        "pck10": float((err <= 10.0 + 1e-9).mean()),
        "views": by_view,
        "s_per_frame": seconds / max(len(keys), 1),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=DATA)
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--reference-cache",
                   default=os.path.join(OUT_ROOT, "..", "thumbnail_index.npz"))
    p.add_argument("--subset", type=int, default=40)
    p.add_argument("--device", default="cuda")
    p.add_argument("--stage", choices=["layers", "crop", "transform", "refs", "all"],
                   default="all")
    p.add_argument("--out", default=os.path.join(OUT_ROOT, "tuning.json"))
    args = p.parse_args(argv)

    frames, gt, split = load_all(args.data_dir)
    keys = stratified_subset(validation_keys(frames, gt, split), frames, split, args.subset)
    from experiments.dinov2_matcher.refs import validation_fish

    fish = validation_fish(frames, split)
    pool = ReferencePool(ReferenceSelector(args.data_dir, cache_path=args.reference_cache),
                         exclude_fish=fish)
    print(f"validation frames: {len(keys)}; excluded fish: {fish}", file=sys.stderr)
    model = build_model(args.weights, args.device)

    base = dict(method="10a", crop="oracle", refs="nearest1", layers="12,18,24",
                ratio_radius=2, ratio_min=1.15, transform="affine", ransac_px=4.0)
    stamps = {
        "layers": ["24", "12", "18", "6", "12,24", "18,24", "12,18,24", "6,12,18,24"],
        "crop": ["oracle", "full"],
        "transform": ["partial_affine", "affine", "homography"],
        "refs": ["nearest1", "nearest3"],
    }
    configs = []
    seen = set()

    def add(**kw):
        c = dict(base, **kw)
        tag = json.dumps(c, sort_keys=True)
        if tag not in seen:
            seen.add(tag)
            configs.append(c)

    if args.stage in ("layers", "all"):
        for layers in stamps["layers"]:
            add(layers=layers, method="10a", crop="oracle", refs="nearest1")
        for layers in stamps["layers"]:
            add(layers=layers, method="10b", crop="oracle", refs="nearest1")
    if args.stage in ("crop", "all"):
        for crop in stamps["crop"]:
            for method in ("10a", "10b"):
                add(layers="18,24", crop=crop, method=method)
    if args.stage in ("transform", "all"):
        for tr in stamps["transform"]:
            for rmin in (1.05, 1.15):
                add(layers="18,24", crop="oracle", method="10b", transform=tr,
                    ratio_min=rmin)
    if args.stage in ("refs", "all"):
        for refs in stamps["refs"]:
            for method in ("10a", "10b"):
                add(layers="18,24", crop="oracle", method=method, refs=refs)

    results = []
    best = None
    for i, cfg in enumerate(configs, 1):
        bank = FeatureBank(model, args.device, frames, gt,
                           [int(x) for x in cfg["layers"].split(",")],
                           cfg["crop"], 0.20)
        r = predict_config(cfg, keys, frames, gt, split, pool, bank)
        r["config"] = cfg
        results.append(r)
        if best is None or (r["median_um"], r["p95_um"]) < (best["median_um"], best["p95_um"]):
            best = r
        v = " ".join(f"{k}:{d['median']:.1f}/{d['pck']:.3f}" for k, d in r["views"].items())
        print(f"[{i}/{len(configs)}] {cfg['method']} {cfg['crop']:6s} "
              f"refs={cfg['refs']:8s} L={cfg['layers']:11s} "
              f"tr={cfg['transform']:14s} rmin={cfg['ratio_min']:.2f}  "
              f"med={r['median_um']:.2f} p95={r['p95_um']:.1f} "
              f"pck={r['pck10']:.4f} {v}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"validation_fish": fish, "keys": keys,
                   "best": best, "results": results}, fh, indent=2)
    print("\nbest:", json.dumps(best["config"], sort_keys=True))
    print(f"median {best['median_um']:.2f} µm, p95 {best['p95_um']:.1f}, "
          f"PCK@10 {best['pck10']:.4f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
