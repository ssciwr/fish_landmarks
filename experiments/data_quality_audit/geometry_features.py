"""Per-landmark neighbour-geometry features (ticket 37).

Stage/view shape priors are estimated on the **train split only** from the
canonical manifest.  For every frame we report:

* ``shape_resid_um`` -- residual of the landmark to the mean stage shape after
  a similarity transform fitted on the *other* landmarks (leave-one-out, so a
  single bad point cannot drag the fit);
* ``pair_z`` -- mean absolute z-score of the landmark's normalised pairwise
  distances against the train-only stage prior;
* ``pair_min_um`` / ``pair_min_z`` -- the nearest-neighbour distance and its
  z-score (collapsed / duplicate landmark detector).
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
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DATA = os.path.join(SCRATCH, "data")
OUT = os.path.join(SCRATCH, "experiments", "data_quality_audit")


def load_points():
    frames = {r["frame_key"]: r for r in csv.DictReader(open(os.path.join(DATA, "frames.csv")))}
    split = {r["frame_key"]: r for r in csv.DictReader(open(os.path.join(DATA, "split.csv")))}
    pts: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(DATA, "landmarks.csv"))):
        if r["status"] != "usable" or r["frame_key"] not in split:
            continue
        pts[r["frame_key"]][int(r["landmark_index"])] = (float(r["x"]), float(r["y"]))
    keys = [k for k in split if k in pts]
    return frames, split, pts, sorted(keys)


def similarity_fit(src: np.ndarray, dst: np.ndarray):
    """Umeyama similarity (scale, rotation, translation) src -> dst."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s = src - mu_s
    d = dst - mu_d
    var_s = (s ** 2).sum() / len(src)
    cov = d.T @ s / len(src)
    u, sv, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    scale = sv.sum() / max(var_s, 1e-12)
    t = mu_d - scale * r @ mu_s
    return scale, r, t


def apply_sim(m, pts):
    scale, r, t = m
    return (scale * (r @ pts.T)).T + t


def normalised_shape(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(0)
    z = pts - c
    rms = np.sqrt((z ** 2).sum() / len(z))
    return z / max(rms, 1e-9)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(OUT, "geometry_features.csv"))
    args = p.parse_args(argv)
    frames, split, pts, keys = load_points()

    # Train-only stage priors.
    groups = defaultdict(list)
    for k in keys:
        if split[k]["split"] != "train":
            continue
        groups[(frames[k]["view"], frames[k]["stage"])].append(k)
    fallback = defaultdict(list)
    for (view, stage), ks in groups.items():
        fallback[view].extend(ks)
    priors = {}
    for (view, stage), ks in groups.items():
        if len(ks) < 4:
            continue
        arrs = [normalised_shape(np.asarray([pts[k][i] for i in sorted(pts[k])])) for k in ks]
        priors[(view, stage)] = np.mean(arrs, axis=0)
    for view, ks in fallback.items():
        arrs = [normalised_shape(np.asarray([pts[k][i] for i in sorted(pts[k])])) for k in ks]
        priors[(view, "")] = np.mean(arrs, axis=0)

    # Pairwise-distance priors: log distance / frame RMS size.
    pair_priors = {}
    for (view, stage), ks in list(groups.items()):
        if len(ks) < 4:
            continue
        vals = defaultdict(list)
        for k in ks:
            arr = np.asarray([pts[k][i] for i in sorted(pts[k])])
            z = arr - arr.mean(0)
            size = np.sqrt((z ** 2).sum() / len(z))
            d = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1) / max(size, 1e-9)
            for i in range(len(arr)):
                for j in range(i + 1, len(arr)):
                    vals[(i, j)].append(d[i, j])
        pair_priors[(view, stage)] = {
            p: (float(np.mean(v)), float(np.std(v) + 1e-6)) for p, v in vals.items()
        }

    out = []
    for k in keys:
        fr = frames[k]
        view, stage = fr["view"], fr["stage"]
        arr = np.asarray([pts[k][i] for i in sorted(pts[k])])
        prior = priors.get((view, stage), priors.get((view, "")))
        z = arr - arr.mean(0)
        size = np.sqrt((z ** 2).sum() / len(z))
        pp = pair_priors.get((view, stage)) or pair_priors.get((view, "")) or {}

        for i in range(len(arr)):
            resid_um = float("nan")
            if prior is not None and len(arr) > 3:
                keep = [j for j in range(len(arr)) if j != i]
                src = normalised_shape(arr[keep])
                dst = prior[keep]
                m = similarity_fit(src, dst)
                pred = apply_sim(m, normalised_shape(arr)[i : i + 1])[0]
                resid_norm = float(np.linalg.norm(pred - prior[i]))
                resid_um = resid_norm * size * np.mean(
                    [float(fr["scale_x_override"] or fr["scale_x"]),
                     float(fr["scale_y_override"] or fr["scale_y"])]
                )
            zs = []
            dmin = np.inf
            dmin_z = np.inf
            for j in range(len(arr)):
                if i == j:
                    continue
                d = float(np.linalg.norm(arr[i] - arr[j]) / max(size, 1e-9))
                dmin = min(dmin, d)
                key = (min(i, j), max(i, j))
                if key in pp:
                    mu, sd = pp[key]
                    zz = abs(d - mu) / sd
                    zs.append(zz)
                    if j > i:
                        continue
                # symmetric access for pair z on the nearer neighbour
                if j < i and key in pp:
                    pass
            # nearest-neighbour z
            for j in range(len(arr)):
                if i == j:
                    continue
                d = float(np.linalg.norm(arr[i] - arr[j]) / max(size, 1e-9))
                key = (min(i, j), max(i, j))
                if key in pp:
                    mu, sd = pp[key]
                    dmin_z = min(dmin_z, abs(d - mu) / sd)
            out.append(
                {
                    "frame_key": k,
                    "landmark_index": i,
                    "view": view,
                    "fish_id": fr["fish_id"],
                    "split": split[k]["split"],
                    "batch": fr["batch"],
                    "stage": stage,
                    "shape_resid_um": resid_um,
                    "pair_z": float(np.mean(zs) if zs else np.nan),
                    "pair_max_z": float(np.max(zs) if zs else np.nan),
                    "pair_min_um": float(dmin * size
                                        * np.mean([float(fr["scale_x_override"] or fr["scale_x"]),
                                                   float(fr["scale_y_override"] or fr["scale_y"])])),
                    "pair_min_z": float(dmin_z),
                }
            )
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {args.out} ({len(out)} landmarks)")


if __name__ == "__main__":
    main()
