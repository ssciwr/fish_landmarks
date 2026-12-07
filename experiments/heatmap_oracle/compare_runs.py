"""Compare completed oracle-heatmap runs and decompose the error budget.

Each run root must contain ``<view>/model.pt``, ``<view>/predictions.csv``,
``<view>/train_meta.json`` (written by ``train.py``), ``<view>/predict_meta.json``
(written by ``predict.py``) and ``summary.json``/``overall_clean`` (written by
``score_all.py`` + ``analysis.py``).

The table reports the standard clean-holdout metrics plus the physical size of
one output heatmap cell in µm.  Comparing that cell size against the measured
error separates output-grid quantisation from the model/label residual: if the
median error is several cells, decoding resolution cannot be the binding limit.

Run from the repo root::

    .venv/bin/python -m experiments.heatmap_oracle.compare_runs \
        --run baseline384_s2=.scratch/.../baseline384_s2 \
        --run crops512_s2=.scratch/.../crops512_s2 \
        --out .scratch/.../heatmap_precision/comparison.md
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from experiments.heatmap_oracle import data as D


def _run_meta(run_root: str):
    metas = []
    for view in ("frontal", "sagittal"):
        path = os.path.join(run_root, view, "train_meta.json")
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            m = json.load(fh)
        p = os.path.join(run_root, view, "predict_meta.json")
        predict = {}
        if os.path.exists(p):
            with open(p) as fh:
                predict = json.load(fh)
        if not m.get("crop_size"):
            m["crop_size"] = predict.get("crop_size")
        metas.append({"view": view, **m, "predict": predict})
    return metas


def _cell_um_by_frame(crop_size: int, stride: int):
    """Median/p90 µm per output cell over the clean holdout landmarks."""
    frames, split, gt = D.load_manifest()
    audit = D._load_audit()
    keys = [
        k
        for k in split
        if split[k]["split"] == "holdout"
        and audit.get(k, {}).get("bad") != "1"
        and k in gt
    ]
    out_w = crop_size // stride
    cells = []
    for key in keys:
        pts = np.asarray(gt[key], dtype=np.float64)
        _, _, side = D.crop_box(pts, D.MARGIN)
        scale = float(frames[key]["scale_x"])  # px per µm
        cell_um = (side / out_w) / scale
        cells.extend([cell_um] * len(pts))
    cells = np.asarray(cells)
    return {
        "cell_um_median": float(np.median(cells)),
        "cell_um_p90": float(np.percentile(cells, 90)),
        "out_w": out_w,
    }


def _summary(run_root: str):
    path = os.path.join(run_root, "summary.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{run_root}: missing summary.json")
    with open(path) as fh:
        return json.load(fh)


def _train_cost(metas):
    sec = sum((m.get("train_seconds") or 0.0 for m in metas), 0.0)
    vram = max((m.get("peak_vram_gb") or 0.0 for m in metas), default=0.0)
    infer = [m["predict"].get("ms_per_frame") for m in metas
             if m["predict"].get("ms_per_frame")]
    return {
        "train_seconds": sec,
        "peak_vram_gb": vram,
        "ms_per_frame": float(np.mean(infer)) if infer else None,
        "infer_vram_gb": max(
            (m["predict"].get("peak_vram_gb") or 0.0 for m in metas), default=0.0
        ),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True,
                   metavar="NAME=PATH", help="repeat for each run, in table order")
    p.add_argument("--out", default=None, help="Markdown output path")
    p.add_argument("--json", default=None, help="optional JSON output path")
    args = p.parse_args(argv)

    rows = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        summary = _summary(path)
        metas = _run_meta(path)
        base = metas[0] if metas else {}
        crop = int(base.get("crop_size") or 384)
        stride = int(base.get("stride") or 2)
        cell = _cell_um_by_frame(crop, stride)
        cost = _train_cost(metas)
        clean = summary["overall_clean"]["all"]
        # Nearest-cell (argmax) decode would leave a 2D median error of
        # ~0.52 * cell for uniform sub-cell offsets; DARK's sub-pixel step is
        # below that, so this is a conservative upper bound on the part of the
        # error that output-grid quantisation can explain.
        grid_floor = 0.52 * cell["cell_um_median"]
        rows[name] = {
            "path": path,
            "arch": base.get("arch"),
            "crop_size": crop,
            "stride": stride,
            "sigma": base.get("sigma"),
            "batch": base.get("batch"),
            "accum": base.get("accum", 1),
            "params_m": base.get("params_m"),
            "grid_floor_um": grid_floor,
            "median_over_cell": clean["median"] / cell["cell_um_median"],
            "excess_over_grid_floor_um": clean["median"] - grid_floor,
            **cell,
            **cost,
            **{k: clean[k] for k in (
                "median", "p90", "p95", "max", "pck10",
                "frames_all_le_10", "n_frames", "frac_frames_all_le_10",
                "wrong_animal_frames",
            )},
        }

    def fmt(v, nd=2):
        return "—" if v is None else f"{v:.{nd}f}"

    lines = [
        "# Heatmap precision comparison",
        "",
        "| run | arch | crop | stride | cell µm (med / p90) | median | p90 | p95 | max | PCK@10 | all≤10 | wrong | train min | infer ms/f | train VRAM | infer VRAM |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['arch']} | {r['crop_size']} | {r['stride']} | "
            f"{fmt(r['cell_um_median'])} / {fmt(r['cell_um_p90'])} | "
            f"{fmt(r['median'])} | {fmt(r['p90'])} | {fmt(r['p95'])} | "
            f"{fmt(r['max'], 1)} | {r['pck10']:.4f} | "
            f"{r['frames_all_le_10']}/{r['n_frames']} | "
            f"{r['wrong_animal_frames']} | {fmt(r['train_seconds'] / 60, 1)} | "
            f"{fmt(r['ms_per_frame'], 1)} | {fmt(r['peak_vram_gb'], 2)} | "
            f"{fmt(r['infer_vram_gb'], 2)} |"
        )
    lines += [
        "",
        "## Error decomposition",
        "",
        "`grid floor` = 0.52 × cell µm (2D median of a uniform ±0.5-cell nearest-"
        "cell decode; DARK sub-pixel decoding should be below this). `excess` = "
        "median − grid floor is the part that must come from model/label error.",
        "",
        "| run | cell µm | grid floor µm | median µm | median / cell | excess µm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {fmt(r['cell_um_median'])} | "
            f"{fmt(r['grid_floor_um'])} | {fmt(r['median'])} | "
            f"{fmt(r['median_over_cell'], 2)} | "
            f"{fmt(r['excess_over_grid_floor_um'])} |"
        )
    lines += [
        "",
        "## Per view",
        "",
        "| run | view | median µm | p90 µm | p95 µm | max µm | PCK@10 | wrong |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in rows:
        summary = _summary(rows[name]["path"])
        for view in ("f", "s"):
            s = summary["overall_clean"].get(f"view:{view}")
            if not s:
                continue
            lines.append(
                f"| {name} | {view} | {fmt(s['median'])} | {fmt(s['p90'])} | "
                f"{fmt(s['p95'])} | {fmt(s['max'], 1)} | {s['pck10']:.4f} | "
                f"{s['wrong_animal_frames']} |"
            )
    lines += [
        "",
        "## Per stage",
        "",
        "| run | stage | n frames | median µm | p90 µm | p95 µm | PCK@10 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in rows:
        summary = _summary(rows[name]["path"])
        for key in sorted(summary["overall_clean"]):
            if not key.startswith("stage "):
                continue
            s = summary["overall_clean"][key]
            lines.append(
                f"| {name} | {key[6:]} | {s['n_frames']} | {fmt(s['median'])} | "
                f"{fmt(s['p90'])} | {fmt(s['p95'])} | {s['pck10']:.4f} |"
            )
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
        print(f"wrote {args.out}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)
        print(f"wrote {args.json}")
    return rows


if __name__ == "__main__":
    main()
