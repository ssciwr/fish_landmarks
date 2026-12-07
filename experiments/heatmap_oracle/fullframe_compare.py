"""Compare full-frame vs oracle-crop runs on the standard clean holdout.

Handles both run layouts:

* full-frame (``fullframe_train.py`` / ``fullframe_predict.py``): each view's
  ``predict_meta.json`` records ``cell_um_median`` directly.
* oracle crop (``train.py`` / ``predict.py``): cell size is recomputed from the
  GT target-fish box exactly as ``compare_runs.py`` does.

Reads ``summary.json`` written by ``analysis.py`` so the metrics are bit-for-bit
the same ones reported elsewhere.  Emits the ticket-36 table plus the µm-per-cell
error decomposition.

Run from the repo root::

    .venv/bin/python -m experiments.heatmap_oracle.fullframe_compare \
        --run baseline=$R/heatmap_precision/baseline384_s2 \
        --run ff768=$R/heatmap_fullframe/ff768_s2 \
        --out $R/heatmap_fullframe/comparison.md \
        --json $R/heatmap_fullframe/comparison.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from experiments.heatmap_oracle import data as D
from experiments.heatmap_oracle.compare_runs import _cell_um_by_frame


def _view_meta(run_root: str):
    out = {}
    for view in ("frontal", "sagittal"):
        d = os.path.join(run_root, view)
        tm = os.path.join(d, "train_meta.json")
        pm = os.path.join(d, "predict_meta.json")
        if not os.path.exists(tm):
            continue
        with open(tm) as fh:
            train = json.load(fh)
        with open(pm) as fh:
            pred = json.load(fh) if os.path.exists(pm) else {}
        out[view] = {"train": train, "predict": pred}
    return out


def _cell(run_root: str, metas: dict) -> dict:
    """Physical output-cell size in µm (median / p90 over clean holdout)."""
    cells = [m["predict"].get("cell_um_median") for m in metas.values()
             if m["predict"].get("cell_um_median")]
    if cells:
        p90s = [m["predict"].get("cell_um_p90") for m in metas.values()
                if m["predict"].get("cell_um_p90")]
        return {
            "cell_um_median": float(np.mean(cells)),
            "cell_um_p90": float(np.mean(p90s)) if p90s else None,
        }
    # Oracle-crop run: recompute from the GT box.
    base = next(iter(metas.values()))
    crop = int(
        base["train"].get("crop_size")
        or base["predict"].get("crop_size")
        or 384
    )
    stride = int(base["train"].get("stride") or base["predict"].get("stride") or 2)
    return _cell_um_by_frame(crop, stride)


def _summary(run_root: str):
    path = os.path.join(run_root, "summary.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{run_root}: missing summary.json")
    with open(path) as fh:
        return json.load(fh)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True,
                   metavar="NAME=PATH", help="repeat in table order")
    p.add_argument("--out", default=None)
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)

    rows = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        summary = _summary(path)
        metas = _view_meta(path)
        if not metas:
            raise FileNotFoundError(f"{path}: no <view>/train_meta.json")
        cell = _cell(path, metas)
        clean = summary["overall_clean"]["all"]
        per_view = summary["overall_clean"]
        train_secs = sum(m["train"].get("train_seconds") or 0.0 for m in metas.values())
        peak = max((m["train"].get("peak_vram_gb") or 0.0 for m in metas.values()),
                   default=0.0)
        infer_ms = [m["predict"].get("ms_per_frame") for m in metas.values()
                    if m["predict"].get("ms_per_frame")]
        infer_vram = [m["predict"].get("peak_vram_gb") for m in metas.values()
                      if m["predict"].get("peak_vram_gb")]
        base = next(iter(metas.values()))["train"]
        base_pred = next(iter(metas.values()))["predict"]
        crop_size = base.get("crop_size") or base_pred.get("crop_size")
        grid_floor = 0.52 * cell["cell_um_median"]
        rows[name] = {
            "path": path,
            "arch": base.get("arch"),
            "tag": base.get("tag") or f"crop{crop_size}",
            "crop_size": crop_size,
            "canvas": (
                f"{base.get('canvas_h')}x{base.get('canvas_w')}"
                if base.get("canvas_h") else None
            ),
            "stride": base.get("stride"),
            "sigma": base.get("sigma"),
            "params_m": base.get("params_m"),
            "cell_um_median": cell["cell_um_median"],
            "cell_um_p90": cell.get("cell_um_p90"),
            "grid_floor_um": grid_floor,
            "median_over_cell": clean["median"] / cell["cell_um_median"],
            "excess_um": clean["median"] - grid_floor,
            "train_min": train_secs / 60.0,
            "peak_vram_gb": peak,
            "ms_per_frame": float(np.mean(infer_ms)) if infer_ms else None,
            "infer_vram_gb": max(infer_vram) if infer_vram else None,
            "views": per_view,
            **{k: clean[k] for k in (
                "median", "p90", "p95", "max", "pck10",
                "frames_all_le_10", "n_frames", "frac_frames_all_le_10",
                "wrong_animal_frames",
            )},
        }

    def fmt(v, nd=2):
        return "—" if v is None else f"{v:.{nd}f}"

    lines = [
        "# Full-frame vs oracle-crop heatmap",
        "",
        "| run | arch | input | stride | cell µm | median | p90 | p95 | max | "
        "PCK@10 | all≤10 | wrong | train min | infer ms/f | train VRAM |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for name, r in rows.items():
        inp = r["canvas"] or f"crop {r['crop_size']}"
        lines.append(
            f"| {name} | {r['arch']} | {inp} | {r['stride']} | "
            f"{fmt(r['cell_um_median'])} | {fmt(r['median'])} | "
            f"{fmt(r['p90'])} | {fmt(r['p95'])} | {fmt(r['max'], 1)} | "
            f"{r['pck10']:.4f} | {r['frames_all_le_10']}/{r['n_frames']} | "
            f"{r['wrong_animal_frames']} | {fmt(r['train_min'], 1)} | "
            f"{fmt(r['ms_per_frame'], 1)} | {fmt(r['peak_vram_gb'])} |"
        )
    lines += [
        "",
        "## Error decomposition",
        "",
        "`grid floor` = 0.52 × cell µm (2D median of a uniform ±0.5-cell "
        "nearest-cell decode, a conservative upper bound on quantisation). "
        "`excess` = median − grid floor is the part that must come from "
        "model/label/target-selection error.",
        "",
        "| run | cell µm | grid floor µm | median µm | median / cell | excess µm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {fmt(r['cell_um_median'])} | {fmt(r['grid_floor_um'])} | "
            f"{fmt(r['median'])} | {fmt(r['median_over_cell'])} | "
            f"{fmt(r['excess_um'])} |"
        )
    lines += [
        "",
        "## Per view",
        "",
        "| run | view | median µm | p90 µm | p95 µm | max µm | PCK@10 | wrong |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in rows.items():
        for view in ("f", "s"):
            s = r["views"].get(f"view:{view}")
            if not s:
                continue
            lines.append(
                f"| {name} | {view} | {fmt(s['median'])} | {fmt(s['p90'])} | "
                f"{fmt(s['p95'])} | {fmt(s['max'], 1)} | {s['pck10']:.4f} | "
                f"{s['wrong_animal_frames']} |"
            )

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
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
