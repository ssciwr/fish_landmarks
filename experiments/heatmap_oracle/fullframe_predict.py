"""Predict with a full-frame heatmap model and score on the standard holdout.

Writes ``<out>/predictions.csv`` (all cached frames; evaluate.py keeps only the
holdout) in **input-frame pixels**, plus ``predict_meta.json`` with end-to-end
latency, peak VRAM and canvas/cell geometry.

The output layout matches the crop pipeline so the existing scorers work
unchanged::

    RUN_ROOT/ff768_s2/{sagittal,frontal}/predictions.csv
    .venv/bin/python -m experiments.heatmap_oracle.score_all --out RUN_ROOT/ff768_s2
    .venv/bin/python -m experiments.heatmap_oracle.analysis  --out RUN_ROOT/ff768_s2

Usage from the repo root::

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        -m experiments.heatmap_oracle.fullframe_predict --view s \
        --out .scratch/.../heatmap_fullframe/ff768_s2/sagittal
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from experiments.heatmap_oracle import data as D
from experiments.heatmap_oracle import fullframe as FF
from experiments.heatmap_oracle.model import build_model, load_checkpoint


@torch.no_grad()
def predict_view(view: str, ckpt_path: str, batch: int = 8):
    ck = load_checkpoint(ckpt_path, device="cuda")
    meta = ck["meta"]
    k = meta["k"]
    stride = meta["stride"]
    sigma = float(meta.get("sigma", 2.0))
    tag = meta.get("tag") or "ff768"
    canvas_h, canvas_w = FF.canvas_size(tag)
    imgs, items, _ = FF.load_cache(view, tag)
    model = build_model(meta["arch"], k, stride).cuda()
    model.load_state_dict(ck["state_dict"])
    model.eval()

    rows = []
    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        xs = [
            D.CropDataset._normalize(
                imgs[it["index"]].astype(np.float32)
            ).transpose(2, 0, 1)
            for it in chunk
        ]
        x = torch.from_numpy(np.stack(xs)).float().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        heat = torch.relu(pred.float()).cpu().numpy()
        for b, it in enumerate(chunk):
            dec = D.decode_dark(heat[b], stride, sigma=sigma)
            peaks = heat[b].max(axis=(1, 2))
            # canvas px -> input-frame px (undo the resize/letterbox)
            fx = it["src_w"] / canvas_w
            fy = it["src_h"] / canvas_h
            for c in range(k):
                rows.append(
                    {
                        "label": it["frame_key"],
                        "landmark_index": c,
                        "x": f"{dec[c, 0] * fx:.6f}",
                        "y": f"{dec[c, 1] * fy:.6f}",
                        "confidence": f"{float(peaks[c]):.6f}",
                        "split": it["split"],
                    }
                )
    return rows, meta, items


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--view", choices=["s", "f"], required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args(argv)

    view_name = D.VIEW_NAME[args.view]
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    ckpt = args.ckpt or os.path.join(out_dir, "model.pt")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows, meta, items = predict_view(args.view, ckpt, args.batch)
    infer_seconds = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 2**30
    n_frames = len({r["label"] for r in rows})

    canvas_h, canvas_w = FF.canvas_size(meta["tag"])
    # Physical cell size (µm): one output cell covers stride canvas px.  Report
    # the x/y average over cached frames.
    cell_um = []
    for it in items:
        cell_um.append(
            0.5
            * (
                meta["stride"] * it["src_w"] / canvas_w / it["scale_x"]
                + meta["stride"] * it["src_h"] / canvas_h / it["scale_y"]
            )
        )
    cell_um = np.asarray(cell_um, dtype=np.float64)
    predict_meta = {
        "infer_seconds": infer_seconds,
        "ms_per_frame": 1000.0 * infer_seconds / max(1, n_frames),
        "n_frames": n_frames,
        "peak_vram_gb": peak_vram,
        "tag": meta["tag"],
        "canvas_h": canvas_h,
        "canvas_w": canvas_w,
        "stride": meta["stride"],
        "sigma": meta.get("sigma"),
        "out_h": canvas_h // meta["stride"],
        "out_w": canvas_w // meta["stride"],
        "cell_um_median": float(np.median(cell_um)),
        "cell_um_p90": float(np.percentile(cell_um, 90)),
    }
    with open(os.path.join(out_dir, "predict_meta.json"), "w") as fh:
        json.dump(predict_meta, fh, indent=1)
    print(f"{view_name}: {predict_meta['ms_per_frame']:.1f} ms/frame, "
          f"peak {peak_vram:.2f} GiB, cell {predict_meta['cell_um_median']:.2f} µm")

    cols = ["label", "landmark_index", "x", "y", "confidence"]
    pred_path = os.path.join(out_dir, "predictions.csv")
    with open(pred_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_hold = sum(1 for r in rows if r["split"] == "holdout")
    print(f"{view_name}: wrote {pred_path} ({len(rows)} rows, "
          f"{n_hold} holdout landmarks)")


if __name__ == "__main__":
    main()
