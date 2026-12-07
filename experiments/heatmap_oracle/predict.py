"""Predict with a trained oracle-crop heatmap model and score with the
standard evaluator (ticket 28).

Writes ``<out>/<view>/predictions.csv`` (holdout + train rows; the evaluator
ignores non-holdout labels) and a view-filtered manifest so ``evaluate.py``
can produce a clean per-view report in the same directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

from experiments.heatmap_oracle import data as D
from experiments.heatmap_oracle.model import build_model, load_checkpoint

ROOT = D.ROOT


def write_view_manifest(view: str, dst: str, clean: bool = False):
    """Copy the manifest filtered to one view for evaluate.py.

    Ticket 29 already baked the mirror repair into ``landmarks.csv``, so the
    coordinates are copied verbatim (no second ``W - x``).  With ``clean=True``
    holdout frames flagged as bad labels are dropped.
    """
    os.makedirs(dst, exist_ok=True)
    frames, split, gt = D.load_manifest()
    audit = D._load_audit()
    keys_all = {k for k in split if split[k]["view"] == view}
    keys = keys_all
    if clean:
        keys = {
            k
            for k in keys
            if split[k]["split"] != "holdout"
            or audit.get(k, {}).get("bad") != "1"
        }
    # frames/landmarks keep every view frame so predictions for dropped holdout
    # frames still resolve; only split.csv decides what is scored.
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
    lrows = D.read_csv(os.path.join(D.DATA, "landmarks.csv"))
    with open(os.path.join(dst, "landmarks.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lrows[0].keys()))
        w.writeheader()
        for r in lrows:
            if r["frame_key"] not in keys_all:
                continue
            w.writerow(r)


@torch.no_grad()
def predict_view(view: str, ckpt_path: str, batch: int = 16, refine: bool = True,
                 crop_size: int | None = None):
    ck = load_checkpoint(ckpt_path, device="cuda")
    meta = ck["meta"]
    k = meta["k"]
    stride = meta["stride"]
    sigma = float(meta.get("sigma", 2.0))
    if crop_size is None:
        crop_size = meta.get("crop_size") or D.CROP_SIZE
    crops, items = D.load_cache(view, crop_size=crop_size)
    model = build_model(meta["arch"], k, stride).cuda()
    model.load_state_dict(ck["state_dict"])
    model.eval()

    rows = []
    refiner_path = os.path.join(os.path.dirname(ckpt_path), "refiner.pt")
    coarse_all = None
    refined_all = None
    if refine and os.path.exists(refiner_path):
        from experiments.heatmap_oracle import refiner as R

        rck = load_checkpoint(refiner_path, device="cuda")
        ref = R.Refiner(k).cuda()
        ref.load_state_dict(rck["state_dict"])
        ref.eval()
        coarse_all = R.coarse_predictions(model, crops, items, k, stride, batch)
        refined_all = R.apply_refiner(ref, crops, items, coarse_all, k)
        print(f"  using stage-2 refiner {refiner_path}")

    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        imgs = []
        for it in chunk:
            img = crops[it["index"]].astype(np.float32)
            imgs.append(D.CropDataset._normalize(img).transpose(2, 0, 1))
        x = torch.from_numpy(np.stack(imgs)).float().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        heat = torch.relu(pred.float()).cpu().numpy()
        for b, it in enumerate(chunk):
            dec = (refined_all[start + b] if refined_all is not None
                   else D.decode_dark(heat[b], stride, sigma=sigma))
            peaks = heat[b].max(axis=(1, 2))
            s = crop_size / it["side"]
            # crop px -> frame px: frame = (crop / s) + offset
            xf = dec[:, 0] / s + it["left"]
            yf = dec[:, 1] / s + it["top"]
            for c in range(k):
                rows.append(
                    {
                        "label": it["frame_key"],
                        "landmark_index": c,
                        "x": f"{xf[c]:.6f}",
                        "y": f"{yf[c]:.6f}",
                        "confidence": f"{float(peaks[c]):.6f}",
                        "split": it["split"],
                    }
                )
    return rows, meta


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--view", choices=["s", "f"], required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", default=None,
                   help="view output directory (default: <OUT>/<view>)")
    p.add_argument("--crop-size", type=int, default=None,
                   help="crop cache resolution (default: checkpoint meta, else "
                        "HEATMAP_CROP_SIZE/384)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--no-refine", action="store_true")
    p.add_argument("--score", action="store_true", help="run evaluate.py per view")
    p.add_argument("--threshold-um", type=float, default=10.0)
    args = p.parse_args(argv)

    view_name = D.VIEW_NAME[args.view]
    out_dir = args.out or os.path.join(D.OUT, view_name)
    ckpt = args.ckpt or os.path.join(out_dir, "model.pt")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows, meta = predict_view(args.view, ckpt, args.batch, refine=not args.no_refine,
                              crop_size=args.crop_size)
    infer_seconds = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / 2**30
    n_frames = len({r["label"] for r in rows})
    predict_meta = {
        "infer_seconds": infer_seconds,
        "ms_per_frame": 1000.0 * infer_seconds / max(1, n_frames),
        "n_frames": n_frames,
        "peak_vram_gb": peak_vram,
        "refine": not args.no_refine,
        "crop_size": meta.get("crop_size"),
        "stride": meta.get("stride"),
    }
    with open(os.path.join(out_dir, "predict_meta.json"), "w") as fh:
        json.dump(predict_meta, fh, indent=1)
    print(f"{view_name}: {predict_meta['ms_per_frame']:.1f} ms/frame, "
          f"peak {peak_vram:.2f} GiB")
    cols = ["label", "landmark_index", "x", "y", "confidence"]
    pred_path = os.path.join(out_dir, "predictions.csv")
    with open(pred_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_hold = sum(1 for r in rows if r["split"] == "holdout")
    print(f"{view_name}: wrote {pred_path} ({len(rows)} rows, "
          f"{n_hold} holdout landmarks)")

    if args.score:
        sys.path.insert(0, ROOT)
        from experiments import evaluate as E

        data_dir = os.path.join(out_dir, "manifest")
        write_view_manifest(args.view, data_dir)
        E.main([
            "--predictions", pred_path,
            "--data-dir", data_dir,
            "--out-dir", out_dir,
            "--threshold-um", str(args.threshold_um),
        ])
        clean_dir = os.path.join(out_dir, "manifest_clean")
        write_view_manifest(args.view, clean_dir, clean=True)
        E.main([
            "--predictions", pred_path,
            "--data-dir", clean_dir,
            "--out-dir", os.path.join(out_dir, "clean"),
            "--threshold-um", str(args.threshold_um),
        ])


if __name__ == "__main__":
    main()
