"""Train a full-frame direct heatmap model (ticket 36).

Same recipe as the oracle-crop ceiling (ticket 30/34): ImageNet HRNet backbone,
Gaussian MSE targets (sigma 2 output cells), DARK sub-pixel decode, AdamW +
cosine, bf16 autocast, augmentation, whole-fish train-only validation.  The
only change is the input: the whole 1536x1024 frame instead of a GT target-fish
crop.  Nothing is cropped to the ground truth.

Usage from the repo root::

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
        -m experiments.heatmap_oracle.fullframe_train --view s --tag ff768 \
        --arch hrnet_w32 --pretrained weights/hrnet_w32-36af842e.pth \
        --epochs 120 --batch 8 --accum 2 --loss mse --coord-weight 0 --drop-bad \
        --out .scratch/fish-landmark-detection/experiments/heatmap_fullframe/ff768_s2/sagittal
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments.heatmap_oracle import data as D
from experiments.heatmap_oracle import fullframe as FF
from experiments.heatmap_oracle.model import (
    build_model,
    heatmap_loss,
    save_checkpoint,
)
from experiments.heatmap_oracle.train import val_split


def collate(batch, k, canvas_h, canvas_w, stride, sigma):
    imgs = np.stack([b[0] for b in batch])
    pts = np.stack([b[1] for b in batch])
    tgts = FF.make_targets(pts, k, canvas_h, canvas_w, stride, sigma)
    return (
        torch.from_numpy(imgs).float(),
        torch.from_numpy(tgts).float(),
        torch.from_numpy(pts).float(),
    )


@torch.no_grad()
def evaluate_px(model, loader, device, stride, sigma=2.0, cell_um=None):
    """Return (median, p95, max) in canvas pixels; optionally also in µm."""
    model.eval()
    errs = []
    errs_um = []
    for img, tgt, pts in loader:
        img = img.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(img)
        heat = torch.relu(pred.float()).cpu().numpy()
        pts_np = pts.numpy()
        for b in range(len(heat)):
            dec = D.decode_dark(heat[b], stride, sigma=sigma)
            e = np.linalg.norm(dec - pts_np[b], axis=1)
            errs.append(e)
            if cell_um is not None:
                errs_um.append(e * cell_um[b])
    e = np.concatenate(errs)
    out = [float(np.median(e)), float(np.percentile(e, 95)), float(e.max())]
    if errs_um:
        eu = np.concatenate(errs_um)
        out += [float(np.median(eu)), float(np.percentile(eu, 95))]
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--view", choices=["s", "f"], required=True)
    p.add_argument("--tag", choices=sorted(FF.CANVAS), default="ff768")
    p.add_argument("--arch", default="hrnet_w32")
    p.add_argument("--pretrained", default="none")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--coord-weight", type=float, default=0.0)
    p.add_argument("--loss", choices=["bce", "mse"], default="mse")
    p.add_argument("--aug", choices=["full", "light"], default="full")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--no-val", action="store_true")
    p.add_argument("--drop-bad", action="store_true")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    k = D.LANDMARK_COUNT[args.view]
    view_name = D.VIEW_NAME[args.view]
    canvas_h, canvas_w = FF.canvas_size(args.tag)

    FF.build_cache(args.view, args.tag)
    imgs, items, cache_meta = FF.load_cache(args.view, args.tag)
    if args.drop_bad:
        n0 = sum(1 for it in items if it["split"] == "train")
        items = [
            it for it in items if it["split"] != "train" or not it.get("bad", False)
        ]
        n1 = sum(1 for it in items if it["split"] == "train")
        print(f"dropped bad labels: kept {n1}/{n0} train frames")

    val_fish = val_split(items) if not args.no_val else set()
    train_items = [
        it for it in items if it["split"] == "train" and it["fish_id"] not in val_fish
    ]
    val_items = [
        it for it in items if it["split"] == "train" and it["fish_id"] in val_fish
    ]
    print(f"{view_name}: {len(train_items)} train, {len(val_items)} val "
          f"(fish {sorted(val_fish)}), K={k}, canvas {canvas_h}x{canvas_w}")

    ds = FF.FullFrameDataset(
        imgs, train_items, k, train=True, canvas_h=canvas_h, canvas_w=canvas_w,
        aug=args.aug,
    )
    ds.rng = np.random.default_rng(args.seed)
    dl = DataLoader(
        ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        drop_last=True, persistent_workers=args.workers > 0,
        collate_fn=lambda b: collate(
            b, k, canvas_h, canvas_w, args.stride, args.sigma
        ),
    )
    vdl = None
    val_cell_um = None
    if val_items:
        vds = FF.FullFrameDataset(
            imgs, val_items, k, train=False, canvas_h=canvas_h, canvas_w=canvas_w
        )
        vdl = DataLoader(
            vds, batch_size=args.batch, shuffle=False, num_workers=2,
            collate_fn=lambda b: collate(
                b, k, canvas_h, canvas_w, args.stride, args.sigma
            ),
        )
        # µm per canvas pixel is anisotropic only through source aspect; use
        # the mean of the x/y factors for a scalar val error in µm.
        val_cell_um = np.array(
            [
                0.5 * (canvas_w / it["src_w"] / it["scale_x"]
                       + canvas_h / it["src_h"] / it["scale_y"])
                for it in val_items
            ],
            dtype=np.float64,
        )

    model = build_model(args.arch, k, args.stride,
                        pretrained=args.pretrained).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warmup = 5
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda ep: min(1.0, (ep + 1) / warmup)
        if ep < warmup
        else 0.5 * (1 + np.cos(np.pi * (ep - warmup) / max(1, args.epochs - warmup))),
    )

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "model.pt")
    best = float("inf")
    t0 = time.time()
    hist = []
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        n = 0
        opt.zero_grad(set_to_none=True)
        for step, (img, tgt, pts) in enumerate(dl):
            img = img.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img)
            loss, l_hm, l_c = heatmap_loss(
                pred.float(), tgt, args.coord_weight, args.stride, args.loss
            )
            (loss / args.accum).backward()
            tot += loss.item()
            n += 1
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        if n % args.accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()
        med = None
        if vdl is not None and ((ep + 1) % 5 == 0 or ep == args.epochs - 1):
            med, p95, mx, med_um, p95_um = evaluate_px(
                model, vdl, device, args.stride, args.sigma, val_cell_um
            )
            improved = med_um < best if best != float("inf") else True
            # Track the best model on µm (physical scale), not canvas pixels.
            if improved:
                best = med_um
                save_checkpoint(ckpt, model, {
                    "view": args.view, "k": k, "arch": args.arch,
                    "stride": args.stride, "sigma": args.sigma,
                    "tag": args.tag, "canvas_h": canvas_h, "canvas_w": canvas_w,
                    "src_w": FF.SRC_W, "src_h": FF.SRC_H,
                    "epoch": ep, "val_median_px": med, "val_median_um": med_um,
                })
            print(f"  ep {ep + 1:3d} loss {tot / n:.4f} val median {med:.2f} px "
                  f"({med_um:.2f} µm) p95 {p95:.2f} px ({p95_um:.2f} µm) "
                  f"max {mx:.2f}{' *' if improved else ''}", flush=True)
        elif (ep + 1) % 10 == 0:
            print(f"  ep {ep + 1:3d} loss {tot / n:.4f} lr "
                  f"{sched.get_last_lr()[0]:.2e}", flush=True)
        hist.append({"epoch": ep + 1, "loss": tot / n, "val_median_px": med})
        if os.path.exists(os.path.join(out_dir, "STOP")):
            print("  STOP file found; ending training early", flush=True)
            break

    if args.no_val or not os.path.exists(ckpt):
        save_checkpoint(ckpt, model, {
            "view": args.view, "k": k, "arch": args.arch, "stride": args.stride,
            "sigma": args.sigma, "tag": args.tag, "canvas_h": canvas_h,
            "canvas_w": canvas_w, "src_w": FF.SRC_W, "src_h": FF.SRC_H,
            "epoch": args.epochs, "val_median_px": None,
        })
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    meta = {
        "view": view_name, "arch": args.arch, "k": k, "stride": args.stride,
        "sigma": args.sigma, "tag": args.tag, "canvas_h": canvas_h,
        "canvas_w": canvas_w, "src_w": FF.SRC_W, "src_h": FF.SRC_H,
        "epochs": args.epochs, "batch": args.batch, "accum": args.accum,
        "pretrained": args.pretrained,
        "pretrained_report": getattr(model, "pretrained_report", None),
        "lr": args.lr, "coord_weight": args.coord_weight, "seed": args.seed,
        "n_train": len(train_items), "n_val": len(val_items),
        "val_fish": sorted(val_fish), "params_m": nparam / 1e6,
        "train_seconds": dt, "peak_vram_gb": peak,
        "best_val_median_um": best if best != float("inf") else None,
    }
    with open(os.path.join(out_dir, "train_meta.json"), "w") as fh:
        json.dump({**meta, "history": hist}, fh, indent=1)
    print(f"done in {dt / 60:.1f} min, peak VRAM {peak:.2f} GiB, best val "
          f"{best:.2f} µm -> {ckpt}")
    return ckpt


if __name__ == "__main__":
    main()
