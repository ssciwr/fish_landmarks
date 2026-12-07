"""Train one view-specific oracle-crop heatmap model (ticket 28).

Usage::

    .venv/bin/python -m experiments.heatmap_oracle.train --view s --epochs 60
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
from experiments.heatmap_oracle.model import (
    build_model,
    heatmap_loss,
    make_targets,
    save_checkpoint,
)
from experiments.heatmap_oracle.data import soft_argmax  # noqa: F401


def val_split(items, frac: float = 0.13):
    """Whole-fish validation set from the train split (never touch holdout)."""
    fish = {}
    for it in items:
        if it["split"] == "train":
            fish.setdefault(it["fish_id"], 0)
            fish[it["fish_id"]] += 1
    total = sum(fish.values())
    chosen = []
    for fid, n in sorted(fish.items(), key=lambda kv: -kv[1]):
        if sum(fish[f] for f in chosen) / total >= frac:
            break
        chosen.append(fid)
    return set(chosen)


def collate(batch, k, size, stride, sigma):
    imgs = np.stack([b[0] for b in batch])
    pts = np.stack([b[1] for b in batch])
    tgts = make_targets(pts, k, size, stride, sigma)
    return (
        torch.from_numpy(imgs).float(),
        torch.from_numpy(tgts).float(),
        torch.from_numpy(pts).float(),
    )


@torch.no_grad()
def evaluate_px(model, loader, device, view, stride, sigma=2.0):
    model.eval()
    errs = []
    for img, tgt, pts in loader:
        img = img.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(img)
        heat = torch.relu(pred.float()).cpu().numpy()
        pts_np = pts.numpy()
        for b in range(len(heat)):
            dec = D.decode_dark(heat[b], stride, sigma=sigma)
            errs.append(np.linalg.norm(dec - pts_np[b], axis=1))
    e = np.concatenate(errs)
    return float(np.median(e)), float(np.percentile(e, 95)), float(e.max())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--view", choices=["s", "f"], required=True)
    p.add_argument("--arch", default="hrnet_w18")
    p.add_argument("--pretrained", default="none",
                   help="'timm', 'auto', a timm pretrained tag, or a local "
                        ".pth/.safetensors backbone checkpoint")
    p.add_argument("--stride", type=int, default=2,
                   help="heatmap stride: 2 (half-res), 1 (full-res) or 4")
    p.add_argument("--crop-size", type=int, default=D.CROP_SIZE,
                   help="square oracle crop resolution (default from "
                        "HEATMAP_CROP_SIZE, else 384)")
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch", type=int, default=16,
                   help="micro-batch size per forward/backward")
    p.add_argument("--accum", type=int, default=1,
                   help="gradient-accumulation steps; effective batch = batch*accum")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--coord-weight", type=float, default=0.05)
    p.add_argument("--loss", choices=["bce", "mse"], default="bce")
    p.add_argument("--aug", choices=["full", "light"], default="full")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--no-val", action="store_true")
    p.add_argument("--min-align-score", type=float, default=0.0,
                   help="drop train frames whose label alignment score is below this")
    p.add_argument("--drop-bad", action="store_true",
                   help="drop train frames flagged as mis-registered in label_audit.csv")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    k = D.LANDMARK_COUNT[args.view]
    view_name = D.VIEW_NAME[args.view]

    D.build_cache(args.view, crop_size=args.crop_size)
    crops, items = D.load_cache(args.view, crop_size=args.crop_size)
    if args.drop_bad:
        n0 = sum(1 for it in items if it["split"] == "train")
        items = [
            it for it in items if it["split"] != "train" or not it.get("bad", False)
        ]
        n1 = sum(1 for it in items if it["split"] == "train")
        print(f"dropped bad labels: kept {n1}/{n0} train frames")
    if args.min_align_score > 0:
        scores = D.compute_alignment_scores(args.view)
        keep = {k for k, v in scores.items() if v >= args.min_align_score}
        n0 = sum(1 for it in items if it["split"] == "train")
        items = [it for it in items if it["split"] != "train" or it["frame_key"] in keep]
        n1 = sum(1 for it in items if it["split"] == "train")
        print(f"alignment filter >= {args.min_align_score}: kept {n1}/{n0} train frames")
    val_fish = val_split(items) if not args.no_val else set()
    train_items = [it for it in items if it["split"] == "train" and it["fish_id"] not in val_fish]
    val_items = [it for it in items if it["split"] == "train" and it["fish_id"] in val_fish]
    print(f"{view_name}: {len(train_items)} train, {len(val_items)} val "
          f"(fish {sorted(val_fish)}), K={k}")

    ds = D.CropDataset(crops, train_items, k, train=True, aug=args.aug,
                       size=args.crop_size)
    ds.rng = np.random.default_rng(args.seed)
    dl = DataLoader(
        ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        drop_last=True, persistent_workers=args.workers > 0,
        collate_fn=lambda b: collate(b, k, args.crop_size, args.stride, args.sigma),
    )
    vdl = None
    if val_items:
        vds = D.CropDataset(crops, val_items, k, train=False, size=args.crop_size)
        vdl = DataLoader(
            vds, batch_size=args.batch, shuffle=False, num_workers=2,
            collate_fn=lambda b: collate(b, k, args.crop_size, args.stride, args.sigma),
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

    out_dir = args.out or os.path.join(D.OUT, view_name)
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
            med, p95, mx = evaluate_px(model, vdl, device, args.view, args.stride,
                                       args.sigma)
            improved = med < best
            if improved:
                best = med
                save_checkpoint(ckpt, model, {
                    "view": args.view, "k": k, "arch": args.arch,
                    "stride": args.stride, "sigma": args.sigma,
                    "crop_size": args.crop_size, "margin": D.MARGIN,
                    "epoch": ep, "val_median_px": med,
                })
            print(f"  ep {ep + 1:3d} loss {tot / n:.4f} val median {med:.2f} px "
                  f"p95 {p95:.2f} max {mx:.2f}{' *' if improved else ''}", flush=True)
        elif (ep + 1) % 10 == 0:
            print(f"  ep {ep + 1:3d} loss {tot / n:.4f} lr {sched.get_last_lr()[0]:.2e}",
                  flush=True)
        hist.append({"epoch": ep + 1, "loss": tot / n, "val_median_px": med})
        if os.path.exists(os.path.join(out_dir, "STOP")):
            print("  STOP file found; ending training early", flush=True)
            break

    if args.no_val or not os.path.exists(ckpt):
        save_checkpoint(ckpt, model, {
            "view": args.view, "k": k, "arch": args.arch, "stride": args.stride,
            "sigma": args.sigma, "crop_size": args.crop_size, "margin": D.MARGIN,
            "epoch": args.epochs, "val_median_px": None,
        })
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    meta = {
        "view": view_name, "arch": args.arch, "k": k, "stride": args.stride,
        "crop_size": args.crop_size, "sigma": args.sigma,
        "epochs": args.epochs, "batch": args.batch,
        "accum": args.accum, "pretrained": args.pretrained,
        "pretrained_report": getattr(model, "pretrained_report", None),
        "lr": args.lr, "coord_weight": args.coord_weight, "seed": args.seed,
        "n_train": len(train_items), "n_val": len(val_items),
        "val_fish": sorted(val_fish), "params_m": nparam / 1e6,
        "train_seconds": dt, "peak_vram_gb": peak, "best_val_median_px": best,
    }
    with open(os.path.join(out_dir, "train_meta.json"), "w") as fh:
        json.dump({**meta, "history": hist}, fh, indent=1)
    print(f"done in {dt / 60:.1f} min, peak VRAM {peak:.2f} GiB, best val median "
          f"{best:.2f} px -> {ckpt}")


if __name__ == "__main__":
    main()
