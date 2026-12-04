"""Train one view-specific HRNet heatmap model.

This reproduces ``weights/heatmap_fish_w32/{sagittal,frontal}.pt``.  It is a
library entry point rather than a CLI subcommand:

    python -m fish_landmarks.training.heatmap --view s \\
        --manifest-dir data/manifests \\
        --pretrained weights/hrnet_w32-36af842e.pth

The recipe is the shipped one: oracle crop, Gaussian targets at stride 2,
HRNet-W32 backbone initialised from the AP-10K checkpoint, AdamW + cosine,
bf16 autocast, whole-fish validation carved out of the train split only.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import heatmaps as H
from ..model import build_model
from . import common as C
from .losses import heatmap_loss
from .pretrained import load_pretrained_backbone

__all__ = ["main", "train"]


def _resolve_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def _collate(batch, k, size, stride, sigma):
    images = np.stack([item[0] for item in batch])
    points = np.stack([item[1] for item in batch])
    targets = C.make_targets(points, k, size, stride, sigma)
    return (
        torch.from_numpy(images).float(),
        torch.from_numpy(targets).float(),
        torch.from_numpy(points).float(),
    )


@torch.no_grad()
def evaluate_px(model, loader, device, stride, sigma=2.0):
    """Median / p95 / max DARK-decoded landmark error in crop pixels."""
    model.eval()
    errors = []
    for images, _targets, points in loader:
        images = images.to(device, non_blocking=True)
        if device.startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(images)
        else:
            prediction = model(images)
        heat = torch.relu(prediction.float()).cpu().numpy()
        points_np = points.numpy()
        for batch_index in range(len(heat)):
            decoded = H.decode_dark(heat[batch_index], stride, sigma=sigma)
            errors.append(np.linalg.norm(decoded - points_np[batch_index], axis=1))
    errors = np.concatenate(errors)
    return (
        float(np.median(errors)),
        float(np.percentile(errors, 95)),
        float(errors.max()),
    )


def _save_checkpoint(path, model, meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def _auto_label_audit(manifest_dir: str, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    candidate = os.path.join(manifest_dir, "label_audit.csv")
    return candidate if os.path.exists(candidate) else None


def train(args):
    """Run one training job from parsed arguments and return its metadata."""
    if args.view not in C.LANDMARK_COUNT:
        raise ValueError(f"unknown view {args.view!r}; expected 'f' or 's'")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _resolve_device(args.device)
    k = C.LANDMARK_COUNT[args.view]
    view_name = C.VIEW_NAME[args.view]
    epochs = args.epochs
    if epochs is None:
        epochs = 120 if args.view == "s" else 150

    label_audit = _auto_label_audit(args.manifest_dir, args.label_audit)
    C.build_crop_cache(
        args.manifest_dir,
        args.cache_dir,
        args.view,
        data_root=args.data_root,
        crop_size=args.crop_size,
        margin=args.margin,
        label_audit=label_audit,
    )
    crops, items = C.load_crop_cache(
        args.cache_dir, args.view, crop_size=args.crop_size
    )

    if args.drop_bad:
        n_before = sum(1 for item in items if item["split"] == "train")
        items = [
            item
            for item in items
            if item["split"] != "train" or not item.get("bad", False)
        ]
        n_after = sum(1 for item in items if item["split"] == "train")
        print(f"dropped bad labels: kept {n_after}/{n_before} train frames")

    val_fish = C.val_split(items) if not args.no_val else set()
    train_items = [
        item
        for item in items
        if item["split"] == "train" and item["fish_id"] not in val_fish
    ]
    val_items = [
        item
        for item in items
        if item["split"] == "train" and item["fish_id"] in val_fish
    ]
    print(
        f"{view_name}: {len(train_items)} train, {len(val_items)} val "
        f"(fish {sorted(val_fish)}), K={k}",
        flush=True,
    )

    dataset = C.CropDataset(
        crops, train_items, k, train=True, aug=args.aug,
        size=args.crop_size,
    )
    dataset.rng = np.random.default_rng(args.seed)
    collate = functools.partial(
        _collate, k=k, size=args.crop_size, stride=args.stride,
        sigma=args.sigma,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        persistent_workers=args.workers > 0,
        collate_fn=collate,
    )
    val_loader = None
    if val_items:
        val_dataset = C.CropDataset(
            crops, val_items, k, train=False, size=args.crop_size
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch,
            shuffle=False,
            num_workers=min(2, args.workers),
            collate_fn=collate,
        )

    model = build_model(args.arch, k, args.stride).to(device)
    if args.pretrained and args.pretrained != "none":
        model.pretrained_report = load_pretrained_backbone(
            model, args.pretrained, args.arch
        )
    else:
        model.pretrained_report = None
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd
    )
    warmup = 5
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda epoch: min(1.0, (epoch + 1) / warmup)
        if epoch < warmup
        else 0.5
        * (
            1
            + np.cos(
                np.pi * (epoch - warmup) / max(1, epochs - warmup)
            )
        ),
    )

    os.makedirs(args.out, exist_ok=True)
    checkpoint_name = args.checkpoint or f"{view_name}.pt"
    checkpoint = os.path.join(args.out, checkpoint_name)
    best = float("inf")
    started = time.time()
    history = []

    for epoch in range(epochs):
        model.train()
        total = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step, (images, targets, _points) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if device.startswith("cuda"):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = model(images)
            else:
                prediction = model(images)
            loss, _heatmap_loss, _coord_loss = heatmap_loss(
                prediction.float(), targets, args.coord_weight, args.stride,
                args.loss,
            )
            (loss / args.accum).backward()
            total += loss.item()
            steps += 1
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        if steps % args.accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        median = None
        if val_loader is not None and (
            (epoch + 1) % 5 == 0 or epoch == epochs - 1
        ):
            median, p95, maximum = evaluate_px(
                model, val_loader, device, args.stride, args.sigma
            )
            improved = median < best
            if improved:
                best = median
                _save_checkpoint(
                    checkpoint,
                    model,
                    {
                        "view": args.view,
                        "k": k,
                        "arch": args.arch,
                        "stride": args.stride,
                        "sigma": args.sigma,
                        "crop_size": args.crop_size,
                        "margin": args.margin,
                        "epoch": epoch,
                        "val_median_px": median,
                        "loss": args.loss,
                    },
                )
            print(
                f"  ep {epoch + 1:3d} loss {total / max(steps, 1):.4f} "
                f"val median {median:.2f} px p95 {p95:.2f} max {maximum:.2f}"
                f"{' *' if improved else ''}",
                flush=True,
            )
        elif (epoch + 1) % 10 == 0:
            print(
                f"  ep {epoch + 1:3d} loss {total / max(steps, 1):.4f} "
                f"lr {scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

        history.append(
            {
                "epoch": epoch + 1,
                "loss": total / max(steps, 1),
                "val_median_px": median,
            }
        )
        if os.path.exists(os.path.join(args.out, "STOP")):
            print("  STOP file found; ending training early", flush=True)
            break

    if args.no_val or not os.path.exists(checkpoint):
        _save_checkpoint(
            checkpoint,
            model,
            {
                "view": args.view,
                "k": k,
                "arch": args.arch,
                "stride": args.stride,
                "sigma": args.sigma,
                "crop_size": args.crop_size,
                "margin": args.margin,
                "epoch": epochs,
                "val_median_px": None,
                "loss": args.loss,
            },
        )

    elapsed = time.time() - started
    peak_vram = (
        torch.cuda.max_memory_allocated() / 2**30
        if device.startswith("cuda")
        else 0.0
    )
    meta = {
        "view": view_name,
        "arch": args.arch,
        "k": k,
        "stride": args.stride,
        "crop_size": args.crop_size,
        "sigma": args.sigma,
        "margin": args.margin,
        "epochs": epochs,
        "batch": args.batch,
        "accum": args.accum,
        "loss": args.loss,
        "aug": args.aug,
        "pretrained": args.pretrained,
        "pretrained_report": model.pretrained_report,
        "lr": args.lr,
        "weight_decay": args.wd,
        "coord_weight": args.coord_weight,
        "seed": args.seed,
        "manifest_dir": os.path.abspath(args.manifest_dir),
        "cache_dir": os.path.abspath(args.cache_dir),
        "n_train": len(train_items),
        "n_val": len(val_items),
        "val_fish": sorted(val_fish),
        "params_m": n_params / 1e6,
        "train_seconds": elapsed,
        "peak_vram_gb": peak_vram,
        "best_val_median_px": None if best == float("inf") else best,
    }
    with open(os.path.join(args.out, "train_meta.json"), "w") as fh:
        json.dump({**meta, "history": history}, fh, indent=1)
    print(
        f"done in {elapsed / 60:.1f} min, peak VRAM {peak_vram:.2f} GiB, "
        f"best val median {best:.2f} px -> {checkpoint}",
        flush=True,
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--view", choices=["s", "f"], required=True)
    parser.add_argument(
        "--manifest-dir",
        default=os.environ.get("FISH_LANDMARK_MANIFESTS", "data/manifests"),
        help="directory with frames.csv, split.csv and landmarks.csv",
    )
    parser.add_argument(
        "--data-root", default=".",
        help="root used to resolve relative source_lif paths",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get(
            "FISH_LANDMARK_CACHE", "data/cache/heatmap_oracle"
        ),
        help="crop cache directory",
    )
    parser.add_argument(
        "--label-audit", default=None,
        help="optional label_audit.csv; defaults to <manifest-dir>/label_audit.csv",
    )
    parser.add_argument("--arch", default="hrnet_w32")
    parser.add_argument(
        "--pretrained", default="none",
        help="'none', 'timm', 'auto', a timm tag, or a local backbone checkpoint",
    )
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=H.DEFAULT_CROP_SIZE)
    parser.add_argument("--margin", type=float, default=H.DEFAULT_MARGIN)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="default: 120 sagittal / 150 frontal (the shipped schedules)",
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--accum", type=int, default=1,
        help="gradient accumulation; effective batch = batch * accum",
    )
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--coord-weight", type=float, default=0.0)
    parser.add_argument("--loss", choices=["mse", "bce"], default="mse")
    parser.add_argument("--aug", choices=["full", "light"], default="full")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="auto",
        help="'auto', 'cuda', 'cuda:0' or 'cpu'",
    )
    parser.add_argument(
        "--out", default="runs/heatmap",
        help="output directory; the checkpoint defaults to <view-name>.pt",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="checkpoint filename inside --out (default: sagittal.pt/frontal.pt)",
    )
    parser.add_argument("--no-val", action="store_true")
    parser.add_argument(
        "--drop-bad", action="store_true",
        help="drop train frames flagged in label_audit.csv",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return train(args)


if __name__ == "__main__":
    main()
