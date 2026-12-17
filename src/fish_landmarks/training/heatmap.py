"""Train one view-specific HRNet heatmap model from a dataset or manifest.

The unified entry point is ``fish-landmarks train --model heatmap``; the
legacy library entry point keeps working::

    python -m fish_landmarks.training.heatmap --view s \\
        --manifest-dir data/manifests \\
        --pretrained weights/hrnet_w32-36af842e.pth

The recipe is the shipped one: oracle crop, Gaussian targets at stride 2,
HRNet-W32 backbone initialised from the AP-10K checkpoint, AdamW + cosine,
bf16 autocast.  A new dataset uses its recorded train/validation split and
active exclusions directly.  A legacy manifest with no validation split keeps
the old whole-fish carve-out from ``train``; the holdout rows may be loaded for
provenance but are never trained on or evaluated.

Every run writes its checkpoint, ``run_config.json``, ``train_meta.json``,
``events.jsonl`` and ``train.log`` through the shared :class:`JobRunner`.
"""

from __future__ import annotations

import argparse
import functools
import os
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import heatmaps as H
from ..model import build_model
from . import common as C
from .jobs import JobRunner, validate_artifact_name
from .losses import heatmap_loss
from .pretrained import load_pretrained_backbone
from .source import (
    CacheStopped,
    TrainingDataError,
    build_training_cache,
    resolve_training_data,
)

__all__ = ["main", "train", "build_parser", "evaluate_px"]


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
    """Save a checkpoint atomically (temporary file + ``os.replace``)."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=directory, prefix=".checkpoint.", suffix=".pt"
    )
    os.close(fd)
    try:
        torch.save({"state_dict": model.state_dict(), "meta": meta}, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _checkpoint_meta(args, view: str, k: int, epoch: int, best,
                     status: str = "completed") -> dict:
    return {
        "view": view,
        "k": k,
        "arch": args.arch,
        "stride": args.stride,
        "sigma": args.sigma,
        "crop_size": args.crop_size,
        "margin": args.margin,
        "epoch": int(epoch),
        "val_median_px": None if best == float("inf") else best,
        "loss": args.loss,
        "aug": args.aug,
        "status": str(status),
        "stopped": str(status) == "stopped",
        "finetune": _finetune_path(args),
    }


def _arg(args, name, default):
    return getattr(args, name, default)


def _finetune_path(args) -> str | None:
    raw = _arg(args, "finetune", None)
    if raw is None:
        return None
    text = os.path.expanduser(str(raw).strip())
    return text or None


_VIEW_ALIASES = {"f": "f", "frontal": "f", "s": "s", "sagittal": "s"}


def _load_finetune_checkpoint(path: str, *, view: str, arch: str, k: int,
                              stride: int) -> dict:
    """Load and validate an existing heatmap checkpoint for fine-tuning.

    The checkpoint must match the target view, landmark count, architecture
    and stride, and its ``state_dict`` must load strictly into that model.  A
    probe model is built to verify compatibility before the run directory is
    created; the returned state dict is loaded again by the training job.
    """
    if not os.path.isfile(path):
        if os.path.isdir(path):
            raise ValueError(
                f"fine-tune checkpoint is a directory, not a file: {path}"
            )
        raise FileNotFoundError(f"fine-tune checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - report a clear checkpoint error
        raise ValueError(
            f"could not read fine-tune checkpoint {path}: {exc}"
        ) from exc
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("state_dict"), dict
    ):
        raise ValueError(
            f"fine-tune checkpoint {path} has no state_dict; expected a "
            "heatmap training checkpoint"
        )
    state_dict = checkpoint["state_dict"]
    meta = checkpoint.get("meta")
    if not isinstance(meta, dict):
        meta = {}

    if meta.get("k") is not None:
        try:
            meta_k = int(meta["k"])
        except (TypeError, ValueError):
            meta_k = None
        if meta_k is not None and meta_k != int(k):
            raise ValueError(
                f"fine-tune checkpoint {path} predicts {meta_k} landmarks "
                f"but view {view!r} requires k={k}"
            )
    if meta.get("view") is not None:
        meta_view = _VIEW_ALIASES.get(str(meta["view"]).strip().lower())
        if meta_view is not None and meta_view != view:
            raise ValueError(
                f"fine-tune checkpoint {path} is for view "
                f"{meta['view']!r}, but this run trains view {view!r}"
            )
    if meta.get("arch") is not None and str(meta["arch"]) != str(arch):
        raise ValueError(
            f"fine-tune checkpoint {path} uses architecture "
            f"{meta['arch']!r}, not --arch {arch!r}; pass --arch "
            f"{meta['arch']}"
        )
    if meta.get("stride") is not None:
        try:
            meta_stride = int(meta["stride"])
        except (TypeError, ValueError):
            meta_stride = None
        if meta_stride is not None and meta_stride != int(stride):
            raise ValueError(
                f"fine-tune checkpoint {path} uses stride {meta_stride}, "
                f"not --stride {stride}"
            )

    probe = build_model(arch, k, stride)
    try:
        probe.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"fine-tune checkpoint {path} is incompatible with "
            f"arch={arch} view={view}: {exc}"
        ) from exc
    return {
        "path": path,
        "state_dict": state_dict,
        "meta": meta,
    }


def _write_run_config(runner, args, data, view, view_name, device, epochs,
                      checkpoint, n_train, n_val, cache_fingerprint=None,
                      cache_reused=None):
    config = {
        "model": "heatmap",
        "view": view,
        "view_name": view_name,
        "data": data.data_dir,
        "data_mode": data.mode,
        "validation_mode": data.validation_mode,
        "data_root": data.data_root,
        "cache_dir": os.path.abspath(args.cache_dir),
        "cache_fingerprint": cache_fingerprint,
        "cache_reused": cache_reused,
        "out": runner.out_dir,
        "checkpoint": checkpoint,
        "epochs": epochs,
        "loss": args.loss,
        "arch": args.arch,
        "stride": args.stride,
        "sigma": args.sigma,
        "crop_size": args.crop_size,
        "margin": args.margin,
        "batch": args.batch,
        "accum": args.accum,
        "lr": args.lr,
        "weight_decay": args.wd,
        "coord_weight": args.coord_weight,
        "aug": args.aug,
        "pretrained": args.pretrained,
        "finetune": _finetune_path(args),
        "workers": args.workers,
        "device": device,
        "seed": args.seed,
        "no_val": bool(args.no_val),
        "drop_bad": bool(args.drop_bad),
        "n_train": int(n_train),
        "n_val": int(n_val),
    }
    runner.write_json("run_config.json", config)
    return config


def _finish_for_cache_stop(runner, args, data, view, view_name, device, epochs,
                           checkpoint, n_train, n_val, finetune_ckpt=None):
    """A stop during cache construction still leaves a complete run directory."""
    runner.log(
        "stop requested during cache construction; saving the initial "
        "checkpoint and the run metadata"
    )
    k = C.LANDMARK_COUNT[view]
    saved = None
    try:
        model = build_model(args.arch, k, args.stride)
        if finetune_ckpt is not None:
            model.load_state_dict(finetune_ckpt["state_dict"], strict=True)
        _save_checkpoint(
            checkpoint, model,
            _checkpoint_meta(
                args, view, k, 0, float("inf"), status="stopped"
            ),
        )
        saved = checkpoint
        runner.phase("save")
        runner.emit(
            "save",
            checkpoint=checkpoint,
            epoch=0,
            reason="stop_before_training",
        )
    except Exception as exc:  # noqa: BLE001 - a stop must still finish cleanly
        runner.log(f"could not save the untrained checkpoint: {exc}")
    meta = {
        "status": "stopped",
        "stopped": True,
        "view": view_name,
        "view_code": view,
        "arch": args.arch,
        "k": k,
        "stride": args.stride,
        "sigma": args.sigma,
        "crop_size": args.crop_size,
        "margin": args.margin,
        "epochs": epochs,
        "epochs_completed": 0,
        "batch": args.batch,
        "accum": args.accum,
        "loss": args.loss,
        "aug": args.aug,
        "pretrained": args.pretrained,
        "finetune": _finetune_path(args),
        "finetune_report": None,
        "lr": args.lr,
        "weight_decay": args.wd,
        "coord_weight": args.coord_weight,
        "seed": args.seed,
        "data": data.data_dir,
        "data_mode": data.mode,
        "validation_mode": data.validation_mode,
        "cache_dir": os.path.abspath(args.cache_dir),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "train_seconds": 0.0,
        "peak_vram_gb": 0.0,
        "best_val_median_px": None,
        "metrics": {"best_val_median_px": None},
        "history": [],
        "checkpoint": saved,
    }
    runner.write_json("train_meta.json", meta)
    runner.phase("done")
    runner.done(
        status="stopped",
        epochs=0,
        checkpoint=saved,
        best_val_median_px=None,
    )
    return meta


def _select_items(data, cache_items, view, *, no_val: bool, drop_bad: bool):
    """Split loaded cache items into train/validation using the source rules."""
    selectable = {item["frame_key"] for item in data.items(view)}
    selected = [
        item for item in cache_items if item["frame_key"] in selectable
    ]
    dropped = None
    if drop_bad:
        before = sum(1 for item in selected if item["split"] == "train")
        selected = [
            item
            for item in selected
            if item["split"] != "train" or not item.get("bad", False)
        ]
        after = sum(1 for item in selected if item["split"] == "train")
        dropped = (before, after)

    if data.validation_mode == "carve_out":
        val_fish = set() if no_val else C.val_split(selected)
        train_items = [
            item
            for item in selected
            if item["split"] == "train" and item["fish_id"] not in val_fish
        ]
        val_items = [
            item
            for item in selected
            if item["split"] == "train" and item["fish_id"] in val_fish
        ]
    else:
        val_fish = set()
        train_items = [item for item in selected if item["split"] == "train"]
        val_items = (
            []
            if no_val
            else [
                item
                for item in selected
                if item["split"] == "validation"
            ]
        )
    return {
        "train_items": train_items,
        "val_items": val_items,
        "val_fish": val_fish,
        "dropped": dropped,
    }


def _train(args, data, runner: JobRunner, audit: dict | None = None,
           finetune_ckpt: dict | None = None):
    view = args.view
    if view not in C.LANDMARK_COUNT:
        raise ValueError(f"unknown view {view!r}; expected 'f' or 's'")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _resolve_device(args.device)
    k = C.LANDMARK_COUNT[view]
    view_name = C.VIEW_NAME[view]
    epochs = args.epochs
    if epochs is None:
        epochs = 120 if view == "s" else 150
    if args.crop_size % 32:
        raise ValueError("crop_size must be a multiple of 32 for HRNet fusion")

    checkpoint_name = validate_artifact_name(
        args.checkpoint or f"{view_name}.pt"
    )
    # Registering before any write lets --overwrite remove a previous custom
    # checkpoint as well as the known run artifacts.
    checkpoint = runner.register_artifact(checkpoint_name)
    n_train_pre = len(data.items(view, "train"))
    n_val_pre = (
        0 if args.no_val else len(data.items(view, "validation"))
    )

    _write_run_config(
        runner, args, data, view, view_name, device, epochs, checkpoint_name,
        n_train_pre, n_val_pre,
    )
    runner.phase("start")
    runner.emit(
        "start",
        view=view,
        view_name=view_name,
        data=data.data_dir,
        mode=data.mode,
        validation_mode=data.validation_mode,
        epochs=epochs,
        device=device,
        finetune=_finetune_path(args),
    )
    runner.log(
        f"training {view_name}: data={data.data_dir} mode={data.mode} "
        f"validation={data.validation_mode} epochs={epochs} device={device}"
        + (
            f" finetune={_finetune_path(args)}"
            if _finetune_path(args)
            else ""
        )
    )

    runner.phase("cache")
    cache_keys = data.cache_keys(view)
    if audit is None:
        audit = _label_audit(args, data)
    try:
        cache = build_training_cache(
            data,
            args.cache_dir,
            view,
            crop_size=args.crop_size,
            margin=args.margin,
            force=bool(_arg(args, "force_cache", False)),
            image_loader=_arg(args, "image_loader", None),
            label_audit=audit,
            progress=lambda current, total, message: runner.progress(
                current, total, message=message
            ),
            stop=runner.stop_requested,
        )
    except CacheStopped:
        runner.emit(
            "cache",
            current=0,
            total=len(cache_keys),
            status="stopped",
            message="stop requested during cache construction",
        )
        return _finish_for_cache_stop(
            runner, args, data, view, view_name, device, epochs, checkpoint,
            n_train_pre, n_val_pre, finetune_ckpt,
        )
    runner.emit(
        "cache",
        current=cache.n_frames,
        total=cache.n_frames,
        reused=bool(cache.reused),
        fingerprint=cache.fingerprint,
        message=(
            f"{view_name} crop cache reused"
            if cache.reused
            else f"{view_name} crop cache built"
        ),
    )
    runner.log(
        f"cache: {view_name} {cache.n_frames} frame(s) "
        f"({'reused' if cache.reused else 'built'}) "
        f"fingerprint={cache.fingerprint[:12]}"
    )

    crops, cache_items = C.load_crop_cache(
        args.cache_dir, view, crop_size=args.crop_size
    )
    selection = _select_items(
        data, cache_items, view,
        no_val=bool(args.no_val), drop_bad=bool(args.drop_bad),
    )
    train_items = selection["train_items"]
    val_items = selection["val_items"]
    val_fish = selection["val_fish"]
    dropped = selection["dropped"]
    if dropped is not None:
        runner.log(
            f"dropped bad labels: kept {dropped[1]}/{dropped[0]} train frames"
        )

    if not train_items:
        raise TrainingDataError(
            f"no trainable {view_name} frames after split/exclusions"
        )
    runner.log(
        f"{view_name}: {len(train_items)} train, {len(val_items)} val "
        f"(fish {sorted(val_fish)}), K={k}"
    )

    _write_run_config(
        runner, args, data, view, view_name, device, epochs, checkpoint_name,
        len(train_items), len(val_items), cache.fingerprint, cache.reused,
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
        # Keep the shipped drop-last behaviour for full batches while still
        # training a tiny dataset (a one-epoch smoke run must take a step).
        drop_last=len(train_items) > args.batch,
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

    finetune = _finetune_path(args)
    if finetune and finetune_ckpt is None:
        finetune_ckpt = _load_finetune_checkpoint(
            finetune, view=view, arch=args.arch, k=k, stride=args.stride
        )
    if finetune and args.pretrained and args.pretrained != "none":
        raise ValueError(
            "--finetune and --pretrained cannot be combined; fine-tuning "
            "already initialises the full model from an existing checkpoint"
        )
    model = build_model(args.arch, k, args.stride).to(device)
    if finetune_ckpt is not None:
        model.load_state_dict(finetune_ckpt["state_dict"], strict=True)
        model.pretrained_report = None
        model.finetune_report = {
            "source": finetune_ckpt["path"],
            "loaded": len(finetune_ckpt["state_dict"]),
            "total": len(model.state_dict()),
        }
        runner.log(f"fine-tune init <- {finetune_ckpt['path']}")
    elif args.pretrained and args.pretrained != "none":
        model.pretrained_report = load_pretrained_backbone(
            model, args.pretrained, args.arch
        )
        model.finetune_report = None
    else:
        model.pretrained_report = None
        model.finetune_report = None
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

    runner.phase("train")
    runner.emit("phase", message="training phase")
    best = float("inf")
    started = time.time()
    history = []
    stopped = False
    checkpoint_saved = False
    last_epoch = 0
    last_validation = None

    for epoch in range(epochs):
        if runner.stop_requested():
            stopped = True
            runner.log(f"stop requested before epoch {epoch + 1}")
            break
        runner.phase("train")
        model.train()
        total = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        interrupted = False
        for step, (images, targets, _points) in enumerate(loader):
            if runner.stop_requested():
                stopped = True
                interrupted = True
                runner.log(
                    f"stop requested during epoch {epoch + 1} batch {step + 1}"
                )
                break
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

        average_loss = total / max(steps, 1)
        last_epoch = epoch + 1
        lr = scheduler.get_last_lr()[0]
        runner.progress(
            epoch + 1,
            epochs,
            type="epoch",
            loss=average_loss,
            lr=lr,
            message=(
                f"epoch {epoch + 1} loss {average_loss:.4f} lr {lr:.2e}"
            ),
        )
        runner.log(
            f"  ep {epoch + 1:3d} loss {average_loss:.4f} lr {lr:.2e}"
        )

        median = None
        if (
            not interrupted
            and val_loader is not None
            and ((epoch + 1) % 5 == 0 or epoch == epochs - 1)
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
                    _checkpoint_meta(args, view, k, epoch + 1, best),
                )
                checkpoint_saved = True
                runner.phase("save")
                runner.emit(
                    "save",
                    checkpoint=checkpoint,
                    epoch=epoch + 1,
                    best_val_median_px=median,
                    reason="improved",
                )
            runner.phase("validation")
            best_px = None if best == float("inf") else best
            last_validation = {
                "epoch": epoch + 1,
                "median_px": median,
                "p95_px": p95,
                "max_px": maximum,
                "best_px": best_px,
                "improved": bool(improved),
            }
            runner.emit(
                "validation",
                current=epoch + 1,
                total=epochs,
                median_px=median,
                p95_px=p95,
                max_px=maximum,
                best_px=best_px,
                median=median,
                p95=p95,
                max=maximum,
                best=best_px,
                improved=bool(improved),
                message=(
                    f"validation median {median:.2f} px p95 {p95:.2f} "
                    f"max {maximum:.2f}"
                ),
            )
            runner.log(
                f"    val median {median:.2f} px p95 {p95:.2f} "
                f"max {maximum:.2f}{' *' if improved else ''}"
            )

        history.append(
            {
                "epoch": epoch + 1,
                "loss": average_loss,
                "lr": lr,
                "val_median_px": median,
            }
        )
        if runner.stop_requested():
            stopped = True
            runner.log("stop requested; ending training early")
            break

    if not checkpoint_saved:
        reason = "stopped" if stopped else (
            "no_validation" if args.no_val else "final"
        )
        metadata_best = float("inf") if args.no_val else best
        _save_checkpoint(
            checkpoint,
            model,
            _checkpoint_meta(
                args, view, k, last_epoch, metadata_best,
                status="stopped" if stopped else "completed",
            ),
        )
        checkpoint_saved = True
        runner.phase("save")
        runner.emit(
            "save",
            checkpoint=checkpoint,
            epoch=last_epoch,
            reason=reason,
            best_val_median_px=None if best == float("inf") else best,
        )
    elif stopped:
        # An improved checkpoint was written earlier in the run.  Re-save it
        # with stopped metadata so the checkpoint and train_meta.json agree;
        # the weights are unchanged.
        metadata_best = float("inf") if args.no_val else best
        _save_checkpoint(
            checkpoint,
            model,
            _checkpoint_meta(
                args, view, k, last_epoch, metadata_best, status="stopped"
            ),
        )
        runner.phase("save")
        runner.emit(
            "save",
            checkpoint=checkpoint,
            epoch=last_epoch,
            reason="stopped",
            best_val_median_px=None if best == float("inf") else best,
        )

    elapsed = time.time() - started
    peak_vram = (
        torch.cuda.max_memory_allocated() / 2**30
        if device.startswith("cuda")
        else 0.0
    )
    best_px = None if best == float("inf") else best
    meta = {
        "status": "stopped" if stopped else "completed",
        "stopped": bool(stopped),
        "view": view_name,
        "view_code": view,
        "arch": args.arch,
        "k": k,
        "stride": args.stride,
        "sigma": args.sigma,
        "crop_size": args.crop_size,
        "margin": args.margin,
        "epochs": epochs,
        "epochs_completed": len(history),
        "batch": args.batch,
        "accum": args.accum,
        "loss": args.loss,
        "aug": args.aug,
        "pretrained": args.pretrained,
        "pretrained_report": model.pretrained_report,
        "finetune": _finetune_path(args),
        "finetune_report": getattr(model, "finetune_report", None),
        "lr": args.lr,
        "weight_decay": args.wd,
        "coord_weight": args.coord_weight,
        "seed": args.seed,
        "data": data.data_dir,
        "data_mode": data.mode,
        "validation_mode": data.validation_mode,
        "cache_dir": os.path.abspath(args.cache_dir),
        "cache_fingerprint": cache.fingerprint,
        "cache_reused": cache.reused,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "val_fish": sorted(val_fish),
        "params_m": n_params / 1e6,
        "train_seconds": elapsed,
        "peak_vram_gb": peak_vram,
        "best_val_median_px": best_px,
        "metrics": {
            "best_val_median_px": best_px,
            "last_loss": history[-1]["loss"] if history else None,
            "epochs_completed": len(history),
            "last_validation": last_validation,
        },
        "history": history,
        "checkpoint": checkpoint,
    }
    runner.write_json("train_meta.json", meta)
    runner.phase("done")
    runner.done(
        status=meta["status"],
        epochs=len(history),
        checkpoint=checkpoint,
        best_val_median_px=best_px,
        train_seconds=elapsed,
    )
    runner.log(
        f"done ({meta['status']}) in {elapsed / 60:.1f} min, "
        f"best val median "
        f"{'n/a' if best_px is None else f'{best_px:.2f} px'} -> {checkpoint}"
    )
    return meta


def _label_audit(args, data):
    """Resolve the effective label audit once for cache checks and build.

    An explicit ``--label-audit`` overrides the source audit in every mode,
    including a new dataset directory; it is never silently ignored.
    """
    explicit = _arg(args, "label_audit", None)
    if explicit:
        return C.load_label_audit(explicit)
    return data.label_audit


def train(args):
    """Run one heatmap training job from parsed arguments and return metadata."""
    data_dir = _arg(args, "data", None) or _arg(args, "manifest_dir", None)
    if not data_dir:
        raise ValueError("a training source is required (--data DIR)")
    data = resolve_training_data(
        data_dir, _arg(args, "data_root", "."), view=args.view
    )
    explicit_checkpoint = _arg(args, "checkpoint", None)
    if explicit_checkpoint is not None:
        # Reject path escapes before touching the run directory.
        validate_artifact_name(explicit_checkpoint)
    # Validate cheap inputs and load the effective audit before the run
    # directory exists, so a bad crop size or audit path cannot leave a
    # half-created run behind.
    if int(_arg(args, "crop_size", H.DEFAULT_CROP_SIZE)) % 32:
        raise ValueError("crop_size must be a multiple of 32 for HRNet fusion")
    finetune = _finetune_path(args)
    pretrained = _arg(args, "pretrained", "none")
    if finetune and pretrained and pretrained != "none":
        raise ValueError(
            "--finetune and --pretrained cannot be combined; fine-tuning "
            "already initialises the full model from an existing checkpoint"
        )
    finetune_ckpt = None
    if finetune:
        finetune_ckpt = _load_finetune_checkpoint(
            finetune,
            view=args.view,
            arch=args.arch,
            k=C.LANDMARK_COUNT[args.view],
            stride=args.stride,
        )
    audit = _label_audit(args, data)
    runner = JobRunner(
        args.out,
        overwrite=bool(_arg(args, "overwrite", False)),
        event_callback=_arg(args, "event_callback", None),
    )
    try:
        return _train(args, data, runner, audit, finetune_ckpt)
    finally:
        runner.close()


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
    parser.add_argument(
        "--finetune", default=None, metavar="CHECKPOINT",
        help="existing heatmap checkpoint to fine-tune (must match view/arch)",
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
    parser.add_argument(
        "--overwrite", action="store_true",
        help="replace a non-empty run directory",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return train(args)


if __name__ == "__main__":
    main()
