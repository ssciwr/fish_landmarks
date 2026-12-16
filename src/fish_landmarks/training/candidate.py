"""Train the fish/debris proposal classifier from a dataset or legacy manifest.

The unified entry point is ``fish-landmarks train --model classifier``; the old
library entry point keeps working for reproducing the shipped checkpoint::

    python -m fish_landmarks.training.candidate \\
        --manifest-dir data/manifests \\
        --out weights/fish_candidate_clf.pt

Proposals come from the same dense generator used at inference
(:func:`fish_landmarks.selector.generate_proposals`); positives are proposals
with IoU >= 0.5 against the ground-truth landmark box.  A new dataset uses its
recorded train/validation split and active exclusions directly.  A legacy
manifest with no validation split keeps the old whole-fish carve-out out of
``train``; the holdout is never trained on or evaluated (legacy source
resolution may still load its rows for provenance).

Every unified run writes its checkpoint, ``run_config.json``, ``train_meta.json``,
``events.jsonl`` and ``train.log`` through the shared
:class:`~fish_landmarks.training.jobs.JobRunner`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from ..fish_classifier import GEO_DIM, PATCH, CandidateNet
from ..loader import load_frame_rgb
from ..selector import VIEW_BOX, generate_proposals
from . import common as C
from .jobs import JobRunner, validate_artifact_name
from .source import TrainingDataError, resolve_training_data

__all__ = [
    "main",
    "train",
    "train_legacy",
    "build_features",
    "build_parser",
    "select_training_frames",
    "FeatureStopped",
    "POSITIVE_IOU",
    "FIT_FISH",
    "VAL_FISH",
]

FIT_FISH = {
    "11-1", "13-2", "32-2", "33-1", "39-1", "4-2", "49-1", "60-1",
    "7-2", "84-2", "95-1", "129-1",
}
VAL_FISH = {"10-1", "29-1", "72-2"}
POSITIVE_IOU = 0.5
DEFAULT_CHECKPOINT = "fish_candidate_clf.pt"


class FeatureStopped(RuntimeError):
    """A stop request interrupted classifier feature construction."""


# ----------------------------------------------------------------------
# Legacy manifest reading (kept for the old module entry point)
# ----------------------------------------------------------------------
def _read(path: str) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _load_manifest(manifest_dir: str):
    frames = {
        r["frame_key"]: r
        for r in _read(os.path.join(manifest_dir, "frames.csv"))
    }
    split = {
        r["frame_key"]: r
        for r in _read(os.path.join(manifest_dir, "split.csv"))
    }
    gt: dict[str, list[tuple[int, float, float]]] = {}
    for row in _read(os.path.join(manifest_dir, "landmarks.csv")):
        if row["status"] != "usable":
            continue
        gt.setdefault(row["frame_key"], []).append(
            (int(row["landmark_index"]), float(row["x"]), float(row["y"]))
        )
    for key in gt:
        gt[key] = sorted(gt[key])
    return frames, split, gt


# ----------------------------------------------------------------------
# Proposal features
# ----------------------------------------------------------------------
def _iou(a, b) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(ix1 - ix0, 0.0) * max(iy1 - iy0, 0.0)
    union = (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - inter
    )
    return inter / union if union > 0 else 0.0


def _scale_x(frame: dict) -> float | None:
    raw = (frame.get("scale_x") or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if np.isfinite(value) and value > 0 else None


def _feature_frame(data, key: str) -> dict:
    """A frame dict carrying the crop/proposal metadata from a data source."""
    item = data.frame(key)
    frame = dict(item["frame"])
    frame_row = item.get("frame_row", {})
    frame.setdefault("scale_x", frame_row.get("scale_x", ""))
    frame.setdefault("scale_y", frame_row.get("scale_y", ""))
    return frame


def build_features(
    keys,
    frames=None,
    split=None,
    gt=None,
    data_root: str = ".",
    *,
    data=None,
    progress=None,
    stop=None,
    image_loader=None,
):
    """Build CNN patches, geometry vectors, labels and frame ids.

    Pass either ``frames``/``split``/``gt`` mappings (legacy manifest path) or a
    resolved ``data`` source.  ``progress(current, total, message)`` is called
    once per frame and ``stop()`` is polled before each frame; a stop request
    raises :class:`FeatureStopped`.

    Returns ``(X, G, y, iou, frame_index)``.  ``X`` is ``(N, 1118)``:
    30 geometry values, a 24x24 grayscale patch and 16x16 dark/blue masks.
    """
    if data is not None:
        frames = {key: _feature_frame(data, key) for key in keys}
        split = {key: data.frame(key) for key in keys}
        gt = {key: data.landmarks[key] for key in keys}
    elif frames is None or split is None or gt is None:
        raise ValueError(
            "build_features needs frames/split/gt mappings or a resolved data "
            "source"
        )

    loader = image_loader or load_frame_rgb
    features, geometry, labels, ious, frame_index = [], [], [], [], []
    total = len(keys)
    for frame_id, key in enumerate(keys):
        if stop is not None and stop():
            raise FeatureStopped(
                "stop requested during classifier feature construction"
            )
        frame = frames[key]
        rgb = loader(
            os.path.join(data_root, frame["source_lif"]),
            frame["frame_name"],
            projection=frame["projection"] or None,
            flip_x=frame["flip_x"] == "True",
        )
        points = np.array([(x, y) for _, x, y in gt[key]])
        gt_box = (
            points[:, 0].min(), points[:, 1].min(),
            points[:, 0].max(), points[:, 1].max(),
        )
        for proposal in generate_proposals(
            rgb, split[key]["view"], scale_x=_scale_x(frame)
        ):
            values = proposal.features
            patch = values[
                GEO_DIM:GEO_DIM + PATCH * PATCH
            ].reshape(1, PATCH, PATCH)
            dark = values[
                GEO_DIM + PATCH * PATCH:
                GEO_DIM + PATCH * PATCH + 256
            ].reshape(16, 16)
            blue = values[
                GEO_DIM + PATCH * PATCH + 256:
            ].reshape(16, 16)
            dark = cv2.resize(
                dark, (PATCH, PATCH), interpolation=cv2.INTER_LINEAR
            )[None]
            blue = cv2.resize(
                blue, (PATCH, PATCH), interpolation=cv2.INTER_LINEAR
            )[None]
            features.append(np.concatenate([patch, dark, blue], axis=0))
            geometry.append(values[:GEO_DIM])
            overlap = _iou(proposal.box, gt_box)
            ious.append(overlap)
            labels.append(1.0 if overlap >= POSITIVE_IOU else 0.0)
            frame_index.append(frame_id)
        if progress is not None:
            progress(frame_id + 1, total, f"features {frame_id + 1}/{total}")
    if not features:
        raise TrainingDataError(
            "no proposals were generated for the selected frames"
        )
    return (
        np.stack(features),
        np.stack(geometry),
        np.array(labels, np.float32),
        np.array(ious),
        np.array(frame_index),
    )


# ----------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------
def _parse_fish(value) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, (set, list, tuple, frozenset)):
        return {str(part).strip() for part in value if str(part).strip()}
    return {part.strip() for part in str(value).split(",") if part.strip()}


def _limit_keys(keys, limit: int, seed: int) -> list[str]:
    ordered = sorted(set(keys))
    if limit and limit < len(ordered):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(ordered, size=limit, replace=False)
        return sorted(str(key) for key in chosen)
    return ordered


def select_training_frames(
    data,
    *,
    view: str | None = None,
    fit_fish: set[str] | None = None,
    val_fish: set[str] | None = None,
    fit_limit: int = 0,
    val_limit: int = 0,
    seed: int = 0,
) -> dict:
    """Select fit/validation frame keys from a resolved training source.

    Default (no fish overrides): fit is the source ``train`` split, validation
    is the recorded ``validation`` split.  A legacy manifest with only
    train/holdout keeps the whole-fish carve-out from ``train``.  Explicit
    ``fit_fish``/``val_fish`` select only ``train`` rows, reproducing the old
    FIT_FISH/VAL_FISH recipe.  Active dataset exclusions are already applied by
    :meth:`TrainingData.items`.

    The unified selection always returns sorted keys, so repeated runs and the
    recorded ``run_config.json`` are deterministic.  Bit-exact reproduction of
    the shipped checkpoint instead uses the legacy module entry point
    (``python -m fish_landmarks.training.candidate``), whose original random
    selection order and default fish limits are preserved.
    """
    views = [view] if view is not None else data.views()
    train_items = [
        item for name in views for item in data.items(name, "train")
    ]

    fit_kind = "split"
    if fit_fish:
        fit_pool = [
            item for item in train_items if item["fish_id"] in fit_fish
        ]
        fit_kind = "override"
    else:
        fit_pool = list(train_items)

    if val_fish:
        val_pool = [
            item for item in train_items if item["fish_id"] in val_fish
        ]
        val_kind = "override"
    elif data.has_validation_split or data.mode == "dataset":
        # A dataset never falls back to a hidden train carve-out, even when it
        # records no validation rows at all (validation_mode == "empty"); the
        # caller then sees the explicit empty-validation failure below.
        val_pool = [
            item
            for name in views
            for item in data.items(name, "validation")
        ]
        val_kind = "split"
    else:
        val_fish_ids = C.val_split(train_items)
        val_pool = [
            item for item in train_items if item["fish_id"] in val_fish_ids
        ]
        val_kind = "carve_out"
        if fit_kind != "override":
            fit_pool = [
                item
                for item in fit_pool
                if item["fish_id"] not in val_fish_ids
            ]

    if not fit_pool:
        raise TrainingDataError(
            f"no trainable frames in {data.data_dir} after "
            "split/exclusions/fish selection"
        )
    if not val_pool:
        if data.mode == "dataset" and data.validation_mode == "empty":
            raise TrainingDataError(
                f"no validation frames in {data.data_dir}: the dataset records "
                "no validation rows (validation_mode=empty), and classifier "
                "training requires validation; assign validation fish or pass "
                "--val-fish explicitly"
            )
        raise TrainingDataError(
            f"no validation frames in {data.data_dir} after "
            "split/exclusions/fish selection"
        )

    fit_keys = _limit_keys(
        [item["frame_key"] for item in fit_pool], fit_limit, seed
    )
    val_keys = _limit_keys(
        [item["frame_key"] for item in val_pool], val_limit, seed
    )
    return {
        "fit_keys": fit_keys,
        "val_keys": val_keys,
        "views": views,
        "fit_fish": sorted({data.frame(key)["fish_id"] for key in fit_keys}),
        "val_fish": sorted({data.frame(key)["fish_id"] for key in val_keys}),
        "fit_selection": fit_kind,
        "val_selection": val_kind,
    }


# ----------------------------------------------------------------------
# Training helpers
# ----------------------------------------------------------------------
def _resolve_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def _save_checkpoint(path, model, geo_mean, geo_std, meta) -> None:
    """Save a checkpoint atomically (temporary file + ``os.replace``)."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=directory, prefix=".checkpoint.", suffix=".pt"
    )
    os.close(fd)
    try:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "geo_mean": np.asarray(geo_mean, dtype=np.float32),
                "geo_std": np.asarray(geo_std, dtype=np.float32),
                "meta": meta,
            },
            tmp,
        )
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _checkpoint_meta(data, selection, epochs, batch, lr, wd, seed,
                     metrics, status="completed", finetune=None) -> dict:
    return {
        "geo_dim": GEO_DIM,
        "patch": PATCH,
        "view_box": {key: list(value) for key, value in VIEW_BOX.items()},
        "train_split": (
            f"{data.mode} train {selection['fit_selection']} "
            f"({len(selection['fit_keys'])} frames)"
        ),
        "val_split": (
            f"{data.mode} validation {selection['val_selection']} "
            f"({len(selection['val_keys'])} frames)"
        ),
        "score": "raw logit; sigmoid for --min-fish-score",
        "epochs": int(epochs),
        "batch": int(batch),
        "lr": float(lr),
        "weight_decay": float(wd),
        "seed": int(seed),
        "data": data.data_dir,
        "data_mode": data.mode,
        "validation_mode": data.validation_mode,
        "status": str(status),
        "stopped": str(status) == "stopped",
        "finetune": finetune,
        "metrics": metrics,
    }


def _pct(values, percentile: float, *, scale: float = 1.0):
    if len(values) == 0:
        return None
    return float(np.percentile(values, percentile)) * scale


def _validation_metrics(y_val: np.ndarray, probabilities: np.ndarray) -> dict:
    y_val = np.asarray(y_val, dtype=np.float32).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    if y_val.size == 0 or probabilities.size == 0:
        # No validation scores: report explicit nulls instead of NaN from
        # ``y_val.mean()``/percentiles and the numpy empty-slice warning.
        return {
            "val_precision_at_0.5": None,
            "val_recall_at_0.5": None,
            "val_positive_rate": None,
            "val_positive_score_p50": None,
            "val_negative_score_p95": None,
            "val_score_distribution": {
                "positive": {"p10": None, "p50": None, "p90": None},
                "negative": {"p10": None, "p50": None, "p90": None},
            },
        }
    positive = y_val >= 0.5
    predicted = probabilities >= 0.5
    true_positive = int((predicted & positive).sum())
    false_positive = int((predicted & ~positive).sum())
    false_negative = int((~predicted & positive).sum())
    positives = probabilities[positive]
    negatives = probabilities[~positive]
    distribution = {
        "positive": {
            "p10": _pct(positives, 10),
            "p50": _pct(positives, 50),
            "p90": _pct(positives, 90),
        },
        "negative": {
            "p10": _pct(negatives, 10),
            "p50": _pct(negatives, 50),
            "p90": _pct(negatives, 90),
        },
    }
    return {
        "val_precision_at_0.5": true_positive
        / max(true_positive + false_positive, 1),
        "val_recall_at_0.5": true_positive
        / max(true_positive + false_negative, 1),
        "val_positive_rate": float(y_val.mean()),
        "val_positive_score_p50": _pct(positives, 50),
        "val_negative_score_p95": _pct(negatives, 95),
        "val_score_distribution": distribution,
    }


def _predict(model, X, G, device, batch: int = 1024) -> np.ndarray:
    """Return sigmoid probabilities for one feature matrix."""
    model.eval()
    scores = np.empty(len(X), np.float32)
    with torch.no_grad():
        for start in range(0, len(X), batch):
            logits = model(
                torch.tensor(X[start:start + batch], device=device),
                torch.tensor(
                    G[start:start + batch], device=device,
                    dtype=torch.float32,
                ),
            )
            scores[start:start + batch] = logits.cpu().numpy()
    return 1.0 / (1.0 + np.exp(-scores))


def _arg(args, name, default):
    return getattr(args, name, default)


def _finetune_path(args) -> str | None:
    raw = _arg(args, "finetune", None)
    if raw is None:
        return None
    text = os.path.expanduser(str(raw).strip())
    return text or None


def _load_finetune_checkpoint(path: str) -> dict:
    """Load and validate an existing classifier checkpoint for fine-tuning."""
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
            "classifier training checkpoint"
        )
    state_dict = checkpoint["state_dict"]
    meta = checkpoint.get("meta")
    if not isinstance(meta, dict):
        meta = {}
    if meta.get("geo_dim") is not None:
        try:
            meta_geo_dim = int(meta["geo_dim"])
        except (TypeError, ValueError):
            meta_geo_dim = None
        if meta_geo_dim is not None and meta_geo_dim != GEO_DIM:
            raise ValueError(
                f"fine-tune checkpoint {path} uses geo_dim={meta_geo_dim}, "
                f"expected {GEO_DIM}"
            )
    if meta.get("patch") is not None:
        try:
            meta_patch = int(meta["patch"])
        except (TypeError, ValueError):
            meta_patch = None
        if meta_patch is not None and meta_patch != PATCH:
            raise ValueError(
                f"fine-tune checkpoint {path} uses patch={meta_patch}, "
                f"expected {PATCH}"
            )

    probe = CandidateNet(GEO_DIM)
    try:
        probe.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"fine-tune checkpoint {path} is incompatible with the "
            f"candidate classifier: {exc}"
        ) from exc

    geo_mean = geo_std = None
    if checkpoint.get("geo_mean") is not None and checkpoint.get("geo_std") is not None:
        try:
            geo_mean = np.asarray(
                checkpoint["geo_mean"], dtype=np.float32
            ).reshape(-1)
            geo_std = np.asarray(
                checkpoint["geo_std"], dtype=np.float32
            ).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"fine-tune checkpoint {path} has invalid geometry "
                "normalisation arrays"
            ) from exc
        if geo_mean.shape != (GEO_DIM,) or geo_std.shape != (GEO_DIM,):
            raise ValueError(
                f"fine-tune checkpoint {path} geometry normalisation has "
                f"shape {geo_mean.shape}/{geo_std.shape}; expected "
                f"({GEO_DIM},)"
            )
        if not np.all(np.isfinite(geo_mean)) or not np.all(
            np.isfinite(geo_std)
        ) or not np.all(geo_std > 0):
            raise ValueError(
                f"fine-tune checkpoint {path} geometry normalisation must "
                "be finite with positive std"
            )
    return {
        "path": path,
        "state_dict": state_dict,
        "meta": meta,
        "geo_mean": geo_mean,
        "geo_std": geo_std,
    }


# ----------------------------------------------------------------------
# Unified dataset-aware job
# ----------------------------------------------------------------------
def _run_summary(args, data, selection, epochs, batch, lr, wd, seed, device,
                 checkpoint_name) -> dict:
    return {
        "model": "classifier",
        "data": data.data_dir,
        "data_mode": data.mode,
        "validation_mode": data.validation_mode,
        "data_root": _arg(args, "data_root", "."),
        "out": _arg(args, "out", None),
        "checkpoint": checkpoint_name,
        "finetune": _finetune_path(args),
        "view": _arg(args, "view", None),
        "views": selection["views"],
        "fit_selection": selection["fit_selection"],
        "val_selection": selection["val_selection"],
        "fit_fish": selection["fit_fish"],
        "val_fish": selection["val_fish"],
        "fit_frames": list(selection["fit_keys"]),
        "val_frames": list(selection["val_keys"]),
        "n_fit_frames": len(selection["fit_keys"]),
        "n_val_frames": len(selection["val_keys"]),
        "epochs": int(epochs),
        "batch": int(batch),
        "lr": float(lr),
        "weight_decay": float(wd),
        "seed": int(seed),
        "device": device,
        "positive_iou": POSITIVE_IOU,
        "loss": "bce",
    }


def _finish_before_training(runner, data, selection, device, model, config,
                            checkpoint, checkpoint_name, started, reason,
                            geo_stats=None):
    """A stop during feature construction still leaves a coherent run."""
    runner.log(
        "stop requested during feature construction; saving the initial "
        "classifier checkpoint and the run metadata"
    )
    saved = None
    try:
        meta = _checkpoint_meta(
            data, selection, config["epochs"], config["batch"],
            config["lr"], config["weight_decay"], config["seed"], {},
            status="stopped", finetune=config.get("finetune"),
        )
        if geo_stats is None:
            geo_mean = np.zeros(GEO_DIM, np.float32)
            geo_std = np.ones(GEO_DIM, np.float32)
        else:
            geo_mean, geo_std = geo_stats
        _save_checkpoint(
            checkpoint, model, geo_mean, geo_std, meta,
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

    elapsed = time.time() - started
    metrics = {}
    config = dict(config)
    config.update(
        status="stopped",
        stopped=True,
        metrics=metrics,
        train_seconds=elapsed,
        checkpoint_path=saved,
    )
    runner.write_json("run_config.json", config)
    meta = dict(config)
    meta.update(
        model="classifier",
        epochs_completed=0,
        history=[],
        n_fit_proposals=0,
        n_val_proposals=0,
    )
    runner.write_json("train_meta.json", meta)
    runner.phase("done")
    runner.done(
        status="stopped",
        epochs=0,
        checkpoint=saved,
        train_seconds=elapsed,
        reason=reason,
    )
    return meta


def _select_frames(args, data) -> dict:
    """Resolve the unified classifier fit/validation selection from arguments."""
    return select_training_frames(
        data,
        view=_arg(args, "view", None),
        fit_fish=_parse_fish(_arg(args, "fit_fish", None)),
        val_fish=_parse_fish(_arg(args, "val_fish", None)),
        fit_limit=int(_arg(args, "fit_limit", 0) or 0),
        val_limit=int(_arg(args, "val_limit", 0) or 0),
        seed=int(_arg(args, "seed", 0)),
    )


def _train(args, data, selection, runner: JobRunner,
           finetune_ckpt: dict | None = None):
    seed = int(_arg(args, "seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _resolve_device(_arg(args, "device", "auto"))
    epochs = int(_arg(args, "epochs", None) or 4)
    batch = int(_arg(args, "batch", None) or 512)
    raw_lr = _arg(args, "lr", None)
    lr = 2e-3 if raw_lr is None else float(raw_lr)
    raw_wd = _arg(args, "wd", None)
    wd = 1e-4 if raw_wd is None else float(raw_wd)
    data_root = _arg(args, "data_root", ".") or "."
    image_loader = _arg(args, "image_loader", None)

    fit_keys = selection["fit_keys"]
    val_keys = selection["val_keys"]
    finetune = _finetune_path(args)
    if finetune and finetune_ckpt is None:
        finetune_ckpt = _load_finetune_checkpoint(finetune)
    checkpoint_name = validate_artifact_name(
        _arg(args, "checkpoint", None) or DEFAULT_CHECKPOINT
    )
    # Registering before any write lets --overwrite remove a previous custom
    # checkpoint as well as the known run artifacts.
    checkpoint = runner.register_artifact(checkpoint_name)
    started = time.time()

    config = _run_summary(
        args, data, selection, epochs, batch, lr, wd, seed, device,
        checkpoint_name,
    )
    config["out"] = runner.out_dir
    runner.write_json("run_config.json", config)
    runner.phase("start")
    runner.emit(
        "start",
        model="classifier",
        data=data.data_dir,
        mode=data.mode,
        validation_mode=data.validation_mode,
        epochs=epochs,
        device=device,
        fit_frames=len(fit_keys),
        val_frames=len(val_keys),
        finetune=finetune,
    )
    runner.log(
        f"training classifier: data={data.data_dir} mode={data.mode} "
        f"validation={data.validation_mode} "
        f"fit={len(fit_keys)} frames val={len(val_keys)} frames "
        f"epochs={epochs} device={device}"
        + (f" finetune={finetune}" if finetune else "")
    )

    model = CandidateNet(GEO_DIM).to(device)
    finetune_report = None
    if finetune_ckpt is not None:
        model.load_state_dict(finetune_ckpt["state_dict"], strict=True)
        finetune_report = {
            "source": finetune_ckpt["path"],
            "loaded": len(finetune_ckpt["state_dict"]),
            "total": len(model.state_dict()),
            "geo_stats_reused": finetune_ckpt.get("geo_mean") is not None,
        }
        runner.log(f"fine-tune init <- {finetune_ckpt['path']}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    runner.phase("features")
    feature_started = time.time()
    try:
        X_fit, G_fit, y_fit, _iou_fit, _idx_fit = build_features(
            fit_keys,
            data=data,
            data_root=data_root,
            progress=lambda current, total, message: runner.progress(
                current, total, message=message, split="fit"
            ),
            stop=runner.stop_requested,
            image_loader=image_loader,
        )
        X_val, G_val, y_val, _iou_val, _frame_val = build_features(
            val_keys,
            data=data,
            data_root=data_root,
            progress=lambda current, total, message: runner.progress(
                current, total, message=message, split="val"
            ),
            stop=runner.stop_requested,
            image_loader=image_loader,
        )
    except FeatureStopped:
        runner.emit(
            "features",
            current=0,
            total=len(fit_keys) + len(val_keys),
            status="stopped",
            message="stop requested during feature construction",
        )
        geo_stats = None
        if finetune_ckpt is not None and finetune_ckpt.get("geo_mean") is not None:
            geo_stats = (finetune_ckpt["geo_mean"], finetune_ckpt["geo_std"])
        return _finish_before_training(
            runner, data, selection, device, model, config, checkpoint,
            checkpoint_name, started, "stop_before_training", geo_stats,
        )
    feature_seconds = time.time() - feature_started
    runner.emit(
        "features",
        current=len(fit_keys) + len(val_keys),
        total=len(fit_keys) + len(val_keys),
        fit_frames=len(fit_keys),
        val_frames=len(val_keys),
        fit_proposals=int(len(X_fit)),
        val_proposals=int(len(X_val)),
        message=(
            f"features fit {len(X_fit)} proposals / val {len(X_val)} "
            f"proposals"
        ),
    )
    runner.log(
        f"features: fit {tuple(X_fit.shape)} / val {tuple(X_val.shape)} "
        f"in {feature_seconds:.1f}s"
    )

    if finetune_ckpt is not None and finetune_ckpt.get("geo_mean") is not None:
        geo_mean = finetune_ckpt["geo_mean"]
        geo_std = finetune_ckpt["geo_std"]
    else:
        geo_mean = G_fit.mean(0)
        geo_std = G_fit.std(0) + 1e-6
    G_fit = (G_fit - geo_mean) / geo_std
    G_val = (G_val - geo_mean) / geo_std

    X_fit_t = torch.tensor(X_fit, device=device)
    G_fit_t = torch.tensor(G_fit, device=device, dtype=torch.float32)
    y_fit_t = torch.tensor(y_fit, device=device)
    positives = float(y_fit.sum())
    negatives = float(len(y_fit) - positives)
    positive_weight = torch.tensor(
        [negatives / max(positives, 1.0)], device=device
    )

    runner.phase("train")
    runner.emit("phase", message="training phase")
    history = []
    metrics: dict = {}
    stopped = False
    checkpoint_saved = False
    last_epoch = 0
    train_started = time.time()
    for epoch in range(epochs):
        if runner.stop_requested():
            stopped = True
            runner.log(f"stop requested before epoch {epoch + 1}")
            break
        runner.phase("train")
        model.train()
        permutation = torch.randperm(len(X_fit), device=device)
        total = 0.0
        seen = 0
        interrupted = False
        for start in range(0, len(X_fit), batch):
            if runner.stop_requested():
                stopped = True
                interrupted = True
                runner.log(
                    f"stop requested during epoch {epoch + 1} "
                    f"after {seen} proposal(s)"
                )
                break
            index = permutation[start:start + batch]
            optimizer.zero_grad()
            logits = model(X_fit_t[index], G_fit_t[index])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y_fit_t[index], pos_weight=positive_weight
            )
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
            seen += len(index)
        average_loss = total / max(seen, 1)
        last_epoch = epoch + 1
        runner.progress(
            epoch + 1,
            epochs,
            type="epoch",
            loss=average_loss,
            message=f"epoch {epoch + 1} loss {average_loss:.4f}",
        )
        runner.log(f"  ep {epoch + 1:3d} loss {average_loss:.4f}")

        epoch_metrics = None
        if not interrupted:
            runner.phase("validation")
            probabilities = _predict(model, X_val, G_val, device)
            epoch_metrics = _validation_metrics(y_val, probabilities)
            metrics = epoch_metrics
            runner.emit(
                "validation",
                current=epoch + 1,
                total=epochs,
                **epoch_metrics,
                message=(
                    f"val precision "
                    f"{epoch_metrics['val_precision_at_0.5']:.3f} recall "
                    f"{epoch_metrics['val_recall_at_0.5']:.3f} pos rate "
                    f"{epoch_metrics['val_positive_rate']:.4f}"
                ),
            )
            runner.log(
                f"    val precision "
                f"{epoch_metrics['val_precision_at_0.5']:.3f} recall "
                f"{epoch_metrics['val_recall_at_0.5']:.3f} pos rate "
                f"{epoch_metrics['val_positive_rate']:.4f}"
            )
            _save_checkpoint(
                checkpoint, model, geo_mean, geo_std,
                _checkpoint_meta(
                    data, selection, epochs, batch, lr, wd, seed, metrics,
                    finetune=finetune,
                ),
            )
            checkpoint_saved = True
            runner.phase("save")
            runner.emit(
                "save",
                checkpoint=checkpoint,
                epoch=epoch + 1,
                reason="epoch",
            )

        history.append(
            {
                "epoch": epoch + 1,
                "loss": average_loss,
                "proposals": seen,
                "metrics": epoch_metrics,
            }
        )
        if runner.stop_requested():
            stopped = True
            runner.log("stop requested; ending training early")
            break

    if not checkpoint_saved:
        reason = "stopped" if stopped else "final"
        _save_checkpoint(
            checkpoint, model, geo_mean, geo_std,
            _checkpoint_meta(
                data, selection, epochs, batch, lr, wd, seed, metrics,
                status="stopped" if stopped else "completed",
                finetune=finetune,
            ),
        )
        checkpoint_saved = True
        runner.phase("save")
        runner.emit(
            "save",
            checkpoint=checkpoint,
            epoch=last_epoch,
            reason=reason,
        )
    elif stopped:
        # A checkpoint was already written during the last epoch (the stop was
        # requested after validation).  Re-save it so the checkpoint metadata
        # records the same stopped state as train_meta.json, without changing
        # the weights.
        _save_checkpoint(
            checkpoint, model, geo_mean, geo_std,
            _checkpoint_meta(
                data, selection, epochs, batch, lr, wd, seed, metrics,
                status="stopped", finetune=finetune,
            ),
        )
        runner.phase("save")
        runner.emit(
            "save",
            checkpoint=checkpoint,
            epoch=last_epoch,
            reason="stopped",
        )

    train_seconds = time.time() - train_started
    elapsed = time.time() - started
    status = "stopped" if stopped else "completed"
    metrics = dict(metrics)
    metrics.update(
        fit_frames=len(fit_keys),
        val_frames=len(val_keys),
        fit_proposals=int(len(X_fit)),
        val_proposals=int(len(X_val)),
        fit_positive_rate=float(y_fit.mean()),
        fit_seconds=feature_seconds,
        train_seconds=train_seconds,
        total_seconds=elapsed,
        epochs_completed=len(history),
        seed=seed,
    )
    config = dict(config)
    config.update(
        status=status,
        stopped=bool(stopped),
        metrics=metrics,
        history=history,
        train_seconds=elapsed,
        feature_seconds=feature_seconds,
        checkpoint_path=checkpoint,
        finetune_report=finetune_report,
    )
    runner.write_json("run_config.json", config)
    meta = {
        "status": status,
        "stopped": bool(stopped),
        "model": "classifier",
        "data": data.data_dir,
        "data_mode": data.mode,
        "validation_mode": data.validation_mode,
        "finetune": finetune,
        "finetune_report": finetune_report,
        "views": selection["views"],
        "fit_selection": selection["fit_selection"],
        "val_selection": selection["val_selection"],
        "fit_fish": selection["fit_fish"],
        "val_fish": selection["val_fish"],
        "fit_frames": list(fit_keys),
        "val_frames": list(val_keys),
        "n_fit_frames": len(fit_keys),
        "n_val_frames": len(val_keys),
        "n_fit_proposals": int(len(X_fit)),
        "n_val_proposals": int(len(X_val)),
        "epochs": epochs,
        "epochs_completed": len(history),
        "batch": batch,
        "lr": lr,
        "weight_decay": wd,
        "seed": seed,
        "device": device,
        "checkpoint": checkpoint,
        "positive_iou": POSITIVE_IOU,
        "metrics": metrics,
        "history": history,
        "feature_seconds": feature_seconds,
        "train_seconds": train_seconds,
        "total_seconds": elapsed,
    }
    runner.write_json("train_meta.json", meta)
    runner.phase("done")
    runner.done(
        status=status,
        epochs=len(history),
        checkpoint=checkpoint,
        train_seconds=elapsed,
        metrics=metrics,
    )
    runner.log(
        f"done ({status}) in {elapsed / 60:.2f} min -> {checkpoint}"
    )
    return meta


def _train_unified(args):
    data_dir = _arg(args, "data", None)
    if not data_dir:
        raise ValueError("a training source is required (--data DIR)")
    data = resolve_training_data(
        data_dir,
        _arg(args, "data_root", "."),
        view=_arg(args, "view", None),
    )
    explicit_checkpoint = _arg(args, "checkpoint", None)
    if explicit_checkpoint is not None:
        # Reject path escapes before touching the run directory.
        validate_artifact_name(explicit_checkpoint)
    # Resolve and validate the frame selection and any fine-tune checkpoint
    # before creating the run directory: a missing validation split or an
    # incompatible checkpoint must fail without leaving events.jsonl/train.log
    # behind and forcing --overwrite on retry.
    selection = _select_frames(args, data)
    finetune = _finetune_path(args)
    finetune_ckpt = None
    if finetune:
        finetune_ckpt = _load_finetune_checkpoint(finetune)
    runner = JobRunner(
        _arg(args, "out", None),
        overwrite=bool(_arg(args, "overwrite", False)),
        event_callback=_arg(args, "event_callback", None),
    )
    try:
        return _train(args, data, selection, runner, finetune_ckpt)
    finally:
        runner.close()


def train(args):
    """Dispatch to the unified job (``data``) or the legacy recipe."""
    if _arg(args, "data", None):
        return _train_unified(args)
    if _arg(args, "manifest_dir", None):
        return train_legacy(args)
    raise ValueError("a training source is required (--data DIR)")


# ----------------------------------------------------------------------
# Legacy recipe (kept for python -m fish_landmarks.training.candidate)
# ----------------------------------------------------------------------
def _select_keys(split, gt, fish, limit: int, seed: int) -> list[str]:
    keys = [
        key
        for key in split
        if split[key]["split"] == "train"
        and split[key]["fish_id"] in fish
        and key in gt
    ]
    if not keys:
        raise RuntimeError(
            f"no train frames for fish {sorted(fish)} in the manifest"
        )
    rng = np.random.default_rng(seed)
    keys = sorted(keys)
    size = min(limit, len(keys)) if limit else len(keys)
    return list(rng.choice(keys, size=size, replace=False))


def train_legacy(args):
    """Run the original manifest recipe and return metrics."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    frames, split, gt = _load_manifest(args.manifest_dir)
    fit_fish = _parse_fish(args.fit_fish) or set()
    val_fish = _parse_fish(args.val_fish) or set()
    fit_keys = _select_keys(split, gt, fit_fish, args.fit_limit, args.seed)
    val_keys = _select_keys(split, gt, val_fish, args.val_limit, args.seed)
    print(
        f"fit {len(fit_keys)} frames / val {len(val_keys)} frames "
        f"(train split only)",
        flush=True,
    )

    started = time.time()
    X_fit, G_fit, y_fit, _iou_fit, _idx_fit = build_features(
        fit_keys, frames, split, gt, data_root=args.data_root
    )
    X_val, G_val, y_val, _iou_val, _frame_val = build_features(
        val_keys, frames, split, gt, data_root=args.data_root
    )
    print(
        f"features {X_fit.shape} / {X_val.shape} "
        f"in {time.time() - started:.0f}s",
        flush=True,
    )

    geo_mean = G_fit.mean(0)
    geo_std = G_fit.std(0) + 1e-6
    G_fit = (G_fit - geo_mean) / geo_std
    G_val = (G_val - geo_mean) / geo_std

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CandidateNet(GEO_DIM).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd
    )
    positives = y_fit.sum()
    negatives = len(y_fit) - positives
    positive_weight = torch.tensor(
        [negatives / max(positives, 1.0)], device=device
    )

    X_fit_t = torch.tensor(X_fit, device=device)
    G_fit_t = torch.tensor(G_fit, device=device, dtype=torch.float32)
    y_fit_t = torch.tensor(y_fit, device=device)
    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(X_fit), device=device)
        total = 0.0
        for start in range(0, len(X_fit), args.batch):
            index = permutation[start:start + args.batch]
            optimizer.zero_grad()
            logits = model(X_fit_t[index], G_fit_t[index])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y_fit_t[index], pos_weight=positive_weight
            )
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        print(f"epoch {epoch} loss {total / len(X_fit):.4f}", flush=True)

    probabilities = _predict(model, X_val, G_val, device)
    metrics = _validation_metrics(y_val, probabilities)
    metrics.update(
        {
            "fit_frames": len(fit_keys),
            "val_frames": len(val_keys),
            "fit_proposals": int(len(X_fit)),
            "val_proposals": int(len(X_val)),
            "fit_positive_rate": float(y_fit.mean()),
            "fit_seconds": time.time() - started,
            "seed": args.seed,
        }
    )
    print(
        f"val precision {metrics['val_precision_at_0.5']:.3f} "
        f"recall {metrics['val_recall_at_0.5']:.3f} "
        f"pos rate {metrics['val_positive_rate']:.4f} "
        f"score pos p50 {metrics['val_positive_score_p50']} "
        f"neg p95 {metrics['val_negative_score_p95']}",
        flush=True,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "geo_mean": geo_mean,
            "geo_std": geo_std,
            "meta": {
                "geo_dim": GEO_DIM,
                "patch": PATCH,
                "view_box": {key: list(value) for key, value in VIEW_BOX.items()},
                "train_split": (
                    f"train fish {sorted(fit_fish)} ({len(fit_keys)} frames)"
                ),
                "val_split": (
                    f"train fish {sorted(val_fish)} ({len(val_keys)} frames)"
                ),
                "score": "raw logit; sigmoid for --min-fish-score",
                "epochs": args.epochs,
                "batch": args.batch,
                "lr": args.lr,
                "weight_decay": args.wd,
                "seed": args.seed,
                "manifest_dir": os.path.abspath(args.manifest_dir),
                "metrics": metrics,
            },
        },
        args.out,
    )
    meta_path = os.path.splitext(args.out)[0] + "_train_meta.json"
    with open(meta_path, "w") as fh:
        json.dump(metrics, fh, indent=1)
    print(f"wrote {args.out} and {meta_path}", flush=True)
    return metrics


# ----------------------------------------------------------------------
# Legacy CLI parser / entry point
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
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
        "--out", default="runs/candidate/fish_candidate_clf.pt",
        help="output checkpoint path",
    )
    parser.add_argument(
        "--fit-limit", type=int, default=350,
        help="random train frames used for fitting (0 = all)",
    )
    parser.add_argument(
        "--val-limit", type=int, default=150,
        help="random train frames used for validation (0 = all)",
    )
    parser.add_argument(
        "--fit-fish", default=",".join(sorted(FIT_FISH)),
        help="comma-separated train fish for fitting",
    )
    parser.add_argument(
        "--val-fish", default=",".join(sorted(VAL_FISH)),
        help="comma-separated train fish for the fish-grouped validation",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="auto",
        help="'auto', 'cuda', 'cuda:0' or 'cpu'",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return train_legacy(args)


if __name__ == "__main__":
    main()
