"""Dataset, crop-cache and augmentation helpers for model training.

The manifests and crop geometry match the shipped models: a square crop around
the ground-truth landmark bounding box plus a 20 % margin, resized to 384 px.
Training uses only ``split == "train"`` rows; the holdout is never loaded by
either training script.
"""

from __future__ import annotations

import csv
import json
import os

import cv2
import numpy as np

from .. import heatmaps as H
from ..loader import load_frame_rgb

__all__ = [
    "LANDMARK_COUNT",
    "VIEW_NAME",
    "DEFAULT_CROP_SIZE",
    "DEFAULT_MARGIN",
    "read_csv",
    "load_manifest",
    "load_label_audit",
    "build_crop_cache",
    "load_crop_cache",
    "load_frame",
    "val_split",
    "CropDataset",
    "make_targets",
]

LANDMARK_COUNT = {"f": 14, "s": 9}
VIEW_NAME = {"f": "frontal", "s": "sagittal"}
DEFAULT_CROP_SIZE = H.DEFAULT_CROP_SIZE
DEFAULT_MARGIN = H.DEFAULT_MARGIN


def read_csv(path: str) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_manifest(manifest_dir: str):
    """Load ``frames.csv``, ``split.csv`` and ``landmarks.csv``.

    Returns ``(frames, split, gt)`` where ``frames``/``split`` are keyed by the
    stable ``<lif-path>#<frame-index>`` key and ``gt`` maps a frame key to the
    sorted ``(x, y)`` landmark list.
    """
    frames = {
        r["frame_key"]: r
        for r in read_csv(os.path.join(manifest_dir, "frames.csv"))
    }
    split = {
        r["frame_key"]: r
        for r in read_csv(os.path.join(manifest_dir, "split.csv"))
    }
    gt: dict[str, list[tuple[float, float]]] = {}
    for row in read_csv(os.path.join(manifest_dir, "landmarks.csv")):
        if row["status"] != "usable":
            continue
        gt.setdefault(row["frame_key"], []).append(
            (int(row["landmark_index"]), float(row["x"]), float(row["y"]))
        )
    gt = {
        key: [(x, y) for _, x, y in sorted(points)]
        for key, points in gt.items()
    }
    return frames, split, gt


def load_label_audit(path: str | None) -> dict[str, dict]:
    """Load ``label_audit.csv`` if present, else return an empty map."""
    if not path:
        return {}
    if not os.path.exists(path):
        raise FileNotFoundError(f"label audit not found: {path}")
    return {r["frame_key"]: r for r in read_csv(path)}


def load_frame(frame: dict, data_root: str = ".") -> np.ndarray:
    """Load one manifest frame as an ``(H, W, 3)`` RGB array."""
    return load_frame_rgb(
        os.path.join(data_root, frame["source_lif"]),
        frame["frame_name"],
        projection=frame["projection"] or None,
        flip_x=frame["flip_x"] == "True",
    )


def _cache_paths(cache_dir: str, view: str, crop_size: int):
    run_dir = os.path.join(cache_dir, VIEW_NAME[view])
    os.makedirs(run_dir, exist_ok=True)
    suffix = "" if crop_size == DEFAULT_CROP_SIZE else f"_c{crop_size}"
    return (
        run_dir,
        os.path.join(run_dir, f"crops{suffix}.npy"),
        os.path.join(run_dir, f"meta{suffix}.json"),
    )


def build_crop_cache(
    manifest_dir: str,
    cache_dir: str,
    view: str,
    data_root: str = ".",
    *,
    force: bool = False,
    crop_size: int = DEFAULT_CROP_SIZE,
    margin: float = DEFAULT_MARGIN,
    label_audit: str | None = None,
):
    """Build the uint8 oracle-crop cache for one view.

    Mirrored annotation exports are repaired (``x -> W - x``) when
    ``label_audit.csv`` flags them, except for rows the manifest already marks
    ``label_quality == "mirror_fixed"`` or the loader already flips.  The audit's
    ``bad`` flag is stored per crop so training can drop mis-registered labels.
    """
    if view not in LANDMARK_COUNT:
        raise ValueError(f"unknown view {view!r}; expected 'f' or 's'")
    if crop_size % 32:
        raise ValueError("crop_size must be a multiple of 32 for HRNet fusion")

    _run_dir, crops_path, meta_path = _cache_paths(cache_dir, view, crop_size)
    if os.path.exists(crops_path) and os.path.exists(meta_path) and not force:
        return _run_dir

    frames, split, gt = load_manifest(manifest_dir)
    audit = load_label_audit(label_audit)
    keys = sorted(
        key
        for key in split
        if split[key]["view"] == view
        and key in gt
        and frames[key]["status"] == "usable"
    )
    if not keys:
        raise RuntimeError(f"no usable {VIEW_NAME[view]} frames in {manifest_dir}")

    n = len(keys)
    crops = np.lib.format.open_memmap(
        crops_path, mode="w+", dtype=np.uint8,
        shape=(n, crop_size, crop_size, 3),
    )
    meta = []
    n_mirror = 0
    try:
        for i, key in enumerate(keys):
            frame = frames[key]
            rgb = load_frame(frame, data_root)
            points = np.asarray(gt[key], dtype=np.float32)
            audit_row = audit.get(key)
            mirrored = (
                audit_row is not None
                and audit_row.get("mirror") == "1"
                and frame.get("label_quality") != "mirror_fixed"
                and frame.get("flip_x") != "True"
            )
            if mirrored:
                points = np.c_[rgb.shape[1] - points[:, 0], points[:, 1]]
                n_mirror += 1

            left, top, side = H.crop_box(points, margin=margin)
            matrix = H.crop_matrix(left, top, side, size=crop_size)
            crops[i] = H.extract_crop(
                rgb, left, top, side, size=crop_size
            )
            points_crop = H.apply_matrix(matrix, points)
            meta.append(
                {
                    "index": i,
                    "frame_key": key,
                    "fish_id": split[key]["fish_id"],
                    "split": split[key]["split"],
                    "batch": frame.get("batch", ""),
                    "stage": frame.get("stage", ""),
                    "left": float(left),
                    "top": float(top),
                    "side": float(side),
                    "mirrored": bool(mirrored),
                    "bad": bool(
                        audit_row is not None and audit_row.get("bad") == "1"
                    ),
                    "score": (
                        float(audit_row["best_score"])
                        if audit_row is not None
                        else None
                    ),
                    "points_crop": np.asarray(
                        points_crop, dtype=np.float64
                    ).tolist(),
                }
            )
            if (i + 1) % 100 == 0:
                print(f"  {view}: {i + 1}/{n}", flush=True)
    finally:
        crops.flush()
        del crops

    with open(meta_path, "w") as fh:
        json.dump(
            {
                "view": view,
                "crop_size": crop_size,
                "margin": margin,
                "n_mirrored": n_mirror,
                "items": meta,
            },
            fh,
        )
    return _run_dir


def load_crop_cache(cache_dir: str, view: str,
                    crop_size: int = DEFAULT_CROP_SIZE):
    _run_dir, crops_path, meta_path = _cache_paths(cache_dir, view, crop_size)
    if not os.path.exists(crops_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"crop cache missing for view {view!r}; build it first"
        )
    crops = np.load(crops_path, mmap_mode="r")
    with open(meta_path) as fh:
        meta = json.load(fh)
    return crops, meta["items"]


def val_split(items, frac: float = 0.13) -> set[str]:
    """Whole-fish validation carve-out from the train split.

    The holdout split is never touched.  Fish are taken largest-first so the
    validation fraction is as close to ``frac`` as whole fish allow.
    """
    fish: dict[str, int] = {}
    for item in items:
        if item["split"] == "train":
            fish[item["fish_id"]] = fish.get(item["fish_id"], 0) + 1
    total = sum(fish.values())
    chosen: list[str] = []
    for fish_id, _count in sorted(fish.items(), key=lambda kv: -kv[1]):
        if sum(fish[f] for f in chosen) / max(total, 1) >= frac:
            break
        chosen.append(fish_id)
    return set(chosen)


class CropDataset:
    """Oracle crops with the geometric/photometric augmentation used to ship.

    Horizontal flips are deliberately not used: the landmark set is ordered
    left/right and the corpus has a consistent head orientation.
    """

    def __init__(self, crops, items, k: int, train: bool,
                 size: int = DEFAULT_CROP_SIZE, aug: str = "full"):
        self.crops = crops
        self.items = items
        self.k = k
        self.train = train
        self.size = size
        self.aug = aug
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        image = self.crops[item["index"]].astype(np.float32)
        points = np.asarray(item["points_crop"], dtype=np.float32)
        if self.train:
            image, points = self._augment(image, points)
        image = H.normalize(image)
        return image.transpose(2, 0, 1).copy(), points

    def _augment(self, image: np.ndarray, points: np.ndarray):
        height, width = image.shape[:2]
        rng = self.rng
        if self.aug == "light":
            angle = rng.uniform(-6.0, 6.0)
            scale = rng.uniform(0.94, 1.06)
            tx = rng.uniform(-0.03, 0.03) * width
            ty = rng.uniform(-0.03, 0.03) * height
        else:
            # Full preset: full-circle in-plane rotation.
            angle = rng.uniform(-180.0, 180.0)
            scale = rng.uniform(0.88, 1.14)
            tx = rng.uniform(-0.08, 0.08) * width
            ty = rng.uniform(-0.08, 0.08) * height

        center = np.array([width / 2.0, height / 2.0], np.float32)
        rotation = cv2.getRotationMatrix2D(
            (float(center[0]), float(center[1])), angle, 1.0
        )
        affine = np.eye(3, dtype=np.float32)
        affine[:2] = rotation
        affine = affine @ np.array(
            [[scale, 0, 0], [0, scale, 0], [0, 0, 1]], np.float32
        )
        affine[0, 2] += tx
        affine[1, 2] += ty
        image = cv2.warpAffine(
            image, affine[:2], (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )
        points = H.apply_matrix(affine, points)

        # Photometric drift: gain/bias/gamma, then mild noise and blur.
        gain = rng.uniform(0.85, 1.15)
        bias = rng.uniform(-8.0, 8.0)
        gamma = rng.uniform(0.85, 1.18)
        image = np.clip(image, 0, 255) / 255.0
        image = np.clip(image * gain + bias / 255.0, 0, 1) ** gamma * 255.0
        if rng.random() < 0.5:
            image += rng.normal(0.0, 4.0, image.shape).astype(np.float32)
        if rng.random() < 0.25:
            image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.0))
        return np.clip(image, 0, 255), points


def make_targets(points: np.ndarray, k: int, size: int, stride: int,
                 sigma: float) -> np.ndarray:
    """Vectorised Gaussian heatmap targets for a batch of ``(B, K, 2)``."""
    out_size = size // stride
    out = np.zeros((len(points), k, out_size, out_size), np.float32)
    yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32)
    for b in range(len(points)):
        for c in range(k):
            px = points[b, c, 0] / stride
            py = points[b, c, 1] / stride
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            out[b, c] = np.exp(-d2 / (2.0 * sigma ** 2))
    return out
