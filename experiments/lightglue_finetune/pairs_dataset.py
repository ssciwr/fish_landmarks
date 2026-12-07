"""Real same-fish / same-view pairs for glue-factory LightGlue fine-tuning.

Each item is a pair of 512x512 fish-centred crops from the train split with a
homography estimated from the exact ordered landmark correspondences.  The
standard ``homography_matcher`` then derives keypoint matches from that H.

The dataset keeps the holdout fish out by construction: it reads the same
``split.csv`` and only admits rows labelled ``train``.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gluefactory.datasets.base_dataset import BaseDataset  # noqa: E402

SCRATCH = ROOT / ".scratch" / "fish-landmark-detection"
DATA = SCRATCH / "data"
CROP_ROOT = SCRATCH / "experiments" / "lightglue_finetune" / "homography_data" / "images"
CROP_PX = 512
MARGIN = 0.25


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def frame_hash(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def crop_geometry(xy: np.ndarray, width: int, height: int, size: int = CROP_PX, margin: float = MARGIN):
    """Match ``export_crops.square_crop`` and return (left, top, side, scale)."""
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half = max(x1 - x0, y1 - y0) * (0.5 + margin)
    half = max(half, 24.0)
    left = int(round(cx - half))
    top = int(round(cy - half))
    side = int(round(2 * half))
    left = max(0, min(left, width - side)) if side <= width else 0
    top = max(0, min(top, height - side)) if side <= height else 0
    scale = size / float(side)
    return left, top, side, scale


def to_crop(xy: np.ndarray, geom) -> np.ndarray:
    left, top, _, scale = geom
    return (xy - np.array([left, top])) * scale


class FishPairs(BaseDataset):
    default_conf = {
        "data_dir": str(DATA),
        "crop_root": str(CROP_ROOT),
        "crop_px": CROP_PX,
        "pairs_per_frame": 6,
        "cross_stage_per_frame": 2,
        "max_pairs": 6000,
        "val_fraction": 0.1,
        "seed": 0,
        "train_batch_size": 8,
        "val_batch_size": 4,
        "batch_size": 8,
        "num_workers": 4,
        "prefetch_factor": 2,
        "shuffle_training": True,
        "photometric": {"p": 0.75},
    }

    def _init(self, conf):
        self.data_dir = Path(conf.data_dir)
        self.crop_root = Path(conf.crop_root)
        self.crop_px = int(conf.crop_px)
        self.frames = {r["frame_key"]: r for r in read_csv(self.data_dir / "frames.csv")}
        self.split = {r["frame_key"]: r for r in read_csv(self.data_dir / "split.csv")}
        self.gt: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
        for r in read_csv(self.data_dir / "landmarks.csv"):
            if r["status"] == "usable":
                self.gt[r["frame_key"]][int(r["landmark_index"])] = (float(r["x"]), float(r["y"]))

        self.keys = sorted(
            k for k, r in self.split.items()
            if r["split"] == "train" and len(self.gt.get(k, {})) > 0
        )
        self._build_pairs()
        self.images = {"train": [i for i in self.items if i["split"] == "train"],
                       "val": [i for i in self.items if i["split"] == "val"]}

    def _build_pairs(self):
        rng = random.Random(self.conf.seed)
        by_fish_stage = defaultdict(list)
        by_fish = defaultdict(list)
        for key in self.keys:
            r = self.split[key]
            by_fish_stage[(r["view"], r["fish_id"], r["stage"])].append(key)
            by_fish[(r["view"], r["fish_id"])].append(key)

        pairs = []
        seen = set()

        def add_pair(a, b):
            if a == b or (a, b) in seen or (b, a) in seen:
                return
            seen.add((a, b))
            pairs.append((a, b))

        for keys in by_fish_stage.values():
            if len(keys) < 2:
                continue
            for a in keys:
                others = [b for b in keys if b != a]
                for b in rng.sample(others, min(self.conf.pairs_per_frame, len(others))):
                    add_pair(a, b)

        for keys in by_fish.values():
            for a in keys:
                cross = [
                    b for b in keys
                    if b != a and self.split[b]["stage"] != self.split[a]["stage"]
                ]
                if cross:
                    for b in rng.sample(cross, min(self.conf.cross_stage_per_frame, len(cross))):
                        add_pair(a, b)

        rng.shuffle(pairs)
        pairs = pairs[: self.conf.max_pairs]

        items = []
        for a, b in pairs:
            H = self._pair_homography(a, b)
            if H is None:
                continue
            items.append({"a": a, "b": b, "H": H, "split": "train"})
        # deterministic frame-level-ish validation split over pairs
        n_val = max(1, int(round(self.conf.val_fraction * len(items))))
        for item in items[:n_val]:
            item["split"] = "val"
        self.items = items
        print(
            f"FishPairs: {len(items)} valid pairs ({n_val} val) from {len(self.keys)} frames",
            file=sys.stderr,
        )

    def _crop_xy(self, key: str):
        frame = self.frames[key]
        pts = self.gt[key]
        xy = np.asarray([pts[i] for i in sorted(pts)], dtype=np.float64)
        width = int(frame.get("width") or 1536)
        height = int(frame.get("height") or 1024)
        geom = crop_geometry(xy, width, height, self.crop_px)
        return to_crop(xy, geom), geom

    def _pair_homography(self, a: str, b: str):
        try:
            xy0, _ = self._crop_xy(a)
            xy1, _ = self._crop_xy(b)
        except Exception:
            return None
        if len(xy0) < 4:
            return None
        H, mask = cv2.findHomography(xy0, xy1, cv2.RANSAC, 3.0, maxIters=2000, confidence=0.999)
        if H is None or mask is None or int(mask.sum()) < 6:
            return None
        if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-9:
            return None
        return H.astype(np.float32)

    def get_dataset(self, split):
        assert split in ("train", "val")
        return _PairDataset(self, split)

    def __len__(self):
        return len(self.items)


class _PairDataset(torch.utils.data.Dataset):
    def __init__(self, parent: FishPairs, split: str):
        self.parent = parent
        self.items = parent.images[split]
        self.split = split

    def __len__(self):
        return len(self.items)

    def _load(self, key: str) -> np.ndarray:
        name = frame_hash(key) + ".png"
        img = np.asarray(Image.open(self.parent.crop_root / name).convert("RGB"), dtype=np.float32) / 255.0
        # photometric augmentation shared by train only
        if self.split == "train" and np.random.rand() < self.parent.conf.photometric.p:
            gamma = np.random.uniform(0.6, 1.4)
            img = np.clip(img ** gamma, 0, 1)
            gain = np.random.uniform(0.85, 1.15)
            bias = np.random.uniform(-0.08, 0.08)
            img = np.clip(img * gain + bias, 0, 1)
            if np.random.rand() < 0.2:
                img = img + np.random.normal(0, 0.01, img.shape)
                img = np.clip(img, 0, 1)
        return torch.as_tensor(img, dtype=torch.float32).permute(2, 0, 1)

    def __getitem__(self, idx):
        item = self.items[idx]
        img0 = self._load(item["a"])
        img1 = self._load(item["b"])
        return {
            "view0": {"image": img0, "image_size": torch.tensor([img0.shape[-1], img0.shape[-2]])},
            "view1": {"image": img1, "image_size": torch.tensor([img1.shape[-1], img1.shape[-2]])},
            "H_0to1": torch.as_tensor(item["H"], dtype=torch.float32),
            "name": f"{item['a']}--{item['b']}",
            "scene": f"{self.parent.split[item['a']]['view']}/{self.parent.split[item['a']]['fish_id']}",
            "idx": idx,
        }
