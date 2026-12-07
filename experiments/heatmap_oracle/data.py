"""Oracle-crop dataset for the direct heatmap ceiling experiment (ticket 28).

Crops are built from the GT landmark bounding box plus 20% margin, made square
and resized to 384x384.  The affine transform is stored per frame so predicted
crop coordinates can be mapped back to manifest pixels exactly.

Frames are cached as a uint8 memory map per view.  Training uses only
``split == train`` frames from ``data/split.csv``; the holdout is loaded solely
for evaluation.
"""

from __future__ import annotations

import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DATA = os.path.join(SCRATCH, "data")
OUT = os.path.join(SCRATCH, "experiments", "heatmap_oracle")

# Default crop size.  The value can be overridden per call (``crop_size=``
# arguments below) or globally with ``HEATMAP_CROP_SIZE``; 384 keeps the
# historical cache filenames, other sizes get a ``_c<size>`` suffix so the
# ticket-28/30 baseline cache is never clobbered.
CROP_SIZE = int(os.environ.get("HEATMAP_CROP_SIZE", "384"))
MARGIN = 0.20
LANDMARK_COUNT = {"f": 14, "s": 9}
VIEW_NAME = {"f": "frontal", "s": "sagittal"}


# --------------------------------------------------------------------------- #
# Manifest helpers
# --------------------------------------------------------------------------- #
def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_manifest():
    frames = {r["frame_key"]: r for r in read_csv(os.path.join(DATA, "frames.csv"))}
    split = {r["frame_key"]: r for r in read_csv(os.path.join(DATA, "split.csv"))}
    gt: dict[str, list[tuple[float, float]]] = {}
    for r in read_csv(os.path.join(DATA, "landmarks.csv")):
        if r["status"] != "usable":
            continue
        gt.setdefault(r["frame_key"], []).append(
            (int(r["landmark_index"]), float(r["x"]), float(r["y"]))
        )
    # Sort by landmark index so channel i is always landmark i.
    gt = {k: [(x, y) for _, x, y in sorted(v)] for k, v in gt.items()}
    return frames, split, gt


def crop_box(points: np.ndarray, margin: float) -> tuple[float, float, float]:
    """Square crop (left, top, side) around the landmark bbox + margin."""
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    w, h = x1 - x0, y1 - y0
    side = max(w, h) * (1.0 + 2.0 * margin)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return cx - side / 2.0, cy - side / 2.0, side


def crop_matrix(left: float, top: float, side: float, size: int = CROP_SIZE):
    """3x3 homogeneous matrix mapping frame pixels -> crop pixels."""
    s = size / side
    return np.array([[s, 0.0, -left * s], [0.0, s, -top * s], [0.0, 0.0, 1.0]])


def invert(m: np.ndarray) -> np.ndarray:
    return np.linalg.inv(m)


# --------------------------------------------------------------------------- #
# Crop cache
# --------------------------------------------------------------------------- #
def cache_paths(view: str, version: str | None = None, crop_size: int | None = None):
    if version is None:
        version = os.environ.get("HEATMAP_CACHE", "fixed")
    if crop_size is None:
        crop_size = CROP_SIZE
    d = os.path.join(OUT, view)
    os.makedirs(d, exist_ok=True)
    suffix = "" if version == "raw" else f"_{version}"
    if crop_size != 384:
        suffix += f"_c{crop_size}"
    return d, os.path.join(d, f"crops{suffix}.npy"), os.path.join(d, f"meta{suffix}.json")


def _load_audit() -> dict[str, dict]:
    path = os.path.join(OUT, "label_audit.csv")
    if not os.path.exists(path):
        return {}
    return {r["frame_key"]: r for r in read_csv(path)}


def build_cache(view: str, force: bool = False, crop_size: int | None = None):
    """Write crops + meta for one view.

    With the default ``fixed`` cache, landmark x is mirrored (``W - x``) for
    frames whose annotation export was horizontally flipped and the ``bad``
    label flag is recorded.  ``HEATMAP_CACHE=raw`` builds the uncorrected cache.
    ``crop_size`` selects the square crop resolution (defaults to ``CROP_SIZE``).
    """
    sys.path.insert(0, ROOT)
    from experiments.loader import load_frame_rgb

    if crop_size is None:
        crop_size = CROP_SIZE
    d, crops_path, meta_path = cache_paths(view, crop_size=crop_size)
    version = os.environ.get("HEATMAP_CACHE", "fixed")
    audit = _load_audit() if version != "raw" else {}
    if os.path.exists(crops_path) and os.path.exists(meta_path) and not force:
        return d

    frames, split, gt = load_manifest()
    keys = [
        k
        for k in split
        if split[k]["view"] == view and k in gt and frames[k]["status"] == "usable"
    ]
    keys.sort()
    n = len(keys)
    arr = np.lib.format.open_memmap(
        crops_path, mode="w+", dtype=np.uint8, shape=(n, crop_size, crop_size, 3)
    )
    meta = []
    n_mirror = 0
    for i, key in enumerate(keys):
        fr = frames[key]
        rgb = load_frame_rgb(
            os.path.join(ROOT, fr["source_lif"]),
            fr["frame_name"],
            projection=fr["projection"] or None,
            flip_x=fr["flip_x"] == "True",
        )
        pts = np.asarray(gt[key], dtype=np.float32)
        a = audit.get(key)
        # Ticket 29 bakes the mirror into landmarks.csv
        # (label_quality=mirror_fixed); do not apply it a second time.  The four
        # 60-1 z-stacks with flip_x=True were deliberately skipped by ticket 29
        # because the loader override already handles their orientation.
        mirrored = (
            a is not None
            and a["mirror"] == "1"
            and fr.get("label_quality") != "mirror_fixed"
            and fr.get("flip_x") != "True"
        )
        if mirrored:
            pts = np.c_[rgb.shape[1] - pts[:, 0], pts[:, 1]]
            n_mirror += 1
        left, top, side = crop_box(pts, MARGIN)
        m = crop_matrix(left, top, side, size=crop_size)
        crop = cv2.warpAffine(
            rgb,
            m[:2],
            (crop_size, crop_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        arr[i] = crop
        pts_h = np.concatenate([pts, np.ones((len(pts), 1), np.float32)], axis=1)
        pts_crop = (m @ pts_h.T).T[:, :2]
        meta.append(
            {
                "index": i,
                "frame_key": key,
                "fish_id": split[key]["fish_id"],
                "split": split[key]["split"],
                "batch": fr["batch"],
                "stage": fr["stage"],
                "left": float(left),
                "top": float(top),
                "side": float(side),
                "mirrored": bool(mirrored),
                "bad": bool(a is not None and a["bad"] == "1"),
                "score": float(a["best_score"]) if a is not None else None,
                "points_crop": np.asarray(pts_crop, dtype=np.float64).tolist(),
            }
        )
        if (i + 1) % 100 == 0:
            print(f"  {view}: {i + 1}/{n}", flush=True)
    arr.flush()
    with open(meta_path, "w") as fh:
        json.dump({"view": view, "crop_size": crop_size, "margin": MARGIN,
                   "version": version, "n_mirrored": n_mirror, "items": meta}, fh)
    return d


def load_cache(view: str, crop_size: int | None = None):
    d, crops_path, meta_path = cache_paths(view, crop_size=crop_size)
    crops = np.load(crops_path, mmap_mode="r")
    with open(meta_path) as fh:
        meta = json.load(fh)
    return crops, meta["items"]


def alignment_score(crop: np.ndarray, pts: np.ndarray) -> float:
    """Mean edge magnitude at the GT points / median edge magnitude.

    A label whose points sit on tissue scores well above 1; a cluster in blank
    background scores ~1.  Used to audit label↔image registration (a known
    defect in part of this corpus: ~13% of frames have the whole landmark
    cluster displaced off the specimen).
    """
    im = crop.astype(np.float32).mean(axis=2)
    gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2)
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, crop.shape[1] - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, crop.shape[0] - 1)
    return float(g[yi, xi].mean() / max(float(np.median(g)), 1e-6))


def scores_path(view: str) -> str:
    return os.path.join(OUT, view, "alignment_scores.json")


def compute_alignment_scores(view: str, force: bool = False):
    """Write ``alignment_scores.json``: frame_key -> edge score."""
    path = scores_path(view)
    if os.path.exists(path) and not force:
        with open(path) as fh:
            return json.load(fh)
    crops, items = load_cache(view)
    out = {}
    for it in items:
        out[it["frame_key"]] = alignment_score(
            crops[it["index"]], np.asarray(it["points_crop"])
        )
    with open(path, "w") as fh:
        json.dump(out, fh, indent=0)
    return out


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CropDataset:
    """In-memory oracle crops with geometric + photometric augmentation.

    Horizontal flips are deliberately not used: the landmarks are an ordered
    left/right set and the corpus has a consistent head orientation, so a flip
    would create a pose that never occurs (research note, section 3.2).
    """

    def __init__(self, crops, items, k, train: bool, size: int = CROP_SIZE,
                 aug: str = "full"):
        self.crops = crops
        self.items = items
        self.k = k
        self.train = train
        self.size = size
        self.aug = aug
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        img = self.crops[item["index"]].astype(np.float32)
        pts = np.asarray(item["points_crop"], dtype=np.float32)
        if self.train:
            img, pts = self._augment(img, pts)
        img = self._normalize(img)
        # (3,H,W), points as (K,2) in output pixels, heatmaps added by collate.
        return (
            img.transpose(2, 0, 1).copy(),
            pts,
        )

    def _augment(self, img, pts):
        h, w = img.shape[:2]
        rng = self.rng
        if self.aug == "light":
            angle = rng.uniform(-6.0, 6.0)
            scale = rng.uniform(0.94, 1.06)
            tx = rng.uniform(-0.03, 0.03) * w
            ty = rng.uniform(-0.03, 0.03) * h
        else:
            angle = rng.uniform(-12.0, 12.0)
            scale = rng.uniform(0.88, 1.14)
            tx = rng.uniform(-0.08, 0.08) * w
            ty = rng.uniform(-0.08, 0.08) * h
        c = np.array([w / 2.0, h / 2.0], np.float32)
        rot = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), angle, 1.0)
        s = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], np.float32)
        m4 = np.eye(3, dtype=np.float32)
        m4[:2] = rot
        m = m4 @ s
        m[0, 2] += tx
        m[1, 2] += ty
        img = cv2.warpAffine(
            img, m[:2], (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        pts_h = np.concatenate([pts, np.ones((len(pts), 1), np.float32)], axis=1)
        pts = (m @ pts_h.T).T[:, :2]

        # photometric: gain/bias/gamma, then mild noise and blur
        gain = rng.uniform(0.85, 1.15)
        bias = rng.uniform(-8.0, 8.0)
        gamma = rng.uniform(0.85, 1.18)
        img = np.clip(img, 0, 255) / 255.0
        img = np.clip(img * gain + bias / 255.0, 0, 1) ** gamma * 255.0
        if rng.random() < 0.5:
            img += rng.normal(0.0, 4.0, img.shape).astype(np.float32)
        if rng.random() < 0.25:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.0))
        return np.clip(img, 0, 255), pts

    @staticmethod
    def _normalize(img):
        # per-crop, per-channel standardisation: robust to batch/exposure drift
        mean = img.reshape(-1, 3).mean(axis=0)
        std = img.reshape(-1, 3).std(axis=0) + 1e-6
        return (img - mean) / std


def make_heatmaps(pts: np.ndarray, k: int, size: int, stride: int,
                  sigma: float) -> np.ndarray:
    """Gaussian heatmaps (K,H,W) at output resolution ``size // stride``."""
    ho = size // stride
    yy, xx = np.mgrid[0:ho, 0:ho].astype(np.float32)
    out = np.zeros((k, ho, ho), np.float32)
    for c in range(k):
        px = pts[c, 0] / stride
        py = pts[c, 1] / stride
        d2 = (xx - px) ** 2 + (yy - py) ** 2
        out[c] = np.exp(-d2 / (2.0 * sigma ** 2))
    return out


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def decode_dark(heat: np.ndarray, stride: int, sigma: float = 2.0) -> np.ndarray:
    """DARK/UDP-style sub-pixel decode of (K,h,w) heatmaps -> (K,2) crop px.

    Blur with a Gaussian (matching the target sigma) before the log so the
    quadratic Taylor step is well conditioned, as in DARK (Zhang et al. 2020).
    ``sigma`` is in output cells; pass the same value used to build targets so
    stride-1 and stride-2 runs get the same physical Gaussian width.
    """
    k, h, w = heat.shape
    from scipy.ndimage import gaussian_filter

    logs = np.empty_like(heat, dtype=np.float32)
    for c in range(k):
        hm = gaussian_filter(np.maximum(heat[c].astype(np.float32), 0.0), sigma=sigma)
        logs[c] = np.log(np.clip(hm, 1e-10, None))
    out = np.zeros((k, 2), np.float32)
    for c in range(k):
        idx = int(np.argmax(logs[c]))
        y, x = divmod(idx, w)
        x = min(max(x, 1), w - 2)
        y = min(max(y, 1), h - 2)
        hm = logs[c]
        dx = 0.5 * (hm[y, x + 1] - hm[y, x - 1]) / (
            2 * hm[y, x] - hm[y, x + 1] - hm[y, x - 1] + 1e-10
        )
        dy = 0.5 * (hm[y + 1, x] - hm[y - 1, x]) / (
            2 * hm[y, x] - hm[y + 1, x] - hm[y - 1, x] + 1e-10
        )
        # generation centres the peak at pts/stride, so decode with *stride
        out[c, 0] = (x + float(np.clip(dx, -0.5, 0.5))) * stride
        out[c, 1] = (y + float(np.clip(dy, -0.5, 0.5))) * stride
    return out


def soft_argmax(heat, beta: float = 10.0):
    """Differentiable soft-argmax over the last two dims -> (...,2) in cells."""
    import torch

    *lead, h, w = heat.shape
    att = torch.softmax(heat.flatten(-2) * beta, dim=-1).reshape(*lead, h, w)
    xs = torch.arange(w, device=heat.device, dtype=heat.dtype)
    ys = torch.arange(h, device=heat.device, dtype=heat.dtype)
    px = (att.sum(-2) * xs).sum(-1)
    py = (att.sum(-1) * ys).sum(-1)
    return torch.stack([px, py], dim=-1)
