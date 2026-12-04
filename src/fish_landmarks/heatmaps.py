"""Crop geometry, input normalisation and DARK sub-pixel decoding.

The shipped models were trained on a square crop of the target-fish bounding
box plus a 20 % margin, resized to ``crop_size`` (384 px), with Gaussian
heatmap targets at ``stride`` 2 and a DARK (Gaussian-smoothed log) decoder.

Everything a caller needs to go from input-image pixels to crop pixels and
back is here: :func:`crop_from_points`, :func:`crop_from_box`,
:func:`crop_matrix`, :func:`apply_matrix`, :func:`decode_dark`, and the
per-crop per-channel normaliser used at training time.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = [
    "crop_box",
    "crop_from_box",
    "crop_matrix",
    "apply_matrix",
    "invert",
    "extract_crop",
    "normalize",
    "decode_dark",
    "soft_argmax",
]

DEFAULT_MARGIN = 0.20
DEFAULT_CROP_SIZE = 384


def crop_box(points: np.ndarray, margin: float = DEFAULT_MARGIN) -> tuple[float, float, float]:
    """Square crop ``(left, top, side)`` around a landmark bbox + margin."""
    points = np.asarray(points, dtype=np.float64)
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    w, h = x1 - x0, y1 - y0
    side = max(w, h) * (1.0 + 2.0 * margin)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return cx - side / 2.0, cy - side / 2.0, side


def crop_from_box(
    box: tuple[float, float, float, float],
    margin: float = DEFAULT_MARGIN,
) -> tuple[float, float, float]:
    """Square crop ``(left, top, side)`` around ``(x0, y0, x1, y1)`` + margin."""
    x0, y0, x1, y1 = (float(v) for v in box)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        raise ValueError(f"target box has zero size: {box!r}")
    side = max(w, h) * (1.0 + 2.0 * margin)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return cx - side / 2.0, cy - side / 2.0, side


def crop_matrix(left: float, top: float, side: float,
                size: int = DEFAULT_CROP_SIZE) -> np.ndarray:
    """3x3 homogeneous matrix mapping input-frame pixels -> crop pixels."""
    s = size / side
    return np.array([[s, 0.0, -left * s], [0.0, s, -top * s], [0.0, 0.0, 1.0]])


def invert(m: np.ndarray) -> np.ndarray:
    return np.linalg.inv(m)


def apply_matrix(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a homogeneous 3x3 matrix to ``(N, 2)`` points."""
    points = np.asarray(points, dtype=np.float64)
    hom = np.concatenate([points, np.ones((len(points), 1), np.float64)], axis=1)
    return (m @ hom.T).T[:, :2]


def extract_crop(rgb: np.ndarray, left: float, top: float, side: float,
                 size: int = DEFAULT_CROP_SIZE) -> np.ndarray:
    """Warp ``rgb`` to the square crop; replicate borders like training."""
    m = crop_matrix(left, top, side, size=size)
    return cv2.warpAffine(
        np.asarray(rgb, dtype=np.uint8),
        m[:2],
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def normalize(img: np.ndarray) -> np.ndarray:
    """Per-crop, per-channel standardisation (the training normaliser)."""
    img = np.asarray(img, dtype=np.float32)
    mean = img.reshape(-1, img.shape[-1]).mean(axis=0)
    std = img.reshape(-1, img.shape[-1]).std(axis=0) + 1e-6
    return (img - mean) / std


def decode_dark(heat: np.ndarray, stride: int, sigma: float = 2.0) -> np.ndarray:
    """DARK/UDP sub-pixel decode of ``(K, h, w)`` heatmaps -> ``(K, 2)`` crop px.

    Blur with a Gaussian matching the target sigma before the log so the
    quadratic Taylor step is well conditioned (Zhang et al. 2020).  ``sigma``
    is in output cells; pass the same value used to build the targets.
    """
    from scipy.ndimage import gaussian_filter

    heat = np.asarray(heat, dtype=np.float32)
    k, h, w = heat.shape
    logs = np.empty_like(heat, dtype=np.float32)
    for c in range(k):
        hm = gaussian_filter(np.maximum(heat[c], 0.0), sigma=sigma)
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
    """Differentiable soft-argmax over the last two dims -> (..., 2) in cells."""
    import torch

    *lead, h, w = heat.shape
    att = torch.softmax(heat.flatten(-2) * beta, dim=-1).reshape(*lead, h, w)
    xs = torch.arange(w, device=heat.device, dtype=heat.dtype)
    ys = torch.arange(h, device=heat.device, dtype=heat.dtype)
    px = (att.sum(-2) * xs).sum(-1)
    py = (att.sum(-1) * ys).sum(-1)
    return torch.stack([px, py], dim=-1)
