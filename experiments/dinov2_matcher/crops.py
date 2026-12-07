"""Crop geometry shared with the oracle-crop / heatmap experiments.

The tile used for matching is the ground-truth landmark bounding box, made
square and padded by ``margin`` of its side on every axis (the same geometry as
``experiments/heatmap_oracle/data.py`` and ``experiments/roma_oracle_crop.py``).
For the ``full`` condition the whole frame is resized instead.
"""

from __future__ import annotations

import cv2
import numpy as np

PATCH = 14
# Output side lengths are multiples of 14.  518 is the DINOv2 pretrain
# resolution (37x37 patches), so the patch position embedding needs no
# interpolation for the square oracle crops.
SQUARE_SIZE = 518
# Full frames are 1536x1024; keep that aspect ratio at ~518 px wide.
FULL_W = 518
FULL_H = 350  # 25 * 14


def oracle_crop_matrix(points, margin: float = 0.20, size: int = SQUARE_SIZE):
    """Return ``(left, top, side, M)`` for the square crop around ``points``.

    ``M`` is a 3x3 matrix mapping full-frame input pixels to crop pixels.
    """
    points = np.asarray(points, dtype=np.float64)
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * margin)
    side = float(max(side, 2.0))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    left, top = cx - side / 2.0, cy - side / 2.0
    s = size / side
    m = np.array([[s, 0.0, -left * s], [0.0, s, -top * s], [0.0, 0.0, 1.0]])
    return left, top, side, m


def full_frame_matrix(width: int, height: int, out_w: int = FULL_W, out_h: int = FULL_H):
    """3x3 matrix mapping full-frame pixels to the resized full-frame tile."""
    m = np.array(
        [[out_w / width, 0.0, 0.0], [0.0, out_h / height, 0.0], [0.0, 0.0, 1.0]]
    )
    return m


def warp(rgb: np.ndarray, m: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Apply a crop/resize matrix with edge replication (no black border)."""
    return cv2.warpAffine(
        rgb,
        m[:2],
        (int(out_w), int(out_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def apply_points(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    h = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (m @ h.T).T[:, :2]


def invert(m: np.ndarray) -> np.ndarray:
    return np.linalg.inv(m)
