"""Patch-feature matching: per-landmark (10a) and global transform (10b).

Features are L2-normalised per layer and concatenated, so cosine similarity is
a plain dot product.  Both matchers use the same dense patch similarity
primitive:

* ratio test — best target score divided by the best score outside a small
  patch-radius neighbourhood (the second-mode suppression);
* mutual nearest neighbours — a correspondence is kept only when the target
  patch's best reference patch is the one that selected it.

``match_landmarks`` (10a) samples the reference descriptor at the landmark's
continuous crop coordinate and maps it directly to the best target patch.
``dense_correspondences`` + ``fit_transform`` (10b) collect thousands of dense
patch correspondences and RANSAC a global partial-affine / affine / homography.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .crops import PATCH


def combine_layers(feats: dict[int, torch.Tensor], layers) -> torch.Tensor:
    """L2-normalise each requested layer, concatenate, L2-normalise again."""
    if len(layers) == 1:
        return F.normalize(feats[layers[0]], dim=-1)
    parts = [F.normalize(feats[layer], dim=-1) for layer in layers]
    return F.normalize(torch.cat(parts, dim=-1), dim=-1)


def sample_descriptors(feat: torch.Tensor, pts_px, in_w: float) -> torch.Tensor:
    """Bilinear sample ``feat`` (Hf,Wf,D) at continuous crop-pixel points."""
    hf, wf, _ = feat.shape
    pts = torch.as_tensor(np.asarray(pts_px, np.float32), device=feat.device)
    gx = pts[:, 0] / PATCH
    gy = pts[:, 1] / PATCH
    gx_n = 2.0 * gx / wf - 1.0
    gy_n = 2.0 * gy / hf - 1.0
    grid = torch.stack((gx_n, gy_n), dim=-1).reshape(1, -1, 1, 2)
    out = F.grid_sample(
        feat.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False
    )
    return out[0, :, :, 0].T  # (N, D)


def _quadratic_offset(sim: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """Sub-patch peak offset from a 3x3 similarity patch (clamped to ±0.5)."""
    h, w = sim.shape

    def vertex(a, b, c):
        denom = 2.0 * (b - (a + c) / 2.0)
        if abs(denom) < 1e-9:
            return 0.0
        return float(np.clip((c - a) / denom / 2.0, -0.5, 0.5))

    dx = vertex(sim[i, max(j - 1, 0)], sim[i, j], sim[i, min(j + 1, w - 1)])
    dy = vertex(sim[max(i - 1, 0), j], sim[i, j], sim[min(i + 1, h - 1), j])
    return dx, dy


def _ratio_map(sim2d: np.ndarray, i: int, j: int, radius: int) -> float:
    """best / second-best outside a ``radius`` patch square around (i,j)."""
    h, w = sim2d.shape
    best = float(sim2d[i, j])
    mask = np.ones_like(sim2d, dtype=bool)
    mask[
        max(i - radius, 0): min(i + radius + 1, h),
        max(j - radius, 0): min(j + radius + 1, w),
    ] = False
    if not mask.any():
        return 1.0
    second = float(sim2d[mask].max())
    return best / max(second, 1e-9)


def _template_scores(ref_feat, tgt_feat, i0, j0, window):
    """Local normalised cross-correlation of a reference feature patch.

    Score at target cell ``(i, j)`` is the mean dot product between the
    reference patch centred on ``(i0, j0)`` and the target patch centred on
    ``(i+i0-edge, j+j0-edge)`` for a ``(2w+1)^2`` window.  Using context makes
    repetitive texture patches far less ambiguous than a single descriptor.
    """
    hf, wf, d = tgt_feat.shape
    w = window
    score = torch.zeros((hf, wf), device=tgt_feat.device)
    count = torch.zeros((hf, wf), device=tgt_feat.device)
    flat_t = tgt_feat.reshape(hf, wf, d)
    for di in range(-w, w + 1):
        ri = i0 + di
        if ri < 0 or ri >= hf:
            continue
        for dj in range(-w, w + 1):
            rj = j0 + dj
            if rj < 0 or rj >= wf:
                continue
            r = ref_feat[ri, rj]
            i_lo, i_hi = max(0, -di), min(hf, hf - di)
            j_lo, j_hi = max(0, -dj), min(wf, wf - dj)
            if i_lo >= i_hi or j_lo >= j_hi:
                continue
            t = flat_t[i_lo + di:i_hi + di, j_lo + dj:j_hi + dj]
            score[i_lo:i_hi, j_lo:j_hi] += t @ r
            count[i_lo:i_hi, j_lo:j_hi] += 1
    return score / count.clamp_min(1.0), count


def match_landmarks(
    ref_feat: torch.Tensor,
    ref_pts_px,
    tgt_feat: torch.Tensor,
    ratio_radius: int = 2,
    refine: bool = True,
    window: int = 0,
) -> dict:
    """Per-landmark (10a) matching.

    ``ref_pts_px`` are reference landmark coordinates in reference crop pixels.
    Returns target crop-pixel coordinates, confidence and diagnostics.  The
    sub-patch offset from the quadratic peak of the similarity map is applied,
    so the output is not quantised to the 14 px grid.  ``window > 0`` replaces
    the single descriptor with a local template (see :func:`_template_scores`).
    """
    hf, wf, d = tgt_feat.shape
    ref_desc = F.normalize(sample_descriptors(ref_feat, ref_pts_px, 1), dim=-1)
    tgt_desc = tgt_feat.reshape(-1, d)
    if window > 0:
        scores = []
        for p in np.asarray(ref_pts_px, np.float64):
            i0 = int(np.clip(int(p[1] // PATCH), window, hf - 1 - window))
            j0 = int(np.clip(int(p[0] // PATCH), window, wf - 1 - window))
            s, _ = _template_scores(ref_feat, tgt_feat, i0, j0, window)
            scores.append(s.reshape(-1))
        scores = torch.stack(scores).detach().cpu().numpy()
    else:
        scores = (ref_desc @ tgt_desc.T).detach().cpu().numpy()  # (K, N)

    n = len(ref_pts_px)
    xy = np.zeros((n, 2), np.float64)
    conf = np.zeros(n, np.float64)
    ratio = np.zeros(n, np.float64)
    best_flat = scores.argmax(axis=1)
    # Mutual check: which landmark is each target patch's favourite?
    best_land = scores.argmax(axis=0)

    for k in range(n):
        flat = int(best_flat[k])
        i, j = divmod(flat, wf)
        sim2d = scores[k].reshape(hf, wf)
        dx, dy = _quadratic_offset(sim2d, i, j) if refine else (0.0, 0.0)
        xy[k] = ((j + dx + 0.5) * PATCH, (i + dy + 0.5) * PATCH)
        r = _ratio_map(sim2d, i, j, ratio_radius)
        mutual = int(best_land[flat]) == k
        ratio[k] = r
        # Confidence in [0,1]: positive margin above the second mode, halved
        # when the match is not mutual.
        conf[k] = float(np.clip((r - 1.0) / 0.5, 0.0, 1.0)) * (1.0 if mutual else 0.5)
    return {"xy": xy, "confidence": conf, "ratio": ratio, "mutual": best_land}


def dense_correspondences(
    ref_feat: torch.Tensor,
    tgt_feat: torch.Tensor,
    ratio_radius: int = 2,
    ratio_min: float = 1.15,
    score_min: float = 0.50,
) -> dict:
    """Dense mutual patch correspondences with a ratio test.

    Patch coordinates are returned as crop-pixel centres in each tile.
    """
    hf_r, wf_r, d = ref_feat.shape
    hf_t, wf_t, _ = tgt_feat.shape
    r = ref_feat.reshape(-1, d)
    t = tgt_feat.reshape(-1, d)
    sim = (r @ t.T).detach().cpu().numpy()  # (Nr, Nt)

    best_j = sim.argmax(axis=1)
    best_i = sim.argmax(axis=0)
    mutual = best_i[best_j] == np.arange(len(best_j))

    # Top-(2r+1)^2+1 values: the last is guaranteed outside the square
    # neighbourhood of the best cell.
    kk = (2 * ratio_radius + 1) ** 2 + 1
    kk = min(kk, sim.shape[1])
    top = np.partition(sim, -kk, axis=1)[:, -kk:]
    best = top[:, -1]
    second = top[:, 0] if top.shape[1] > 1 else best
    ratio = best / np.maximum(second, 1e-9)

    keep = mutual & (ratio >= ratio_min) & (best >= score_min)
    idx = np.nonzero(keep)[0]
    j = best_j[idx]
    src = np.stack(
        (((idx % wf_r) + 0.5) * PATCH, ((idx // wf_r) + 0.5) * PATCH), axis=1
    ).astype(np.float64)
    dst = np.stack(
        (((j % wf_t) + 0.5) * PATCH, ((j // wf_t) + 0.5) * PATCH), axis=1
    ).astype(np.float64)
    return {
        "src": src,
        "dst": dst,
        "ratio": ratio[idx],
        "score": best[idx],
        "n_candidates": int(len(best_j)),
        "n_mutual": int(mutual.sum()),
    }


def fit_transform(src, dst, model: str = "affine", ransac_px: float = 4.0):
    """RANSAC a global transform mapping reference crop pixels -> target crop px."""
    if len(src) < 4:
        return None
    if model == "partial_affine":
        m, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_px,
            maxIters=5000, confidence=0.999,
        )
        if m is not None:
            m = np.vstack([m, [0.0, 0.0, 1.0]])
    elif model == "affine":
        m, inliers = cv2.estimateAffine2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_px,
            maxIters=5000, confidence=0.999,
        )
        if m is not None:
            m = np.vstack([m, [0.0, 0.0, 1.0]])
    elif model == "homography":
        m, inliers = cv2.findHomography(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_px,
            maxIters=5000, confidence=0.999,
        )
    else:
        raise ValueError(f"unknown transform model {model!r}")
    if m is None:
        return None
    inliers = inliers.ravel().astype(bool) if inliers is not None else np.zeros(len(src), bool)
    residual = np.full(len(src), np.inf)
    if inliers.any():
        proj = cv2.perspectiveTransform(src[inliers][None], m)[0]
        residual[inliers] = np.linalg.norm(proj - dst[inliers], axis=1)
    return {
        "matrix": m,
        "inliers": inliers,
        "n_inliers": int(inliers.sum()),
        "inlier_frac": float(inliers.mean()) if len(src) else 0.0,
        "median_inlier_residual_px": (
            float(np.median(residual[inliers])) if inliers.any() else None
        ),
    }


def apply_transform(m: np.ndarray, pts_px):
    pts = np.asarray(pts_px, np.float64).reshape(-1, 2)
    return cv2.perspectiveTransform(pts[None], m)[0]
