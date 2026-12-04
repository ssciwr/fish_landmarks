"""Reusable prediction core (no CLI, no global state).

A :class:`Predictor` owns one view's checkpoint and model.  Callers load the
frame themselves (see :mod:`fish_landmarks.loader`) and pass an input-image
target box (the target fish bounding box, the same convention as the GT
landmark bbox used in training).  The box is padded by the checkpoint's
``margin``, cropped to ``crop_size``, normalised the same way as training, run
through the HRNet-W32 heatmap model, decoded with DARK, and mapped back to
input-image pixels.

The confidence per landmark is the **raw heatmap peak** (a ranking score, not
a calibrated probability).
"""

from __future__ import annotations

import os

import numpy as np
import torch

from . import heatmaps as H
from .ambiguity import FishPrediction
from .model import build_model, load_checkpoint
from .selector import Proposal, TargetFishNotFound, nms_proposals, select_fish

__all__ = [
    "Predictor", "VIEW_TO_NAME", "NAME_TO_VIEW", "default_checkpoint",
    "refined_box", "predict_frame_multifish",
]

VIEW_TO_NAME = {"s": "sagittal", "f": "frontal"}
NAME_TO_VIEW = {v: k for k, v in VIEW_TO_NAME.items()}


def default_checkpoint(model_dir: str, view: str) -> str:
    if view not in VIEW_TO_NAME:
        raise ValueError(f"unknown view {view!r}; expected 'f' or 's'")
    return os.path.join(model_dir, f"{VIEW_TO_NAME[view]}.pt")


def refined_box(points: np.ndarray) -> tuple[float, float, float, float]:
    """Bounding box of one fish's predicted landmarks, in input pixels."""
    points = np.asarray(points, dtype=np.float64)
    return (float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max()))


def predict_frame_multifish(
    rgb: np.ndarray,
    view: str,
    predictor: Predictor,
    classifier,
    scale_x: float | None = None,
    min_score: float = 0.0,
    pool: int = 50,
    max_fish: int = 10,
) -> list[FishPrediction]:
    """Run the full multi-fish stage-1 path for one already-loaded frame.

    Returns fish sorted by :func:`fish_landmarks.ambiguity.combined_fish_score`
    (classifier fish score + mean landmark confidence), so ``fish_id == 1`` is
    the review top-1.  Raises :class:`TargetFishNotFound` when no plausible fish
    survives selection.
    """
    if classifier is None:
        raise TargetFishNotFound(
            "multi-fish selection requires a candidate classifier")
    proposals = select_fish(
        rgb, view, classifier, scale_x=scale_x,
        min_score=min_score, pool=pool,
    )
    first = predictor.predict_batch(rgb, [p.box for p in proposals])
    refined = []
    for proposal, (points, confidence, _crop) in zip(proposals, first):
        refined.append(
            Proposal(
                box=refined_box(points),
                features=proposal.features,
                kind=proposal.kind,
                center_kind=proposal.center_kind,
                size_kind=proposal.size_kind,
                score=float(np.mean(confidence)),
                fish_score=float(proposal.fish_score),
            )
        )
    retained = nms_proposals(refined, iou_thr=0.5, center_dist=60.0)
    if max_fish > 0:
        retained = retained[:max_fish]
    if not retained:
        raise TargetFishNotFound("no fish candidate survived selection")
    second = predictor.predict_batch(rgb, [p.box for p in retained])
    fish = [
        FishPrediction(
            fish_id=0,
            box=tuple(float(v) for v in proposal.box),
            points=np.asarray(points, dtype=np.float64),
            confidence=np.asarray(confidence, dtype=np.float64),
            fish_score=float(proposal.fish_score),
        )
        for proposal, (points, confidence, _crop) in zip(retained, second)
    ]
    fish.sort(key=lambda item: item.combined_score, reverse=True)
    for fish_id, item in enumerate(fish, start=1):
        item.fish_id = fish_id
    return fish


class Predictor:
    """One loaded model for one view."""

    def __init__(self, checkpoint: str, device: str | None = None, channels=None):
        self.checkpoint_path = checkpoint
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = load_checkpoint(checkpoint, device=self.device)
        self.meta = ck["meta"]
        self.k = int(self.meta["k"])
        self.stride = int(self.meta["stride"])
        self.sigma = float(self.meta.get("sigma", 2.0))
        self.crop_size = int(self.meta.get("crop_size") or H.DEFAULT_CROP_SIZE)
        self.margin = float(self.meta.get("margin", H.DEFAULT_MARGIN))
        self.arch = self.meta["arch"]
        self.channels = channels

        self.model = build_model(self.arch, self.k, self.stride).to(self.device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, rgb: np.ndarray,
                box: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict landmarks for one frame.

        ``rgb`` is ``(H, W, 3)`` uint8; ``box`` is ``(x0, y0, x1, y1)`` in
        input-image pixels.  Returns ``(points, confidence, crop)`` where
        ``points`` is ``(K, 2)`` in input-image pixels.
        """
        left, top, side = H.crop_from_box(box, margin=self.margin)
        crop = H.extract_crop(rgb, left, top, side, size=self.crop_size)
        x = H.normalize(crop)
        if self.channels is not None:
            # Only the selected RGB slots are kept; omitted slots are neutral
            # (zero) in normalised space.
            keep = [bool(v) for v in self.channels]
            if len(keep) != 3:
                raise ValueError("channels must have three booleans (RGB)")
            x = x * np.asarray(keep, dtype=np.float32)
        x = torch.from_numpy(x.transpose(2, 0, 1)[None]).float().to(self.device)

        use_bf16 = self.device.startswith("cuda")
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = self.model(x)
        else:
            pred = self.model(x)
        heat = torch.relu(pred.float()).cpu().numpy()[0]
        dec = H.decode_dark(heat, self.stride, sigma=self.sigma)
        conf = heat.max(axis=(1, 2))

        # crop px -> input-image px: frame = crop_px * side / crop_size + offset
        s = self.crop_size / side
        pts = dec / s + np.array([left, top], dtype=np.float32)
        return pts.astype(np.float64), conf.astype(np.float64), crop

    @torch.no_grad()
    def predict_batch(self, rgb: np.ndarray,
                      boxes: list[tuple[float, float, float, float]],
                      batch_size: int = 16):
        """Predict several fish crops in one batched forward pass.

        Returns a list of ``(points, confidence, crop)`` in the same order as
        ``boxes``.  Crops are processed ``batch_size`` at a time so a frame with
        many candidates stays inside 24 GB.
        """
        if not boxes:
            return []
        crops = []
        geometry = []
        for box in boxes:
            left, top, side = H.crop_from_box(box, margin=self.margin)
            crop = H.extract_crop(rgb, left, top, side, size=self.crop_size)
            x = H.normalize(crop)
            if self.channels is not None:
                keep = [bool(v) for v in self.channels]
                if len(keep) != 3:
                    raise ValueError("channels must be three booleans (RGB)")
                x = x * np.asarray(keep, dtype=np.float32)
            crops.append(x.transpose(2, 0, 1))
            geometry.append((left, top, side))

        out = []
        use_bf16 = self.device.startswith("cuda")
        for start in range(0, len(crops), batch_size):
            chunk = np.stack(crops[start:start + batch_size])
            x = torch.from_numpy(chunk).float().to(self.device)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = self.model(x)
            else:
                pred = self.model(x)
            heat = torch.relu(pred.float()).cpu().numpy()
            for j in range(heat.shape[0]):
                left, top, side = geometry[start + j]
                dec = H.decode_dark(heat[j], self.stride, sigma=self.sigma)
                conf = heat[j].max(axis=(1, 2))
                s = self.crop_size / side
                pts = dec / s + np.array([left, top], dtype=np.float32)
                out.append((pts.astype(np.float64), conf.astype(np.float64),
                            crops[start + j].transpose(1, 2, 0)))
        return out
