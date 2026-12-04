"""Heatmap losses and target helpers shared by the training recipe."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .. import heatmaps as H

__all__ = ["heatmap_loss", "target_points_to_crop"]


def target_points_to_crop(target: torch.Tensor, stride: int) -> torch.Tensor:
    """Reconstruct peak points from Gaussian targets by argmax."""
    batch, k, _h, width = target.shape
    flat = target.reshape(batch, k, -1).argmax(dim=2)
    ys = (flat // width).float()
    xs = (flat % width).float()
    return torch.stack([xs, ys], dim=2) * stride


def heatmap_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    coord_weight: float = 0.0,
    stride: int = 2,
    kind: str = "mse",
):
    """Heatmap loss plus an optional soft-argmax coordinate term.

    The shipped models use MSE on Gaussian targets.  BCE is kept as an option
    because it can converge faster when the background dominates, but either
    way the background is the same for every landmark.
    """
    if kind == "bce":
        heatmap = F.binary_cross_entropy_with_logits(pred, target)
    elif kind == "mse":
        heatmap = F.mse_loss(pred, target)
    else:
        raise ValueError(f"unknown heatmap loss {kind!r}; expected 'mse' or 'bce'")

    coord = torch.zeros((), device=pred.device)
    if coord_weight > 0:
        soft = H.soft_argmax(pred, beta=10.0) * stride
        truth = target_points_to_crop(target, stride)
        coord = F.l1_loss(soft, truth)
    return heatmap + coord_weight * coord, heatmap.detach(), coord.detach()
