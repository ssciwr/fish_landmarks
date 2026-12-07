"""Heatmap model + train loop for the oracle-crop ceiling (ticket 28).

Model: timm HRNet (from scratch; ImageNet weights are not reachable from this
sandbox) with the classification head replaced by a small heatmap decoder that
fuses stride-4 and stride-2 features and outputs K heatmaps at stride 2.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Local import kept at module level: data.py only imports cv2/numpy.
from experiments.heatmap_oracle.data import soft_argmax


class HeatmapHead(nn.Module):
    def __init__(self, in_ch: int, k: int, ch: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, k, 1),
        )

    def forward(self, x):
        return self.conv(x)


class HeatmapNet(nn.Module):
    def __init__(self, arch: str, k: int, stride: int = 2, pretrained: str = "none"):
        super().__init__()
        import timm

        self.stride = stride
        # ``pretrained`` is handled below so the heatmap head stays randomly
        # initialised: only the HRNet backbone is warm-started.
        self.backbone = timm.create_model(arch, pretrained=False, features_only=True)
        chans = self.backbone.feature_info.channels()
        # features_only returns stride 2,4,8,16,32 for HRNet
        c_hi, c_lo = chans[0], chans[1]
        if stride == 2:
            self.head = HeatmapHead(c_hi + c_lo, k)
        elif stride == 1:
            # Full-resolution output grid: fuse the stride-2 and stride-4
            # branches upsampled to the input resolution.  A lighter head keeps
            # the 512 px activation/VRAM budget tractable.
            self.head = HeatmapHead(c_hi + c_lo, k, ch=64)
        else:
            self.head = HeatmapHead(c_lo, k)
        self.pretrained_report = None
        if pretrained and pretrained != "none":
            from experiments.heatmap_oracle.pretrained import (
                load_pretrained_backbone,
            )

            self.pretrained_report = load_pretrained_backbone(self, pretrained, arch)

    def forward(self, x):
        feats = self.backbone(x)
        hi, lo = feats[0], feats[1]
        if self.stride == 2:
            lo = F.interpolate(lo, size=hi.shape[-2:], mode="bilinear",
                               align_corners=False)
            out = self.head(torch.cat([hi, lo], dim=1))
        elif self.stride == 1:
            size = x.shape[-2:]
            hi = F.interpolate(hi, size=size, mode="bilinear",
                               align_corners=False)
            lo = F.interpolate(lo, size=size, mode="bilinear",
                               align_corners=False)
            out = self.head(torch.cat([hi, lo], dim=1))
        else:
            out = self.head(lo)
        return out


def build_model(arch: str, k: int, stride: int = 2, pretrained: str = "none"):
    return HeatmapNet(arch, k, stride, pretrained=pretrained)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def heatmap_loss(pred, target, coord_weight: float = 0.0, stride: int = 2,
                 kind: str = "bce"):
    """Heatmap loss + optional soft-argmax L1 coordinate term.

    ``bce`` (soft-target cross-entropy on logits) converges much faster than
    MSE here: the all-zero heatmap is a strong local minimum for MSE because
    the target is zero almost everywhere, while BCE keeps a gradient on both
    the peak and the background.
    """
    if kind == "bce":
        l_hm = F.binary_cross_entropy_with_logits(pred, target)
    else:
        l_hm = F.mse_loss(pred, target)
    l_coord = torch.zeros((), device=pred.device)
    if coord_weight > 0:
        soft = soft_argmax(pred, beta=10.0) * stride  # (B,K,2) crop pixels
        tgt = target_points_to_crop(target, stride)
        l_coord = F.l1_loss(soft, tgt)
    return l_hm + coord_weight * l_coord, l_hm.detach(), l_coord.detach()


def target_points_to_crop(target, stride):
    """Reconstruct points from Gaussian targets by argmax (cheap, exact)."""
    b, k, h, w = target.shape
    flat = target.reshape(b, k, -1).argmax(dim=2)
    ys = (flat // w).float()
    xs = (flat % w).float()
    return torch.stack([xs, ys], dim=2) * stride


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_targets(pts: np.ndarray, k: int, size: int, stride: int, sigma: float):
    """Vectorised Gaussian heatmap targets for a batch of (B,K,2) points."""
    ho = size // stride
    out = np.zeros((len(pts), k, ho, ho), np.float32)
    yy, xx = np.mgrid[0:ho, 0:ho].astype(np.float32)
    for b in range(len(pts)):
        for c in range(k):
            px, py = pts[b, c, 0] / stride, pts[b, c, 1] / stride
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            out[b, c] = np.exp(-d2 / (2.0 * sigma ** 2))
    return out


def save_checkpoint(path, model, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, model=None, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if model is not None:
        model.load_state_dict(ck["state_dict"])
    return ck
