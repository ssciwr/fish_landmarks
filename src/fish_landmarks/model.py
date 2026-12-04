"""HRNet-W32 heatmap model matching the shipped inference checkpoints.

The shipped checkpoints (``weights/heatmap_fish_w32/{sagittal,frontal}.pt``)
were trained by ``experiments/heatmap_oracle/train.py`` as a timm HRNet
backbone (``features_only=True``) plus a small heatmap decoder fusing the
stride-4 and stride-2 features.  This module reproduces that architecture
exactly and loads the checkpoint ``state_dict`` strictly.

``meta`` (arch, k, stride, sigma, crop_size, margin) is returned with the
checkpoint so inference never hard-codes model geometry.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["HeatmapNet", "HeatmapHead", "build_model", "load_checkpoint"]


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
    def __init__(self, arch: str, k: int, stride: int = 2):
        super().__init__()
        import timm

        self.stride = stride
        self.backbone = timm.create_model(arch, pretrained=False, features_only=True)
        chans = self.backbone.feature_info.channels()
        # features_only returns stride 2,4,8,16,32 for HRNet
        c_hi, c_lo = chans[0], chans[1]
        if stride == 2:
            self.head = HeatmapHead(c_hi + c_lo, k)
        elif stride == 1:
            self.head = HeatmapHead(c_hi + c_lo, k, ch=64)
        else:
            self.head = HeatmapHead(c_lo, k)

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


def build_model(arch: str, k: int, stride: int = 2) -> HeatmapNet:
    return HeatmapNet(arch, k, stride)


def load_checkpoint(path: str, device: str | torch.device = "cpu") -> dict:
    """Load one inference checkpoint and return ``{"state_dict", "meta"}``.

    Raises a clear ``FileNotFoundError`` so the CLI can report a missing model
    without a traceback.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"model checkpoint not found: {path}")
    return torch.load(path, map_location=device, weights_only=False)
