"""Minimal DINOv2 ViT-L/14 forward pass for patch-feature extraction.

The checkpoint in ``weights/dinov2_vitl14_pretrain.pth`` is the public
DINOv2 ViT-L/14 pretrain state dict (Apache-2.0).  It has no dependency on the
``dinov2``/``torch.hub`` package: the architecture is inlined here (patch 14,
width 1024, depth 24, 16 heads, LayerScale, 37x37 patch position embedding for
the 518 px pretraining resolution).

We only need the patch-token stream, so the classifier head and mask token are
ignored.  ``features`` returns per-requested-layer ``(Hf, Wf, 1024)`` maps, each
passed through the final LayerNorm (as DINOv2's ``get_intermediate_layers``
does) so every layer is on the same scale.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_WEIGHTS = os.path.join(ROOT, "weights", "dinov2_vitl14_pretrain.pth")

PATCH = 14
WIDTH = 1024
DEPTH = 24
HEADS = 16

# ImageNet statistics (DINOv2 uses the same normalisation).
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class PatchEmbed(nn.Module):
    def __init__(self, in_chans=3, embed_dim=WIDTH, patch_size=PATCH):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                      # (B, D, Hf, Wf)
        return x.flatten(2).transpose(1, 2)   # (B, Hf*Wf, D)


class Attention(nn.Module):
    def __init__(self, dim=WIDTH, num_heads=HEADS):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        b, n, _ = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b, n, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(b, n, -1)
        return self.proj(x)


class LayerScale(nn.Module):
    def __init__(self, dim=WIDTH):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim=WIDTH, hidden=4 * WIDTH):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim=WIDTH, num_heads=HEADS):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoV2ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + (518 // PATCH) ** 2, WIDTH))
        self.blocks = nn.ModuleList([Block() for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def _interpolate_pos(self, hf, wf):
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        gh = gw = 518 // PATCH
        if (hf, wf) == (gh, gw):
            return torch.cat((cls_pos, patch_pos), dim=1)
        p = patch_pos.reshape(1, gh, gw, WIDTH).permute(0, 3, 1, 2)
        p = F.interpolate(p, size=(hf, wf), mode="bicubic", align_corners=False)
        p = p.permute(0, 2, 3, 1).reshape(1, hf * wf, WIDTH)
        return torch.cat((cls_pos, p), dim=1)

    def forward(self, x, layers):
        """Return ``{layer: (Hf, Wf, D)}`` for 1-based block indices in ``layers``."""
        hf, wf = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        x = self.patch_embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = x + self._interpolate_pos(hf, wf)
        out = {}
        wanted = set(layers)
        for i, block in enumerate(self.blocks, 1):
            x = block(x)
            if i in wanted:
                f = self.norm(x)[:, 1:].reshape(x.shape[0], hf, wf, WIDTH)
                out[i] = f[0]
        return out


def build_model(weights: str = DEFAULT_WEIGHTS, device: str = "cuda") -> DinoV2ViT:
    if not os.path.exists(weights):
        raise FileNotFoundError(weights)
    model = DinoV2ViT()
    state = torch.load(weights, map_location="cpu", weights_only=False)
    state = {k: v for k, v in state.items() if k in model.state_dict()} if not (
        set(state) <= set(model.state_dict())
    ) else state
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"DINOv2 weight mismatch: missing={list(missing)[:5]} "
            f"unexpected={list(unexpected)[:5]}"
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


def preprocess(rgb: np.ndarray, device: str, size=None) -> torch.Tensor:
    """uint8 ``(H,W,3)`` image -> normalised ``(1,3,H',W')`` tensor.

    ``size`` is an optional ``(width, height)`` resize target.  When omitted the
    image is used as-is (it must already be a multiple of the patch size).
    """
    if size is not None:
        import cv2

        rgb = cv2.resize(
            rgb,
            (int(size[0]), int(size[1])),
            interpolation=cv2.INTER_AREA if size[0] < rgb.shape[1] else cv2.INTER_LINEAR,
        )
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return x


def extract(
    model: DinoV2ViT,
    rgb: np.ndarray,
    device: str,
    layers=(12, 18, 24),
    size=None,
) -> dict[int, torch.Tensor]:
    """Extract per-layer patch features for one RGB image."""
    with torch.inference_mode():
        x = preprocess(rgb, device, size=size)
        return model(x, layers)
