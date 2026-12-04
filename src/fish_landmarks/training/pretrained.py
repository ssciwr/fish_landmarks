"""Warm-start a heatmap model's HRNet backbone from pretrained weights.

Both shipped heatmap models used the AP-10K HRNet-W32 backbone as the
initialiser; the random heatmap head is always trained from scratch.  The
loader is deliberately non-strict and key-aware because MMPose adds
``backbone.`` prefixes and timm classification checkpoints contain extra
``incre_modules``/``fc`` tensors.
"""

from __future__ import annotations

import os

import torch

__all__ = ["DEFAULT_WEIGHT_DIR", "CANONICAL", "load_pretrained_backbone"]

DEFAULT_WEIGHT_DIR = os.environ.get("FISH_LANDMARKS_WEIGHTS", "weights")

CANONICAL = {
    "hrnet_w18": [
        "hrnet_w18.ms_aug_in1k.safetensors",
        "hrnet_w18_ap10k_backbone.pth",
    ],
    "hrnet_w32": [
        "hrnet_w32-36af842e.pth",
        "hrnet_w32_ap10k_backbone.pth",
    ],
    "hrnet_w48": [
        "hrnet_w48-8ef0771d.pth",
        "hrnet_w48_ap10k_backbone.pth",
    ],
}


def _strip_prefixes(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        for prefix in ("module.", "model.", "net."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key.startswith("backbone."):
            key = key[len("backbone."):]
        out[key] = value
    return out


def _read_state_dict(path: str) -> dict:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model", "model_state_dict"):
        if (
            isinstance(checkpoint, dict)
            and key in checkpoint
            and isinstance(checkpoint[key], dict)
        ):
            checkpoint = checkpoint[key]
            break
    if (
        isinstance(checkpoint, dict)
        and "backbone" in checkpoint
        and isinstance(checkpoint["backbone"], dict)
    ):
        checkpoint = checkpoint["backbone"]
    return checkpoint


def _timm_backbone_state(arch: str, pretrained_name: str) -> dict:
    import timm

    reference = timm.create_model(
        pretrained_name, pretrained=True, features_only=True
    )
    return reference.state_dict()


def load_pretrained_backbone(model, spec: str, arch: str) -> dict:
    """Copy matching tensors from ``spec`` into ``model.backbone``.

    ``spec`` is ``timm``, ``auto`` (canonical local file, else timm), a timm
    tag, or a local ``.pth``/``.safetensors`` checkpoint.  Returns and prints a
    report so a silent partial load is impossible.
    """
    if not spec or spec == "none":
        return {"source": None, "loaded": 0, "total": 0}

    source = spec
    if spec == "timm":
        source = arch if "." in arch else f"{arch}.ms_aug_in1k"
    elif spec == "auto":
        source = None
        for name in CANONICAL.get(arch, []):
            path = os.path.join(DEFAULT_WEIGHT_DIR, name)
            if os.path.exists(path):
                source = path
                break
        if source is None:
            source = arch if "." in arch else f"{arch}.ms_aug_in1k"

    if os.path.exists(source):
        state = _read_state_dict(source)
    else:
        state = _timm_backbone_state(arch, source)

    state = _strip_prefixes(state)
    target = model.backbone.state_dict()
    matched, missing_shape, unexpected = {}, [], []
    for key, tensor in state.items():
        if key in target and tuple(tensor.shape) == tuple(target[key].shape):
            matched[key] = tensor
        elif key in target:
            missing_shape.append(
                (key, tuple(tensor.shape), tuple(target[key].shape))
            )
        else:
            unexpected.append(key)
    missing = [key for key in target if key not in matched]

    model.backbone.load_state_dict(matched, strict=False)
    report = {
        "source": source,
        "loaded": len(matched),
        "total": len(target),
        "missing": len(missing),
        "unexpected": len(unexpected),
        "shape_mismatch": len(missing_shape),
        "missing_examples": missing[:8],
        "unexpected_examples": unexpected[:8],
        "shape_mismatch_examples": missing_shape[:4],
    }
    print(
        f"  pretrained init <- {source}: loaded {len(matched)}/{len(target)} "
        f"backbone tensors ({len(missing)} missing, {len(unexpected)} "
        f"unexpected, {len(missing_shape)} shape mismatches)",
        flush=True,
    )
    if missing:
        print(f"    missing example: {missing[:5]}", flush=True)
    if unexpected:
        print(f"    unexpected example: {unexpected[:5]}", flush=True)
    if missing_shape:
        print(f"    shape mismatch example: {missing_shape[:2]}", flush=True)
    return report
