"""Initialise the oracle-crop HRNet backbone from pretrained weights.

The canonical pretrained checkpoints for ticket 30 are:

* ImageNet (timm, MIT)::

      weights/hrnet_w18.ms_aug_in1k.safetensors
      https://huggingface.co/timm/hrnet_w18.ms_aug_in1k/resolve/main/model.safetensors
      weights/hrnet_w18.ms_aug_in1k_config.json
      https://huggingface.co/timm/hrnet_w18.ms_aug_in1k/resolve/main/config.json

* AP-10K animal-pose backbone (MMPose)::

      weights/hrnet_w32_ap10k_backbone.pth
      https://download.openmmlab.com/mmpose/pretrain_models/hrnet_w32-36af842e.pth
      weights/hrnet_w48_ap10k_backbone.pth
      https://download.openmmlab.com/mmpose/pretrain_models/hrnet_w48-8ef0771d.pth

Usage from ``train.py``::

    --pretrained timm                      # timm hub name (needs network/cache)
    --pretrained auto                      # local canonical file, else timm
    --pretrained weights/hrnet_w32_ap10k_backbone.pth
    --pretrained weights/hrnet_w18.ms_aug_in1k.safetensors

Loading is deliberately non-strict and key-aware: MMPose prefixes keys with
``backbone.`` and the timm classification checkpoints contain extra
``incre_modules``/``downsamp_modules`` keys.  Every load prints what matched,
what was missing from the backbone and what was skipped, so a silent partial
load is impossible.
"""

from __future__ import annotations

import os

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_WEIGHT_DIR = os.path.join(ROOT, "weights")

# Canonical files from the ticket, keyed by the timm arch they initialise.
CANONICAL = {
    "hrnet_w18": [
        "hrnet_w18.ms_aug_in1k.safetensors",
    ],
    "hrnet_w32": [
        "hrnet_w32_ap10k_backbone.pth",
    ],
    "hrnet_w48": [
        "hrnet_w48_ap10k_backbone.pth",
    ],
}


def _strip_prefixes(state: dict) -> dict:
    """Remove wrapper prefixes used by MMPose / DataParallel / Lightning."""
    out = {}
    for k, v in state.items():
        key = k
        for prefix in ("module.", "model.", "net."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key.startswith("backbone."):
            key = key[len("backbone."):]
        out[key] = v
    return out


def _read_state_dict(path: str) -> dict:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model", "model_state_dict"):
        if isinstance(ck, dict) and key in ck and isinstance(ck[key], dict):
            ck = ck[key]
            break
    if isinstance(ck, dict) and "backbone" in ck and isinstance(ck["backbone"], dict):
        ck = ck["backbone"]
    return ck


def _timm_backbone_state(arch: str, pretrained_name: str) -> dict:
    import timm

    ref = timm.create_model(pretrained_name, pretrained=True, features_only=True)
    return ref.state_dict()


def load_pretrained_backbone(model, spec: str, arch: str) -> dict:
    """Copy matching tensors from ``spec`` into ``model.backbone``.

    ``spec`` is one of ``timm``, ``auto``, a timm pretrained tag (contains a
    ``.`` and no path separator), or a local ``.pth``/``.safetensors`` file.
    Returns a small report dict (also printed).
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
            missing_shape.append((key, tuple(tensor.shape), tuple(target[key].shape)))
        else:
            unexpected.append(key)
    missing = [k for k in target if k not in matched]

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
        f"backbone tensors ({len(missing)} missing, {len(unexpected)} unexpected, "
        f"{len(missing_shape)} shape mismatches)",
        flush=True,
    )
    if missing:
        print(f"    missing example: {missing[:5]}", flush=True)
    if unexpected:
        print(f"    unexpected example: {unexpected[:5]}", flush=True)
    if missing_shape:
        print(f"    shape mismatch example: {missing_shape[:2]}", flush=True)
    return report
