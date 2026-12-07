#!/usr/bin/env python
"""Ticket 15: single-pair RoMa smoke test on real fish data.

Loads all three LIF channels as an RGB composite for a reference/target pair of
the same fish and view, runs ``roma_outdoor`` with the research-recommended
settings, and samples the dense warp + certainty at the reference landmarks
(converted pixel coordinates from the dataset manifest).

This is a load-and-warp smoke test, not an accuracy benchmark.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from readlif.reader import LifFile
from romatch import roma_outdoor

try:
    from loader import load_frame_rgb
except ModuleNotFoundError:  # importing this file as ``experiments.roma_smoke``
    from experiments.loader import load_frame_rgb


DEFAULT_LIF = Path("data/Images/Batch3/13-2.lif")
DEFAULT_FRAMES = Path(".scratch/fish-landmark-detection/data/frames.csv")
DEFAULT_LANDMARKS = Path(".scratch/fish-landmark-detection/data/landmarks.csv")
DEFAULT_REF = "13-2_1dph_05_s"
DEFAULT_TGT = "13-2_1dph_06_s"

WEIGHT_URLS = {
    "roma_outdoor.pth": "https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth",
    "dinov2_vitl14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
}


def _zero_pad_key(name: str) -> str:
    """Normalize numeric runs so CSV ``_05_`` matches LIF ``_5_``."""
    return re.sub(r"\d+", lambda m: str(int(m.group())), name)


def _find_lif_name(lif: LifFile, label: str) -> str:
    wanted = _zero_pad_key(label)
    for image in lif.get_iter_image():
        if _zero_pad_key(image.name) == wanted:
            return image.name
    raise KeyError(f"no LIF image matching CSV label {label!r}")


def _manifest_frame_key(frames_csv: Path, lif_path: Path, label: str) -> str:
    wanted_label = _zero_pad_key(label)
    wanted_lif = lif_path.resolve()
    with frames_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if _zero_pad_key(row["frame_name"]) != wanted_label:
                continue
            if Path(row["source_lif"]).resolve() == wanted_lif:
                return row["frame_key"]
    raise KeyError(f"no frame manifest row for {label!r} in {lif_path}")


def _load_landmarks(
    landmarks_csv: Path, frame_key: str, image_size: tuple[int, int]
) -> np.ndarray:
    rows = []
    with landmarks_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["frame_key"] == frame_key:
                rows.append(
                    (int(row["landmark_index"]), float(row["x"]), float(row["y"]))
                )
    if not rows:
        raise KeyError(f"no landmark rows for {frame_key!r} in {landmarks_csv}")
    rows.sort()
    xy = np.asarray([(x, y) for _, x, y in rows], dtype=np.float32)
    width, height = image_size
    if (xy[:, 0] < 0).any() or (xy[:, 0] >= width).any():
        raise ValueError(f"landmark x outside image width {width}: {xy[:, 0]}")
    if (xy[:, 1] < 0).any() or (xy[:, 1] >= height).any():
        raise ValueError(f"landmark y outside image height {height}: {xy[:, 1]}")
    return xy


def _fetch_default_weights(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Download the two default checkpoints, with explicit failure diagnostics."""
    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    fetched = {}
    failures = []
    for filename, url in WEIGHT_URLS.items():
        cache_path = cache_dir / filename
        print(f"weights: {filename} -> {cache_path}", flush=True)
        try:
            fetched[filename] = torch.hub.load_state_dict_from_url(
                url, map_location=device
            )
        except Exception as exc:
            failures.append((filename, url, cache_path, exc))

    if failures:
        print("\nERROR: could not download/load required default weights.", file=sys.stderr)
        for filename, url, cache_path, exc in failures:
            print(f"  missing file: {filename}", file=sys.stderr)
            print(f"    url:        {url}", file=sys.stderr)
            print(f"    cache path: {cache_path}", file=sys.stderr)
            print(f"    cause:      {type(exc).__name__}: {exc}", file=sys.stderr)
        raise RuntimeError(f"missing {len(failures)} default RoMa weight file(s)")

    return fetched["roma_outdoor.pth"], fetched["dinov2_vitl14_pretrain.pth"]


def _sample_warp(
    warp: torch.Tensor,
    certainty: torch.Tensor,
    ref_xy: np.ndarray,
    ref_size: tuple[int, int],
    tgt_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the A->B channels of the dense warp at reference pixels."""
    width_ref, height_ref = ref_size
    width_tgt, height_tgt = tgt_size
    if warp.ndim == 4:  # match() returns a leading batch dimension
        warp = warp[0]
    if certainty.ndim == 3:
        certainty = certainty[0]
    warp_ab = warp[..., 2:4]  # (H, W, 2), normalized target coordinates
    uv = torch.as_tensor(
        np.stack(
            (
                2.0 * ref_xy[:, 0] / width_ref - 1.0,
                2.0 * ref_xy[:, 1] / height_ref - 1.0,
            ),
            axis=-1,
        ),
        dtype=torch.float32,
        device=warp.device,
    )
    grid = uv[None, None]  # (1, 1, N, 2)
    sampled_uv = F.grid_sample(
        warp_ab.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False
    )[0, :, 0, :].T
    sampled_cert = F.grid_sample(
        certainty[None, None], grid, mode="bilinear", align_corners=False
    )[0, 0, 0, :]
    xy_tgt = torch.stack(
        (
            (sampled_uv[:, 0] + 1.0) * width_tgt / 2.0,
            (sampled_uv[:, 1] + 1.0) * height_tgt / 2.0,
        ),
        dim=-1,
    )
    return xy_tgt.cpu().numpy(), sampled_cert.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lif", type=Path, default=DEFAULT_LIF)
    parser.add_argument("--frames", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--landmarks", type=Path, default=DEFAULT_LANDMARKS)
    parser.add_argument("--ref-label", default=DEFAULT_REF)
    parser.add_argument("--tgt-label", default=DEFAULT_TGT)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this smoke test expects a GPU")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")

    lif = LifFile(str(args.lif))
    ref_name = _find_lif_name(lif, args.ref_label)
    tgt_name = _find_lif_name(lif, args.tgt_label)
    print(f"pair: {ref_name} -> {tgt_name}")

    ref_img = Image.fromarray(load_frame_rgb(str(args.lif), ref_name), mode="RGB")
    tgt_img = Image.fromarray(load_frame_rgb(str(args.lif), tgt_name), mode="RGB")
    ref_key = _manifest_frame_key(args.frames, args.lif, args.ref_label)
    ref_xy = _load_landmarks(args.landmarks, ref_key, ref_img.size)
    print(f"reference image: {ref_img.size} RGB, target image: {tgt_img.size} RGB")
    print(f"reference frame key: {ref_key}")
    print(f"reference landmarks: {len(ref_xy)} (manifest pixel coordinates)")

    roma_weights, dinov2_weights = _fetch_default_weights(device)
    print("weights loaded: yes")
    model = roma_outdoor(
        device=device,
        weights=roma_weights,
        dinov2_weights=dinov2_weights,
        coarse_res=560,
        upsample_res=864,
        symmetric=False,
        upsample_preds=True,
        use_custom_corr=False,
    )
    print(
        f"model: roma_outdoor coarse_res=560 upsample_res=864 "
        f"symmetric=False device={device}",
        flush=True,
    )

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        warp, certainty = model.match(ref_img, tgt_img, device=device)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

    warped_xy, cert = _sample_warp(
        warp, certainty, ref_xy, ref_img.size, tgt_img.size
    )

    print(f"warp: {tuple(warp.shape)} {warp.dtype}")
    print(f"certainty: {tuple(certainty.shape)} {certainty.dtype}")
    print(f"runtime: {elapsed * 1000:.1f} ms")
    print(f"peak GPU memory: allocated {peak_alloc:.2f} GiB, reserved {peak_reserved:.2f} GiB")
    print("\nlandmark  ref_x    ref_y    warped_x  warped_y  certainty")
    for i, ((rx, ry), (wx, wy), c) in enumerate(zip(ref_xy, warped_xy, cert), start=1):
        print(f"{i:>8}  {rx:7.2f}  {ry:7.2f}  {wx:8.2f}  {wy:8.2f}  {c:9.4f}")


if __name__ == "__main__":
    main()
