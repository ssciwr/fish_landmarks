#!/usr/bin/env python
"""Ticket 14: DISK + LightGlue single-pair smoke test.

Loads a labelled sagittal frame as the reference, injects its landmark pixel
coordinates from the manifest (``.scratch/fish-landmark-detection/data/landmarks.csv``,
already ``x_csv * scale_x`` / ``y_csv * scale_y``) as keypoints on the DISK dense
descriptor map, matches them against DISK keypoints detected on a nearby frame of
the same fish and view with ``kornia.feature.LightGlue("disk")``, and prints the
per-landmark assignment. The target frame's own manifest landmarks are printed
alongside the prediction as a plausibility check only.

Frames are loaded with :func:`experiments.loader.load_frame_rgb`, which
de-interleaves the LIF pixel buffer, so all three channels (RGB) are used.
Do not use ``readlif.LifImage.get_frame``: it returns tiled frames here.

Run with the project env::

    .venv/bin/python experiments/lightglue_smoke.py

Only the default kornia weight paths are used (``DISK.from_pretrained("depth")``
and ``LightGlue("disk")``). No fallback or substitute model is attempted.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kornia.feature import DISK, LightGlue
from readlif.reader import LifFile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import load_frame_rgb  # noqa: E402  (fixed interleaved LIF reader)

# Exact files the two default kornia calls below fetch, and where they land.
EXPECTED_WEIGHTS = [
    (
        "depth-save.pth",
        "https://huggingface.co/kornia/disk/resolve/main/depth-save.pth",
        "https://raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth",
    ),
    (
        "disk_lightglue_v0-1_arxiv-pth",
        "https://huggingface.co/kornia/lightglue/resolve/main/disk_lightglue.pth",
        "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth",
    ),
]


def _normalize_frame_name(name: str) -> str:
    """Canonical key for LIF/CSV frame names (drop zero padding and case)."""
    return re.sub(r"\d+", lambda m: str(int(m.group())), name.strip().lower())


def find_image_index(lif: LifFile, wanted: str) -> int:
    key = _normalize_frame_name(wanted)
    hits = [
        i
        for i, info in enumerate(lif.image_list)
        if _normalize_frame_name(info["name"]) == key
    ]
    if len(hits) != 1:
        names = [info["name"] for info in lif.image_list if "1dph" in info["name"]]
        raise ValueError(f"could not uniquely resolve {wanted!r}; dph frames: {names}")
    return hits[0]


def manifest_frame_key(lif_path: Path, frame_index: int) -> str:
    """Manifest ``frame_key``, e.g. ``data/Images/Batch3/13-2.lif#0009``."""
    rel = lif_path.resolve().relative_to(REPO.resolve()).as_posix()
    return f"{rel}#{frame_index:04d}"


def read_manifest_landmarks(
    landmarks_path: Path, key: str
) -> tuple[list[int], list[tuple[float, float]]]:
    """Return landmark index and already-converted pixel coords from the manifest."""
    rows: list[tuple[int, float, float]] = []
    with open(landmarks_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["frame_key"] != key or row["status"] != "usable":
                continue
            rows.append((int(row["landmark_index"]), float(row["x"]), float(row["y"])))
    if not rows:
        raise ValueError(f"no usable manifest landmarks for frame_key {key!r}")
    rows.sort(key=lambda r: r[0])
    return [r[0] for r in rows], [(r[1], r[2]) for r in rows]


def to_tensor(rgb_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    """(H,W,3) uint8 RGB -> (1,3,H,W) float32 in [0,1]."""
    arr = np.ascontiguousarray(rgb_u8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    x = torch.as_tensor(arr, dtype=torch.float32, device=device) / 255.0
    return x.permute(2, 0, 1)[None]


def sample_dense(dense: torch.Tensor, xy: torch.Tensor, wh: tuple[int, int]) -> torch.Tensor:
    """Bilinearly sample a (1,D,H,W) descriptor map at (L,2) pixel coords."""
    width, height = wh
    g = xy.clone()
    g[:, 0] = 2.0 * g[:, 0] / (width - 1) - 1.0
    g[:, 1] = 2.0 * g[:, 1] / (height - 1) - 1.0
    sampled = F.grid_sample(dense, g[None, None], align_corners=True)
    return F.normalize(sampled[0, :, 0, :].T, dim=-1)  # (L,D)


def weight_report() -> str:
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    lines = [f"torch hub cache: {cache}"]
    for name, primary, fallback in EXPECTED_WEIGHTS:
        lines.append(f"  {name}  (primary {primary}; fallback {fallback})")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lif", type=Path, default=REPO / "data/Images/Batch3/13-2.lif"
    )
    parser.add_argument(
        "--landmarks",
        type=Path,
        default=REPO / ".scratch/fish-landmark-detection/data/landmarks.csv",
    )
    parser.add_argument("--ref-frame", default="13-2_1dph_05_s")
    parser.add_argument("--target-frame", default="13-2_1dph_06_s")
    parser.add_argument("--max-keypoints", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"torch {torch.__version__}  kornia {__import__('kornia').__version__}")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(device)}")
        torch.cuda.reset_peak_memory_stats(device)

    lif = LifFile(str(args.lif))
    ref_idx = find_image_index(lif, args.ref_frame)
    tgt_idx = find_image_index(lif, args.target_frame)
    ref_name = lif.image_list[ref_idx]["name"]
    tgt_name = lif.image_list[tgt_idx]["name"]
    ref_img = load_frame_rgb(str(args.lif), ref_name)
    tgt_img = load_frame_rgb(str(args.lif), tgt_name)
    print(f"ref:    [{ref_idx}] {ref_name!r} shape={ref_img.shape} channels=RGB")
    print(f"target: [{tgt_idx}] {tgt_name!r} shape={tgt_img.shape} channels=RGB")
    for label, img in (("ref", ref_img), ("target", tgt_img)):
        means = img.reshape(-1, 3).mean(axis=0)
        print(f"  {label} channel means: R={means[0]:.1f} G={means[1]:.1f} B={means[2]:.1f}")

    ref_key = manifest_frame_key(args.lif, ref_idx)
    tgt_key = manifest_frame_key(args.lif, tgt_idx)
    landmark_ids, landmark_xy = read_manifest_landmarks(args.landmarks, ref_key)
    target_ids, target_xy = read_manifest_landmarks(args.landmarks, tgt_key)
    print(
        f"landmarks: {len(landmark_xy)} rows from {args.landmarks.name} "
        f"({ref_key}; manifest pixel coords)"
    )
    if target_ids != landmark_ids:
        raise ValueError("reference and target landmark indices differ")
    target_label = dict(zip(target_ids, target_xy))

    # --- weights: fail loudly and report exact artifacts, no substitution ---
    try:
        disk = DISK.from_pretrained("depth").to(device).eval()
        lg = LightGlue(
            "disk",
            depth_confidence=-1,
            width_confidence=-1,
            filter_threshold=0.0,
        ).to(device).eval()
    except Exception as exc:  # noqa: BLE001 - report the download failure verbatim
        print("\nWEIGHTS LOADED: no")
        print(f"error: {type(exc).__name__}: {exc}")
        print("missing downloads (default kornia paths):")
        print(weight_report())
        return 2
    print("WEIGHTS LOADED: yes (DISK depth-save.pth, LightGlue disk_lightglue_v0-1_arxiv-pth)")

    ref_t = to_tensor(ref_img, device)
    tgt_t = to_tensor(tgt_img, device)
    h0, w0 = ref_t.shape[-2:]
    h1, w1 = tgt_t.shape[-2:]
    k0 = torch.tensor(landmark_xy, dtype=torch.float32, device=device)  # (L,2) x,y
    # kornia LightGlue rejects keypoints outside the image; clamp only to report it.
    if bool(((k0[:, 0] < 0) | (k0[:, 0] > w0 - 1) | (k0[:, 1] < 0) | (k0[:, 1] > h0 - 1)).any()):
        raise ValueError("a landmark falls outside the reference frame")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    with torch.inference_mode():
        _, dense0 = disk.heatmap_and_dense_descriptors(ref_t)  # (1,128,H0,W0)
        d0 = sample_dense(dense0, k0, (w0, h0))[None]  # (1,L,128)
        f1 = disk(tgt_t, n=args.max_keypoints, pad_if_not_divisible=True)[0]
        k1 = f1.keypoints[None]  # (1,N,2)
        d1 = f1.descriptors[None]  # (1,N,128)
        out = lg(
            {
                "image0": {
                    "keypoints": k0[None],
                    "descriptors": d0,
                    "image_size": torch.tensor([[w0, h0]], device=device),
                },
                "image1": {
                    "keypoints": k1,
                    "descriptors": d1,
                    "image_size": torch.tensor([[w1, h1]], device=device),
                },
            }
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime_ms = (time.perf_counter() - t_start) * 1000.0

    matches0 = out["matches0"][0].cpu()
    scores0 = out["matching_scores0"][0].cpu()
    k1_cpu = k1[0].cpu()
    log_assignment = out.get("log_assignment")
    n_valid = int((matches0 >= 0).sum())

    print(f"\ntarget DISK keypoints: {k1_cpu.shape[0]}")
    print(f"matches0: {matches0.tolist()}")
    print(f"matching_scores0: {[round(float(s), 4) for s in scores0]}")
    print(f"match count: {n_valid} / {len(matches0)}")
    print(f"runtime (dense ref + target DISK + LightGlue): {runtime_ms:.1f} ms")
    if device.type == "cuda":
        print(f"peak GPU allocated: {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB")
        print(f"peak GPU reserved:  {torch.cuda.max_memory_reserved(device) / 2**20:.1f} MiB")
    if log_assignment is not None:
        print(f"log_assignment shape: {tuple(log_assignment.shape)}")

    print("\nper-landmark (label columns are the target frame's own manifest coords):")
    print(
        "  lm_idx   ref_x   ref_y   tgt_idx   tgt_x   tgt_y   score"
        "  label_x  label_y    dist"
    )
    dists = []
    for i, (lm_id, (rx, ry)) in enumerate(zip(landmark_ids, landmark_xy)):
        j = int(matches0[i])
        lx, ly = target_label[lm_id]
        if j >= 0:
            tx, ty = (float(v) for v in k1_cpu[j])
            tgt = f"{j:7d} {tx:7.2f} {ty:7.2f}"
            dist = float(np.hypot(tx - lx, ty - ly))
            dists.append(dist)
            dist_s = f"{dist:7.2f}"
        else:
            tgt = f"{'-':>7} {'-':>7} {'-':>7}"
            dist_s = f"{'-':>7}"
        print(
            f"  {lm_id:>6} {rx:7.2f} {ry:7.2f}   {tgt} {float(scores0[i]):7.4f}"
            f"  {lx:7.2f}  {ly:7.2f} {dist_s}"
        )
    if dists:
        print(
            f"  matched-vs-labelled distance: median={np.median(dists):.2f} px, "
            f"mean={np.mean(dists):.2f} px, max={np.max(dists):.2f} px"
        )

    return 0 if n_valid > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
