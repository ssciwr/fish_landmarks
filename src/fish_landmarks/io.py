"""Input discovery, frame naming and CSV output.

One CSV is written per input ``.lif`` as ``<out>/<lif-stem>.csv`` with the
multi-fish contract schema::

    label,frame_key,source_lif,frame_name,view,fish_id,fish_score,
    fish_x0,fish_y0,fish_x1,fish_y1,landmark_index,x,y,confidence

``label`` and ``frame_key`` are the same stable per-frame key
(``<lif-path>#<frame_index:04d>``) so the row is self-describing and the
evaluation harness can resolve it exactly.  ``source_lif`` / ``frame_name`` /
``view`` let the review GUI load the original frame without re-running the
model.  ``fish_score`` is the train-only fish/debris classifier probability;
the per-landmark ``confidence`` is the raw heatmap peak.  ``fish_id`` is 1..N
within a frame (ranked by fish score + mean landmark confidence) and the fish
box is the input-image-pixel box reported for that fish.

``<out>/stage1_frames.csv`` is a sidecar manifest with every attempted frame,
including frames where no fish survived (so ``review`` can queue them as
exclude candidates).
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

from readlif.reader import LifFile

from .loader import channel_names

__all__ = [
    "LifFrameInfo",
    "infer_view",
    "frame_key",
    "source_lif_path",
    "list_lif_frames",
    "input_paths",
    "output_path",
    "write_predictions",
    "write_frame_manifest",
    "read_frame_manifest",
    "COLUMNS",
    "FRAME_COLUMNS",
]

COLUMNS = [
    "label", "frame_key", "source_lif", "frame_name", "view",
    "fish_id", "fish_score",
    "fish_x0", "fish_y0", "fish_x1", "fish_y1",
    "landmark_index", "x", "y", "confidence",
]

FRAME_COLUMNS = [
    "frame_key", "source_lif", "frame_name", "view",
    "projection", "flip_x", "coord_frame", "status", "n_fish",
]

MANIFEST_NAME = "stage1_frames.csv"


def input_paths(path: str) -> list[str]:
    """Return the ``.lif`` files for a file or directory input, sorted."""
    path = os.path.abspath(path)
    if os.path.isdir(path):
        names = sorted(
            n for n in os.listdir(path)
            if n.lower().endswith(".lif") and os.path.isfile(os.path.join(path, n))
        )
        paths = [os.path.join(path, n) for n in names]
        if not paths:
            raise FileNotFoundError(f"no .lif files in directory: {path}")
        return paths
    if not os.path.isfile(path):
        raise FileNotFoundError(f"input not found: {path}")
    if not path.lower().endswith(".lif"):
        raise ValueError(f"input is not a .lif file: {path}")
    return [path]


def infer_view(name: str) -> str:
    """Infer ``f``/``s`` from a frame name (last f/s-like token)."""
    import re

    base = name.strip()
    base = re.sub(r"/series\d+$", "", base, flags=re.IGNORECASE)
    if "/" in base:
        base = base.split("/")[0]
    tokens = re.split(r"[_\s]+", base)
    for tok in reversed(tokens):
        low = tok.casefold()
        if low in {"f", "s", "zf", "zs"}:
            return "f" if low.endswith("f") else "s"
    if base and base[-1].casefold() in {"f", "s"}:
        return base[-1].casefold()
    return ""


def source_lif_path(lif_path: str) -> str:
    """Path string used in ``frame_key`` and in the review-facing CSV."""
    rel = os.path.relpath(os.path.abspath(lif_path), os.getcwd())
    return rel.replace(os.sep, "/")


def frame_key(lif_path: str, index: int) -> str:
    """Stable manifest-style frame key: ``<path-relative-to-cwd>#NNNN``."""
    return f"{source_lif_path(lif_path)}#{index:04d}"


@dataclass
class LifFrameInfo:
    index: int
    name: str
    view: str
    channels: list[str]
    z: int
    scale_x: float | None
    scale_y: float | None
    width: int
    height: int


def list_lif_frames(lif_path: str) -> list[LifFrameInfo]:
    """Enumerate one LIF's image elements with inferred view and channels."""
    lif = LifFile(lif_path)
    out = []
    for idx, image in enumerate(lif.image_list):
        name = str(image["name"])
        dims = image.get("dims")
        z = int(getattr(dims, "z", 1) or 1) if dims is not None else 1
        scale = image.get("scale") or (None, None, None, None)
        sx = float(scale[0]) if scale[0] is not None else None
        sy = float(scale[1]) if scale[1] is not None else None
        try:
            chans = channel_names(lif_path, name)
        except Exception:  # noqa: BLE001 - metadata is optional for view naming
            chans = []
        out.append(
            LifFrameInfo(
                index=idx,
                name=name,
                view=infer_view(name),
                channels=[c.lower() for c in chans],
                z=z,
                scale_x=sx,
                scale_y=sy,
                width=int(getattr(dims, "x", 0) or 0),
                height=int(getattr(dims, "y", 0) or 0),
            )
        )
    return out


def output_path(out_dir: str, lif_path: str) -> str:
    stem = os.path.splitext(os.path.basename(lif_path))[0]
    return os.path.join(out_dir, f"{stem}.csv")


def write_predictions(path: str, rows: list[dict]) -> None:
    """Atomically write the prediction CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in COLUMNS})
    os.replace(tmp, path)


def read_frame_manifest(out_dir: str) -> dict[str, dict]:
    """Return the stage-1 frame manifest keyed by ``frame_key`` (or ``{}``)."""
    path = os.path.join(out_dir, MANIFEST_NAME)
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as fh:
        return {row["frame_key"]: row for row in csv.DictReader(fh)}


def write_frame_manifest(out_dir: str, records: list[dict]) -> None:
    """Merge ``records`` into ``<out>/stage1_frames.csv`` atomically."""
    merged = read_frame_manifest(out_dir)
    for record in records:
        key = record["frame_key"]
        merged[key] = {name: record.get(name, "") for name in FRAME_COLUMNS}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, MANIFEST_NAME)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FRAME_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for key in sorted(merged):
            writer.writerow({name: merged[key].get(name, "") for name in FRAME_COLUMNS})
    os.replace(tmp, path)
