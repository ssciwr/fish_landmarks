"""Reusable dataset primitives: LIF metadata, names, numbers and splits.

These helpers are extracted from the scratch manifest builder so the package
dataset workflow can use them without importing anything from ``.scratch``.
The conversion deliberately keeps the CSV micrometre convention: coordinates
are multiplied per axis by the LIF scale (pixels per micrometre), use the
top-left origin, and start unflipped.  Explicit vertical (left/right) and
horizontal (top/bottom) mirror repairs can flip x or y respectively.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from readlif.reader import LifFile

from ..loader import _find_image_description, _parse_layout

__all__ = [
    "LifFrameMeta",
    "read_lif_metadata",
    "name_without_series",
    "parse_view",
    "parse_fish_stage",
    "normalize_name",
    "names_equivalent",
    "parse_decimal",
    "csv_point_to_pixels",
    "MIRROR_REPAIR_TOKEN",
    "HORIZONTAL_MIRROR_REPAIR_TOKEN",
    "VERTICAL_MIRROR_TOKENS",
    "HORIZONTAL_MIRROR_TOKENS",
    "assign_whole_fish_splits",
    "frame_fractions",
]

MIRROR_REPAIR_TOKEN = "mirror_repair"
HORIZONTAL_MIRROR_REPAIR_TOKEN = "horizontal_mirror_repair"
VERTICAL_MIRROR_TOKENS = frozenset({"mirror", MIRROR_REPAIR_TOKEN})
HORIZONTAL_MIRROR_TOKENS = frozenset(
    {"horizontal_mirror", HORIZONTAL_MIRROR_REPAIR_TOKEN}
)

_NUMERIC_RE = re.compile(r"0*\d+")
_STAGE_RE = re.compile(r"^(?:\d+dph|stage\d+|srage\d+)$", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?$"
)
_SERIES_RE = re.compile(r"/series\d+$", re.IGNORECASE)

_TRAIN = "train"
_VALIDATION = "validation"


@dataclass
class LifFrameMeta:
    """Metadata for one LIF image element, read without loading pixel data."""

    frame_index: int
    frame_name: str
    view: str
    fish_id: str
    stage: str
    width: int
    height: int
    z: int
    scale_x: float | None
    scale_y: float | None
    channels: list[str]
    batch: str = ""

    @property
    def green_channel(self) -> int | None:
        """Index of the unique ``Green`` LUT, or ``None`` when absent."""
        hits = [
            index
            for index, channel in enumerate(self.channels)
            if channel.casefold() == "green"
        ]
        return hits[0] if len(hits) == 1 else None


def name_without_series(name: str) -> str:
    """Drop readlif's ``/SeriesNNN`` suffix from a frame name."""
    return _SERIES_RE.sub("", name.strip())


def parse_view(name: str) -> str:
    """Return ``f``/``s`` from the last f/s-like token in a frame name."""
    base = name_without_series(name)
    if "/" in base:
        base = base.split("/")[0]
    tokens = re.split(r"[_\s]+", base)
    for token in reversed(tokens):
        low = token.casefold()
        if low in {"f", "s", "zf", "zs"}:
            return "f" if low.endswith("f") else "s"
    if base and base[-1].casefold() in {"f", "s"}:
        return base[-1].casefold()
    return ""


def parse_fish_stage(name: str) -> tuple[str, str]:
    """Split a frame name into ``(fish_id, stage)``.

    A stage token is one of ``1dph``, ``stage35`` or the legacy ``srage``
    spelling. Names without a stage (for example test-dataset frames) return
    the base name and an empty stage.
    """
    base = name_without_series(name)
    if "/" in base:
        base = base.split("/")[0]
    tokens = base.split("_")
    for index, token in enumerate(tokens):
        if _STAGE_RE.match(token):
            stage = token.casefold().replace("srage", "stage")
            return "_".join(tokens[:index]), stage
    return base.rstrip("_ "), ""


def normalize_name(name: str) -> str:
    """Case-fold, drop the series suffix and canonicalise numeric groups.

    Numeric underscore/hyphen groups are stripped of zero padding
    individually, so ``10-1_1dph_08_s`` and ``10-1_1dph_8_s`` match.
    """
    text = name.strip().casefold()
    text = _SERIES_RE.sub("", text)
    text = text.rstrip("_ ")
    parts = re.split(r"([_-])", text)
    folded = [
        str(int(part)) if _NUMERIC_RE.fullmatch(part) else part
        for part in parts
    ]
    return "".join(folded).rstrip("_ ")


def names_equivalent(a: str, b: str) -> bool:
    """Return true for an exact match or the shared normalized identity."""
    return a == b or normalize_name(a) == normalize_name(b)


def parse_decimal(raw: str) -> float:
    """Parse a CSV decimal with either a comma or a point separator.

    Decimal commas are numeric: ``999,722`` becomes ``999.722``. There is no
    sentinel interpretation here; finiteness and range checks belong to the
    structural validation stage. Non-finite spellings (``nan``/``inf``) are
    left for that stage to reject rather than treated as special coordinates.
    """
    text = str(raw).strip()
    if not text:
        raise ValueError("empty decimal value")
    if not _NUMBER_RE.fullmatch(text):
        if text.casefold() in {
            "nan", "+nan", "-nan",
            "inf", "+inf", "-inf",
            "infinity", "+infinity", "-infinity",
        }:
            return float(text)
        raise ValueError(f"not a decimal number: {raw!r}")
    return float(text.replace(",", "."))


def _meta_value(meta: Any, key: str) -> Any:
    """Read a metadata field from a mapping (CSV row) or an object."""
    if isinstance(meta, Mapping):
        return meta.get(key)
    return getattr(meta, key, None)


def _scale_for(meta: Any, axis: str) -> float:
    """Return the per-frame override or the LIF scale for one axis."""
    override = _meta_value(meta, f"{axis}_override")
    value = override if override not in (None, "") else _meta_value(meta, axis)
    if value in (None, ""):
        raise ValueError(f"missing {axis} scale for frame")
    return float(value)


def csv_point_to_pixels(
    x_csv: float,
    y_csv: float,
    meta: Any,
    *,
    flip_x: bool = False,
    flip_y: bool = False,
    mirror: bool = False,
    mirror_y: bool = False,
) -> tuple[float, float]:
    """Convert one CSV micrometre point to input-image pixels.

    Uses ``x_px = x_csv * scale_x`` and ``y_px = y_csv * scale_y`` with the
    top-left origin. ``meta`` may be a :class:`LifFrameMeta`, any object with
    the same attributes, or a mapping such as a ``frames.csv`` row;
    ``scale_x_override``/``scale_y_override`` take precedence when present.
    Vertical mirrors (``flip_x``/``mirror``) change x around the frame width,
    while horizontal mirrors (``flip_y``/``mirror_y``) change y around the
    frame height.
    """
    scale_x = _scale_for(meta, "scale_x")
    scale_y = _scale_for(meta, "scale_y")
    x = float(x_csv) * scale_x
    y = float(y_csv) * scale_y
    if flip_x or mirror:
        width = _meta_value(meta, "width")
        if width in (None, ""):
            raise ValueError("missing frame width for vertical mirror")
        if flip_x:
            x = float(width) - x
        if mirror:
            x = float(width) - x
    if flip_y or mirror_y:
        height = _meta_value(meta, "height")
        if height in (None, ""):
            raise ValueError("missing frame height for horizontal mirror")
        if flip_y:
            y = float(height) - y
        if mirror_y:
            y = float(height) - y
    return x, y


def _fish_frame_counts(groups: Any) -> dict[str, int]:
    """Normalise supported group representations to ``fish -> frame count``.

    A mapping may carry either counts or per-fish frame collections; an
    iterable of frame records is grouped by their ``fish_id``.
    """
    if isinstance(groups, Mapping):
        counts: dict[str, int] = {}
        for fish, value in groups.items():
            if isinstance(value, int) and not isinstance(value, bool):
                count = int(value)
            elif isinstance(value, str):
                count = 1
            else:
                try:
                    count = len(value)
                except TypeError as exc:
                    raise ValueError(
                        f"cannot count frames for fish {fish!r}"
                    ) from exc
            counts[str(fish)] = count
        return counts

    counts = {}
    for record in groups:
        if isinstance(record, Mapping):
            fish = record.get("fish_id")
        else:
            fish = getattr(record, "fish_id", None)
        if fish is None:
            raise ValueError("group records must expose a fish_id")
        key = str(fish)
        counts[key] = counts.get(key, 0) + 1
    return counts


def assign_whole_fish_splits(
    groups: Mapping[str, Any] | Iterable[Any],
    val_fraction: float,
    seed: int = 0,
) -> dict[str, str]:
    """Assign whole fish to deterministic train/validation groups.

    ``groups`` maps each fish identifier to its number of usable frames (or to
    its frame collection), or is an iterable of frame records with ``fish_id``.
    Sorted fish identifiers are shuffled with ``random.Random(seed)`` and the
    validation set grows until it reaches ``val_fraction`` of the frames, so a
    whole fish never straddles the split. The actual fraction may overshoot the
    request because fish are indivisible; use :func:`frame_fractions` on the
    resulting per-frame labels to report it.
    """
    fraction = float(val_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("val_fraction must be between 0.0 and 1.0")
    counts = _fish_frame_counts(groups)
    if any(count < 0 for count in counts.values()):
        raise ValueError("fish frame counts must be non-negative")

    assigned = {fish: _TRAIN for fish in counts}
    total = sum(counts.values())
    if fraction == 1.0:
        return {fish: _VALIDATION for fish in sorted(counts)}
    if not counts or total == 0 or fraction == 0.0:
        return {fish: assigned[fish] for fish in sorted(assigned)}

    fish_ids = sorted(counts)
    random.Random(seed).shuffle(fish_ids)
    target = fraction * total
    validation_frames = 0
    for fish in fish_ids:
        if validation_frames >= target:
            break
        assigned[fish] = _VALIDATION
        validation_frames += counts[fish]
    return {fish: assigned[fish] for fish in sorted(assigned)}


def _split_label(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        label = value.get("split")
    else:
        label = getattr(value, "split", None)
    if label is None:
        raise ValueError(f"cannot read a split label from {value!r}")
    return str(label)


def frame_fractions(
    splits: Mapping[str, Any] | Iterable[Any],
) -> dict[str, float]:
    """Return the actual frame fraction per split label.

    ``splits`` may be a mapping of frame key to split label, a mapping of split
    label to frame count, or an iterable of labels / rows with a ``split``
    field. Empty input returns an empty mapping.
    """
    if isinstance(splits, Mapping):
        values = list(splits.values())
        if values and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in values
        ):
            counts = Counter(
                {str(label): int(count) for label, count in splits.items()}
            )
        else:
            counts = Counter(_split_label(value) for value in values)
    else:
        counts = Counter(_split_label(value) for value in splits)
    total = sum(counts.values())
    if not total:
        return {}
    return {label: counts[label] / total for label in sorted(counts)}


def _batch_from_path(path: str) -> str:
    match = re.search(r"[\\/]Batch(\d+)", path)
    if match:
        return match.group(1)
    if "/Test_dataset/" in path or "\\Test_dataset\\" in path:
        return "test"
    return ""


def read_lif_metadata(path: str | Path) -> list[LifFrameMeta]:
    """Read per-image LIF metadata without loading any pixel frames.

    The LIF XML header supplies dimensions, scale and channel LUT names; the
    frame names and readlif dimension objects supply the view and fish/stage.
    """
    lif_path = str(path)
    lif = LifFile(lif_path)
    batch = _batch_from_path(lif_path)
    frames: list[LifFrameMeta] = []
    for index, image in enumerate(lif.image_list):
        name = str(image["name"])
        dims = image.get("dims")
        scale = image.get("scale") or (None, None, None, None)
        fish_id, stage = parse_fish_stage(name)
        description = _find_image_description(lif.xml_root, name)
        layout = _parse_layout(description)
        frames.append(
            LifFrameMeta(
                frame_index=index,
                frame_name=name,
                view=parse_view(name),
                fish_id=fish_id,
                stage=stage,
                width=int(getattr(dims, "x", 0) or 0),
                height=int(getattr(dims, "y", 0) or 0),
                z=int(getattr(dims, "z", 1) or 1),
                scale_x=(
                    float(scale[0]) if scale[0] is not None else None
                ),
                scale_y=(
                    float(scale[1]) if scale[1] is not None else None
                ),
                channels=[
                    lut for lut, _byte_offset, _sample_offset in layout.channels
                ],
                batch=batch,
            )
        )
    return frames
