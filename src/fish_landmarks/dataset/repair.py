"""Apply review-marked vertical and/or horizontal mirror repairs.

Review marks live in ``review.csv`` (``mirror_vertical``/``mirror_horizontal``).
``repair`` reads those flags, flips the corresponding landmark coordinates
(``x -> W - x`` and/or ``y -> H - y``), records an applied marker on every
landmark row and on the frame's review state, and appends provenance.  Applied
axes are never flipped twice; re-running the command is a no-op.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .primitives import (
    HORIZONTAL_MIRROR_REPAIR_TOKEN,
    MIRROR_REPAIR_TOKEN,
)
from .review_state import (
    MIRROR_AXIS_HORIZONTAL,
    MIRROR_AXIS_VERTICAL,
    applied_mirror_axes,
    mark_mirror_applied,
    normalize_mirror_axis,
    pending_mirror_axes,
    review_state,
)
from .store import DatasetError, DatasetStore, format_cell, truthy, utc_now

__all__ = [
    "RepairError",
    "RepairResult",
    "repair_mirror",
    "MIRROR_AXIS_VERTICAL",
    "MIRROR_AXIS_HORIZONTAL",
    "MIRROR_REPAIR_TOKEN",
    "HORIZONTAL_MIRROR_REPAIR_TOKEN",
    "MIRRORED_REPAIRED_QUALITY",
    "normalize_mirror_axis",
]

MIRRORED_REPAIRED_QUALITY = "mirrored_repaired"


class RepairError(DatasetError):
    """A mirror repair cannot be applied."""


@dataclass
class RepairResult:
    """Outcome of one :func:`repair_mirror` call."""

    repaired: list[str] = field(default_factory=list)
    already_applied: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    n_landmarks: int = 0
    axes_applied: dict[str, list[str]] = field(default_factory=dict)
    timestamp: str = ""
    provenance_event: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.repaired)


def _as_float(value: Any) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return math.nan


def _span(frame: dict, axis: str) -> float:
    field_name = "width" if axis == MIRROR_AXIS_VERTICAL else "height"
    span = _as_float(frame.get(field_name))
    if not (math.isfinite(span) and span > 0):
        raise RepairError(
            f"frame {frame.get('frame_key', '')!r} has invalid {field_name} "
            f"{frame.get(field_name)!r}; cannot apply {axis} mirror repair"
        )
    return span


def _append_token(transform: str, token: str) -> str:
    parts = [part for part in str(transform or "").split("+") if part]
    if token not in parts:
        parts.append(token)
    return "+".join(parts)


def _frame_landmarks(store: DatasetStore, frame_key: str) -> list[dict]:
    return [
        row for row in store.landmarks
        if row.get("frame_key") == frame_key
    ]


def _selected_frames(
    store: DatasetStore, frames: str | Iterable[str] | None
) -> list[str]:
    if frames is None:
        return sorted(
            key for key in store.frames
            if pending_mirror_axes(store, key)
            or truthy(review_state(store, key).get("mirror_vertical"))
            or truthy(review_state(store, key).get("mirror_horizontal"))
        )
    requested = [frames] if isinstance(frames, str) else list(frames)
    requested = [str(key) for key in requested]
    if not requested:
        raise RepairError("--frames was given but no frame key was supplied")
    resolved = store.resolve_keys(requested)
    unique: list[str] = []
    for key in resolved:
        if key not in unique:
            unique.append(key)
    return unique


def repair_mirror(
    store: DatasetStore,
    frames: str | Iterable[str] | None = None,
    *,
    save: bool = True,
) -> RepairResult:
    """Apply every pending review mirror flag (vertical and/or horizontal).

    When ``frames`` is omitted, all frames with pending mirror marks are
    repaired.  Each axis is applied at most once: applied markers on the
    landmark rows and ``review.csv`` make re-runs a no-op.  All validation and
    span checks happen before any mutation.
    """
    selected = _selected_frames(store, frames)
    timestamp = utc_now()
    result = RepairResult(timestamp=timestamp)

    plan: list[tuple[str, list[str], float, float]] = []
    for key in selected:
        applied = applied_mirror_axes(store, key)
        pending = pending_mirror_axes(store, key)
        if not pending:
            if applied:
                result.already_applied.append(key)
            else:
                result.unchanged.append(key)
            continue
        frame = store.frames[key]
        landmarks = _frame_landmarks(store, key)
        if not landmarks:
            raise RepairError(
                f"frame {key!r} has no landmarks to mirror; flag it only for "
                "labelled frames"
            )
        vertical = MIRROR_AXIS_VERTICAL in pending
        horizontal = MIRROR_AXIS_HORIZONTAL in pending
        if not pending:
            result.already_applied.append(key)
            continue
        vertical_span = _span(frame, MIRROR_AXIS_VERTICAL) if vertical else 0.0
        horizontal_span = _span(frame, MIRROR_AXIS_HORIZONTAL) if horizontal else 0.0
        axes = sorted(pending)
        result.axes_applied[key] = axes
        plan.append((key, axes, vertical_span, horizontal_span))

    if not plan:
        if result.already_applied and not result.unchanged:
            result.warnings.append(
                f"mirror repair already applied to {len(result.already_applied)} "
                "selected frame(s); no coordinates were changed"
            )
        return result

    repaired_landmarks = 0
    for key, axes, vertical_span, horizontal_span in plan:
        landmarks = _frame_landmarks(store, key)
        vertical = MIRROR_AXIS_VERTICAL in axes
        horizontal = MIRROR_AXIS_HORIZONTAL in axes
        for row in landmarks:
            token = []
            if vertical:
                row["x"] = format_cell(vertical_span - _as_float(row.get("x")))
                row["mirrored_vertical"] = "1"
                token.append(MIRROR_REPAIR_TOKEN)
            if horizontal:
                row["y"] = format_cell(horizontal_span - _as_float(row.get("y")))
                row["mirrored_horizontal"] = "1"
                token.append(HORIZONTAL_MIRROR_REPAIR_TOKEN)
            transform = str(row.get("transform", ""))
            for item in token:
                transform = _append_token(transform, item)
            row["transform"] = transform
            repaired_landmarks += 1
        store.frames[key]["label_quality"] = MIRRORED_REPAIRED_QUALITY
        for axis in axes:
            mark_mirror_applied(store, key, axis)
        result.repaired.append(key)

    result.n_landmarks = repaired_landmarks
    event = {
        "event": "mirror_repair",
        "frames": list(result.repaired),
        "axes": {
            key: list(axes) for key, axes in result.axes_applied.items()
        },
        "landmarks_repaired": repaired_landmarks,
        "label_quality": MIRRORED_REPAIRED_QUALITY,
        "timestamp": timestamp,
    }
    result.provenance_event = event
    repairs = store.metadata.setdefault("repairs", [])
    if isinstance(repairs, list):
        repairs.append(dict(event))
    store.append_provenance(event)
    if save:
        store.save()
    return result
