"""Per-frame review state and mirror flags (schema v2).

Findings in ``flags.csv`` are diagnostics only.  The single decision logic is
the ``needs_review`` boolean on a finding plus the per-frame state stored in
``review.csv``:

* ``checked``: the reviewer has screened the frame; it is skipped in later
  review sessions (and never affects training inclusion);
* ``mirror_vertical`` / ``mirror_horizontal``: the reviewer flagged the frame's
  landmarks for a later vertical/horizontal mirror repair;
* ``mirror_*_applied``: ``dataset repair`` applied that axis; applied axes are
  permanent and cannot be mirrored twice.
"""

from __future__ import annotations

from typing import Iterable, Mapping

from .primitives import HORIZONTAL_MIRROR_TOKENS, VERTICAL_MIRROR_TOKENS
from .store import (
    REVIEW_COLUMNS,
    DatasetError,
    DatasetStore,
    is_automatic_row,
    truthy,
    utc_now,
)

__all__ = [
    "MIRROR_AXIS_VERTICAL",
    "MIRROR_AXIS_HORIZONTAL",
    "normalize_mirror_axis",
    "default_review_row",
    "review_state",
    "ensure_review_state",
    "is_checked",
    "set_checked",
    "set_mirror_flag",
    "mark_mirror_applied",
    "applied_mirror_axes",
    "pending_mirror_axes",
    "pending_mirror_frames",
    "frame_needs_review",
    "frame_auto_excluded",
    "pending_review_frames",
    "review_counts",
    "reopen_on_new_findings",
]

MIRROR_AXIS_VERTICAL = "vertical"
MIRROR_AXIS_HORIZONTAL = "horizontal"

_AXIS_COLUMNS = {
    MIRROR_AXIS_VERTICAL: ("mirror_vertical", "mirror_vertical_applied"),
    MIRROR_AXIS_HORIZONTAL: ("mirror_horizontal", "mirror_horizontal_applied"),
}


def normalize_mirror_axis(axis: str) -> str:
    text = str(axis or "").strip().casefold()
    if text in {"vertical", "v", "x", "mirror", "mirror_vertical"}:
        return MIRROR_AXIS_VERTICAL
    if text in {"horizontal", "h", "y", "mirror_horizontal", "mirror-horizontal"}:
        return MIRROR_AXIS_HORIZONTAL
    raise ValueError(f"unknown mirror axis: {axis!r}")


def default_review_row(frame_key: str) -> dict:
    row = {name: "" for name in REVIEW_COLUMNS}
    row.update(
        {
            "frame_key": str(frame_key),
            "checked": "0",
            "checked_at": "",
            "mirror_vertical": "0",
            "mirror_horizontal": "0",
            "mirror_vertical_applied": "0",
            "mirror_horizontal_applied": "0",
        }
    )
    return row


def review_state(store: DatasetStore, frame_key: str) -> dict:
    row = store.review.get(str(frame_key))
    if row is None:
        return default_review_row(frame_key)
    merged = default_review_row(frame_key)
    merged.update(row)
    return merged


def ensure_review_state(store: DatasetStore, frame_key: str) -> dict:
    key = str(frame_key)
    row = store.review.get(key)
    if row is None:
        row = default_review_row(key)
        store.review[key] = row
    else:
        for name, value in default_review_row(key).items():
            row.setdefault(name, value)
    return row


def is_checked(store: DatasetStore, frame_key: str) -> bool:
    return truthy(store.review.get(str(frame_key), {}).get("checked"))


def set_checked(
    store: DatasetStore,
    frame_key: str,
    checked: bool = True,
    *,
    save: bool = True,
) -> dict:
    key = str(frame_key)
    if key not in store.frames:
        raise DatasetError(f"unknown frame: {key!r}")
    row = ensure_review_state(store, key)
    wanted = "1" if checked else "0"
    row["checked"] = wanted
    row["checked_at"] = utc_now() if checked else ""
    if save:
        store.save()
    return row


def set_mirror_flag(
    store: DatasetStore,
    frame_key: str,
    axis: str,
    value: bool = True,
    *,
    save: bool = True,
) -> dict:
    """Set or cancel the reviewer's pending mirror mark for one axis.

    An axis that has already been applied is locked: trying to alter it keeps
    the flag applied and changes nothing.
    """
    key = str(frame_key)
    if key not in store.frames:
        raise DatasetError(f"unknown frame: {key!r}")
    axis_name = normalize_mirror_axis(axis)
    flag_column, applied_column = _AXIS_COLUMNS[axis_name]
    row = ensure_review_state(store, key)
    if truthy(row.get(applied_column)):
        row[flag_column] = "1"
        if save:
            store.save()
        return row
    row[flag_column] = "1" if value else "0"
    if save:
        store.save()
    return row


def mark_mirror_applied(store: DatasetStore, frame_key: str, axis: str) -> dict:
    axis_name = normalize_mirror_axis(axis)
    flag_column, applied_column = _AXIS_COLUMNS[axis_name]
    row = ensure_review_state(store, frame_key)
    row[flag_column] = "1"
    row[applied_column] = "1"
    return row


def applied_mirror_axes(store: DatasetStore, frame_key: str) -> set[str]:
    """Return mirror axes already applied to this frame's stored landmarks."""
    key = str(frame_key)
    state = store.review.get(key, {})
    axes: set[str] = set()
    if truthy(state.get("mirror_vertical_applied")):
        axes.add(MIRROR_AXIS_VERTICAL)
    if truthy(state.get("mirror_horizontal_applied")):
        axes.add(MIRROR_AXIS_HORIZONTAL)

    landmark_tokens: set[str] = set()
    landmark_columns: set[str] = set()
    for row in store.landmarks:
        if row.get("frame_key") != key:
            continue
        landmark_tokens.update(
            part
            for part in str(row.get("transform", "")).casefold().split("+")
            if part
        )
        if truthy(row.get("mirrored_vertical")):
            landmark_columns.add(MIRROR_AXIS_VERTICAL)
        if truthy(row.get("mirrored_horizontal")):
            landmark_columns.add(MIRROR_AXIS_HORIZONTAL)
    if landmark_tokens & VERTICAL_MIRROR_TOKENS:
        axes.add(MIRROR_AXIS_VERTICAL)
    if landmark_tokens & HORIZONTAL_MIRROR_TOKENS:
        axes.add(MIRROR_AXIS_HORIZONTAL)
    axes.update(landmark_columns)
    return axes


def pending_mirror_axes(store: DatasetStore, frame_key: str) -> set[str]:
    """Return mirror axes marked in review but not applied yet."""
    state = review_state(store, frame_key)
    applied = applied_mirror_axes(store, frame_key)
    axes: set[str] = set()
    if truthy(state.get("mirror_vertical")) and MIRROR_AXIS_VERTICAL not in applied:
        axes.add(MIRROR_AXIS_VERTICAL)
    if truthy(state.get("mirror_horizontal")) and MIRROR_AXIS_HORIZONTAL not in applied:
        axes.add(MIRROR_AXIS_HORIZONTAL)
    return axes


def pending_mirror_frames(store: DatasetStore) -> list[str]:
    return sorted(
        key for key in store.frames if pending_mirror_axes(store, key)
    )


def frame_needs_review(store: DatasetStore, frame_key: str) -> bool:
    key = str(frame_key)
    return any(
        row.get("frame_key") == key
        and row.get("finding_id")
        and truthy(row.get("needs_review"))
        for row in store.flags
    )


def frame_auto_excluded(store: DatasetStore, frame_key: str) -> bool:
    key = str(frame_key)
    return any(
        row.get("frame_key") == key
        and truthy(row.get("active"))
        and is_automatic_row(row)
        for row in store.exclusions
    )


def pending_review_frames(
    store: DatasetStore, *, include_auto_excluded: bool = False
) -> list[str]:
    """Return frame keys in the review queue.

    Default queue: unchecked frames with at least one ``needs_review`` finding
    that are not automatically excluded (manually excluded frames stay in the
    queue until checked).  When ``include_auto_excluded`` is true, auto-excluded
    frames are appended at the end so ambiguous/fixable frames come first.
    """
    flagged = sorted(
        {
            str(row.get("frame_key", ""))
            for row in store.flags
            if row.get("frame_key")
            and row.get("finding_id")
            and truthy(row.get("needs_review"))
            and str(row.get("frame_key", "")) in store.frames
        }
    )
    normal: list[str] = []
    auto: list[str] = []
    for key in flagged:
        if is_checked(store, key):
            continue
        if frame_auto_excluded(store, key):
            auto.append(key)
        else:
            normal.append(key)
    return normal + (auto if include_auto_excluded else [])


def review_counts(store: DatasetStore) -> dict[str, int]:
    flags = [
        row for row in store.flags
        if row.get("finding_id") and truthy(row.get("needs_review"))
    ]
    flagged_frames = {
        str(row.get("frame_key", ""))
        for row in flags
        if row.get("frame_key") in store.frames
    }
    checked = {key for key, row in store.review.items() if truthy(row.get("checked"))}
    pending = pending_review_frames(store)
    pending_with_auto = pending_review_frames(store, include_auto_excluded=True)
    return {
        "total_findings": sum(1 for row in store.flags if row.get("finding_id")),
        "review_findings": len(flags),
        "flagged_frames": len(flagged_frames),
        "checked_frames": len(checked & flagged_frames),
        "pending_frames": len(pending),
        "pending_frames_with_auto": len(pending_with_auto),
    }


def reopen_on_new_findings(
    store: DatasetStore, previous_ids: Mapping[str, Iterable[str]]
) -> list[str]:
    """Uncheck frames that gained a new needs_review finding id."""
    current: dict[str, set[str]] = {}
    for row in store.flags:
        if not row.get("finding_id") or not truthy(row.get("needs_review")):
            continue
        key = str(row.get("frame_key", ""))
        if not key:
            continue
        current.setdefault(key, set()).add(str(row["finding_id"]))
    reopened: list[str] = []
    for key, ids in current.items():
        old = {str(item) for item in previous_ids.get(key, ())}
        if ids - old and key in store.review and truthy(store.review[key].get("checked")):
            store.review[key]["checked"] = "0"
            store.review[key]["checked_at"] = ""
            reopened.append(key)
    return sorted(reopened)
