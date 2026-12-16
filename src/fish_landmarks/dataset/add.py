"""Add one LIF + landmark CSV pair to a dataset directory.

Structural validation happens immediately.  Every LIF frame is recorded, even
when its label is unusable, and each structural failure gets an automatic
exclusion.  Nothing is copied: the dataset stores the LIF/CSV paths, their
hashes and the derived frame/landmark rows.

The old ``999.722`` sentinel rule is deliberately absent.  Decimal commas are
decimals, and coordinates are only rejected by the structural checks
(non-finite, ``|value| >= 1e5``, grossly outside the frame, collapsed points).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import primitives as P
from .primitives import read_lif_metadata
from .store import (
    FRAME_COLUMNS,
    SOURCE_COLUMNS,
    DatasetConflictError,
    DatasetError,
    DatasetStore,
    format_cell,
    stable_id,
    truthy,
    utc_now,
)

__all__ = [
    "AddResult",
    "add_source",
    "LANDMARK_COUNT",
    "INVALID_STATUSES",
    "ADVISORY_QUALITY",
]

LANDMARK_COUNT = {"f": 14, "s": 9}
VALUE_LIMIT = 1e5
# Points may sit slightly outside the nominal frame without being a gross
# annotation error.  The margin is 5 % of the axis (at least one pixel).
GROSS_MARGIN_FRACTION = 0.05
COLLAPSED_TOLERANCE_PX = 1.0

INVALID_STATUSES = {
    "wrong_count",
    "view_mismatch",
    "non_finite",
    "gross_out_of_frame",
    "missing_scale",
    "missing_dimensions",
    "duplicate_label",
    "ambiguous_name",
    "collapsed",
    "unhandled_z_stack",
    "missing_green",
    "misregistered",
}
ADVISORY_QUALITY = {
    "ok", "off_specimen", "multi_specimen", "edge_points", "z_stack",
    "recovered_z_stack",
}
_FIXED_LABEL_QUALITY = {"ok", "mirror_fixed", "mirrored_repaired", "misregistered"}

_VIEW_TOKEN_RE = re.compile(
    r"(?i)(?:[_-](?:zf|zs|[fs])|(?<=[0-9])[fs])$"
)


def _match_stem(name: str) -> str:
    """Normalize a frame/label name with its trailing view token removed.

    Newer exports use ``11900_01_A10_f`` for a frame named ``11900_01_A10F``,
    and some multi-view LIFs omit the view token on the LIF side entirely.
    Comparing the view-stripped normalized stem, with the parsed view kept
    separately, matches those names without collapsing ``_f`` and ``_s``
    frames of the same specimen.
    """
    base = P.name_without_series(str(name).strip())
    if "/" in base:
        base = base.split("/")[0]
    return P.normalize_name(_VIEW_TOKEN_RE.sub("", base).strip())


@dataclass
class AddResult:
    """Summary of one :func:`add_source` call."""

    source_id: str
    lif: str
    csv: str
    view: str
    n_frames: int
    n_new_frames: int
    n_labelled_frames: int
    n_landmarks: int
    n_unmatched: int
    n_duplicate: int
    n_automatic_exclusions: int
    split_by: str
    val_fraction: float
    status_counts: dict[str, int] = field(default_factory=dict)
    split_counts: dict[str, int] = field(default_factory=dict)
    split_fractions: dict[str, float] = field(default_factory=dict)
    fish_overlap: int = 0
    fish_overlap_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_flags: int = 0
    flag_counts: dict[str, int] = field(default_factory=dict)
    n_mirror_flags: int = 0
    mirror_flag_counts: dict[str, int] = field(default_factory=dict)
    unresolved_mirror_frames: list[str] = field(default_factory=list)


@dataclass
class _Point:
    x: float
    y: float
    raw_x: str
    raw_y: str
    error: str = ""


@dataclass
class _CsvLabel:
    label: str
    norm: str
    view: str
    points: list[_Point]
    order: int
    frame_key: str = ""
    match_kind: str = ""
    candidates: list[str] = field(default_factory=list)

    @property
    def n_points(self) -> int:
        return len(self.points)


class _LabelTable:
    """The result of matching one CSV's labels against one LIF's frames."""

    def __init__(self) -> None:
        self.winners: dict[str, _CsvLabel] = {}
        self.duplicates: dict[str, list[_CsvLabel]] = {}
        self.ambiguous_frames: set[str] = set()
        self.ambiguous_labels: list[_CsvLabel] = []
        self.unmatched: list[_CsvLabel] = []
        self.losers: list[_CsvLabel] = []


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _stored_path(path: str | os.PathLike[str]) -> str:
    """Return the canonical reference path stored in the dataset."""
    return os.path.abspath(os.path.normpath(os.fspath(path))).replace(os.sep, "/")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc
    return digest.hexdigest()


def _meta_value(meta: Any, name: str, default: Any = None) -> Any:
    if isinstance(meta, Mapping):
        return meta.get(name, default)
    return getattr(meta, name, default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        try:
            return int(float(str(value)))
        except (TypeError, ValueError):
            return default


def _as_float(value: Any) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return math.nan


def _finite_positive(value: Any) -> bool:
    number = _as_float(value)
    return math.isfinite(number) and number > 0.0


def _csv_source_view(csv_path: str) -> str:
    name = Path(csv_path).name.casefold()
    if "frontal" in name:
        return "f"
    if "sagittal" in name:
        return "s"
    return ""


def fish_group_id(fish_id: Any, fallback: str) -> str:
    """Return the whole-fish group id used by split inheritance.

    ``parse_fish_stage`` keeps the view suffix when a name has no explicit
    stage (``11900_01_A1f``).  Stripping a trailing view token keeps the two
    views of one fish in the same split group while leaving staged ids such as
    ``58-2`` unchanged.
    """
    fid = str(fish_id or "").strip()
    if not fid:
        return fallback
    stripped = _VIEW_TOKEN_RE.sub("", fid).strip()
    return stripped or fid


def _read_csv_labels(csv_path: str) -> tuple[list[_CsvLabel], str]:
    """Read and group the CSV's long-format landmark rows by label."""
    try:
        with open(csv_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            field_map = {
                str(name).strip().casefold(): name
                for name in (reader.fieldnames or [])
            }
            label_key = field_map.get("label")
            x_key = field_map.get("x")
            y_key = field_map.get("y")
            if label_key is None or x_key is None or y_key is None:
                raise DatasetError(
                    f"{csv_path}: landmark CSV needs Label, x and y columns; "
                    f"found {reader.fieldnames or []}"
                )
            groups: OrderedDict[str, list[_Point]] = OrderedDict()
            for line_no, row in enumerate(reader, start=2):
                label = str(row.get(label_key) or "").strip()
                if not label:
                    if any(str(value or "").strip() for value in row.values()):
                        raise DatasetError(
                            f"{csv_path}:{line_no}: landmark row has no Label"
                        )
                    continue
                raw_x = str(row.get(x_key) or "")
                raw_y = str(row.get(y_key) or "")
                error = ""
                try:
                    x = P.parse_decimal(raw_x)
                    y = P.parse_decimal(raw_y)
                except ValueError as exc:
                    x = math.nan
                    y = math.nan
                    error = f"{csv_path}:{line_no}: {exc}"
                groups.setdefault(label, []).append(
                    _Point(
                        x=x,
                        y=y,
                        raw_x=raw_x,
                        raw_y=raw_y,
                        error=error,
                    )
                )
    except OSError as exc:
        raise DatasetError(f"cannot read {csv_path}: {exc}") from exc

    labels: list[_CsvLabel] = []
    for order, (label, points) in enumerate(groups.items()):
        labels.append(
            _CsvLabel(
                label=label,
                norm=P.normalize_name(label),
                view=P.parse_view(label),
                points=points,
                order=order,
            )
        )
    return labels, _csv_source_view(csv_path)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def _match_labels(
    metas: list[Any],
    labels: list[_CsvLabel],
    *,
    default_view: str | None = None,
) -> _LabelTable:
    """Match labels by exact frame name, normalized name, then view-stripped stem.

    Unique exact matches claim their frames first.  Only then are normalized
    names considered against frames that are still unclaimed.  Finally a
    normalized comparison with the trailing view token removed handles
    ``name_f``/``nameF`` and LIF frames that omit the view suffix; labels and
    frames with explicit but conflicting views are kept apart.
    """
    exact: dict[str, list[str]] = defaultdict(list)
    normed: dict[str, list[str]] = defaultdict(list)
    stems: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for meta in metas:
        key = _meta_value(meta, "frame_key")
        name = str(_meta_value(meta, "frame_name", ""))
        exact[name].append(key)
        normed[P.normalize_name(name)].append(key)
        view = P.parse_view(name) or (default_view or "")
        stems[_match_stem(name)].append((key, view))

    matches: dict[str, list[tuple[_CsvLabel, str]]] = defaultdict(list)
    table = _LabelTable()
    claimed: set[str] = set()

    def claim(label: _CsvLabel, candidates: list[str], kind: str) -> None:
        label.frame_key = candidates[0]
        label.match_kind = kind
        label.candidates = list(candidates)
        claimed.add(candidates[0])
        matches[candidates[0]].append((label, kind))

    def ambiguous(label: _CsvLabel, candidates: Iterable[str]) -> None:
        label.match_kind = "ambiguous"
        label.candidates = sorted(candidates)
        table.ambiguous_labels.append(label)
        table.ambiguous_frames.update(label.candidates)

    # Phase 1: every label whose exact frame name is unique.
    for label in labels:
        candidates = exact.get(label.label, [])
        if len(candidates) == 1:
            claim(label, candidates, "exact")

    # Phase 2: normalized names against the frames left unclaimed.
    pending: list[_CsvLabel] = []
    for label in labels:
        if label.frame_key:
            continue
        exact_candidates = exact.get(label.label, [])
        if exact_candidates:
            # The exact name is not unique, so it never becomes a winner.
            ambiguous(label, exact_candidates)
            continue
        raw_candidates = normed.get(label.norm, [])
        candidates = [key for key in raw_candidates if key not in claimed]
        if len(candidates) == 1:
            claim(label, candidates, "normalized")
        elif len(candidates) > 1:
            ambiguous(label, candidates)
        elif raw_candidates:
            # Every normalized candidate is already claimed by an exact match:
            # this label is a duplicate of that frame, not a free match.
            target = sorted(raw_candidates)[0]
            label.frame_key = target
            label.match_kind = "normalized"
            label.candidates = sorted(raw_candidates)
            matches[target].append((label, "normalized"))
        else:
            pending.append(label)

    # Phase 3: view-stripped stems against frames still unclaimed.  Prefer
    # candidates whose view agrees (or is unspecified); fall back to a single
    # conflicting-view frame so structural validation reports view_mismatch.
    for label in pending:
        raw = stems.get(_match_stem(label.label), [])
        free = [(key, view) for key, view in raw if key not in claimed]
        label_view = label.view or (default_view or "")
        compatible = [
            key
            for key, view in free
            if not label_view or not view or label_view == view
        ]
        candidates = compatible
        if not candidates and len(free) == 1:
            candidates = [free[0][0]]
        if len(candidates) == 1:
            claim(label, candidates, "normalized")
        elif len(candidates) > 1:
            ambiguous(label, candidates)
        elif raw and not free:
            target = sorted(key for key, _view in raw)[0]
            label.frame_key = target
            label.match_kind = "normalized"
            label.candidates = sorted(key for key, _view in raw)
            matches[target].append((label, "normalized"))
        else:
            label.match_kind = "missing"
            table.unmatched.append(label)

    for frame_key, candidates in matches.items():
        if len(candidates) == 1:
            table.winners[frame_key] = candidates[0][0]
            continue
        # Duplicate CSV labels resolving to one frame: the exact match wins,
        # otherwise the first CSV occurrence.  The frame is invalid either way.
        ranked = sorted(
            candidates,
            key=lambda item: (0 if item[1] == "exact" else 1, item[0].order),
        )
        winner = ranked[0][0]
        table.winners[frame_key] = winner
        table.duplicates[frame_key] = [item[0] for item in candidates]
        for loser, _kind in candidates:
            if loser is not winner:
                table.losers.append(loser)

    # A frame that is only named ambiguously and received no other label is
    # recorded as structurally ambiguous.  Frames with a valid label keep it.
    table.ambiguous_frames -= set(table.winners)
    return table


# ---------------------------------------------------------------------------
# Structural validation
# ---------------------------------------------------------------------------
def _convert_point(
    point: _Point,
    frame: Mapping[str, str],
    *,
    mirror: bool = False,
    mirror_y: bool = False,
) -> tuple[float, float]:
    """Convert CSV micrometres to pixels using the shared primitives rule.

    ``scale_x_override``/``scale_y_override`` win over the LIF scale,
    ``flip_x`` mirrors around the frame width, and ``mirror``/``mirror_y``
    apply explicit vertical (x) or horizontal (y) repairs.  Missing geometry
    yields ``nan`` rather than a guessed coordinate.
    """
    if point.error or not math.isfinite(point.x) or not math.isfinite(point.y):
        return (math.nan, math.nan)
    if not (_finite_positive(frame.get("scale_x")) and
            _finite_positive(frame.get("scale_y"))):
        return (math.nan, math.nan)
    try:
        return P.csv_point_to_pixels(
            point.x,
            point.y,
            frame,
            flip_x=truthy(frame.get("flip_x")),
            mirror=mirror,
            mirror_y=mirror_y,
        )
    except (TypeError, ValueError):
        return (math.nan, math.nan)


def _point_transform(
    frame: Mapping[str, str], *, mirror: bool, mirror_y: bool = False
) -> str:
    """Describe exactly how a landmark row was converted.

    Composable parts are ``scale``, ``override``, ``flip_x``, ``mirror`` and
    ``horizontal_mirror_repair``; a failed conversion has no transform.
    """
    if not (_finite_positive(frame.get("scale_x")) and
            _finite_positive(frame.get("scale_y"))):
        return ""
    parts = ["scale"]
    if (
        str(frame.get("scale_x_override", "")).strip()
        or str(frame.get("scale_y_override", "")).strip()
    ):
        parts.append("override")
    if truthy(frame.get("flip_x")):
        parts.append("flip_x")
    if mirror:
        parts.append("mirror")
    if mirror_y:
        parts.append(P.HORIZONTAL_MIRROR_REPAIR_TOKEN)
    return "+".join(parts)


def _grossly_outside(
    point: _Point,
    frame: Mapping[str, str],
    *,
    mirror: bool = False,
    mirror_y: bool = False,
) -> bool:
    x, y = _convert_point(point, frame, mirror=mirror, mirror_y=mirror_y)
    if not (math.isfinite(x) and math.isfinite(y)):
        # Missing scale/geometry is reported by its own structural status.
        return False
    width = _as_float(frame.get("width"))
    height = _as_float(frame.get("height"))
    if not (_finite_positive(width) and _finite_positive(height)):
        return False
    margin_x = max(1.0, GROSS_MARGIN_FRACTION * width)
    margin_y = max(1.0, GROSS_MARGIN_FRACTION * height)
    return not (
        -margin_x <= x <= width + margin_x
        and -margin_y <= y <= height + margin_y
    )


def _collapsed(
    label: _CsvLabel,
    frame: Mapping[str, str],
    *,
    mirror: bool = False,
    mirror_y: bool = False,
) -> bool:
    points = [
        _convert_point(point, frame, mirror=mirror, mirror_y=mirror_y)
        for point in label.points
    ]
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
        return False
    for index, (x1, y1) in enumerate(points):
        for x2, y2 in points[index + 1:]:
            if math.hypot(x1 - x2, y1 - y2) < COLLAPSED_TOLERANCE_PX:
                return True
    return False


def _frame_structural_failure(frame: Mapping[str, str]) -> str | None:
    """Return a frame-level invalid status, or ``None``.

    ``--view`` scopes the CSV labels; it does not invalidate the other view's
    unlabelled frames.  A view conflict is therefore a label-level check in
    :func:`_label_structural_status`, never a frame-level one.
    """
    if _as_int(frame.get("z"), 1) > 1:
        return "unhandled_z_stack"
    if str(frame.get("green_channel", "")).strip() == "":
        return "missing_green"
    if not (
        _finite_positive(frame.get("scale_x"))
        and _finite_positive(frame.get("scale_y"))
    ):
        return "missing_scale"
    if not (
        _finite_positive(frame.get("width"))
        and _finite_positive(frame.get("height"))
    ):
        return "missing_dimensions"
    return None


def _label_structural_status(
    label: _CsvLabel,
    frame: Mapping[str, str],
    *,
    declared_view: str | None,
    csv_view: str,
    mirror: bool = False,
    mirror_y: bool = False,
) -> str:
    """Return the label's structural status (``usable`` when it passes)."""
    views = {
        view
        for view in (
            str(frame.get("view", "")),
            label.view,
            csv_view,
            declared_view or "",
        )
        if view in {"f", "s"}
    }
    if len(views) > 1:
        return "view_mismatch"

    expected = None
    for view in (
        str(frame.get("view", "")),
        label.view,
        declared_view or "",
        csv_view,
    ):
        if view in LANDMARK_COUNT:
            expected = LANDMARK_COUNT[view]
            break
    if expected is None:
        expected = LANDMARK_COUNT["f"] if label.n_points == 14 else (
            LANDMARK_COUNT["s"] if label.n_points == 9 else None
        )
    if expected is None or label.n_points != expected:
        return "wrong_count"

    if any(point.error for point in label.points):
        return "non_finite"
    values = [
        value
        for point in label.points
        for value in (point.x, point.y)
    ]
    if not all(math.isfinite(value) for value in values):
        return "non_finite"
    if any(abs(value) >= VALUE_LIMIT for value in values):
        return "gross_out_of_frame"
    if any(
        _grossly_outside(point, frame, mirror=mirror, mirror_y=mirror_y)
        for point in label.points
    ):
        return "gross_out_of_frame"
    if _collapsed(label, frame, mirror=mirror, mirror_y=mirror_y):
        return "collapsed"
    return "usable"


_REPAIR_LABEL_QUALITY = {"mirror_fixed", "mirrored_repaired"}


def _quality_for(status: str, existing: Mapping[str, str]) -> tuple[str, str]:
    """Return ``(quality, label_quality)`` for a freshly validated frame.

    Usable frames get ``quality=ok`` unless an advisory quality is already
    recorded.  Invalid frames must not write empty cells: they carry their
    structural status (or the documented ``z_stack`` quality) and an
    established repair/misregistration label quality, otherwise ``unknown``.
    """
    current_quality = str(existing.get("quality", "")).strip()
    current_label_quality = str(existing.get("label_quality", "")).strip()
    if status == "usable":
        quality = current_quality
        if quality not in ADVISORY_QUALITY or quality == "z_stack":
            quality = "ok"
        label_quality = (
            current_label_quality
            if current_label_quality in _FIXED_LABEL_QUALITY
            else "ok"
        )
        return quality, label_quality
    if status == "unhandled_z_stack":
        quality = "z_stack"
    elif current_quality in ADVISORY_QUALITY and current_quality != "ok":
        quality = current_quality
    else:
        quality = status
    label_quality = (
        current_label_quality
        if current_label_quality in _REPAIR_LABEL_QUALITY
        or current_label_quality == "misregistered"
        else "unknown"
    )
    return quality, label_quality


def _note_for(
    status: str,
    label: _CsvLabel | None,
    *,
    candidates: Iterable[str] = (),
) -> str:
    notes: list[str] = []
    if label is not None:
        notes.append(f"label={label.label}")
        if status == "wrong_count":
            notes.append(f"n_points={label.n_points}")
    if status == "duplicate_label":
        notes.append("duplicate_label=multiple_csv_labels")
    if status == "ambiguous_name":
        listed = "|".join(sorted(candidates))
        if listed:
            notes.append(f"ambiguous_candidates={listed}")
    if status == "missing_green":
        notes.append("no_green_lut")
    elif status == "unhandled_z_stack":
        notes.append("z_stack")
    elif status == "missing_scale":
        notes.append("missing_or_zero_scale")
    elif status == "missing_dimensions":
        notes.append("missing_frame_dimensions")
    return "; ".join(notes)


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------
def _old_group_split(store: DatasetStore) -> dict[str, str]:
    old: dict[str, str] = {}
    mixed: set[str] = set()
    for row in store.split.values():
        group = row.get("fish_id", "")
        split = row.get("split", "")
        if not group or split not in {"train", "validation"}:
            continue
        if group in old and old[group] != split:
            mixed.add(group)
        old.setdefault(group, split)
    for group in mixed:
        old.pop(group, None)
    return old


def _update_split(
    store: DatasetStore,
    *,
    val_fraction: float,
    split_by: str,
    seed: int,
    result: AddResult,
) -> None:
    usable = sorted(
        key for key, row in store.frames.items() if row.get("status") == "usable"
    )
    if not usable:
        store.split = {}
        result.split_counts = {}
        result.split_fractions = {}
        return

    usable_set = set(usable)
    old_frame_split = {
        row["frame_key"]: row.get("split", "")
        for row in store.split.values()
        if row.get("frame_key") in usable_set
        and row.get("split") in {"train", "validation"}
    }
    target = float(val_fraction) * len(usable)
    assignments: dict[str, str] = {}

    if split_by == "frame":
        assignments.update(old_frame_split)
        new_keys = [key for key in usable if key not in assignments]
        random.Random(seed).shuffle(new_keys)
        validation = sum(
            1 for split in assignments.values() if split == "validation"
        )
        for key in new_keys:
            if validation < target:
                assignments[key] = "validation"
                validation += 1
            else:
                assignments[key] = "train"
    else:
        group_counts = Counter(
            fish_group_id(
                store.frames[key].get("fish_id", ""), key
            )
            for key in usable
        )
        groups = sorted(group_counts)
        old_group = _old_group_split(store)
        group_split = {
            group: old_group[group]
            for group in groups
            if group in old_group
        }
        new_groups = [group for group in groups if group not in group_split]
        random.Random(seed).shuffle(new_groups)
        validation = sum(
            group_counts[group]
            for group, split in group_split.items()
            if split == "validation"
        )
        for group in new_groups:
            if validation < target:
                group_split[group] = "validation"
                validation += group_counts[group]
            else:
                group_split[group] = "train"
        assignments = {
            key: group_split[
                fish_group_id(store.frames[key].get("fish_id", ""), key)
            ]
            for key in usable
        }

    new_split: dict[str, dict] = {}
    splits_by_group: dict[str, set[str]] = defaultdict(set)
    for key in usable:
        frame = store.frames[key]
        group = fish_group_id(frame.get("fish_id", ""), key)
        split = assignments[key]
        new_split[key] = {
            "frame_key": key,
            "view": frame.get("view", ""),
            "fish_id": group,
            "frame_id": frame.get("frame_id", ""),
            "split": split,
        }
        splits_by_group[group].add(split)
    store.split = new_split

    counts = Counter(row["split"] for row in new_split.values())
    result.split_counts = dict(sorted(counts.items()))
    result.split_fractions = P.frame_fractions(
        {key: row["split"] for key, row in new_split.items()}
    )
    overlap = sorted(
        group
        for group, splits in splits_by_group.items()
        if {"train", "validation"} <= splits
    )
    result.fish_overlap = len(overlap)
    result.fish_overlap_ids = overlap
    if split_by == "frame" and overlap:
        result.warnings.append(
            f"--split-by frame puts {len(overlap)} fish in both train and "
            f"validation: {', '.join(overlap)}"
        )


# ---------------------------------------------------------------------------
# Automatic structural exclusions
# ---------------------------------------------------------------------------
def _recorded_repair_axes(
    store: DatasetStore,
    frame_key: str,
    frame: Mapping[str, str],
    *,
    source_id: str,
) -> set[str]:
    """Return the mirror axes already recorded for this source's frame.

    A repaired frame must keep its mirror on re-add instead of silently
    reverting to the unrepaired coordinates.  Repair state is source-specific:
    when ``--replace-labels`` swaps in a different CSV, that CSV's raw labels
    are converted without inheriting the previous CSV's mirror.
    """
    owners = {
        str(row.get("source", "")).strip()
        for row in store.landmarks
        if row.get("frame_key") == frame_key
    }
    owners.discard("")
    if owners:
        if owners != {str(source_id)}:
            return set()
    elif str(frame.get("source_id", "")).strip() != str(source_id):
        return set()
    axes: set[str] = set()
    tokens: set[str] = set()
    for row in store.landmarks:
        if row.get("frame_key") != frame_key:
            continue
        tokens.update(
            part
            for part in str(row.get("transform", "")).casefold().split("+")
            if part
        )
        if truthy(row.get("mirrored_vertical")):
            axes.add("vertical")
        if truthy(row.get("mirrored_horizontal")):
            axes.add("horizontal")
    if tokens & P.VERTICAL_MIRROR_TOKENS:
        axes.add("vertical")
    if tokens & P.HORIZONTAL_MIRROR_TOKENS:
        axes.add("horizontal")
    # Older repaired frames only carry label_quality, with no mirror token.
    if not axes and str(frame.get("label_quality", "")).strip() in (
        _REPAIR_LABEL_QUALITY
    ):
        axes.add("vertical")
    return axes


def _has_recorded_repair(
    store: DatasetStore,
    frame_key: str,
    frame: Mapping[str, str],
    *,
    source_id: str,
) -> bool:
    """Compatibility wrapper: return true when any mirror axis is recorded."""
    return bool(_recorded_repair_axes(store, frame_key, frame, source_id=source_id))


def _mirror_flag_source_id(row: Mapping[str, Any]) -> str:
    """Return the source recorded in a mirror flag's evidence, if any."""
    try:
        evidence = json.loads(str(row.get("evidence") or "{}"))
    except (TypeError, ValueError):
        return ""
    if not isinstance(evidence, Mapping):
        return ""
    return str(evidence.get("source_id", "")).strip()


def _previous_source_mirror_flags(
    store: DatasetStore, source_id: str, scope: Iterable[str]
) -> dict[str, list[dict]]:
    """Copy this source's existing mirror flags before an add re-scores it."""
    return {
        key: [
            dict(row)
            for row in store.flags
            if row.get("frame_key") == key
            and row.get("source") == "mirror"
            and _mirror_flag_source_id(row) == source_id
        ]
        for key in scope
    }


def _restore_unreadable_mirror_flags(
    store: DatasetStore,
    previous: Mapping[str, list[dict]],
    unreadable: Iterable[str],
) -> list[str]:
    """Keep old mirror findings for frames whose image could not be decoded."""
    from .mirror import MIRROR_SCORES

    rescored = {
        str(row.get("frame_key", ""))
        for row in store.flags
        if row.get("source") == "mirror"
        and row.get("code") == MIRROR_SCORES
    }
    unresolved = sorted(
        key
        for key in set(unreadable)
        if previous.get(key) and key not in rescored
    )
    known_ids = {
        str(row.get("finding_id", ""))
        for row in store.flags
        if str(row.get("finding_id", ""))
    }
    restored = False
    for key in unresolved:
        for row in previous[key]:
            finding_id = str(row.get("finding_id", ""))
            if finding_id and finding_id in known_ids:
                continue
            store.flags.append(dict(row))
            if finding_id:
                known_ids.add(finding_id)
            restored = True
    if restored:
        store.flags.sort(
            key=lambda row: (row.get("frame_key", ""), row.get("finding_id", ""))
        )
    return unresolved


def _last_forced_include_reason(store: DatasetStore, frame_key: str) -> str:
    """Return the reason of the latest forced include, if it is the last event."""
    for row in reversed(store.exclusions_log):
        if row.get("frame_key") != frame_key:
            continue
        reason = str(row.get("reason", ""))
        if row.get("action") == "include" and reason.startswith(
            "forced_include:"
        ):
            return reason.split(":", 1)[1]
        if row.get("action") in {"exclude", "include"}:
            return ""
    return ""


def _primary_exclusion(rows: list[dict]) -> dict:
    """Pick the row to keep active: structural/automatic first."""
    return min(
        rows,
        key=lambda row: (
            0 if row.get("source") == "structural" else 1,
            0 if truthy(row.get("automatic")) else 1,
            row.get("timestamp", ""),
        ),
    )


def _sync_structural_exclusion(
    store: DatasetStore, frame_key: str, status: str, timestamp: str
) -> None:
    """Reconcile the automatic structural exclusion for one frame.

    There is never more than one active row.  A logged forced include survives
    a re-add with the same structural reason; only a changed reason recreates
    the automatic exclusion.
    """
    active = [
        row
        for row in store.exclusions
        if row.get("frame_key") == frame_key and truthy(row.get("active"))
    ]
    if status in INVALID_STATUSES:
        if not active and _last_forced_include_reason(store, frame_key) == status:
            return
        if active:
            primary = _primary_exclusion(active)
            changed = (
                primary.get("reason") != status
                or primary.get("source") != "structural"
                or not truthy(primary.get("automatic"))
            )
            primary.update(
                {
                    "frame_key": frame_key,
                    "reason": status,
                    "source": "structural",
                    "timestamp": timestamp,
                    "automatic": "1",
                    "active": "1",
                }
            )
            for extra in active:
                if extra is primary:
                    continue
                extra["active"] = "0"
                extra["timestamp"] = timestamp
                store.exclusions_log.append(
                    {
                        "frame_key": frame_key,
                        "action": "include",
                        "reason": "duplicate_active_exclusion",
                        "source": extra.get("source", "") or "structural",
                        "automatic": extra.get("automatic", "") or "0",
                        "timestamp": timestamp,
                    }
                )
            if changed:
                store.exclusions_log.append(
                    {
                        "frame_key": frame_key,
                        "action": "exclude",
                        "reason": status,
                        "source": "structural",
                        "automatic": "1",
                        "timestamp": timestamp,
                    }
                )
            return
        store.exclusions.append(
            {
                "frame_key": frame_key,
                "reason": status,
                "source": "structural",
                "timestamp": timestamp,
                "automatic": "1",
                "active": "1",
            }
        )
        store.exclusions_log.append(
            {
                "frame_key": frame_key,
                "action": "exclude",
                "reason": status,
                "source": "structural",
                "automatic": "1",
                "timestamp": timestamp,
            }
        )
        return

    for row in active:
        # Review exclusions are decisions, not structural state: re-adding a
        # source must not silently clear an accepted review recommendation.
        if (
            row.get("source") == "structural"
            or (
                truthy(row.get("automatic"))
                and row.get("source") != "review"
            )
        ):
            row["active"] = "0"
            row["timestamp"] = timestamp
            store.exclusions_log.append(
                {
                    "frame_key": frame_key,
                    "action": "include",
                    "reason": "structural_cleared",
                    "source": "structural",
                    "automatic": "1",
                    "timestamp": timestamp,
                }
            )


# ---------------------------------------------------------------------------
# Public add
# ---------------------------------------------------------------------------
def add_source(
    store: DatasetStore,
    lif_path: str | os.PathLike[str],
    csv_path: str | os.PathLike[str],
    *,
    view: str | None = None,
    val_fraction: float = 0.2,
    split_by: str = "fish",
    seed: int = 0,
    replace_labels: bool = False,
    review: bool = False,
    image_loader=None,
    metadata: list[Any] | None = None,
    save: bool = True,
) -> AddResult:
    """Add one LIF/CSV pair to ``store``.

    ``metadata`` optionally injects :class:`~.primitives.LifFrameMeta` values
    (tests use this to avoid real LIF files).  ``image_loader`` is passed to the
    QC pass and defaults to the production frame loader.  QC always runs during
    add and never blocks the add: problems become review findings.
    """
    del review  # CLI launches the review app after the add
    if view not in (None, "", "f", "s"):
        raise ValueError("view must be 'f', 's' or None")
    if split_by not in {"fish", "frame"}:
        raise ValueError("split_by must be 'fish' or 'frame'")
    fraction = float(val_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("val_fraction must be between 0.0 and 1.0")

    lif_text = _stored_path(lif_path)
    csv_text = _stored_path(csv_path)
    if not os.path.isfile(lif_text):
        raise DatasetError(f"LIF file not found: {lif_text}")
    if not os.path.isfile(csv_text):
        raise DatasetError(f"landmark CSV not found: {csv_text}")

    if metadata is None:
        try:
            metas = read_lif_metadata(lif_text)
        except (OSError, ValueError) as exc:
            raise DatasetError(
                f"cannot read LIF metadata from {lif_text}: {exc}"
            ) from exc
    else:
        metas = list(metadata)
    if not metas:
        raise DatasetError(f"LIF contains no image frames: {lif_text}")

    indices = [_as_int(_meta_value(meta, "frame_index"), -1) for meta in metas]
    if len(set(indices)) != len(indices) or -1 in indices:
        raise DatasetError(
            f"LIF metadata has duplicate or missing frame indices: {lif_text}"
        )

    labels, csv_view = _read_csv_labels(csv_text)
    lif_sha = _sha256(lif_text)
    csv_sha = _sha256(csv_text)
    source_id = stable_id("source", lif_text, csv_text)
    now = utc_now()

    recorded_lif_shas = {
        str(row.get("lif_sha256", "")).strip()
        for row in store.sources.values()
        if row.get("lif") == lif_text and row.get("lif_sha256")
    }
    if recorded_lif_shas and lif_sha not in recorded_lif_shas:
        raise DatasetConflictError(
            f"LIF bytes changed since it was added: {lif_text}; recorded "
            f"sha256 {', '.join(sorted(recorded_lif_shas))} but found "
            f"{lif_sha}. Restore the original LIF, add it under a new path, "
            "or rebuild the dataset; labels are never rebound to changed LIF "
            "bytes."
        )

    # Fish count is a property of the whole source (all of its LIF frames).
    source_fish = {
        fish_group_id(
            _meta_value(meta, "fish_id", "")
            or P.parse_fish_stage(str(_meta_value(meta, "frame_name", "")))[0],
            f"frame{index}",
        )
        for meta, index in zip(metas, indices)
    }
    if split_by == "fish" and len(source_fish) == 1 and fraction not in (0.0, 1.0):
        raise DatasetError(
            f"{lif_text} contains exactly one fish; use --val-fraction 0.0 or "
            "1.0, or pass --split-by frame to split a single fish across "
            "train/validation"
        )

    # Build prospective frames and match labels before mutating the store.
    frame_rows: dict[str, dict] = {}
    for meta, index in zip(metas, indices):
        key = f"{lif_text}#{index:04d}"
        existing = store.frames.get(key)
        row = _merge_frame(
            meta,
            key,
            lif_text,
            source_id,
            lif_sha,
            now,
            existing,
            declared_view=view,
        )
        frame_rows[key] = row

    # Matching needs frame_key/frame_name on the metadata inputs.
    match_metas = []
    for meta, index in zip(metas, indices):
        key = f"{lif_text}#{index:04d}"
        match_metas.append(
            {
                "frame_key": key,
                "frame_name": str(_meta_value(meta, "frame_name", "")),
            }
        )
    table = _match_labels(
        match_metas, labels, default_view=view or csv_view or None
    )

    # Frames of this LIF whose indices disappeared from the freshly read
    # metadata are stale.  They are pruned after the conflict checks, never
    # silently rebound to the new metadata.
    index_set = set(indices)
    stale_keys = sorted(
        key
        for key, row in store.frames.items()
        if row.get("source_lif") == lif_text
        and _as_int(row.get("frame_index"), -1) not in index_set
    )

    # Explicit mirror repairs (vertical and/or horizontal) must survive a
    # re-add.  Capture the recorded axes before clearing this source's labels.
    repair_axes = {
        key: _recorded_repair_axes(
            store,
            key,
            store.frames.get(key, {}),
            source_id=source_id,
        )
        for key in frame_rows
    }
    repair_axes = {
        key: axes for key, axes in repair_axes.items() if axes
    }

    labelled_keys = set(table.winners) | set(table.duplicates)
    conflicts: list[str] = []
    for key in sorted(labelled_keys):
        existing = store.frames.get(key)
        if existing is None or _as_int(existing.get("n_points")) <= 0:
            continue
        owner = existing.get("source_id", "")
        if not owner:
            owners = {
                row.get("source", "")
                for row in store.landmarks
                if row.get("frame_key") == key
            }
            owner = sorted(owner for owner in owners if owner)[0] if owners else ""
        if owner and owner != source_id:
            conflicts.append(key)
    if conflicts and not replace_labels:
        listed = ", ".join(conflicts[:10])
        if len(conflicts) > 10:
            listed += f", ... ({len(conflicts) - 10} more)"
        raise DatasetConflictError(
            f"{len(conflicts)} frame(s) already labelled by another CSV: "
            f"{listed}; pass --replace-labels to replace them"
        )

    previous_review_ids: dict[str, set[str]] = defaultdict(set)
    for flag in store.flags:
        if flag.get("finding_id") and truthy(flag.get("needs_review")):
            key = str(flag.get("frame_key", ""))
            if key:
                previous_review_ids[key].add(str(flag["finding_id"]))

    if stale_keys:
        stale = set(stale_keys)
        for key in stale_keys:
            store.frames.pop(key, None)
        store.landmarks = [
            row for row in store.landmarks if row.get("frame_key") not in stale
        ]
        store.split = {
            key: row
            for key, row in store.split.items()
            if key not in stale
        }
        store.exclusions = [
            row for row in store.exclusions if row.get("frame_key") not in stale
        ]
        store.flags = [
            row for row in store.flags if row.get("frame_key") not in stale
        ]
        for key in stale:
            store.review.pop(key, None)
        from .qc import QC_STATE_KEY

        qc_state = store.metadata.get(QC_STATE_KEY)
        if isinstance(qc_state, dict):
            fingerprints = qc_state.get("frame_fingerprints")
            if isinstance(fingerprints, dict):
                qc_state["frame_fingerprints"] = {
                    key: value
                    for key, value in fingerprints.items()
                    if key not in stale
                }

    # Clear labels this add owns: the whole source on a re-add, or the
    # colliding frames when an explicit replacement was requested.
    cleared: set[str] = set()
    if source_id in store.sources:
        cleared |= _clear_source_labels(store, source_id)
    replace_keys = {
        key for key in labelled_keys if key in conflicts
    } if replace_labels else set()
    for key in replace_keys:
        cleared.add(key)
        _clear_frame_labels(store, key)
        if key not in repair_axes:
            review_row = store.review.get(key)
            if review_row is not None:
                for column in (
                    "mirror_vertical", "mirror_horizontal",
                    "mirror_vertical_applied", "mirror_horizontal_applied",
                ):
                    review_row[column] = "0"

    new_frame_count = 0
    for key, row in frame_rows.items():
        if key not in store.frames:
            new_frame_count += 1
        store.frames[key] = row

    # Apply structural statuses to every frame of this source.  Frames already
    # labelled by a different source are preserved unless this add replaces
    # them.
    evaluated: set[str] = set()
    for key in sorted(frame_rows):
        row = store.frames[key]
        existing_before = frame_rows[key]
        if (
            key not in repair_axes
            and str(existing_before.get("label_quality", "")).strip()
            in _REPAIR_LABEL_QUALITY
        ):
            # A different CSV is replacing these labels: do not carry the old
            # CSV's repair label quality into the new raw coordinates.
            existing_before = dict(existing_before)
            existing_before["label_quality"] = ""
        label = table.winners.get(key)
        preserve_other = (
            label is None
            and key not in table.duplicates
            and key not in table.ambiguous_frames
            and str(row.get("source_id", "")) not in {"", source_id}
            and _as_int(row.get("n_points")) > 0
        )
        if preserve_other:
            continue
        evaluated.add(key)
        status = _frame_structural_failure(row)
        if status is None:
            if key in table.duplicates:
                status = "duplicate_label"
            elif label is None:
                status = (
                    "ambiguous_name"
                    if key in table.ambiguous_frames
                    else "unlabelled"
                )
            else:
                axes = repair_axes.get(key, set())
                status = _label_structural_status(
                    label,
                    row,
                    declared_view=view,
                    csv_view=csv_view,
                    mirror="vertical" in axes,
                    mirror_y="horizontal" in axes,
                )

        row["status"] = status
        if label is not None:
            row["n_points"] = str(label.n_points)
            row["source_id"] = source_id
        elif status == "unlabelled":
            row["n_points"] = "0"
        quality, label_quality = _quality_for(status, existing_before)
        row["quality"] = quality
        row["label_quality"] = label_quality
        if key in table.duplicates:
            row["notes"] = _note_for(status, label)
        elif key in table.ambiguous_frames:
            candidates = sorted(
                label.candidates if label is not None else []
            )
            if not candidates:
                candidates = sorted(
                    {
                        candidate
                        for ambiguous in table.ambiguous_labels
                        if key in ambiguous.candidates
                        for candidate in ambiguous.candidates
                    }
                )
            row["notes"] = _note_for(status, label, candidates=candidates)
        else:
            row["notes"] = _note_for(status, label)

    # Add landmark rows for labels applied by this source.
    store.landmarks = [
        row for row in store.landmarks if row.get("source") != source_id
    ]
    landmark_rows: list[dict] = []
    for key, label in table.winners.items():
        frame = store.frames[key]
        status = frame.get("status", "")
        axes = repair_axes.get(key, set())
        mirror = "vertical" in axes
        mirror_y = "horizontal" in axes
        transform = _point_transform(
            frame, mirror=mirror, mirror_y=mirror_y
        )
        for index, point in enumerate(label.points):
            x, y = _convert_point(
                point, frame, mirror=mirror, mirror_y=mirror_y
            )
            landmark_rows.append(
                {
                    "frame_key": key,
                    "landmark_index": str(index),
                    "x_csv": format_cell(point.x),
                    "y_csv": format_cell(point.y),
                    "x": format_cell(x),
                    "y": format_cell(y),
                    "status": status,
                    "source": source_id,
                    "transform": transform,
                    "mirrored_vertical": "1" if mirror else "0",
                    "mirrored_horizontal": "1" if mirror_y else "0",
                }
            )
    store.landmarks.extend(landmark_rows)

    # Remove stale unmatched labels for this source and record the new ones.
    store.unmatched_labels = [
        row for row in store.unmatched_labels
        if row.get("source_id") != source_id
    ]
    unmatched_rows = _unmatched_rows(
        table, source_id, csv_text, csv_view, view
    )
    store.unmatched_labels.extend(unmatched_rows)
    _prune_resolved_unmatched(store)
    _prune_superseded_unmatched(store)

    # Source row (one row per LIF+CSV add).
    source_row = {name: "" for name in SOURCE_COLUMNS}
    existing_source = store.sources.get(source_id)
    if existing_source:
        source_row.update(existing_source)
    source_row.update(
        {
            "source_id": source_id,
            "lif": lif_text,
            "csv": csv_text,
            "view": view or csv_view or _unique_view(frame_rows.values()),
            "lif_sha256": lif_sha,
            "csv_sha256": csv_sha,
            "added_at": (
                existing_source.get("added_at", now)
                if existing_source else now
            ),
        }
    )
    store.sources[source_id] = source_row

    result = AddResult(
        source_id=source_id,
        lif=lif_text,
        csv=csv_text,
        view=source_row["view"],
        n_frames=len(frame_rows),
        n_new_frames=new_frame_count,
        n_labelled_frames=len(table.winners),
        n_landmarks=len(landmark_rows),
        n_unmatched=sum(
            1 for row in store.unmatched_labels
            if row.get("source_id") == source_id
        ),
        n_duplicate=len(table.duplicates),
        n_automatic_exclusions=0,
        split_by=split_by,
        val_fraction=fraction,
    )
    result.status_counts = dict(sorted(Counter(
        store.frames[key].get("status", "") for key in frame_rows
    ).items()))

    _update_split(
        store,
        val_fraction=fraction,
        split_by=split_by,
        seed=seed,
        result=result,
    )

    exclusions_before = len(store.exclusions)
    touched = evaluated | (cleared - set(frame_rows))
    for key in sorted(touched):
        _sync_structural_exclusion(
            store, key, store.frames.get(key, {}).get("status", ""), now
        )
    result.n_automatic_exclusions = sum(
        1
        for row in store.exclusions[exclusions_before:]
        if truthy(row.get("active")) and truthy(row.get("automatic"))
    )

    # Structural failures are auto-excluded above and also recorded as review
    # findings.  Reconcile them for every touched frame (dropping stale rows for
    # frames that became valid); unchanged findings keep their id/timestamp.
    reconcile_structural_findings(store, touched, created_at=now)

    _refresh_source_counts(store)

    if stale_keys:
        store.append_provenance(
            {
                "event": "lif_frames_pruned",
                "lif": lif_text,
                "source_id": source_id,
                "lif_sha256": lif_sha,
                "frame_keys": stale_keys,
            }
        )

    # Frame QC and mirror/registration scoring run exactly once for this add,
    # sharing one decode pass over the source's frames.  Neither pass excludes
    # frames or changes landmarks/splits; an unreadable frame is recorded as a
    # review finding instead of failing.
    from .mirror import MirrorScorer
    from .qc import IMAGE_UNREADABLE, run_qc

    source_scope = {
        key
        for key, frame in store.frames.items()
        if str(frame.get("source_id", "")).strip() == source_id
    }
    previous_mirror = _previous_source_mirror_flags(
        store, source_id, source_scope
    )
    mirror = MirrorScorer(store, [source_id])
    flags = run_qc(
        store,
        source_ids=[source_id],
        image_loader=image_loader,
        save=False,
        observer=mirror.observe,
        finish=mirror.finish,
    )
    unreadable_keys = {
        str(row.get("frame_key", ""))
        for row in flags
        if row.get("code") == IMAGE_UNREADABLE
    }
    result.unresolved_mirror_frames = _restore_unreadable_mirror_flags(
        store, previous_mirror, unreadable_keys
    )
    if result.unresolved_mirror_frames:
        result.warnings.append(
            f"{len(result.unresolved_mirror_frames)} frame(s) could not be "
            "re-scored for mirror evidence; their previous mirror findings "
            "were preserved as unresolved: "
            f"{', '.join(result.unresolved_mirror_frames)}"
        )
    result.n_flags = len(flags)
    result.flag_counts = dict(sorted(
        Counter(row.get("code", "") for row in flags).items()
    ))
    result.n_mirror_flags = len(mirror.applied)
    result.mirror_flag_counts = dict(sorted(
        Counter(row.get("code", "") for row in mirror.applied).items()
    ))
    unreadable = sum(
        1 for row in flags if row.get("code") == IMAGE_UNREADABLE
    )
    if unreadable:
        result.warnings.append(
            f"{unreadable} frame(s) could not be decoded for QC; "
            "recorded as image_unreadable findings"
        )

    from .review_state import reopen_on_new_findings

    reopen_on_new_findings(store, previous_review_ids)

    if save:
        store.save()
    return result


def _structural_flag(
    store: DatasetStore,
    frame_key: str,
    frame: Mapping[str, str],
    created_at: str,
) -> dict | None:
    """Return the structural review finding for a frame, or None."""
    status = str(frame.get("status", ""))
    reason = status if status in INVALID_STATUSES else ""
    if not reason:
        for row in store.exclusions:
            if (
                row.get("frame_key") == frame_key
                and truthy(row.get("active"))
                and str(row.get("source", "")) == "structural"
                and truthy(row.get("automatic"))
            ):
                reason = str(row.get("reason", "")) or "structural"
                break
    if not reason:
        return None
    from .qc import make_flag

    return make_flag(
        frame_key=frame_key,
        code=reason,
        value=reason,
        threshold="",
        created_at=created_at,
        source="structural",
        needs_review=True,
        evidence={"reason": reason, "status": status},
    )


def reconcile_structural_findings(
    store: DatasetStore,
    frame_keys: Iterable[str] | None = None,
    *,
    created_at: str | None = None,
    save: bool = False,
) -> list[dict]:
    """Create/refresh structural findings and drop stale ones for scope.

    ``frame_keys=None`` reconciles every frame.  Unchanged findings keep their
    id and original ``created_at``; review state is never touched here.
    """
    wanted = None if frame_keys is None else {str(key) for key in frame_keys}
    stamp = created_at or utc_now()
    fresh: dict[str, dict] = {}
    for key in sorted(store.frames):
        if wanted is not None and key not in wanted:
            continue
        row = _structural_flag(store, key, store.frames[key], stamp)
        if row is not None:
            fresh[row["finding_id"]] = row

    current = {
        str(row.get("finding_id", "")): row
        for row in store.flags
        if str(row.get("source", "")) == "structural"
        and (wanted is None or str(row.get("frame_key", "")) in wanted)
    }
    kept: list[dict] = []
    for row in store.flags:
        if str(row.get("source", "")) != "structural":
            kept.append(row)
            continue
        key = str(row.get("frame_key", ""))
        if wanted is not None and key not in wanted:
            kept.append(row)
            continue
        finding = str(row.get("finding_id", ""))
        candidate = fresh.get(finding)
        if candidate is None:
            continue
        old = current.get(finding)
        kept.append(old if old is not None and _same_finding(old, candidate) else candidate)
    present = {str(row.get("finding_id", "")) for row in kept if str(row.get("source", "")) == "structural"}
    for finding, row in fresh.items():
        if finding not in present:
            kept.append(row)
    store.flags = kept
    store.flags.sort(key=lambda row: (row.get("frame_key", ""), row.get("finding_id", "")))
    if save:
        store.save()
    return [
        row for row in store.flags
        if str(row.get("source", "")) == "structural"
        and str(row.get("finding_id", "")) in fresh
    ]


def _same_finding(left: Mapping[str, str], right: Mapping[str, str]) -> bool:
    from .store import FLAG_COLUMNS

    for column in FLAG_COLUMNS:
        if column == "created_at":
            continue
        if str(left.get(column, "")) != str(right.get(column, "")):
            return False
    return True


def _merge_frame(
    meta: Any,
    frame_key: str,
    lif_text: str,
    source_id: str,
    lif_sha: str,
    now: str,
    existing: Mapping[str, str] | None,
    *,
    declared_view: str | None,
) -> dict:
    old = dict(existing) if existing else {name: "" for name in FRAME_COLUMNS}
    frame_name = str(_meta_value(meta, "frame_name", ""))
    derived_fish, derived_stage = P.parse_fish_stage(frame_name)
    meta_view = str(_meta_value(meta, "view", "") or "") or P.parse_view(
        frame_name
    )
    if meta_view in {"f", "s"}:
        frame_view = meta_view
    elif declared_view in {"f", "s"}:
        frame_view = declared_view
    else:
        frame_view = old.get("view", "")
    old["frame_key"] = frame_key
    old["frame_id"] = old.get("frame_id") or stable_id(frame_key)
    old["source_id"] = old.get("source_id") or source_id
    old["source_lif"] = lif_text
    old["frame_index"] = str(_meta_value(meta, "frame_index", ""))
    old["frame_name"] = frame_name
    old["view"] = frame_view
    old["fish_id"] = str(_meta_value(meta, "fish_id", "") or derived_fish)
    old["stage"] = str(_meta_value(meta, "stage", "") or derived_stage)
    old["batch"] = str(_meta_value(meta, "batch", "") or old.get("batch", ""))
    old["width"] = format_cell(_as_int(_meta_value(meta, "width", 0)))
    old["height"] = format_cell(_as_int(_meta_value(meta, "height", 0)))
    old["z"] = format_cell(_as_int(_meta_value(meta, "z", 1), 1))
    channels = _meta_value(meta, "channels", []) or []
    old["channels"] = "|".join(str(channel) for channel in channels)
    old["scale_x"] = format_cell(_meta_value(meta, "scale_x"))
    old["scale_y"] = format_cell(_meta_value(meta, "scale_y"))
    old.setdefault("scale_x_override", "")
    old.setdefault("scale_y_override", "")
    old.setdefault("flip_x", "False")
    old.setdefault("projection", "")
    old.setdefault("calibration_source", "")
    green = _meta_value(meta, "green_channel")
    if green is None:
        hits = [
            index
            for index, channel in enumerate(channels)
            if str(channel).casefold() == "green"
        ]
        green = hits[0] if len(hits) == 1 else None
    old["green_channel"] = "" if green is None else format_cell(green)
    old.setdefault("n_points", "0")
    old.setdefault("status", "")
    old.setdefault("quality", "")
    old.setdefault("label_quality", "")
    old.setdefault("alignment_score", "")
    old["lif_sha256"] = lif_sha
    old["added_at"] = old.get("added_at") or now
    old.setdefault("notes", "")
    return {name: old.get(name, "") for name in FRAME_COLUMNS}


def _unique_view(rows: Iterable[Mapping[str, str]]) -> str:
    views = {row.get("view", "") for row in rows if row.get("view") in {"f", "s"}}
    return views.pop() if len(views) == 1 else ""


def _clear_source_labels(store: DatasetStore, source_id: str) -> set[str]:
    store.landmarks = [
        row for row in store.landmarks if row.get("source") != source_id
    ]
    cleared: set[str] = set()
    for frame_key, frame in store.frames.items():
        if (
            frame.get("source_id") == source_id
            and _as_int(frame.get("n_points")) > 0
        ):
            frame["n_points"] = "0"
            frame["status"] = "unlabelled"
            frame["quality"] = "unlabelled"
            frame["label_quality"] = "unknown"
            frame["notes"] = ""
            cleared.add(frame_key)
    return cleared


def _clear_frame_labels(store: DatasetStore, frame_key: str) -> None:
    store.landmarks = [
        row for row in store.landmarks if row.get("frame_key") != frame_key
    ]
    frame = store.frames.get(frame_key)
    if frame is not None:
        frame["n_points"] = "0"
        frame["status"] = "unlabelled"
        frame["quality"] = "unlabelled"
        frame["label_quality"] = "unknown"
        frame["notes"] = ""


def _prune_resolved_unmatched(store: DatasetStore) -> None:
    """Drop unmatched rows whose label now names a labelled dataset frame.

    Labels are matched within the LIF being added (a batch CSV contains labels
    for several LIFs).  Once another LIF is added, its labels become matched
    and the earlier cross-LIF "unmatched" rows are no longer unresolved.  Only
    labels naming a frame that actually carries labels are removed; labels for
    an existing but still-unlabelled frame stay visible.
    """
    if not store.unmatched_labels:
        return

    exact: dict[str, list[str]] = defaultdict(list)
    normed: dict[str, list[str]] = defaultdict(list)
    for key, frame in store.frames.items():
        name = frame.get("frame_name", "")
        exact[name].append(key)
        normed[P.normalize_name(name)].append(key)

    kept: list[dict] = []
    for row in store.unmatched_labels:
        reason = row.get("reason", "")
        if reason != "no_lif_frame":
            kept.append(row)
            continue
        label = row.get("label", "")
        candidates = exact.get(label, [])
        if not candidates:
            candidates = normed.get(P.normalize_name(label), [])
        resolved = (
            len(candidates) == 1
            and _as_int(store.frames.get(candidates[0], {}).get("n_points")) > 0
        )
        if not resolved:
            kept.append(row)
    store.unmatched_labels = kept


def _prune_superseded_unmatched(store: DatasetStore) -> None:
    """Drop unresolved rows belonging to a superseded CSV/LIF pair.

    After ``--replace-labels`` the previous CSV stops owning any labels for a
    LIF that another source now labels.  Its ``no_lif_frame`` rows must not
    accumulate on every re-add.  Rows for a source that simply has no matching
    frames yet (for example a batch CSV added against another LIF first) are
    kept, and exact duplicates are collapsed.
    """
    if not store.unmatched_labels:
        return

    owners = {
        row.get("source", "") for row in store.landmarks if row.get("source")
    }
    owners |= {
        row.get("source_id", "")
        for row in store.frames.values()
        if _as_int(row.get("n_points")) > 0
    }
    owners.discard("")

    lif_by_source: dict[str, str] = {
        source_id: row.get("lif", "")
        for source_id, row in store.sources.items()
    }
    for row in store.frames.values():
        source_id = row.get("source_id", "")
        if source_id and source_id not in lif_by_source:
            lif_by_source[source_id] = row.get("source_lif", "")
    lifs_with_owners = {
        lif_by_source[source_id]
        for source_id in owners
        if lif_by_source.get(source_id)
    }
    superseded = {
        source_id
        for source_id, row in store.sources.items()
        if source_id not in owners and row.get("lif", "") in lifs_with_owners
    }

    kept: list[dict] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for row in store.unmatched_labels:
        if row.get("source_id", "") in superseded:
            continue
        key = (
            row.get("source_id", ""),
            row.get("label", ""),
            row.get("csv", ""),
            row.get("reason", ""),
            row.get("candidates", ""),
        )
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    store.unmatched_labels = kept


def _unmatched_rows(
    table: _LabelTable,
    source_id: str,
    csv_text: str,
    csv_view: str,
    declared_view: str | None,
) -> list[dict]:
    rows: list[dict] = []
    for label in table.ambiguous_labels:
        rows.append(
            _unmatched_row(
                label, source_id, csv_text, csv_view, declared_view,
                reason="ambiguous_frame",
                candidates=label.candidates,
            )
        )
    for label in table.losers:
        rows.append(
            _unmatched_row(
                label, source_id, csv_text, csv_view, declared_view,
                reason="duplicate_frame",
                candidates=[label.frame_key],
            )
        )
    for label in table.unmatched:
        rows.append(
            _unmatched_row(
                label, source_id, csv_text, csv_view, declared_view,
                reason="no_lif_frame",
                candidates=[],
            )
        )
    # A label that appeared more than once as a separate CSV group cannot be
    # represented by the grouped reader, but identical label text is normal in
    # long-format CSVs.  Nothing further to do here.
    return rows


def _unmatched_row(
    label: _CsvLabel,
    source_id: str,
    csv_text: str,
    csv_view: str,
    declared_view: str | None,
    *,
    reason: str,
    candidates: Iterable[str],
) -> dict:
    return {
        "label": label.label,
        "csv": csv_text,
        "source_id": source_id,
        "view": declared_view or csv_view,
        "label_view": label.view,
        "normalized": label.norm,
        "n_points": str(label.n_points),
        "reason": reason,
        "candidates": "|".join(sorted(candidates)),
    }


def _refresh_source_counts(store: DatasetStore) -> None:
    frames_by_lif = Counter(
        row.get("source_lif", "") for row in store.frames.values()
    )
    labels_by_source = Counter(
        row.get("source_id", "")
        for row in store.frames.values()
        if _as_int(row.get("n_points")) > 0
    )
    for source_id, row in store.sources.items():
        row["n_frames"] = str(frames_by_lif.get(row.get("lif", ""), 0))
        row["n_labels"] = str(labels_by_source.get(source_id, 0))
