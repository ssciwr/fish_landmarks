"""Dataset directory storage: schemas, atomic I/O, ids and key aliases.

The dataset directory is the single source of truth for the new workflow.  It
stores references to LIF/CSV files and derived metadata only; no image or LIF
copies are written.  All CSV files are written atomically (temporary file in
the same directory followed by :func:`os.replace`), so a failed command never
leaves a half-written file.

Rows are kept internally as dictionaries of strings, exactly as they are read
from and written to the CSV files.  Numeric/boolean fields are formatted with
:func:`format_cell` when a row is built.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

__all__ = [
    "DatasetStore",
    "DatasetError",
    "DatasetConflictError",
    "KeyResolutionError",
    "AmbiguousKeyError",
    "UnknownKeyError",
    "SCHEMA_VERSION",
    "METADATA_NAME",
    "SOURCES_NAME",
    "FRAMES_NAME",
    "LANDMARKS_NAME",
    "SPLIT_NAME",
    "UNMATCHED_NAME",
    "EXCLUSIONS_NAME",
    "EXCLUSIONS_LOG_NAME",
    "FLAGS_NAME",
    "REVIEW_NAME",
    "PROVENANCE_NAME",
    "SCHEMA_FILES",
    "SOURCE_COLUMNS",
    "FRAME_COLUMNS",
    "LANDMARK_COLUMNS",
    "SPLIT_COLUMNS",
    "UNMATCHED_COLUMNS",
    "EXCLUSION_COLUMNS",
    "EXCLUSION_LOG_COLUMNS",
    "FLAG_COLUMNS",
    "REVIEW_COLUMNS",
    "stable_id",
    "format_cell",
    "truthy",
    "utc_now",
    "is_automatic_row",
    "AUTOMATIC_EXCLUSION_SOURCES",
    "DEDUPE_EXCLUSION_REASON",
]

SCHEMA_VERSION = 2
# Sources whose exclusions are applied by a tool rather than by a person.
AUTOMATIC_EXCLUSION_SOURCES = frozenset({"structural"})
DEDUPE_EXCLUSION_REASON = "duplicate_active_exclusion"

METADATA_NAME = "metadata.json"
SOURCES_NAME = "sources.csv"
FRAMES_NAME = "frames.csv"
LANDMARKS_NAME = "landmarks.csv"
SPLIT_NAME = "split.csv"
UNMATCHED_NAME = "unmatched_labels.csv"
EXCLUSIONS_NAME = "exclusions.csv"
EXCLUSIONS_LOG_NAME = "exclusions_log.csv"
FLAGS_NAME = "flags.csv"
REVIEW_NAME = "review.csv"
PROVENANCE_NAME = "provenance.jsonl"

SCHEMA_FILES = (
    METADATA_NAME,
    SOURCES_NAME,
    FRAMES_NAME,
    LANDMARKS_NAME,
    SPLIT_NAME,
    UNMATCHED_NAME,
    EXCLUSIONS_NAME,
    EXCLUSIONS_LOG_NAME,
    FLAGS_NAME,
    REVIEW_NAME,
    PROVENANCE_NAME,
)

SOURCE_COLUMNS = [
    "source_id", "lif", "csv", "view", "lif_sha256", "csv_sha256",
    "added_at", "n_frames", "n_labels",
]

FRAME_COLUMNS = [
    "frame_key", "frame_id", "source_id", "source_lif", "frame_index",
    "frame_name", "view", "fish_id", "stage", "batch", "width", "height",
    "z", "channels", "scale_x", "scale_y", "scale_x_override",
    "scale_y_override", "flip_x", "projection", "calibration_source",
    "green_channel", "n_points", "status", "quality", "label_quality",
    "alignment_score", "lif_sha256", "added_at", "notes",
]

LANDMARK_COLUMNS = [
    "frame_key", "landmark_index", "x_csv", "y_csv", "x", "y", "status",
    "source", "transform", "mirrored_vertical", "mirrored_horizontal",
]

SPLIT_COLUMNS = [
    "frame_key", "view", "fish_id", "frame_id", "split",
]

UNMATCHED_COLUMNS = [
    "label", "csv", "source_id", "view", "label_view", "normalized",
    "n_points", "reason", "candidates",
]

EXCLUSION_COLUMNS = [
    "frame_key", "reason", "source", "timestamp", "automatic", "active",
]

EXCLUSION_LOG_COLUMNS = [
    "frame_key", "action", "reason", "source", "automatic", "timestamp",
]

FLAG_COLUMNS = [
    "finding_id", "frame_key", "landmark_index", "code", "value",
    "threshold", "source", "needs_review", "evidence", "created_at",
]

REVIEW_COLUMNS = [
    "frame_key", "checked", "checked_at", "mirror_vertical",
    "mirror_horizontal", "mirror_vertical_applied",
    "mirror_horizontal_applied",
]


class DatasetError(RuntimeError):
    """Base error for invalid dataset directories or operations."""


class DatasetConflictError(DatasetError):
    """The requested add conflicts with labels already recorded."""


class KeyResolutionError(DatasetError):
    """A frame key/alias could not be resolved."""


class AmbiguousKeyError(KeyResolutionError):
    """An alias matches more than one canonical frame key."""

    def __init__(self, key: str, matches: Iterable[str]):
        self.key = key
        self.matches = sorted(matches)
        listed = ", ".join(self.matches)
        super().__init__(
            f"ambiguous frame key {key!r} matches {len(self.matches)} "
            f"canonical keys: {listed}"
        )


class UnknownKeyError(KeyResolutionError):
    """No frame matches the requested key/alias."""

    def __init__(self, key: str):
        self.key = key
        super().__init__(f"unknown frame key or alias: {key!r}")


def utc_now() -> str:
    """Return a stable ISO-8601 UTC timestamp with a ``Z`` suffix."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def stable_id(*parts: Any, length: int = 16) -> str:
    """Return a deterministic short hash of the stringified parts."""
    payload = "\x1f".join(str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]


def format_cell(value: Any) -> str:
    """Format one dataset-cell value for CSV output.

    Mimics the scratch manifest formatter: floats use twelve significant
    digits, non-finite values keep their explicit spelling, and booleans are
    written as ``True``/``False``.  Empty values become an empty cell.
    """
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.12g}"
    return str(value)


def truthy(value: Any) -> bool:
    """Read a CSV boolean cell (``1``, ``true``, ``yes``) as a bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().casefold() in {"1", "true", "yes", "y"}


def is_automatic_row(row: dict) -> bool:
    """Return true when an exclusion was applied automatically by a tool.

    Both the explicit ``automatic`` flag and the structural source count, so
    ``metadata.counts`` and ``dataset show`` agree on legacy and new rows.
    """
    return truthy(row.get("automatic")) or (
        str(row.get("source", "")) in AUTOMATIC_EXCLUSION_SOURCES
    )


def _atomic_write_csv(
    path: Path, columns: list[str], rows: Iterable[dict], *, sort_key=None
) -> None:
    """Write ``rows`` to ``path`` atomically with a stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = list(rows)
    if sort_key is not None:
        ordered.sort(key=sort_key)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=columns,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in ordered:
                writer.writerow(
                    {name: format_cell(row.get(name, "")) for name in columns}
                )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _exclusion_sort_key(row: dict) -> tuple[str, str, str, str]:
    return (
        row.get("frame_key", ""),
        row.get("source", ""),
        row.get("reason", ""),
        row.get("timestamp", ""),
    )


class DatasetStore:
    """A loaded dataset directory.

    ``frames``, ``sources`` and ``split`` are dictionaries keyed by their
    stable id; ``landmarks``, ``unmatched_labels``, ``exclusions``,
    ``exclusions_log`` and ``flags`` are lists of row dictionaries;
    ``review`` maps frame keys to per-frame review state.  ``metadata`` keeps
    the JSON summary.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.metadata: dict[str, Any] = {}
        self.sources: dict[str, dict] = {}
        self.frames: dict[str, dict] = {}
        self.landmarks: list[dict] = []
        self.split: dict[str, dict] = {}
        self.unmatched_labels: list[dict] = []
        self.exclusions: list[dict] = []
        self.exclusions_log: list[dict] = []
        self.flags: list[dict] = []
        self.review: dict[str, dict] = {}
        self._is_new = False

    # ------------------------------------------------------------------
    # Loading / creating
    # ------------------------------------------------------------------
    @classmethod
    def open(
        cls, path: str | os.PathLike[str], create: bool = False
    ) -> DatasetStore:
        """Open a dataset directory, optionally creating a new one.

        A dataset directory with schema files but no ``metadata.json`` is
        refused rather than overwritten.  Unrelated files in the directory are
        left untouched.
        """
        store = cls(path)
        directory = store.path
        if directory.exists() and not directory.is_dir():
            raise DatasetError(f"dataset path is not a directory: {directory}")

        metadata_path = directory / METADATA_NAME
        if metadata_path.exists():
            store._load()
            return store

        if not create:
            raise DatasetError(
                f"not a dataset directory (no metadata.json): {directory}"
            )

        present = [name for name in SCHEMA_FILES if (directory / name).exists()]
        if present:
            raise DatasetError(
                f"refusing to create a dataset in {directory}: schema file(s) "
                f"present without metadata.json: {', '.join(sorted(present))}"
            )
        directory.mkdir(parents=True, exist_ok=True)
        store._initialise()
        return store

    def _initialise(self) -> None:
        now = utc_now()
        self.metadata = {
            "schema_version": SCHEMA_VERSION,
            "created_at": now,
            "updated_at": now,
            "counts": {},
        }
        self.sources = {}
        self.frames = {}
        self.landmarks = []
        self.split = {}
        self.unmatched_labels = []
        self.exclusions = []
        self.exclusions_log = []
        self.flags = []
        self.review = {}
        self._is_new = True
        self.save()

    def _load(self) -> None:
        metadata_path = self.path / METADATA_NAME
        try:
            with open(metadata_path, encoding="utf-8") as fh:
                self.metadata = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(f"cannot read {metadata_path}: {exc}") from exc
        if not isinstance(self.metadata, dict):
            raise DatasetError(f"invalid metadata.json in {self.path}")
        version = self.metadata.get("schema_version")
        try:
            version_int = int(version)
        except (TypeError, ValueError):
            version_int = 0
        if version_int != SCHEMA_VERSION:
            raise DatasetError(
                f"unsupported dataset schema version {version!r} in "
                f"{self.path}; expected {SCHEMA_VERSION}. Re-add the sources "
                "into a new dataset directory; old schemas are not migrated."
            )

        self.sources = {
            row["source_id"]: row for row in _read_csv(self.path / SOURCES_NAME)
        }
        self.frames = {
            row["frame_key"]: row for row in _read_csv(self.path / FRAMES_NAME)
        }
        self.landmarks = _read_csv(self.path / LANDMARKS_NAME)
        self.split = {
            row["frame_key"]: row for row in _read_csv(self.path / SPLIT_NAME)
        }
        self.unmatched_labels = _read_csv(self.path / UNMATCHED_NAME)
        self.exclusions = _read_csv(self.path / EXCLUSIONS_NAME)
        self.exclusions_log = _read_csv(self.path / EXCLUSIONS_LOG_NAME)
        self.flags = _read_csv(self.path / FLAGS_NAME)
        self.review = {
            row["frame_key"]: row
            for row in _read_csv(self.path / REVIEW_NAME)
            if row.get("frame_key")
        }
        self.normalize_exclusions(log=True)

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def refresh_metadata(self) -> dict[str, Any]:
        """Recompute the metadata counts from the current rows."""
        status_counts = Counter(row.get("status", "") for row in self.frames.values())
        split_counts = Counter(row.get("split", "") for row in self.split.values())
        active = [row for row in self.exclusions if truthy(row.get("active"))]
        automatic = [row for row in active if is_automatic_row(row)]
        exclusion_reasons = Counter(row.get("reason", "") for row in active)
        fish = {
            row.get("fish_id", "")
            for row in self.split.values()
            if row.get("fish_id")
        }
        self.metadata["schema_version"] = SCHEMA_VERSION
        self.metadata["counts"] = {
            "sources": len(self.sources),
            "frames": len(self.frames),
            "labelled_frames": sum(
                1 for row in self.frames.values()
                if _as_int(row.get("n_points")) > 0
            ),
            "usable_frames": status_counts.get("usable", 0),
            "landmarks": len(self.landmarks),
            "usable_landmarks": sum(
                1 for row in self.landmarks if row.get("status") == "usable"
            ),
            "fish": len(fish),
            "split_train": split_counts.get("train", 0),
            "split_validation": split_counts.get("validation", 0),
            "unmatched_labels": len(self.unmatched_labels),
            "active_exclusions": len(active),
            "automatic_exclusions": len(automatic),
            "status_counts": dict(sorted(status_counts.items())),
            "exclusion_reasons": dict(sorted(exclusion_reasons.items())),
        }
        return self.metadata["counts"]

    def save(self) -> None:
        """Write every dataset file atomically and refresh metadata counts."""
        self.normalize_exclusions(log=True)
        self.refresh_metadata()
        self.metadata["updated_at"] = utc_now()
        self.path.mkdir(parents=True, exist_ok=True)

        _atomic_write_csv(
            self.path / SOURCES_NAME,
            SOURCE_COLUMNS,
            self.sources.values(),
            sort_key=lambda row: row.get("source_id", ""),
        )
        _atomic_write_csv(
            self.path / FRAMES_NAME,
            FRAME_COLUMNS,
            self.frames.values(),
            sort_key=lambda row: row.get("frame_key", ""),
        )
        _atomic_write_csv(
            self.path / LANDMARKS_NAME,
            LANDMARK_COLUMNS,
            self.landmarks,
            sort_key=lambda row: (
                row.get("frame_key", ""),
                _as_int(row.get("landmark_index")),
            ),
        )
        _atomic_write_csv(
            self.path / SPLIT_NAME,
            SPLIT_COLUMNS,
            self.split.values(),
            sort_key=lambda row: row.get("frame_key", ""),
        )
        _atomic_write_csv(
            self.path / UNMATCHED_NAME,
            UNMATCHED_COLUMNS,
            self.unmatched_labels,
            sort_key=lambda row: (
                row.get("label", ""),
                row.get("source_id", ""),
                row.get("reason", ""),
            ),
        )
        self._write_exclusion_files()

        _atomic_write_csv(
            self.path / FLAGS_NAME,
            FLAG_COLUMNS,
            self.flags,
            sort_key=lambda row: (
                row.get("frame_key", ""),
                row.get("finding_id", ""),
            ),
        )
        _atomic_write_csv(
            self.path / REVIEW_NAME,
            REVIEW_COLUMNS,
            self.review.values(),
            sort_key=lambda row: row.get("frame_key", ""),
        )
        provenance = self.path / PROVENANCE_NAME
        provenance.touch(exist_ok=True)

        # Metadata last: if a crash interrupts the CSV writes the counts may be
        # stale, but every row file is still a complete, atomically replaced
        # file.  Re-saving repairs the metadata.
        _atomic_write_json(self.path / METADATA_NAME, self.metadata)
        self._is_new = False

    def _write_exclusion_files(self) -> None:
        _atomic_write_csv(
            self.path / EXCLUSIONS_NAME,
            EXCLUSION_COLUMNS,
            self.exclusions,
            sort_key=_exclusion_sort_key,
        )
        _atomic_write_csv(
            self.path / EXCLUSIONS_LOG_NAME,
            EXCLUSION_LOG_COLUMNS,
            self.exclusions_log,
        )

    def save_exclusions(self) -> None:
        """Persist exclusions, their log and refreshed metadata only.

        ``frames.csv``, ``landmarks.csv`` and ``split.csv`` are deliberately not
        rewritten: excluding or including a frame must leave them untouched
        (including the recorded split assignment).
        """
        self.normalize_exclusions(log=True)
        self.refresh_metadata()
        self.metadata["updated_at"] = utc_now()
        self.path.mkdir(parents=True, exist_ok=True)
        self._write_exclusion_files()
        _atomic_write_json(self.path / METADATA_NAME, self.metadata)

    def normalize_exclusions(self, *, log: bool = True) -> list[str]:
        """Keep at most one active exclusion row per frame.

        The structural/automatic row is the primary one; manual or duplicate
        rows are deactivated and an ``include`` dedupe event is appended to the
        audit log.  Returns the frame keys that were normalised.
        """
        active: dict[str, list[dict]] = {}
        for row in self.exclusions:
            if truthy(row.get("active")):
                active.setdefault(row.get("frame_key", ""), []).append(row)

        stamp = utc_now()
        normalised: list[str] = []
        for frame_key, rows in sorted(active.items()):
            if len(rows) < 2:
                continue
            primary = min(
                rows,
                key=lambda row: (
                    0 if str(row.get("source", "")) == "structural" else 1,
                    0 if is_automatic_row(row) else 1,
                    row.get("timestamp", ""),
                ),
            )
            for extra in rows:
                if extra is primary:
                    continue
                extra["active"] = "0"
                extra["timestamp"] = stamp
                if log:
                    self.exclusions_log.append(
                        {
                            "frame_key": frame_key,
                            "action": "include",
                            "reason": DEDUPE_EXCLUSION_REASON,
                            "source": extra.get("source", "")
                            or primary.get("source", ""),
                            "automatic": extra.get("automatic", "")
                            or ("1" if is_automatic_row(extra) else "0"),
                            "timestamp": stamp,
                        }
                    )
            normalised.append(frame_key)
        return normalised

    # ------------------------------------------------------------------
    # Key resolution and exclusion helpers
    # ------------------------------------------------------------------
    def resolve_keys(self, keys: str | Iterable[str]) -> list[str]:
        """Resolve canonical frame keys, frame ids or unique LIF-stem aliases.

        Priority per key: exact ``frame_key``, exact ``frame_id``, then the
        unique ``<lif-stem>#<index:04d>`` alias.  Ambiguous aliases raise
        :class:`AmbiguousKeyError` listing every matching canonical key.
        """
        if isinstance(keys, str):
            requested = [keys]
        else:
            requested = [str(key) for key in keys]

        by_id: dict[str, list[str]] = {}
        by_alias: dict[str, list[str]] = {}
        for frame_key, row in self.frames.items():
            frame_id = row.get("frame_id", "")
            if frame_id:
                by_id.setdefault(frame_id, []).append(frame_key)
            source_lif = row.get("source_lif", "")
            stem = Path(source_lif).stem if source_lif else ""
            if stem:
                index = _as_int(row.get("frame_index"))
                by_alias.setdefault(f"{stem}#{index:04d}", []).append(frame_key)

        resolved: list[str] = []
        for key in requested:
            if key in self.frames:
                resolved.append(key)
                continue
            id_matches = by_id.get(key)
            if id_matches:
                if len(id_matches) > 1:
                    raise AmbiguousKeyError(key, id_matches)
                resolved.append(id_matches[0])
                continue
            alias_matches = by_alias.get(key)
            if alias_matches:
                if len(alias_matches) > 1:
                    raise AmbiguousKeyError(key, alias_matches)
                resolved.append(alias_matches[0])
                continue
            raise UnknownKeyError(key)
        return resolved

    def active_exclusions(self) -> list[dict]:
        """Return every exclusion row currently marked active."""
        return [row for row in self.exclusions if truthy(row.get("active"))]

    def is_excluded(self, frame_key: str) -> bool:
        return any(
            row.get("frame_key") == frame_key
            and truthy(row.get("active"))
            for row in self.exclusions
        )

    def append_provenance(self, event: dict[str, Any]) -> None:
        """Append one JSON event to ``provenance.jsonl``."""
        payload = dict(event)
        payload.setdefault("timestamp", utc_now())
        with open(
            self.path / PROVENANCE_NAME, "a", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps(payload, sort_keys=True) + "\n")


def _as_int(value: Any, default: int = 0) -> int:
    """Best-effort integer read used for ordering and counts."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        try:
            return int(float(str(value)))
        except (TypeError, ValueError):
            return default
