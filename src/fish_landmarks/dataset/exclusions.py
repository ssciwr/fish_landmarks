"""Persistent frame exclusions for a dataset directory.

Excluding a frame records dataset state only: the frame row, its landmark rows
and the recorded split are left exactly as they were.  Training and selection
code asks :func:`effective_keys` / :func:`is_excluded` which frames are usable.

``exclusions.csv`` holds the current effective exclusion per frame (at most one
active row per frame key); ``exclusions_log.csv`` is the append-only audit trail
of every accepted exclude/include action.

A manual include of an exclusion that was applied automatically (``automatic``
or ``source="structural"``) is refused unless ``force=True``.  Forced includes
deactivate the automatic row and are logged as ``forced_include:<reason>`` so
the override stays visible in the audit trail.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from .store import (
    AUTOMATIC_EXCLUSION_SOURCES,
    DatasetError,
    DatasetStore,
    is_automatic_row,
    truthy,
    utc_now,
)

__all__ = [
    "ExclusionResult",
    "ExcludeRefusedError",
    "IncludeRefusedError",
    "exclude_frames",
    "include_frames",
    "effective_keys",
    "excluded_keys",
    "is_excluded",
    "exclusion_summary",
    "AUTOMATIC_SOURCES",
]

# Sources whose exclusions are applied by a tool rather than by a person.
AUTOMATIC_SOURCES = AUTOMATIC_EXCLUSION_SOURCES


class ExcludeRefusedError(DatasetError):
    """A manual exclusion would downgrade an automatic exclusion."""

    def __init__(self, blocked: Iterable[tuple[str, str]]):
        self.blocked = sorted(blocked)
        self.keys = [key for key, _reason in self.blocked]
        listed = ", ".join(
            f"{key} ({reason or 'automatic'})" for key, reason in self.blocked
        )
        super().__init__(
            f"{len(self.keys)} frame(s) already have an automatic structural "
            f"exclusion and a manual exclusion would downgrade them: {listed}; "
            "pass --force (or force=True) to override explicitly"
        )


class IncludeRefusedError(DatasetError):
    """A frame excluded automatically can only be included with ``force``."""

    def __init__(self, blocked: Iterable[tuple[str, str]]):
        self.blocked = sorted(blocked)
        self.keys = [key for key, _reason in self.blocked]
        listed = ", ".join(
            f"{key} ({reason or 'automatic'})" for key, reason in self.blocked
        )
        super().__init__(
            f"{len(self.keys)} frame(s) were excluded automatically and need "
            f"an explicit forced include: {listed}; pass --force (or "
            f"force=True) to include them anyway"
        )


@dataclass
class ExclusionResult:
    """Outcome of one exclude/include call."""

    action: str
    keys: list[str]
    changed: list[str] = field(default_factory=list)
    newly: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    forced: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def exclude_frames(
    store: DatasetStore,
    keys: str | Iterable[str],
    reason: str,
    source: str = "manual",
    timestamp: str | None = None,
    automatic: bool = False,
    *,
    force: bool = False,
    save: bool = True,
) -> ExclusionResult:
    """Exclude ``keys`` from training/selection, keeping every dataset row.

    All keys are resolved before anything is mutated, so an ambiguous alias or
    an unknown key changes nothing.  An already excluded frame is updated in
    place (reason/source/timestamp) instead of gaining a second active row.

    Re-excluding an automatically excluded frame never silently downgrades it
    to manual.  Without ``force`` the automatic classification is preserved (an
    idempotent same-reason update is allowed); a genuinely declassifying change
    is refused and changes nothing.  ``force`` allows the downgrade and records
    an override event in the audit log.
    """
    label = str(reason or "").strip()
    if not label:
        raise ValueError("an exclusion needs a non-empty reason")
    origin = str(source or "manual").strip() or "manual"
    stamp = _stamp(timestamp)
    resolved = _resolve(store, keys)
    auto_cell = "1" if automatic else "0"
    declassifies = (not automatic) or origin not in AUTOMATIC_SOURCES

    blocked: list[tuple[str, str]] = []
    if declassifies:
        for key in resolved:
            automatic_rows = [
                row for row in _active_rows(store, key) if _is_automatic(row)
            ]
            if not automatic_rows:
                continue
            old_reason = automatic_rows[0].get("reason", "")
            if label != old_reason:
                blocked.append((key, old_reason))
    if blocked and not force:
        raise ExcludeRefusedError(blocked)

    newly: list[str] = []
    changed: list[str] = []
    forced: list[str] = []
    for key in resolved:
        active = _active_rows(store, key)
        old_reason = ""
        preserve_automatic = False
        if active:
            row = _primary_active_row(active)
            # Collapse legacy duplicate active rows onto the primary one.
            for extra in active:
                if extra is row:
                    continue
                extra["active"] = "0"
                extra["timestamp"] = stamp
            auto_rows = [item for item in active if _is_automatic(item)]
            if auto_rows:
                old_reason = auto_rows[0].get("reason", "")
                override = (
                    force and declassifies and label != old_reason
                )
                if override:
                    forced.append(key)
                else:
                    preserve_automatic = True
        else:
            row = _inactive_row(store, key) or {}
            if row:
                # Reuse the frame's inactive row so exclusions.csv keeps one
                # row per frame instead of growing on every toggle.
                store.exclusions.remove(row)
            else:
                row = {"frame_key": key}
            store.exclusions.append(row)
            newly.append(key)

        updates = {
            "frame_key": key,
            "reason": label,
            "timestamp": stamp,
            "active": "1",
        }
        if preserve_automatic:
            updates["source"] = row.get("source", "") or "structural"
            updates["automatic"] = "1"
        else:
            updates["source"] = origin
            updates["automatic"] = auto_cell
        row.update(updates)
        changed.append(key)
        store.exclusions_log.append(
            {
                "frame_key": key,
                "action": "exclude",
                "reason": label,
                "source": row.get("source", ""),
                "automatic": row.get("automatic", ""),
                "timestamp": stamp,
            }
        )
        if key in forced:
            store.exclusions_log.append(
                {
                    "frame_key": key,
                    "action": "override",
                    "reason": f"forced_override:{old_reason}",
                    "source": origin,
                    "automatic": auto_cell,
                    "timestamp": stamp,
                }
            )

    if save:
        store.save_exclusions()
    return ExclusionResult(
        action="exclude",
        keys=resolved,
        changed=changed,
        newly=newly,
        forced=forced,
    )


def include_frames(
    store: DatasetStore,
    keys: str | Iterable[str],
    *,
    force: bool = False,
    source: str = "manual",
    timestamp: str | None = None,
    save: bool = True,
) -> ExclusionResult:
    """Re-activate ``keys`` (they become eligible for training again).

    Manual and reviewed exclusions are deactivated and logged.  Exclusions that
    were applied automatically (``automatic`` or ``source="structural"``) warn
    and refuse without ``force=True``; the refusal changes nothing.  A forced
    include deactivates the automatic row and logs ``forced_include:<reason>``.
    """
    origin = str(source or "manual").strip() or "manual"
    stamp = _stamp(timestamp)
    resolved = _resolve(store, keys)

    blocked = [
        (key, row.get("reason", ""))
        for key in resolved
        for row in _active_rows(store, key)
        if _is_automatic(row)
    ]
    if blocked and not force:
        raise IncludeRefusedError(blocked)

    changed: list[str] = []
    unchanged: list[str] = []
    forced: list[str] = []
    for key in resolved:
        active = _active_rows(store, key)
        if not active:
            unchanged.append(key)
            continue
        was_automatic = any(_is_automatic(row) for row in active)
        reasons = "|".join(sorted({row.get("reason", "") for row in active}))
        for row in active:
            row["active"] = "0"
            row["timestamp"] = stamp
        store.exclusions_log.append(
            {
                "frame_key": key,
                "action": "include",
                "reason": (
                    f"forced_include:{reasons}" if was_automatic else "include"
                ),
                "source": origin,
                "automatic": "1" if was_automatic else "0",
                "timestamp": stamp,
            }
        )
        changed.append(key)
        if was_automatic:
            forced.append(key)

    warnings = []
    if forced:
        warnings.append(
            "force-included automatically excluded frame(s): "
            + ", ".join(forced)
        )

    if save:
        store.save_exclusions()
    return ExclusionResult(
        action="include",
        keys=resolved,
        changed=changed,
        unchanged=unchanged,
        forced=forced,
        warnings=warnings,
    )


def is_excluded(store: DatasetStore, frame_key: str) -> bool:
    """Return ``True`` when ``frame_key`` has an active exclusion."""
    return store.is_excluded(frame_key)


def excluded_keys(store: DatasetStore) -> list[str]:
    """Return the sorted canonical keys with an active exclusion."""
    return sorted(
        {row.get("frame_key", "") for row in store.active_exclusions()}
        - {""}
    )


def effective_keys(
    store: DatasetStore,
    *,
    split: str | None = None,
    view: str | None = None,
) -> list[str]:
    """Return the sorted frame keys that remain selectable.

    Frames with an active exclusion are removed.  ``split`` optionally keeps
    only frames recorded in that ``split.csv`` split; ``view`` optionally keeps
    one view.  Holdout rows are treated as validation by callers; this helper
    matches the literal value it is given.
    """
    excluded = {row.get("frame_key", "") for row in store.active_exclusions()}
    keys: list[str] = []
    for key, frame in store.frames.items():
        if key in excluded:
            continue
        if view is not None and frame.get("view", "") != view:
            continue
        if split is not None:
            row = store.split.get(key)
            if row is None or row.get("split", "") != split:
                continue
        keys.append(key)
    return sorted(keys)


def exclusion_summary(store: DatasetStore) -> dict:
    """Return active exclusion counts by reason and by source."""
    active = store.active_exclusions()
    reasons = Counter(row.get("reason", "") for row in active)
    sources = Counter(row.get("source", "") for row in active)
    return {
        "active": len(active),
        "frames": len({row.get("frame_key", "") for row in active}),
        "automatic": sum(1 for row in active if is_automatic_row(row)),
        "by_reason": dict(sorted(reasons.items())),
        "by_source": dict(sorted(sources.items())),
    }


def _is_automatic(row: dict) -> bool:
    return is_automatic_row(row)


def _primary_active_row(rows: list[dict]) -> dict:
    return min(
        rows,
        key=lambda row: (
            0 if row.get("source", "") == "structural" else 1,
            0 if _is_automatic(row) else 1,
            row.get("timestamp", ""),
        ),
    )


def _active_rows(store: DatasetStore, key: str) -> list[dict]:
    return [
        row
        for row in store.exclusions
        if row.get("frame_key") == key and truthy(row.get("active"))
    ]


def _inactive_row(store: DatasetStore, key: str) -> dict | None:
    candidates = [
        row
        for row in store.exclusions
        if row.get("frame_key") == key and not truthy(row.get("active"))
    ]
    return candidates[-1] if candidates else None


def _resolve(store: DatasetStore, keys: str | Iterable[str]) -> list[str]:
    requested = [keys] if isinstance(keys, str) else list(keys)
    if not requested:
        raise ValueError("at least one frame key is required")
    resolved = store.resolve_keys(requested)
    # Preserve the requested order but never process the same frame twice.
    seen: set[str] = set()
    unique: list[str] = []
    for key in resolved:
        if key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


def _stamp(timestamp: str | None) -> str:
    text = str(timestamp).strip() if timestamp is not None else ""
    return text or utc_now()
