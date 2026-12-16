"""Human-readable dataset summaries used by ``fish-landmarks dataset show``."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .add import fish_group_id
from .exclusions import exclusion_summary
from .review_state import pending_review_frames, review_counts
from .store import DatasetStore, truthy

__all__ = [
    "DatasetSummary",
    "summarize",
    "format_summary",
    "format_flags",
    "flag_summary",
    "render_path",
]

# Statuses that mean "the frame exists but is not usable".
_REJECTION_STATUSES = {
    "wrong_count", "view_mismatch", "non_finite", "gross_out_of_frame",
    "missing_scale", "missing_dimensions", "duplicate_label",
    "ambiguous_name", "collapsed", "unhandled_z_stack", "missing_green",
    "misregistered",
}


@dataclass
class DatasetSummary:
    """Counts reported by ``dataset show``."""

    data_dir: str
    schema_version: int
    updated_at: str
    sources: int
    frames: int
    labelled_frames: int
    usable_frames: int
    landmarks: int
    usable_landmarks: int
    fish: int
    train_frames: int
    validation_frames: int
    validation_fraction: float
    train_fish: int
    validation_fish: int
    overlapping_fish: int
    unmatched_labels: int
    active_exclusions: int
    automatic_exclusions: int
    flagged_frames: int
    pending_review: int
    checked_frames: int
    status_counts: dict[str, int] = field(default_factory=dict)
    rejection_counts: dict[str, int] = field(default_factory=dict)
    exclusion_reasons: dict[str, int] = field(default_factory=dict)
    exclusion_sources: dict[str, int] = field(default_factory=dict)
    views: dict[str, int] = field(default_factory=dict)

    def render(self) -> str:
        split_total = self.train_frames + self.validation_frames
        validation_pct = (
            100.0 * self.validation_frames / split_total if split_total else 0.0
        )
        train_pct = (
            100.0 * self.train_frames / split_total if split_total else 0.0
        )
        rejected = sum(self.rejection_counts.values())
        lines = [
            f"dataset: {self.data_dir}",
            f"schema: {self.schema_version} (updated {self.updated_at})",
            f"sources: {self.sources}",
            f"frames: {self.frames} (labelled {self.labelled_frames}, "
            f"usable {self.usable_frames})",
            f"landmarks: {self.landmarks} (usable {self.usable_landmarks})",
            f"fish: {self.fish} (train {self.train_fish}, "
            f"validation {self.validation_fish}, "
            f"overlap {self.overlapping_fish})",
            f"split frames: train {self.train_frames} ({train_pct:.1f}%), "
            f"validation {self.validation_frames} ({validation_pct:.1f}%)",
            "status: " + _counts_text(self.status_counts),
            f"rejections: {rejected}"
            + (f" ({_counts_text(self.rejection_counts)})" if rejected else ""),
            f"unmatched labels: {self.unmatched_labels}",
            f"auto exclusions: {self.automatic_exclusions}",
            f"exclusions: {self.active_exclusions} active"
            + (
                f" ({_counts_text(self.exclusion_reasons)})"
                if self.active_exclusions else ""
            ),
            f"review: {self.flagged_frames} flagged frame(s), "
            f"{self.pending_review} pending, {self.checked_frames} checked",
        ]
        if self.active_exclusions:
            lines.append(
                "exclusion sources: " + _counts_text(self.exclusion_sources)
            )
        if self.views:
            lines.append("views: " + _counts_text(self.views))
        return "\n".join(lines)


def _counts_text(counts: dict[str, int]) -> str:
    if not counts:
        return "(none)"
    return " ".join(
        f"{name or '(empty)'}={count}"
        for name, count in sorted(counts.items())
    )


def summarize(store: DatasetStore) -> DatasetSummary:
    """Compute the summary counts for an open dataset store."""
    status_counts = Counter(
        row.get("status", "") for row in store.frames.values()
    )
    rejection_counts = {
        status: count
        for status, count in status_counts.items()
        if status in _REJECTION_STATUSES
    }
    view_counts = Counter(
        row.get("view", "") for row in store.frames.values()
    )
    split_rows = list(store.split.values())
    split_counts = Counter(row.get("split", "") for row in split_rows)

    all_fish = {
        fish_group_id(frame.get("fish_id", ""), key)
        for key, frame in store.frames.items()
    }
    fish_splits: dict[str, set[str]] = {}
    for row in split_rows:
        fish = row.get("fish_id", "")
        if not fish:
            continue
        fish_splits.setdefault(fish, set()).add(row.get("split", ""))
    train_fish = sum(1 for splits in fish_splits.values() if splits == {"train"})
    validation_fish = sum(
        1 for splits in fish_splits.values() if splits == {"validation"}
    )
    overlapping_fish = sum(
        1 for splits in fish_splits.values()
        if {"train", "validation"} <= splits
    )

    exclusions = exclusion_summary(store)
    review = review_counts(store)
    total_split = len(split_rows)

    return DatasetSummary(
        data_dir=str(store.path),
        schema_version=int(store.metadata.get("schema_version", 0) or 0),
        updated_at=str(store.metadata.get("updated_at", "")),
        sources=len(store.sources),
        frames=len(store.frames),
        labelled_frames=sum(
            1 for row in store.frames.values()
            if _int(row.get("n_points")) > 0
        ),
        usable_frames=status_counts.get("usable", 0),
        landmarks=len(store.landmarks),
        usable_landmarks=sum(
            1 for row in store.landmarks if row.get("status") == "usable"
        ),
        fish=len(all_fish),
        train_frames=split_counts.get("train", 0),
        validation_frames=split_counts.get("validation", 0),
        validation_fraction=(
            split_counts.get("validation", 0) / total_split
            if total_split else 0.0
        ),
        train_fish=train_fish,
        validation_fish=validation_fish,
        overlapping_fish=overlapping_fish,
        unmatched_labels=len(store.unmatched_labels),
        active_exclusions=exclusions["active"],
        automatic_exclusions=exclusions["automatic"],
        flagged_frames=review["flagged_frames"],
        pending_review=review["pending_frames"],
        checked_frames=review["checked_frames"],
        status_counts=dict(sorted(status_counts.items())),
        rejection_counts=dict(sorted(rejection_counts.items())),
        exclusion_reasons=exclusions["by_reason"],
        exclusion_sources=exclusions["by_source"],
        views=dict(sorted(view_counts.items())),
    )


def format_summary(store: DatasetStore) -> str:
    """Return the rendered summary text for an open store."""
    return summarize(store).render()


def flag_summary(store: DatasetStore) -> dict:
    """Return finding counts by code/source and review frame lists."""
    flags = [row for row in store.flags if row.get("finding_id")]
    by_code = Counter(row.get("code", "") for row in flags)
    by_source = Counter(row.get("source", "") for row in flags)
    review_flags = [row for row in flags if truthy(row.get("needs_review"))]
    flagged_frames = sorted(
        {
            row.get("frame_key", "")
            for row in review_flags
            if row.get("frame_key") in store.frames
        }
    )
    pending = pending_review_frames(store)
    return {
        "total": len(flags),
        "review_findings": len(review_flags),
        "diagnostic": len(flags) - len(review_flags),
        "by_code": dict(sorted(by_code.items())),
        "by_source": dict(sorted(by_source.items())),
        "review_frames": flagged_frames,
        "pending_frames": pending,
    }


def format_flags(store: DatasetStore) -> str:
    """Render the ``dataset show --flags`` block."""
    summary = flag_summary(store)
    lines = [
        f"flags: {summary['total']} total "
        f"({summary['review_findings']} need review, "
        f"{summary['diagnostic']} diagnostic)",
        "flag codes: " + _counts_text(summary["by_code"]),
        "flag sources: " + _counts_text(summary["by_source"]),
    ]
    pending = summary["pending_frames"]
    if pending:
        lines.append(f"pending review frames: {len(pending)}")
        lines.extend(f"  {key}" for key in pending)
    else:
        lines.append("pending review frames: (none)")
    return "\n".join(lines)


def render_path(data_dir: str) -> str:
    """Open ``data_dir`` and return its rendered summary."""
    return format_summary(DatasetStore.open(data_dir))


def _int(value) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return 0
