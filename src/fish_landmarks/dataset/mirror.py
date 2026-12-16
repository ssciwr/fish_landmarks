"""Advisory identity-versus-mirror and registration support scoring.

Each newly added frame is scored against its own decoded image: the fraction of
ground-truth landmarks that land on specimen support is measured at the
identity coordinates and again at the horizontally mirrored coordinates
``(W - x, y)``.

The scores are advisory only: nothing is repaired, excluded or split here.
Findings are persisted with ``source="mirror"`` and ``needs_review`` set only
for ``mirror_suspect``, ``mirror_ambiguous`` and ``registration_weak``.  The
per-frame ``mirror_scores`` row is stored as a diagnostic with
``needs_review=False``.
"""

from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping

import numpy as np

from .qc import (
    FrameLoader,
    make_flag,
    support_mask,
    usable_landmark_index,
)
from .store import (
    FLAG_COLUMNS,
    DatasetStore,
    utc_now,
)

__all__ = [
    "MirrorScorer",
    "score_frame",
    "score_mirror_registration",
    "MIRROR_SOURCE",
    "MIRROR_STATE_KEY",
    "MIRROR_SCORES",
    "MIRROR_SUSPECT",
    "MIRROR_AMBIGUOUS",
    "REGISTRATION_WEAK",
    "SCORE_WINDOW_FRACTION",
    "SCORE_MIN_RADIUS_PX",
    "STRONG_SUPPORT_SCORE",
    "MIRROR_WIN_MARGIN",
    "AMBIGUOUS_MARGIN",
    "WEAK_SUPPORT_SCORE",
    "EDGE_MARGIN_FRACTION",
    "THRESHOLDS",
]

MIRROR_SOURCE = "mirror"
MIRROR_STATE_KEY = "mirror"

# Code names used by flags.csv, the review app and `dataset show --flags`.
MIRROR_SCORES = "mirror_scores"
MIRROR_SUSPECT = "mirror_suspect"
MIRROR_AMBIGUOUS = "mirror_ambiguous"
REGISTRATION_WEAK = "registration_weak"

# Deterministic thresholds.  Every flag stores the relevant constants in its
# ``threshold`` cell and the full set in ``evidence["thresholds"]``.
SCORE_WINDOW_FRACTION = 0.02
SCORE_MIN_RADIUS_PX = 2
# A landmark "supports" a side when this fraction of its local window is
# specimen support.
STRONG_SUPPORT_SCORE = 0.5
# Mirror must beat identity by this margin before it is called a suspect win.
MIRROR_WIN_MARGIN = 0.15
# Two strong scores farther apart than this are not "both plausible".
AMBIGUOUS_MARGIN = 0.25
# Below this best-case support there is no usable registration evidence.
WEAK_SUPPORT_SCORE = 0.3
# Landmarks within this fraction of a frame edge make registration advisory.
EDGE_MARGIN_FRACTION = 0.02
THRESHOLDS = {
    "score_window_fraction": SCORE_WINDOW_FRACTION,
    "score_min_radius_px": SCORE_MIN_RADIUS_PX,
    "strong_support_score": STRONG_SUPPORT_SCORE,
    "mirror_win_margin": MIRROR_WIN_MARGIN,
    "ambiguous_margin": AMBIGUOUS_MARGIN,
    "weak_support_score": WEAK_SUPPORT_SCORE,
    "edge_margin_fraction": EDGE_MARGIN_FRACTION,
}

_EDGE_QUALITIES = {"edge_points"}
_AMBIGUOUS_QUALITIES = {"off_specimen", "multi_specimen"}


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------
def _flag(
    *,
    frame_key: str,
    code: str,
    value: Any,
    threshold: Any,
    created_at: str,
    landmark_index: Any = "",
    evidence: Mapping[str, Any] | None = None,
    needs_review: bool = True,
) -> dict:
    return make_flag(
        frame_key=frame_key,
        code=code,
        value=value,
        threshold=threshold,
        created_at=created_at,
        landmark_index=landmark_index,
        evidence=evidence,
        source=MIRROR_SOURCE,
        needs_review=needs_review,
    )


def _scores_value(scores: Mapping[str, Any]) -> str:
    return (
        f"identity={float(scores['identity_score']):.6f};"
        f"mirror={float(scores['mirror_score']):.6f}"
    )


def _thresholds_payload() -> dict[str, Any]:
    return dict(THRESHOLDS)


# ---------------------------------------------------------------------------
# Per-frame support scoring
# ---------------------------------------------------------------------------
def _point_triple(point: Any) -> tuple[Any, float, float]:
    """Accept ``(x, y)`` or ``(index, x, y)`` landmark points."""
    values = tuple(point)
    if len(values) >= 3:
        return values[0], float(values[1]), float(values[2])
    return "", float(values[0]), float(values[1])


def _window_fraction(
    support: np.ndarray, x: float, y: float, radius: int
) -> float:
    height, width = int(support.shape[0]), int(support.shape[1])
    col = int(round(x))
    row = int(round(y))
    if not (0 <= col < width and 0 <= row < height):
        return 0.0
    y0, y1 = max(0, row - radius), min(height, row + radius + 1)
    x0, x1 = max(0, col - radius), min(width, col + radius + 1)
    window = support[y0:y1, x0:x1]
    return float(window.mean()) if window.size else 0.0


def _edge_landmark(
    x: float, y: float, width: int, height: int
) -> bool:
    if width <= 0 or height <= 0:
        return False
    distances = (x / width, (width - x) / width, y / height, (height - y) / height)
    return min(distances) < EDGE_MARGIN_FRACTION


def score_frame(
    image: np.ndarray,
    points: Iterable[Any],
) -> dict[str, Any] | None:
    """Score identity versus mirrored landmark support on one decoded frame.

    ``points`` is an iterable of ``(x, y)`` or ``(landmark_index, x, y)``
    ground-truth points in input-image pixels.  Returns ``None`` when the image
    has no usable 2-D shape or there are no points.  Both scores are in
    ``[0, 1]``: the mean fraction of each landmark's local window that lands on
    specimen support.
    """
    array = np.asarray(image)
    if array.ndim < 2:
        return None
    height, width = int(array.shape[0]), int(array.shape[1])
    if height <= 0 or width <= 0:
        return None

    parsed = [_point_triple(point) for point in points]
    parsed = [
        item
        for item in parsed
        if math.isfinite(item[1]) and math.isfinite(item[2])
    ]
    if not parsed:
        return None

    support = support_mask(array)
    radius = max(
        SCORE_MIN_RADIUS_PX,
        int(round(SCORE_WINDOW_FRACTION * min(height, width))),
    )
    identity_support: list[float] = []
    mirror_support: list[float] = []
    edge_landmarks: list[Any] = []
    for index, x, y in parsed:
        identity_support.append(round(_window_fraction(support, x, y, radius), 6))
        mirror_support.append(
            round(_window_fraction(support, width - x, y, radius), 6)
        )
        if _edge_landmark(x, y, width, height):
            edge_landmarks.append(index)

    identity_score = float(np.mean(identity_support)) if identity_support else 0.0
    mirror_score = float(np.mean(mirror_support)) if mirror_support else 0.0
    return {
        "identity_score": round(identity_score, 6),
        "mirror_score": round(mirror_score, 6),
        "identity_landmark_support": identity_support,
        "mirror_landmark_support": mirror_support,
        "edge_landmarks": edge_landmarks,
        "edge_count": len(edge_landmarks),
        "n_landmarks": len(parsed),
        "window_radius_px": radius,
        "width": width,
        "height": height,
    }


def _classify(
    scores: Mapping[str, Any], quality: str
) -> tuple[str, str, int]:
    """Return ``(code, reason, mirror_vote)`` for one scored frame."""
    identity = float(scores["identity_score"])
    mirror = float(scores["mirror_score"])
    margin = mirror - identity
    edge_count = int(scores.get("edge_count", 0) or 0)

    if quality in _EDGE_QUALITIES or edge_count > 0:
        return REGISTRATION_WEAK, "edge_points", 0
    if identity < WEAK_SUPPORT_SCORE and mirror < WEAK_SUPPORT_SCORE:
        return REGISTRATION_WEAK, "no_support", 0
    if quality in _AMBIGUOUS_QUALITIES:
        # A frame already known not to track one specimen must never become a
        # strong repair candidate just because the mirror happens to score.
        return MIRROR_AMBIGUOUS, f"quality:{quality}", 0
    if identity >= STRONG_SUPPORT_SCORE and mirror >= STRONG_SUPPORT_SCORE:
        if abs(margin) <= AMBIGUOUS_MARGIN:
            return MIRROR_AMBIGUOUS, "both_plausible", 0
    if mirror >= STRONG_SUPPORT_SCORE and margin >= MIRROR_WIN_MARGIN:
        return MIRROR_SUSPECT, "mirror_win", 1
    if identity >= STRONG_SUPPORT_SCORE and -margin >= MIRROR_WIN_MARGIN:
        return "", "identity_win", 0
    return REGISTRATION_WEAK, "inconclusive", 0


# ---------------------------------------------------------------------------
# Observer/finish scorer shared by add and standalone reruns
# ---------------------------------------------------------------------------
class MirrorScorer:
    """Score frames in one decode pass and reconcile this source's findings."""

    def __init__(
        self,
        store: DatasetStore,
        source_ids: str | Iterable[str] | None = None,
        *,
        created_at: str | None = None,
    ):
        self.store = store
        if source_ids is None:
            self.selected: set[str] | None = None
        else:
            self.selected = (
                {str(source_ids)}
                if isinstance(source_ids, str)
                else {str(source) for source in source_ids}
            )
        self.created_at = created_at or utc_now()
        self.observations: dict[str, dict[str, Any]] = {}
        self.applied: list[dict] = []
        self._landmarks = usable_landmark_index(store)

    @property
    def scope(self) -> list[str]:
        return sorted(
            key
            for key, frame in self.store.frames.items()
            if self.selected is None
            or frame.get("source_id", "") in self.selected
        )

    def observe(
        self,
        frame_key: str,
        frame: Mapping[str, str],
        image: np.ndarray | None,
        points: Iterable[Any] | None = None,
    ) -> dict[str, Any] | None:
        """Score one already-decoded frame (observer callback)."""
        if image is None or frame.get("status") != "usable":
            return None
        frame_points = (
            list(points)
            if points is not None
            else list(self._landmarks.get(frame_key, []))
        )
        if not frame_points:
            return None
        scores = score_frame(image, frame_points)
        if scores is None:
            return None

        quality = str(frame.get("quality", "")).strip()
        code, reason, _vote = _classify(scores, quality)
        source_id = str(frame.get("source_id", ""))
        observation = {
            "frame_key": frame_key,
            "identity_score": scores["identity_score"],
            "mirror_score": scores["mirror_score"],
            "n_landmarks": scores["n_landmarks"],
            "window_radius_px": scores["window_radius_px"],
            "identity_landmark_support": scores["identity_landmark_support"],
            "mirror_landmark_support": scores["mirror_landmark_support"],
            "edge_landmarks": scores["edge_landmarks"],
            "edge_count": scores["edge_count"],
            "quality": quality,
            "classification": code,
            "reason": reason,
            "source_id": source_id,
        }
        self.observations[frame_key] = observation
        return observation

    def finish(self) -> list[dict]:
        """Write fresh findings from the collected observations."""
        if not self.observations and not self.scope:
            return []

        fresh: list[dict] = []
        for frame_key in sorted(self.observations):
            observation = self.observations[frame_key]
            frame = self.store.frames.get(frame_key, {})
            evidence = self._base_evidence(observation)
            fresh.append(
                _flag(
                    frame_key=frame_key,
                    code=MIRROR_SCORES,
                    value=_scores_value(observation),
                    threshold=(
                        f"support_window>={SCORE_WINDOW_FRACTION};"
                        f"min_radius>={SCORE_MIN_RADIUS_PX}"
                    ),
                    created_at=self.created_at,
                    evidence=evidence,
                    needs_review=False,
                )
            )
            code = observation.get("classification", "")
            if code:
                fresh.append(
                    self._classification_flag(
                        frame_key, code, observation, frame
                    )
                )

        self.applied = self._reconcile(fresh)
        return self.applied

    def _base_evidence(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "identity_score": observation["identity_score"],
            "mirror_score": observation["mirror_score"],
            "margin": round(
                float(observation["mirror_score"])
                - float(observation["identity_score"]),
                6,
            ),
            "identity_landmark_support": observation.get(
                "identity_landmark_support", []
            ),
            "mirror_landmark_support": observation.get(
                "mirror_landmark_support", []
            ),
            "edge_landmarks": observation.get("edge_landmarks", []),
            "edge_count": observation.get("edge_count", 0),
            "n_landmarks": observation.get("n_landmarks", 0),
            "window_radius_px": observation.get("window_radius_px", 0),
            "quality": observation.get("quality", ""),
            "classification": observation.get("classification", ""),
            "reason": observation.get("reason", ""),
            "source_id": observation.get("source_id", ""),
            "thresholds": _thresholds_payload(),
        }

    def _classification_flag(
        self,
        frame_key: str,
        code: str,
        observation: Mapping[str, Any],
        frame: Mapping[str, str],
    ) -> dict:
        evidence = self._base_evidence(observation)
        identity = float(observation["identity_score"])
        mirror = float(observation["mirror_score"])
        margin = mirror - identity

        if code == MIRROR_SUSPECT:
            value: Any = margin
            threshold = (
                f"mirror>={STRONG_SUPPORT_SCORE};"
                f"margin>={MIRROR_WIN_MARGIN}"
            )
        elif code == MIRROR_AMBIGUOUS:
            value = min(identity, mirror)
            if observation.get("quality") in _AMBIGUOUS_QUALITIES:
                threshold = f"quality={observation.get('quality')}"
            else:
                threshold = (
                    f"both>={STRONG_SUPPORT_SCORE};"
                    f"margin<={AMBIGUOUS_MARGIN}"
                )
        else:
            value = int(observation.get("edge_count", 0))
            if observation.get("quality") in _EDGE_QUALITIES:
                threshold = "quality=edge_points"
            elif int(observation.get("edge_count", 0)) > 0:
                threshold = f"edge_margin<{EDGE_MARGIN_FRACTION}"
            else:
                threshold = f"best<{WEAK_SUPPORT_SCORE}"
        evidence["frame_quality"] = frame.get("quality", "")
        return _flag(
            frame_key=frame_key,
            code=code,
            value=value,
            threshold=threshold,
            created_at=self.created_at,
            evidence=evidence,
            needs_review=True,
        )

    def _reconcile(self, fresh: list[dict]) -> list[dict]:
        """Replace this pass's mirror findings within the scorer scope."""
        scope = set(self.scope)
        kept: list[dict] = []
        removed: dict[str, dict] = {}
        for row in self.store.flags:
            if row.get("source") != MIRROR_SOURCE:
                kept.append(row)
                continue
            if row.get("frame_key") in scope:
                removed[row.get("finding_id", "")] = row
                continue
            kept.append(row)

        ordered: dict[str, dict] = {}
        for row in sorted(
            fresh,
            key=lambda item: (
                item.get("frame_key", ""),
                item.get("code", ""),
                item.get("finding_id", ""),
            ),
        ):
            finding = row.get("finding_id", "")
            if finding in ordered:
                continue
            old = removed.get(finding)
            ordered[finding] = old if old is not None and _same_flag(old, row) else row

        self.store.flags = kept + list(ordered.values())
        self.store.flags.sort(
            key=lambda row: (row.get("frame_key", ""), row.get("finding_id", ""))
        )
        return list(ordered.values())


def _same_flag(left: Mapping[str, str], right: Mapping[str, str]) -> bool:
    for column in FLAG_COLUMNS:
        if column == "created_at":
            continue
        if str(left.get(column, "")) != str(right.get(column, "")):
            return False
    return True


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------
def score_mirror_registration(
    store: DatasetStore,
    *,
    source_ids: str | Iterable[str] | None = None,
    image_loader=None,
    save: bool = True,
) -> list[dict]:
    """Score identity-vs-mirror support and reconcile mirror findings."""
    scorer = MirrorScorer(store, source_ids)
    scope = scorer.scope
    if not scope:
        scorer.finish()
        if save:
            store.save()
        return []

    loader = FrameLoader(image_loader)
    for frame_key in scope:
        frame = store.frames[frame_key]
        image, _error = loader.image(frame_key, frame)
        scorer.observe(frame_key, frame, image)
        del image

    applied = scorer.finish()
    if save:
        store.save()
    return applied
