"""Frame QC findings.

Every newly added LIF is decoded once.  The decoded frame and the ground-truth
landmarks are used for advisory checks only:

* points close to the frame border;
* dark/blue (inverse-green) mask support around each landmark;
* bounding-box and pairwise landmark-distance geometry;
* exact-duplicate LIF hashes and pixel/perceptual-hash duplicate frames.

Findings are persisted as rows in ``flags.csv`` with ``needs_review=True``.
Nothing here excludes a frame, changes a landmark coordinate or rewrites
``split.csv``.  The review app lets the reviewer screen and mark frames.

The pixel fingerprints used for duplicate detection are cached inside
``metadata.json`` (``qc.frame_fingerprints``).  That is derived metadata, not a
new dataset file, so the documented dataset directory schema is unchanged.  On
the next add, frames that were fingerprinted before are not decoded again just
to compare hashes; their decoded image is only needed when their own checks are
re-run.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

import numpy as np

from .store import FLAG_COLUMNS, DatasetStore, format_cell, truthy, utc_now

__all__ = [
    "run_qc",
    "finding_id",
    "QC_SOURCE",
    "support_mask",
    "usable_landmark_index",
    "FrameLoader",
    "BORDER_POINT",
    "WEAK_MASK_SUPPORT",
    "DEGENERATE_BBOX",
    "BBOX_ASPECT",
    "BBOX_SIZE",
    "LANDMARK_DISTANCE_OUTLIER",
    "DUPLICATE_FRAME",
    "DUPLICATE_LIF",
    "IMAGE_UNREADABLE",
    "BORDER_FRACTION",
    "SUPPORT_PIXEL_FRACTION",
    "WEAK_FRACTION_THRESHOLD",
    "EXTREME_ASPECT",
    "BBOX_SIZE_MIN_FRACTION",
    "BBOX_SIZE_MAX_FRACTION",
    "DISTANCE_OUTLIER_RATIO",
    "PERCEPTUAL_MAX_DISTANCE",
]

QC_SOURCE = "qc"
QC_STATE_KEY = "qc"

# Code names used by flags.csv, the review app and `dataset show --flags`.
BORDER_POINT = "border_point"
WEAK_MASK_SUPPORT = "weak_mask_support"
DEGENERATE_BBOX = "degenerate_bbox"
BBOX_ASPECT = "bbox_aspect"
BBOX_SIZE = "bbox_size"
LANDMARK_DISTANCE_OUTLIER = "landmark_distance_outlier"
DUPLICATE_FRAME = "duplicate_frame"
DUPLICATE_LIF = "duplicate_lif"
IMAGE_UNREADABLE = "image_unreadable"

# Deterministic thresholds.  They are stored on every flag row so a later run
# (or a reviewer) can tell which rule produced the finding.
BORDER_FRACTION = 0.02
SUPPORT_WINDOW_FRACTION = 0.02
SUPPORT_MIN_RADIUS_PX = 2
SUPPORT_PIXEL_FRACTION = 0.15
WEAK_FRACTION_THRESHOLD = 0.5
DARK_MEAN_MAX = 55.0
INVERSE_GREEN_EXCESS = 15.0
BLUE_GREEN_EXCESS = 20.0
DEGENERATE_MIN_PX = 1.0
EXTREME_ASPECT = 6.0
BBOX_SIZE_MIN_FRACTION = 0.001
BBOX_SIZE_MAX_FRACTION = 0.98
DISTANCE_OUTLIER_RATIO = 4.0
DISTANCE_LOW_RATIO = 0.25
PERCEPTUAL_MAX_DISTANCE = 2



# ---------------------------------------------------------------------------
# Ids and row helpers
# ---------------------------------------------------------------------------
def finding_id(
    frame_key: str,
    landmark_index: str,
    code: str,
    value: str,
    threshold: str,
    source: str,
) -> str:
    """Return the stable finding id.

    ``sha1(frame_key|landmark_index|code|value|threshold|source)[:16]``.
    Empty landmark indexes are the empty string, so a frame finding and a
    per-landmark finding never collide.
    """
    payload = "|".join(
        [
            str(frame_key),
            str(landmark_index or ""),
            str(code),
            str(value),
            str(threshold),
            str(source),
        ]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _number(value: float) -> str:
    return format_cell(float(value))


def make_flag(
    *,
    frame_key: str,
    code: str,
    value: Any,
    threshold: Any,
    created_at: str,
    landmark_index: Any = "",
    evidence: Mapping[str, Any] | None = None,
    source: str = QC_SOURCE,
    needs_review: bool = True,
) -> dict:
    """Build one finding row with the schema-v2 column set."""
    text_value = value if isinstance(value, str) else format_cell(value)
    text_threshold = (
        threshold if isinstance(threshold, str) else format_cell(threshold)
    )
    index = "" if landmark_index in (None, "") else str(landmark_index)
    row = {name: "" for name in FLAG_COLUMNS}
    row.update(
        {
            "frame_key": str(frame_key),
            "landmark_index": index,
            "code": str(code),
            "value": text_value,
            "threshold": text_threshold,
            "source": str(source),
            "needs_review": "1" if needs_review else "0",
            "evidence": json.dumps(
                dict(evidence or {}), sort_keys=True, separators=(",", ":")
            ),
            "created_at": created_at,
        }
    )
    row["finding_id"] = finding_id(
        row["frame_key"],
        row["landmark_index"],
        row["code"],
        row["value"],
        row["threshold"],
        row["source"],
    )
    return row


_flag = make_flag


# ---------------------------------------------------------------------------
# Frame metadata and image loading
# ---------------------------------------------------------------------------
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


def _positive(value: Any) -> bool:
    number = _as_float(value)
    return math.isfinite(number) and number > 0.0


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return ""
    return digest.hexdigest()


class FrameLoader:
    """Decode one frame on demand; the caller releases the array."""

    def __init__(self, image_loader):
        if image_loader is None:
            from ..loader import load_frame_rgb

            image_loader = load_frame_rgb
        self._loader = image_loader

    def image(self, frame_key: str, frame: Mapping[str, str]):
        if not frame.get("source_lif") or not frame.get("frame_name"):
            result = (None, "frame has no source_lif/frame_name")
        else:
            try:
                image = self._loader(
                    frame.get("source_lif", ""),
                    frame.get("frame_name", ""),
                    projection=frame.get("projection") or None,
                    flip_x=str(frame.get("flip_x", "")).strip().casefold()
                    in {"1", "true", "yes", "y"},
                )
            except Exception as exc:  # noqa: BLE001 - advisory per frame
                result = (None, f"{type(exc).__name__}: {exc}")
            else:
                if image is None:
                    result = (None, "image loader returned no image")
                else:
                    try:
                        array = np.asarray(image)
                    except Exception as exc:  # noqa: BLE001
                        result = (None, f"{type(exc).__name__}: {exc}")
                    else:
                        if array.ndim < 2:
                            result = (
                                None,
                                f"image has invalid shape {array.shape!r}",
                            )
                        else:
                            result = (array, "")
        return result


# Backwards-compatible private alias used by the existing module internals.
_Loader = FrameLoader


def _ensure_frame_metadata(
    store: DatasetStore,
    frame_key: str,
    frame: dict,
    image: np.ndarray | None,
    *,
    channels_by_lif: Mapping[str, str],
    sha_by_lif: dict[str, str],
) -> None:
    """Fill any missing width/height/z/channels/LIF hash in ``frames.csv``."""
    if image is not None and image.ndim >= 2:
        height, width = int(image.shape[0]), int(image.shape[1])
        if not _positive(frame.get("width")) and width > 0:
            frame["width"] = format_cell(width)
        if not _positive(frame.get("height")) and height > 0:
            frame["height"] = format_cell(height)

    if str(frame.get("z", "")).strip() == "":
        frame["z"] = "1"

    if not str(frame.get("channels", "")).strip():
        inherited = channels_by_lif.get(frame.get("source_lif", ""), "")
        if inherited:
            frame["channels"] = inherited

    if not str(frame.get("lif_sha256", "")).strip():
        source_lif = frame.get("source_lif", "")
        if source_lif:
            if source_lif not in sha_by_lif:
                sha_by_lif[source_lif] = _sha256_file(source_lif)
            sha = sha_by_lif[source_lif]
            if sha:
                frame["lif_sha256"] = sha


# ---------------------------------------------------------------------------
# Fingerprints and perceptual hashing
# ---------------------------------------------------------------------------
def _pixel_hash(image: np.ndarray) -> str:
    array = np.ascontiguousarray(image)
    digest = hashlib.sha1()
    digest.update(f"{array.shape}|{array.dtype}".encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _gray(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 2:
        return array
    if array.shape[2] >= 3:
        return array[..., :3].mean(axis=2)
    return array[..., 0]


def _perceptual_hash(image: np.ndarray) -> str:
    """A small difference hash (dHash) that is stable across tiny pixel noise."""
    gray = _gray(image)
    height, width = gray.shape
    if height < 2 or width < 2:
        return f"{0:016x}"
    rows = np.linspace(0, height - 1, 8).astype(np.int64)
    cols = np.linspace(0, width - 1, 9).astype(np.int64)
    small = gray[np.ix_(rows, cols)]
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def _hamming(a: str, b: str) -> int:
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except (TypeError, ValueError):
        return 10**9


def _fingerprint(image: np.ndarray) -> dict[str, str]:
    return {
        "pixel": _pixel_hash(image),
        "perceptual": _perceptual_hash(image),
    }


def _cache_entry(image: np.ndarray, frame: Mapping[str, str]) -> dict[str, str]:
    result = _fingerprint(image)
    return {
        "pixel": result["pixel"],
        "perceptual": result["perceptual"],
        "lif_sha256": str(frame.get("lif_sha256", "")).strip(),
        "projection": str(frame.get("projection", "") or ""),
        "flip_x": "1" if truthy(frame.get("flip_x")) else "0",
    }


def _cache_valid(entry: Any, frame: Mapping[str, str]) -> bool:
    if not isinstance(entry, dict):
        return False
    if not entry.get("pixel") or not entry.get("perceptual"):
        return False
    if str(entry.get("lif_sha256", "")) != str(
        frame.get("lif_sha256", "")
    ).strip():
        return False
    if str(entry.get("projection", "")) != str(
        frame.get("projection", "") or ""
    ):
        return False
    expected_flip = "1" if truthy(frame.get("flip_x")) else "0"
    return str(entry.get("flip_x", "")) == expected_flip


# ---------------------------------------------------------------------------
# Landmark reads
# ---------------------------------------------------------------------------
def _landmark_index(
    store: DatasetStore,
) -> dict[str, list[tuple[int, float, float]]]:
    """Index usable landmark points by frame key once per QC run."""
    index: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for row in store.landmarks:
        if row.get("status") != "usable":
            continue
        x = _as_float(row.get("x"))
        y = _as_float(row.get("y"))
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        index[row.get("frame_key", "")].append(
            (_as_int(row.get("landmark_index")), x, y)
        )
    for points in index.values():
        points.sort(key=lambda item: item[0])
    return index


def _frame_points(
    index: Mapping[str, list[tuple[int, float, float]]], frame_key: str
) -> list[tuple[int, float, float]]:
    """Return finite usable ``(landmark_index, x, y)`` ground-truth points."""
    return index.get(frame_key, [])


def usable_landmark_index(
    store: DatasetStore,
) -> dict[str, list[tuple[int, float, float]]]:
    """Public per-frame index of finite usable ground-truth points."""
    return _landmark_index(store)



# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def _check_border(
    frame_key: str,
    frame: Mapping[str, str],
    points: list[tuple[int, float, float]],
    created_at: str,
) -> list[dict]:
    width = _as_float(frame.get("width"))
    height = _as_float(frame.get("height"))
    if not (_positive(width) and _positive(height)):
        return []
    flags: list[dict] = []
    for index, x, y in points:
        distances = {
            "left": x / width,
            "right": (width - x) / width,
            "top": y / height,
            "bottom": (height - y) / height,
        }
        edge, distance = min(distances.items(), key=lambda item: item[1])
        if distance >= BORDER_FRACTION:
            continue
        flags.append(
            _flag(
                frame_key=frame_key,
                landmark_index=index,
                code=BORDER_POINT,
                value=distance,
                threshold=BORDER_FRACTION,
                created_at=created_at,
                evidence={
                    "edge": edge,
                    "distance_px": round(
                        min(
                            max(0.0, x),
                            max(0.0, width - x),
                            max(0.0, y),
                            max(0.0, height - y),
                        ),
                        4,
                    ),
                    "margin_px": round(
                        BORDER_FRACTION * min(width, height), 4
                    ),
                },
            )
        )
    return flags


def _support_mask(image: np.ndarray) -> np.ndarray:
    """Dark / inverse-green / blue-dominant pixels (specimen support)."""
    array = np.asarray(image, dtype=np.int16)
    if array.ndim == 2:
        green = array
        red = array
        blue = array
    elif array.shape[2] >= 3:
        red = array[..., 0]
        green = array[..., 1]
        blue = array[..., 2]
    else:
        plane = array[..., 0]
        red = green = blue = plane
    gray = (red.astype(np.float32) + green + blue) / 3.0
    dark = gray <= DARK_MEAN_MAX
    inverse_green = ((red.astype(np.float32) + blue) / 2.0) - green >= (
        INVERSE_GREEN_EXCESS
    )
    blue_dominant = (blue.astype(np.float32) - green) >= BLUE_GREEN_EXCESS
    return dark | inverse_green | blue_dominant


def support_mask(image: np.ndarray) -> np.ndarray:
    """Public specimen-support mask shared by QC and mirror scoring.

    Support pixels are dark, inverse-green or blue-dominant.  Callers use the
    mask to ask whether a landmark lands on specimen tissue without needing
    model weights.
    """
    return _support_mask(image)



def _check_mask(
    frame_key: str,
    image: np.ndarray,
    points: list[tuple[int, float, float]],
    created_at: str,
) -> list[dict]:
    if not points or image.ndim < 2:
        return []
    height, width = int(image.shape[0]), int(image.shape[1])
    if height <= 0 or width <= 0:
        return []
    support = _support_mask(image)
    radius = max(
        SUPPORT_MIN_RADIUS_PX,
        int(round(SUPPORT_WINDOW_FRACTION * min(height, width))),
    )
    weak: list[int] = []
    for index, x, y in points:
        col = int(round(x))
        row = int(round(y))
        if not (0 <= col < width and 0 <= row < height):
            weak.append(index)
            continue
        y0, y1 = max(0, row - radius), min(height, row + radius + 1)
        x0, x1 = max(0, col - radius), min(width, col + radius + 1)
        window = support[y0:y1, x0:x1]
        fraction = float(window.mean()) if window.size else 0.0
        if fraction < SUPPORT_PIXEL_FRACTION:
            weak.append(index)

    weak_fraction = len(weak) / len(points)
    if weak_fraction <= WEAK_FRACTION_THRESHOLD:
        return []
    return [
        _flag(
            frame_key=frame_key,
            code=WEAK_MASK_SUPPORT,
            value=weak_fraction,
            threshold=WEAK_FRACTION_THRESHOLD,
            created_at=created_at,
            evidence={
                "weak_landmarks": weak,
                "weak_count": len(weak),
                "total_landmarks": len(points),
                "window_radius_px": radius,
                "support_pixel_fraction": SUPPORT_PIXEL_FRACTION,
            },
        )
    ]


def _check_geometry(
    frame_key: str,
    frame: Mapping[str, str],
    points: list[tuple[int, float, float]],
    created_at: str,
) -> list[dict]:
    if len(points) < 2:
        return []
    flags: list[dict] = []
    xs = [x for _index, x, _y in points]
    ys = [y for _index, _x, y in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    box_width = max_x - min_x
    box_height = max_y - min_y
    box_area = box_width * box_height
    frame_width = _as_float(frame.get("width"))
    frame_height = _as_float(frame.get("height"))

    if min(box_width, box_height) < DEGENERATE_MIN_PX:
        flags.append(
            _flag(
                frame_key=frame_key,
                code=DEGENERATE_BBOX,
                value=min(box_width, box_height),
                threshold=DEGENERATE_MIN_PX,
                created_at=created_at,
                evidence={
                    "bbox_width": round(box_width, 4),
                    "bbox_height": round(box_height, 4),
                    "bbox_min_px": round(min(box_width, box_height), 4),
                    "degenerate_min_px": DEGENERATE_MIN_PX,
                },
            )
        )
    else:
        aspect = max(box_width, box_height) / min(box_width, box_height)
        if aspect > EXTREME_ASPECT:
            flags.append(
                _flag(
                    frame_key=frame_key,
                    code=BBOX_ASPECT,
                    value=aspect,
                    threshold=EXTREME_ASPECT,
                    created_at=created_at,
                    evidence={
                        "bbox_width": round(box_width, 4),
                        "bbox_height": round(box_height, 4),
                        "aspect_ratio": round(aspect, 4),
                        "max_aspect": EXTREME_ASPECT,
                    },
                )
            )

    if (
        box_area > 0
        and _positive(frame_width)
        and _positive(frame_height)
    ):
        fraction = box_area / (frame_width * frame_height)
        if fraction < BBOX_SIZE_MIN_FRACTION:
            flags.append(
                _flag(
                    frame_key=frame_key,
                    code=BBOX_SIZE,
                    value=fraction,
                    threshold=BBOX_SIZE_MIN_FRACTION,
                    created_at=created_at,
                    evidence={
                        "bbox_area_fraction": round(fraction, 6),
                        "bbox_area_px": round(box_area, 4),
                        "frame_area_px": round(
                            frame_width * frame_height, 4
                        ),
                        "bound": "min",
                    },
                )
            )
        elif fraction > BBOX_SIZE_MAX_FRACTION:
            flags.append(
                _flag(
                    frame_key=frame_key,
                    code=BBOX_SIZE,
                    value=fraction,
                    threshold=BBOX_SIZE_MAX_FRACTION,
                    created_at=created_at,
                    evidence={
                        "bbox_area_fraction": round(fraction, 6),
                        "bbox_area_px": round(box_area, 4),
                        "frame_area_px": round(
                            frame_width * frame_height, 4
                        ),
                        "bound": "max",
                    },
                )
            )

    if len(points) >= 3:
        nearest: dict[int, float] = {}
        for index, (landmark, x, y) in enumerate(points):
            distances = [
                math.hypot(x - other_x, y - other_y)
                for other, other_x, other_y in points
                if other != landmark
            ]
            nearest[landmark] = min(distances) if distances else 0.0
        ordered = sorted(nearest.values())
        count = len(ordered)
        if count % 2:
            median = ordered[count // 2]
        else:
            median = (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0
        if median > 0:
            for landmark, distance in sorted(nearest.items()):
                ratio = distance / median
                if ratio > DISTANCE_OUTLIER_RATIO:
                    flags.append(
                        _flag(
                            frame_key=frame_key,
                            landmark_index=landmark,
                            code=LANDMARK_DISTANCE_OUTLIER,
                            value=ratio,
                            threshold=DISTANCE_OUTLIER_RATIO,
                            created_at=created_at,
                            evidence={
                                "nearest_distance_px": round(distance, 4),
                                "median_nearest_px": round(median, 4),
                                "bound": "high",
                            },
                        )
                    )
                elif ratio < DISTANCE_LOW_RATIO:
                    flags.append(
                        _flag(
                            frame_key=frame_key,
                            landmark_index=landmark,
                            code=LANDMARK_DISTANCE_OUTLIER,
                            value=ratio,
                            threshold=DISTANCE_LOW_RATIO,
                            created_at=created_at,
                            evidence={
                                "nearest_distance_px": round(distance, 4),
                                "median_nearest_px": round(median, 4),
                                "bound": "low",
                            },
                        )
                    )
    return flags


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------
def _duplicate_flags(
    store: DatasetStore,
    scope: Iterable[str],
    fingerprints: Mapping[str, Mapping[str, str]],
    created_at: str,
) -> list[dict]:
    """Find exact-LIF and pixel/perceptual duplicates for ``scope`` frames.

    Pixel and perceptual hashes are only comparable across different sources
    that share the same view.  One flag is produced per duplicate pair, using
    the lexicographically earlier frame key when it is part of the scope so two
    in-scope frames cannot both report the pair.
    """
    scope_set = set(scope)
    lif_groups: dict[str, list[str]] = defaultdict(list)
    for frame_key, frame in store.frames.items():
        sha = str(frame.get("lif_sha256", "")).strip()
        if sha:
            lif_groups[sha].append(frame_key)

    # canonical pair -> (priority, payload)
    pairs: dict[tuple[str, str], tuple[int, dict]] = {}

    def record(
        left: str,
        right: str,
        *,
        priority: int,
        code: str,
        value: Any,
        threshold: Any,
        matched: str,
        method: str,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        pair = (left, right) if left <= right else (right, left)
        existing = pairs.get(pair)
        if existing is not None and existing[0] <= priority:
            return
        evidence = {
            "matched_frame_key": matched,
            "matched_source_id": store.frames.get(matched, {}).get(
                "source_id", ""
            ),
            "method": method,
        }
        evidence.update(dict(extra or {}))
        pairs[pair] = (
            priority,
            {
                "code": code,
                "value": value,
                "threshold": threshold,
                "evidence": evidence,
            },
        )

    for frame_key in sorted(scope_set):
        frame = store.frames.get(frame_key, {})
        source_id = frame.get("source_id", "")
        view = str(frame.get("view", ""))
        sha = str(frame.get("lif_sha256", "")).strip()

        if sha:
            candidates = sorted(
                other
                for other in lif_groups.get(sha, [])
                if other != frame_key
                and store.frames.get(other, {}).get("source_id", "")
                != source_id
            )
            if candidates:
                matched = candidates[0]
                record(
                    frame_key,
                    matched,
                    priority=0,
                    code=DUPLICATE_LIF,
                    value=sha,
                    threshold="exact_lif_sha256",
                    matched=matched,
                    method="exact_lif_sha256",
                )
                # The whole LIF is already an exact duplicate.
                continue

        current = fingerprints.get(frame_key)
        if not current:
            continue
        pixel = current.get("pixel", "")
        perceptual = current.get("perceptual", "")

        exact: list[str] = []
        similar: list[tuple[int, str]] = []
        for other, other_fp in fingerprints.items():
            if other == frame_key:
                continue
            other_frame = store.frames.get(other, {})
            if other_frame.get("source_id", "") == source_id:
                continue
            if str(other_frame.get("view", "")) != view:
                continue
            if other_fp.get("pixel") == pixel:
                exact.append(other)
            elif perceptual and other_fp.get("perceptual"):
                distance = _hamming(perceptual, other_fp["perceptual"])
                if distance <= PERCEPTUAL_MAX_DISTANCE:
                    similar.append((distance, other))

        if exact:
            matched = sorted(exact)[0]
            record(
                frame_key,
                matched,
                priority=1,
                code=DUPLICATE_FRAME,
                value=pixel,
                threshold="pixel_sha1",
                matched=matched,
                method="pixel_sha1",
                extra={"pixel_hash": pixel},
            )
        elif similar:
            distance, matched = sorted(
                similar, key=lambda item: (item[0], item[1])
            )[0]
            record(
                frame_key,
                matched,
                priority=2,
                code=DUPLICATE_FRAME,
                value=perceptual,
                threshold=f"perceptual_hamming<={PERCEPTUAL_MAX_DISTANCE}",
                matched=matched,
                method="perceptual_dhash",
                extra={
                    "hamming_distance": distance,
                    "perceptual_hash": perceptual,
                },
            )

    flags: list[dict] = []
    for (left, right), (_priority, payload) in sorted(pairs.items()):
        if left in scope_set:
            reporter, matched = left, right
        elif right in scope_set:
            reporter, matched = right, left
        else:
            continue
        evidence = dict(payload["evidence"])
        evidence["matched_frame_key"] = matched
        evidence["matched_source_id"] = store.frames.get(matched, {}).get(
            "source_id", ""
        )
        flags.append(
            _flag(
                frame_key=reporter,
                code=payload["code"],
                value=payload["value"],
                threshold=payload["threshold"],
                created_at=created_at,
                evidence=evidence,
            )
        )
    return flags


# ---------------------------------------------------------------------------
# Flag persistence
# ---------------------------------------------------------------------------
def _same_flag(left: Mapping[str, str], right: Mapping[str, str]) -> bool:
    """Compare a persisted row with a fresh row, ignoring only ``created_at``."""
    for column in FLAG_COLUMNS:
        if column == "created_at":
            continue
        if str(left.get(column, "")) != str(right.get(column, "")):
            return False
    return True


def _store_flags(
    store: DatasetStore, keys: Iterable[str], new_flags: Iterable[dict]
) -> list[dict]:
    """Replace QC findings for ``keys`` without touching the rest.

    An unchanged finding keeps its original ``created_at``, so re-adding an
    unchanged source leaves ``flags.csv`` byte-identical.  Review state is
    never read or written here.
    """
    keyset = set(keys)
    current: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in store.flags:
        if (
            row.get("frame_key") in keyset
            and row.get("source") == QC_SOURCE
        ):
            current[row.get("frame_key", "")][row.get("finding_id", "")] = row

    kept: list[dict] = []
    fresh: dict[str, list[dict]] = defaultdict(list)
    for row in new_flags:
        fresh[row.get("frame_key", "")].append(row)

    for row in store.flags:
        if (
            row.get("frame_key") in keyset
            and row.get("source") == QC_SOURCE
        ):
            continue
        kept.append(row)

    applied: list[dict] = []
    for frame_key in sorted(keyset):
        existing = current.get(frame_key, {})
        rows = sorted(
            fresh.get(frame_key, []),
            key=lambda row: (
                row.get("code", ""),
                _as_int(row.get("landmark_index"), -1),
                row.get("finding_id", ""),
            ),
        )
        for row in rows:
            old = existing.get(row.get("finding_id", ""))
            if old is not None and _same_flag(old, row):
                applied.append(old)
            else:
                applied.append(row)

    store.flags = kept + applied
    store.flags.sort(
        key=lambda row: (row.get("frame_key", ""), row.get("finding_id", ""))
    )
    return applied


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def run_qc(
    store: DatasetStore,
    *,
    source_ids: str | Iterable[str] | None = None,
    image_loader=None,
    force: bool = False,
    save: bool = True,
    observer=None,
    finish=None,
) -> list[dict]:
    """Run frame QC checks and reconcile ``source=qc`` findings.

    ``source_ids`` selects the sources to evaluate (``None`` means the whole
    dataset).  ``image_loader`` has the production signature
    ``(source_lif, frame_name, projection=None, flip_x=False)``; when omitted
    the real :func:`fish_landmarks.loader.load_frame_rgb` is used.

    ``observer`` is called exactly once for every scope frame after that frame
    has been decoded, as ``observer(frame_key, frame_row, image, points)``.
    It lets a second advisory pass (mirror/registration scoring) reuse the same
    decoded array instead of loading the frame again.  ``finish`` is called once
    after the scope pass and before the store is saved.

    The function mutates ``store.flags`` and the ``metadata.json`` fingerprint
    cache.  It never excludes a frame or changes landmarks/splits.  Flags are
    saved unless ``save=False``; ``add_source`` passes ``save=False`` so the
    whole add is still one atomic save.
    """
    if source_ids is None:
        selected: set[str] | None = None
    else:
        selected = (
            {source_ids}
            if isinstance(source_ids, str)
            else {str(source) for source in source_ids}
        )

    state = store.metadata.get(QC_STATE_KEY)
    if not isinstance(state, dict):
        state = {}
    cache = state.get("frame_fingerprints")
    if not isinstance(cache, dict):
        cache = {}
    # Frames that were pruned from frames.csv must not keep fingerprints.
    cache = {key: value for key, value in cache.items() if key in store.frames}
    state["frame_fingerprints"] = cache
    store.metadata[QC_STATE_KEY] = state

    scope = sorted(
        key
        for key, frame in store.frames.items()
        if selected is None or frame.get("source_id", "") in selected
    )
    if not scope:
        if finish is not None:
            finish()
        return []


    created_at = utc_now()
    loader = _Loader(image_loader)

    channels_by_lif: dict[str, str] = {}
    for frame in store.frames.values():
        lif = frame.get("source_lif", "")
        if lif and frame.get("channels") and lif not in channels_by_lif:
            channels_by_lif[lif] = frame["channels"]
    sha_by_lif: dict[str, str] = {}
    landmark_index = _landmark_index(store)

    failures: dict[str, str] = {}
    fingerprints: dict[str, dict[str, str]] = {}
    flags: list[dict] = []
    processed: set[str] = set(scope)

    # Decode each scope frame exactly once: fingerprint it, run the image
    # checks, then let the array go before the next frame.
    for frame_key in scope:
        frame = store.frames[frame_key]
        image, error = loader.image(frame_key, frame)
        if error:
            failures[frame_key] = error
        _ensure_frame_metadata(
            store,
            frame_key,
            frame,
            image,
            channels_by_lif=channels_by_lif,
            sha_by_lif=sha_by_lif,
        )

        entry = None
        if not force and _cache_valid(cache.get(frame_key), frame):
            entry = cache[frame_key]
        elif image is not None and image.ndim >= 2:
            entry = _cache_entry(image, frame)
            cache[frame_key] = entry
        if entry is not None:
            fingerprints[frame_key] = entry

        points = _frame_points(landmark_index, frame_key)
        if error:
            flags.append(
                _flag(
                    frame_key=frame_key,
                    code=IMAGE_UNREADABLE,
                    value="unreadable",
                    threshold="",
                    created_at=created_at,
                    evidence={"error": error},
                )
            )
        flags.extend(
            _check_border(frame_key, frame, points, created_at)
        )
        if image is not None:
            flags.extend(
                _check_mask(frame_key, image, points, created_at)
            )
        flags.extend(
            _check_geometry(frame_key, frame, points, created_at)
        )
        if observer is not None:
            observer(frame_key, frame, image, points)
        del image

    # Frames outside the scope are only needed for cross-source duplicate
    # comparison.  Use a cached fingerprint when possible, otherwise decode
    # one frame at a time and release it immediately.
    for frame_key in sorted(store.frames):
        if frame_key in processed:
            continue
        frame = store.frames[frame_key]
        entry = cache.get(frame_key)
        if not force and _cache_valid(entry, frame):
            fingerprints[frame_key] = entry
            continue
        image, error = loader.image(frame_key, frame)
        if error:
            failures.setdefault(frame_key, error)
            continue
        if image is None:
            continue
        entry = _cache_entry(image, frame)
        cache[frame_key] = entry
        fingerprints[frame_key] = entry
        del image

    cache = {key: value for key, value in cache.items() if key in store.frames}
    state["frame_fingerprints"] = cache
    store.metadata[QC_STATE_KEY] = state

    flags.extend(
        _duplicate_flags(store, scope, fingerprints, created_at)
    )

    applied = _store_flags(store, scope, flags)
    if finish is not None:
        finish()
    if save:
        store.save()
    return applied
