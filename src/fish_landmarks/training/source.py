"""Resolve a training source: a dataset directory or a legacy manifest.

The dataset directory is the source of truth for the new workflow.  It records
the split, the landmark rows and persistent exclusions.  Legacy manifests
(``frames.csv``/``split.csv``/``landmarks.csv`` without ``metadata.json``) keep
their shipped semantics: the manifest filter decides which frames train, a
literal ``validation`` split is used directly, and manifests with only
``train``/``holdout`` keep the old whole-fish carve-out out of ``train`` (the
holdout rows may be loaded for provenance but are never trained on or
evaluated).

The crop cache is keyed by a deterministic content fingerprint over the frames,
landmarks, split and effective label audit of one view plus the crop size,
margin and schema version.  Exclusions are deliberately **not** part of the
fingerprint: excluding a frame filters it at item selection after the cache is
loaded, so it never forces a rebuild.

No runtime import of ``.scratch`` happens here; the legacy reader only needs
the three CSV files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np

from .. import heatmaps as H
from ..dataset.store import DatasetStore, truthy
from ..loader import load_frame_rgb
from . import common as C

__all__ = [
    "TrainingData",
    "TrainingDataError",
    "CacheStopped",
    "CacheInfo",
    "resolve_training_data",
    "cache_paths",
    "cache_is_current",
    "build_training_cache",
    "LEGACY_QUALITIES",
    "LEGACY_LABEL_QUALITIES",
    "SCHEMA_FINGERPRINT_VERSION",
]

LEGACY_QUALITIES = frozenset({"", "ok", "recovered_z_stack"})
LEGACY_LABEL_QUALITIES = frozenset({"", "ok", "mirror_fixed"})
SCHEMA_FINGERPRINT_VERSION = "training-data-v1"


class TrainingDataError(RuntimeError):
    """A training source cannot be resolved or has no trainable frames."""


class CacheStopped(RuntimeError):
    """A stop request interrupted crop-cache construction."""


@dataclass
class CacheInfo:
    """Outcome of one cache build/reuse check.

    ``cache_dir`` is the view directory holding ``crops*.npy``/``meta*.json``.
    The object is path-like so callers that only need the directory can use it
    where :func:`common.build_crop_cache` returned a string.
    """

    cache_dir: str
    fingerprint: str
    reused: bool
    n_frames: int = 0
    meta: dict = field(default_factory=dict)

    def __fspath__(self) -> str:
        return self.cache_dir

    def __str__(self) -> str:
        return self.cache_dir


def _read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _bool_cell(value) -> bool:
    return truthy(value)


def _bool_text(value) -> str:
    return "True" if _bool_cell(value) else "False"


def _finite_point(x, y) -> tuple[float, float]:
    xv, yv = float(x), float(y)
    if not math.isfinite(xv) or not math.isfinite(yv):
        raise TrainingDataError(
            f"non-finite usable landmark coordinate ({xv!r}, {yv!r})"
        )
    return xv, yv


def _resolve_legacy_path(source_lif: str, data_root: str) -> str:
    raw = str(source_lif or "")
    if not raw:
        return raw
    if os.path.isabs(raw):
        return os.path.normpath(raw)
    return os.path.normpath(os.path.join(data_root, raw))


#: Frame-row columns whose content determines the pixels or crop geometry.
#: The fingerprint reads these from the source row, not from a denormalised
#: item, so a changed ``lif_sha256``, dimension or scale always invalidates.
_FRAME_PAYLOAD_FIELDS = (
    "frame_key",
    "frame_id",
    "source_lif",
    "frame_index",
    "frame_name",
    "view",
    "fish_id",
    "stage",
    "batch",
    "width",
    "height",
    "z",
    "channels",
    "scale_x",
    "scale_y",
    "scale_x_override",
    "scale_y_override",
    "flip_x",
    "projection",
    "calibration_source",
    "green_channel",
    "n_points",
    "status",
    "quality",
    "label_quality",
    "alignment_score",
    "lif_sha256",
)


def _frame_payload(frame: dict) -> dict:
    """The frame columns that identify the pixels and crop geometry."""
    payload = {
        name: str(frame.get(name, "")) for name in _FRAME_PAYLOAD_FIELDS
    }
    payload["flip_x"] = _bool_text(frame.get("flip_x", ""))
    return payload


class TrainingData:
    """One resolved training source.

    ``frames`` is keyed by canonical frame key and holds the item dictionaries
    returned by :meth:`items`; ``landmarks`` maps the same key to the sorted
    ``(index, x, y)`` input-pixel landmarks.  ``mode`` is ``"dataset"`` or
    ``"legacy"``; ``validation_mode`` is ``"split"`` when the resolved rows
    record a literal validation split, ``"empty"`` when a dataset records no
    validation rows at all, and ``"carve_out"`` only for a legacy manifest
    whose filtered rows have no validation rows.
    """

    def __init__(
        self,
        data_dir: str,
        *,
        data_root: str = ".",
        mode: str,
        validation_mode: str,
        schema_version,
        frames: dict[str, dict],
        landmarks: dict[str, list[tuple[int, float, float]]],
        excluded: set[str] | None = None,
        store: DatasetStore | None = None,
        label_audit: dict[str, dict] | None = None,
    ):
        self.data_dir = os.path.abspath(data_dir)
        self.data_root = data_root
        self.mode = mode
        self.validation_mode = validation_mode
        self.schema_version = schema_version
        self.frames = frames
        self.landmarks = landmarks
        self.excluded_keys = set(excluded or ())
        self.store = store
        self.label_audit = dict(label_audit or {})

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------
    @property
    def legacy(self) -> bool:
        return self.mode == "legacy"

    @property
    def has_validation_split(self) -> bool:
        """True when the source records non-carved-out validation rows."""
        return self.validation_mode == "split"

    def views(self) -> list[str]:
        return sorted({item["view"] for item in self.frames.values() if item["view"]})

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def frame(self, frame_key: str) -> dict:
        return self.frames[frame_key]

    def frame_points(self, frame_key: str) -> list[tuple[float, float]]:
        return self.frames[frame_key]["points"]

    def _keys_for_view(self, view: str) -> list[str]:
        return sorted(
            key
            for key, item in self.frames.items()
            if item["view"] == view
        )

    def cache_keys(self, view: str) -> list[str]:
        """Keys whose pixels belong in the view's crop cache.

        Exclusions are intentionally not applied here.  Legacy holdout rows are
        kept in the cache exactly as the shipped recipe did, but they never
        appear in :meth:`items`.
        """
        return self._keys_for_view(view)

    def items(
        self,
        view: str,
        split: str | None = None,
        *,
        include_excluded: bool = False,
    ) -> list[dict]:
        """Return selectable train/validation items for ``view``.

        Active dataset exclusions are removed here, after the cache would have
        been loaded.  A new dataset never gains a hidden validation carve-out:
        asking for ``validation`` returns only the recorded validation rows and
        may legitimately return an empty list.
        """
        selected = []
        for key in self._keys_for_view(view):
            item = self.frames[key]
            if item["split"] not in {"train", "validation"}:
                continue
            if split is not None and item["split"] != split:
                continue
            if not include_excluded and key in self.excluded_keys:
                continue
            selected.append(item)
        return selected

    # ------------------------------------------------------------------
    # Fingerprint
    # ------------------------------------------------------------------
    def fingerprint(
        self,
        view: str,
        crop_size: int = C.DEFAULT_CROP_SIZE,
        margin: float = C.DEFAULT_MARGIN,
        *,
        label_audit: dict[str, dict] | None = None,
    ) -> str:
        """Deterministic content fingerprint for one view's crop cache.

        ``label_audit`` overrides the source's own audit map.  The mirror/bad
        flags and score are folded in for every frame (empty when unaudited), so
        switching audits invalidates the cache in both dataset and legacy mode.
        """
        audit_map = self.label_audit if label_audit is None else label_audit
        payload = {
            "version": SCHEMA_FINGERPRINT_VERSION,
            "mode": self.mode,
            "schema_version": self.schema_version,
            "view": view,
            "crop_size": int(crop_size),
            "margin": float(margin),
            "frames": [],
        }
        for key in self.cache_keys(view):
            item = self.frames[key]
            frame = item["frame"]
            audit = audit_map.get(key) if audit_map else None
            entry = {
                "frame_key": key,
                "split": item["split"],
                "fish_id": item["fish_id"],
                "frame": _frame_payload(frame),
                "label_audit": {
                    "mirror": str((audit or {}).get("mirror", "")),
                    "bad": str((audit or {}).get("bad", "")),
                    "best_score": str((audit or {}).get("best_score", "")),
                },
                "landmarks": [
                    [int(index), float(x), float(y)]
                    for index, x, y in self.landmarks[key]
                ],
            }
            payload["frames"].append(entry)
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# Resolution
# ----------------------------------------------------------------------
def _is_dataset_dir(data_dir: str) -> bool:
    return os.path.exists(os.path.join(data_dir, "metadata.json")) and all(
        os.path.exists(os.path.join(data_dir, name))
        for name in ("frames.csv", "split.csv", "landmarks.csv")
    )


def _is_legacy_dir(data_dir: str) -> bool:
    return all(
        os.path.exists(os.path.join(data_dir, name))
        for name in ("frames.csv", "split.csv", "landmarks.csv")
    )


def resolve_training_data(
    data_dir: str,
    data_root: str = ".",
    *,
    view: str | None = None,
) -> TrainingData:
    """Resolve ``data_dir`` as a dataset directory or a legacy manifest dir."""
    if not os.path.isdir(data_dir):
        raise TrainingDataError(f"training data directory not found: {data_dir}")
    if view is not None and view not in C.LANDMARK_COUNT:
        raise ValueError(f"unknown view {view!r}; expected 'f' or 's'")

    if _is_dataset_dir(data_dir):
        return _resolve_dataset(data_dir, view=view)
    if _is_legacy_dir(data_dir):
        return _resolve_legacy(data_dir, data_root=data_root, view=view)
    raise TrainingDataError(
        f"not a dataset directory or legacy manifest directory: {data_dir} "
        "(expected metadata.json + schema files, or frames.csv/split.csv/"
        "landmarks.csv)"
    )


def _resolve_dataset(data_dir: str, *, view: str | None) -> TrainingData:
    store = DatasetStore.open(data_dir)
    excluded = {
        str(row.get("frame_key", ""))
        for row in store.active_exclusions()
        if row.get("frame_key")
    }

    landmarks: dict[str, list[tuple[int, float, float]]] = {}
    for row in store.landmarks:
        if row.get("status") != "usable":
            continue
        key = str(row.get("frame_key", ""))
        if not key:
            continue
        try:
            index = int(str(row.get("landmark_index", "")))
            x, y = _finite_point(row.get("x", ""), row.get("y", ""))
        except (TypeError, ValueError) as exc:
            raise TrainingDataError(
                f"invalid usable landmark row for {key}: {row!r}"
            ) from exc
        landmarks.setdefault(key, []).append((index, x, y))
    for key in landmarks:
        landmarks[key].sort(key=lambda point: point[0])

    frames: dict[str, dict] = {}
    missing_split: list[str] = []
    for key, frame_row in store.frames.items():
        if frame_row.get("status") != "usable":
            continue
        split_row = store.split.get(key)
        if split_row is None:
            # Check every usable frame, not just the requested view: a missing
            # split must never silently remove a frame from training.
            missing_split.append(key)
            continue
        if view is not None and frame_row.get("view") != view:
            continue
        split = str(split_row.get("split", ""))
        if split not in {"train", "validation"}:
            continue
        if key not in landmarks or not landmarks[key]:
            continue
        frames[key] = _make_item(
            key,
            frame_row,
            split_row,
            landmarks[key],
            source_lif=str(frame_row.get("source_lif", "")),
            view=str(frame_row.get("view", "")),
            split=split,
            fish_id=str(
                split_row.get("fish_id") or frame_row.get("fish_id") or ""
            ),
        )

    if missing_split:
        listed = ", ".join(sorted(missing_split)[:20])
        more = (
            ""
            if len(missing_split) <= 20
            else f" (+{len(missing_split) - 20} more)"
        )
        raise TrainingDataError(
            f"usable frame(s) have no split row in {data_dir}: {listed}{more}; "
            "the split cannot be inferred silently"
        )

    schema_version = store.metadata.get("schema_version", 0)
    # A dataset is the source of truth: zero validation rows is an empty
    # validation split, never an invitation to mine ``train`` for a carve-out.
    has_validation = any(
        item["split"] == "validation" for item in frames.values()
    )
    return TrainingData(
        data_dir,
        mode="dataset",
        validation_mode="split" if has_validation else "empty",
        schema_version=schema_version,
        frames=frames,
        landmarks=landmarks,
        excluded=excluded,
        store=store,
    )


def _resolve_legacy(
    data_dir: str, *, data_root: str, view: str | None
) -> TrainingData:
    frame_rows = {
        row["frame_key"]: row
        for row in _read_csv(os.path.join(data_dir, "frames.csv"))
        if row.get("frame_key")
    }
    split_rows = {
        row["frame_key"]: row
        for row in _read_csv(os.path.join(data_dir, "split.csv"))
        if row.get("frame_key")
    }
    if not split_rows:
        raise TrainingDataError(f"legacy manifest has no split rows: {data_dir}")

    raw_landmarks: dict[str, list[tuple[int, float, float]]] = {}
    for row in _read_csv(os.path.join(data_dir, "landmarks.csv")):
        if row.get("status") != "usable":
            continue
        key = str(row.get("frame_key", ""))
        if not key:
            continue
        try:
            index = int(str(row.get("landmark_index", "")))
            x, y = _finite_point(row.get("x", ""), row.get("y", ""))
        except (TypeError, ValueError) as exc:
            raise TrainingDataError(
                f"invalid usable landmark row for {key}: {row!r}"
            ) from exc
        raw_landmarks.setdefault(key, []).append((index, x, y))
    for key in raw_landmarks:
        raw_landmarks[key].sort(key=lambda point: point[0])

    label_audit: dict[str, dict] = {}
    audit_path = os.path.join(data_dir, "label_audit.csv")
    if os.path.exists(audit_path):
        label_audit = {
            row["frame_key"]: row
            for row in _read_csv(audit_path)
            if row.get("frame_key")
        }

    frames: dict[str, dict] = {}
    for key, split_row in sorted(split_rows.items()):
        split = str(split_row.get("split", ""))
        if split not in {"train", "validation", "holdout"}:
            continue
        frame_row = frame_rows.get(key)
        if frame_row is None:
            continue
        if frame_row.get("status") != "usable":
            continue
        # The shipped training filter.  Missing cells mean "not recorded" and
        # are accepted so old minimal manifests stay reproducible.
        if str(frame_row.get("quality", "")) not in LEGACY_QUALITIES:
            continue
        if str(frame_row.get("label_quality", "")) not in LEGACY_LABEL_QUALITIES:
            continue
        points = raw_landmarks.get(key)
        if not points:
            continue
        frame_view = str(split_row.get("view") or frame_row.get("view") or "")
        if view is not None and frame_view != view:
            continue
        frames[key] = _make_item(
            key,
            frame_row,
            split_row,
            points,
            source_lif=_resolve_legacy_path(
                str(frame_row.get("source_lif", "")), data_root
            ),
            view=frame_view,
            split=split,
            fish_id=str(
                split_row.get("fish_id") or frame_row.get("fish_id") or ""
            ),
        )

    # Validation is a per-view property: a manifest may record validation rows
    # only for one view, in which case the other view keeps the train carve-out.
    has_validation = any(
        item["split"] == "validation" for item in frames.values()
    )
    validation_mode = "split" if has_validation else "carve_out"

    landmarks = {
        key: points for key, points in raw_landmarks.items() if key in frames
    }
    return TrainingData(
        data_dir,
        data_root=data_root,
        mode="legacy",
        validation_mode=validation_mode,
        schema_version="legacy-manifest-v1",
        frames=frames,
        landmarks=landmarks,
        label_audit=label_audit,
    )


def _make_item(
    key: str,
    frame_row: dict,
    split_row: dict,
    landmarks: list[tuple[int, float, float]],
    *,
    source_lif: str,
    view: str,
    split: str,
    fish_id: str,
) -> dict:
    # Keep every content-bearing row column on the item so the fingerprint and
    # downstream feature code see the real values (lif_sha256, dimensions,
    # scale, projection, status/quality, ...).
    frame = {
        name: str(frame_row.get(name, "")) for name in _FRAME_PAYLOAD_FIELDS
    }
    frame.update(
        frame_key=key,
        source_lif=source_lif,
        frame_name=str(frame_row.get("frame_name", "")),
        view=view,
        projection=str(frame_row.get("projection", "") or ""),
        flip_x=_bool_text(frame_row.get("flip_x", "")),
    )
    return {
        "frame_key": key,
        "view": view,
        "split": split,
        "fish_id": fish_id,
        "points": [(x, y) for _index, x, y in landmarks],
        "landmarks": list(landmarks),
        "frame": frame,
        "frame_row": dict(frame_row),
        "split_row": dict(split_row),
    }


# ----------------------------------------------------------------------
# Crop cache
# ----------------------------------------------------------------------
def cache_paths(cache_dir: str, view: str, crop_size: int):
    """Return ``(run_dir, crops_path, meta_path)`` for one view/crop size."""
    if view not in C.VIEW_NAME:
        raise ValueError(f"unknown view {view!r}; expected 'f' or 's'")
    run_dir = os.path.join(cache_dir, C.VIEW_NAME[view])
    os.makedirs(run_dir, exist_ok=True)
    suffix = "" if crop_size == C.DEFAULT_CROP_SIZE else f"_c{crop_size}"
    return (
        run_dir,
        os.path.join(run_dir, f"crops{suffix}.npy"),
        os.path.join(run_dir, f"meta{suffix}.json"),
    )


def cache_is_current(
    data: TrainingData,
    cache_dir: str,
    view: str,
    crop_size: int = C.DEFAULT_CROP_SIZE,
    margin: float = C.DEFAULT_MARGIN,
    *,
    force: bool = False,
    label_audit: dict[str, dict] | None = None,
) -> bool:
    """True when an existing cache matches the current content fingerprint."""
    if force:
        return False
    _run_dir, crops_path, meta_path = cache_paths(cache_dir, view, crop_size)
    if not os.path.exists(crops_path) or not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(meta, dict):
        return False
    expected = data.fingerprint(
        view, crop_size, margin, label_audit=label_audit
    )
    if meta.get("fingerprint") != expected:
        return False
    if int(meta.get("crop_size", -1)) != int(crop_size):
        return False
    if float(meta.get("margin", -1.0)) != float(margin):
        return False
    if meta.get("view") != view:
        return False
    items = meta.get("items")
    if not isinstance(items, list) or len(items) != len(data.cache_keys(view)):
        return False
    try:
        crops = np.load(crops_path, mmap_mode="r")
        return int(crops.shape[0]) == len(items)
    except (OSError, ValueError):
        return False


def _default_loader(
    source_lif: str,
    frame_name: str,
    projection=None,
    flip_x: bool = False,
):
    return load_frame_rgb(
        source_lif, frame_name, projection=projection, flip_x=flip_x
    )


def build_training_cache(
    data: TrainingData,
    cache_dir: str,
    view: str,
    *,
    crop_size: int = C.DEFAULT_CROP_SIZE,
    margin: float = C.DEFAULT_MARGIN,
    force: bool = False,
    image_loader=None,
    label_audit: dict[str, dict] | None = None,
    progress=None,
    stop=None,
) -> CacheInfo:
    """Build or reuse the uint8 oracle-crop cache for one view.

    The cache is reused when its recorded content fingerprint matches the
    current frames/landmarks/split, effective label audit, crop size, margin and
    schema.  Exclusions are not part of that fingerprint.  ``progress(current,
    total, message)`` is called for every frame; ``stop()`` is polled before
    each frame and aborts with :class:`CacheStopped`.  Crops and metadata are
    built in temporary files beside the final cache and only atomically
    replaced on success, so a stopped/failed forced rebuild leaves any
    previously valid cache intact.
    """
    if view not in C.LANDMARK_COUNT:
        raise ValueError(f"unknown view {view!r}; expected 'f' or 's'")
    if crop_size % 32:
        raise ValueError("crop_size must be a multiple of 32 for HRNet fusion")

    audit = dict(data.label_audit if label_audit is None else label_audit)
    fingerprint = data.fingerprint(
        view, crop_size, margin, label_audit=audit
    )
    run_dir, crops_path, meta_path = cache_paths(cache_dir, view, crop_size)
    if cache_is_current(
        data,
        cache_dir,
        view,
        crop_size,
        margin,
        force=force,
        label_audit=audit,
    ):
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        return CacheInfo(
            cache_dir=run_dir,
            fingerprint=fingerprint,
            reused=True,
            n_frames=len(meta.get("items", [])),
            meta=meta,
        )

    keys = data.cache_keys(view)
    if not keys:
        raise TrainingDataError(
            f"no usable {C.VIEW_NAME[view]} frames in {data.data_dir}"
        )
    loader = image_loader or _default_loader
    n = len(keys)

    crops_fd, crops_tmp = tempfile.mkstemp(
        dir=run_dir,
        prefix=f".{os.path.basename(crops_path)}.",
        suffix=".tmp",
    )
    os.close(crops_fd)
    meta_fd, meta_tmp = tempfile.mkstemp(
        dir=run_dir,
        prefix=f".{os.path.basename(meta_path)}.",
        suffix=".tmp",
    )
    os.close(meta_fd)

    crops = None
    try:
        crops = np.lib.format.open_memmap(
            crops_tmp,
            mode="w+",
            dtype=np.uint8,
            shape=(n, crop_size, crop_size, 3),
        )
        meta_items = []
        n_mirror = 0
        for i, key in enumerate(keys):
            if stop is not None and stop():
                raise CacheStopped(
                    "stop requested during cache construction"
                )
            item = data.frames[key]
            frame = item["frame"]
            rgb = loader(
                frame["source_lif"],
                frame["frame_name"],
                projection=frame["projection"] or None,
                flip_x=_bool_cell(frame["flip_x"]),
            )
            rgb = np.asarray(rgb)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise TrainingDataError(
                    f"image loader returned {rgb.shape!r} for {key}; "
                    "expected (H, W, 3)"
                )
            points = np.asarray(item["points"], dtype=np.float32)
            audit_row = audit.get(key)
            mirrored = (
                audit_row is not None
                and str(audit_row.get("mirror", "")) == "1"
                and str(frame.get("label_quality", "")) != "mirror_fixed"
                and frame.get("flip_x") != "True"
            )
            if mirrored:
                points = np.c_[rgb.shape[1] - points[:, 0], points[:, 1]]
                n_mirror += 1

            left, top, side = H.crop_box(points, margin=margin)
            matrix = H.crop_matrix(left, top, side, size=crop_size)
            crops[i] = H.extract_crop(rgb, left, top, side, size=crop_size)
            points_crop = H.apply_matrix(matrix, points)
            meta_items.append(
                {
                    "index": i,
                    "frame_key": key,
                    "fish_id": item["fish_id"],
                    "split": item["split"],
                    "view": item["view"],
                    "batch": frame.get("batch", ""),
                    "stage": frame.get("stage", ""),
                    "left": float(left),
                    "top": float(top),
                    "side": float(side),
                    "mirrored": bool(mirrored),
                    "bad": bool(
                        audit_row is not None
                        and str(audit_row.get("bad", "")) == "1"
                    ),
                    "score": (
                        float(audit_row["best_score"])
                        if audit_row is not None
                        and str(audit_row.get("best_score", "")) != ""
                        else None
                    ),
                    "points_crop": np.asarray(
                        points_crop, dtype=np.float64
                    ).tolist(),
                }
            )
            if progress is not None:
                progress(i + 1, n, f"{C.VIEW_NAME[view]}: {i + 1}/{n}")
        crops.flush()
        del crops
        crops = None

        if stop is not None and stop():
            raise CacheStopped("stop requested during cache construction")

        meta = {
            "view": view,
            "crop_size": crop_size,
            "margin": margin,
            "fingerprint": fingerprint,
            "schema_version": data.schema_version,
            "mode": data.mode,
            "n_mirrored": n_mirror,
            "items": meta_items,
        }
        with open(meta_tmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh)

        os.replace(crops_tmp, crops_path)
        os.replace(meta_tmp, meta_path)
    finally:
        if crops is not None:
            try:
                del crops
            except UnboundLocalError:
                pass
        for path in (crops_tmp, meta_tmp):
            if os.path.exists(path):
                os.remove(path)

    return CacheInfo(
        cache_dir=run_dir,
        fingerprint=fingerprint,
        reused=False,
        n_frames=n,
        meta=meta,
    )
