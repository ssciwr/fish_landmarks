"""Tests for dataset add/show (ticket 02).

No real LIF is required: tests inject :class:`LifFrameMeta` values and patch
the reader only for the CLI smoke path.  A fake image loader is passed to prove
the extension hook is accepted without loading any pixels.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fish_landmarks.cli import main
from fish_landmarks.dataset import (
    AmbiguousKeyError,
    DatasetConflictError,
    DatasetError,
    DatasetStore,
    UnknownKeyError,
    add_source,
    exclude_frames,
    include_frames,
)
from fish_landmarks.dataset import show
from fish_landmarks.dataset.add import (
    INVALID_STATUSES,
    fish_group_id,
)
from fish_landmarks.dataset.primitives import (
    LifFrameMeta,
    normalize_name,
    parse_fish_stage,
    parse_view,
)

SCHEMA_FILES = {
    "metadata.json",
    "sources.csv",
    "frames.csv",
    "landmarks.csv",
    "split.csv",
    "unmatched_labels.csv",
    "exclusions.csv",
    "exclusions_log.csv",
    "flags.csv",
    "review.csv",
    "provenance.jsonl",
}


def _meta(
    index: int,
    name: str,
    *,
    width: int = 200,
    height: int = 120,
    z: int = 1,
    scale: tuple[float | None, float | None] = (1.0, 1.0),
    channels: tuple[str, ...] = ("Blue", "Green", "Red"),
    batch: str = "3",
) -> LifFrameMeta:
    fish_id, stage = parse_fish_stage(name)
    return LifFrameMeta(
        frame_index=index,
        frame_name=name,
        view=parse_view(name),
        fish_id=fish_id,
        stage=stage,
        width=width,
        height=height,
        z=z,
        scale_x=scale[0],
        scale_y=scale[1],
        channels=list(channels),
        batch=batch,
    )


def _points(n: int, *, x0: float = 10.0, y0: float = 20.0,
            dx: float = 5.0, dy: float = 4.0):
    return [(x0 + i * dx, y0 + i * dy) for i in range(n)]


class DatasetTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "dataset"
        self._fake_loader = lambda *_args, **_kwargs: None

    def tearDown(self):
        self._tmp.cleanup()

    def _lif(self, name: str = "fake.lif", subdir: str = "Batch3",
             content: bytes = b"fake lif bytes") -> Path:
        path = self.root / subdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def _csv(self, name: str, groups: dict[str, list[tuple[float, float]]],
             *, decimal_comma: bool = False) -> Path:
        path = self.root / name
        with open(path, "w", newline="", encoding="utf-8") as fh:
            import csv

            writer = csv.writer(fh)
            writer.writerow(["Label", "x", "y"])
            for label, points in groups.items():
                for x, y in points:
                    if decimal_comma:
                        writer.writerow([
                            label,
                            f"{x:.6f}".replace(".", ","),
                            f"{y:.6f}".replace(".", ","),
                        ])
                    else:
                        writer.writerow([label, f"{x:.6f}", f"{y:.6f}"])
        return path

    def _open(self) -> DatasetStore:
        return DatasetStore.open(self.data, create=True)

    def _add(self, store: DatasetStore, lif: Path, csv_path: Path,
             metas: list[LifFrameMeta], **kwargs):
        kwargs.setdefault("image_loader", self._fake_loader)
        return add_source(
            store, lif, csv_path, metadata=metas, **kwargs
        )

    def _add_pair(self, store, lif, csv_name, groups, metas, **kwargs):
        path = self._csv(csv_name, groups)
        return self._add(store, lif, path, metas, **kwargs), path


class CreateAndIdempotencyTest(DatasetTestBase):
    def _valid_pair(self, store: DatasetStore):
        lif = self._lif()
        metas = [
            _meta(0, "fishA_1dph_1_f"),
            _meta(1, "fishB_1dph_1_f"),
        ]
        groups = {
            "fishA_1dph_1_f": _points(14),
            "fishB_1dph_1_f": _points(14),
        }
        result, csv_path = self._add_pair(
            store, lif, "Batch3_frontal.csv", groups, metas,
            val_fraction=0.5, seed=1,
        )
        return result, lif, csv_path, metas

    def test_create_writes_schema_and_add_writes_rows_only(self):
        store = self._open()
        self.assertEqual(
            {path.name for path in self.data.iterdir()}, SCHEMA_FILES
        )
        result, lif, csv_path, _ = self._valid_pair(store)

        self.assertEqual(result.n_frames, 2)
        self.assertEqual(result.n_new_frames, 2)
        self.assertEqual(result.n_labelled_frames, 2)
        self.assertEqual(result.n_landmarks, 28)
        self.assertEqual(result.status_counts, {"usable": 2})
        self.assertEqual(len(store.frames), 2)
        self.assertEqual(len(store.sources), 1)
        self.assertEqual(len(store.split), 2)
        self.assertEqual(set(result.split_counts), {"train", "validation"})
        self.assertAlmostEqual(result.split_fractions["validation"], 0.5)

        # References only: no LIF/CSV or image copies in the dataset directory.
        self.assertEqual(
            {path.name for path in self.data.iterdir()}, SCHEMA_FILES
        )
        self.assertFalse((self.data / lif.name).exists())
        self.assertFalse((self.data / csv_path.name).exists())

        frame = next(iter(store.frames.values()))
        self.assertEqual(
            frame["frame_key"], f"{lif.resolve()}#0000"
        )
        self.assertEqual(frame["status"], "usable")
        self.assertEqual(frame["channels"], "Blue|Green|Red")
        self.assertEqual(frame["green_channel"], "1")
        self.assertEqual(len(store.landmarks), 28)
        self.assertTrue(all(r["status"] == "usable" for r in store.landmarks))

    def test_readd_is_idempotent_and_keeps_added_at_and_split(self):
        store = self._open()
        first, lif, csv_path, metas = self._valid_pair(store)
        frames_before = {
            key: dict(row) for key, row in store.frames.items()
        }
        split_before = {
            key: dict(row) for key, row in store.split.items()
        }
        landmarks_before = list(store.landmarks)
        added_at = store.sources[first.source_id]["added_at"]

        second = self._add(
            store, lif, csv_path, metas,
            val_fraction=0.5, seed=1,
        )
        self.assertEqual(second.n_new_frames, 0)
        self.assertEqual(second.n_frames, 2)
        self.assertEqual(len(store.frames), 2)
        self.assertEqual(len(store.landmarks), len(landmarks_before))
        self.assertEqual(len(store.sources), 1)
        self.assertEqual(store.split, split_before)
        self.assertEqual(store.frames, frames_before)
        self.assertEqual(store.sources[first.source_id]["added_at"], added_at)

    def test_automatic_exclusion_count_snapshots_this_add(self):
        store = self._open()
        lif = self._lif()
        metas = [
            _meta(0, "fishA_1dph_1_f"),
            _meta(1, "fishB_1dph_1_f"),
        ]
        groups = {
            "fishA_1dph_1_f": _points(13),  # wrong_count -> automatic
            "fishB_1dph_1_f": _points(14),
        }
        path = self._csv("Batch3_frontal.csv", groups)
        first = self._add(store, lif, path, metas, val_fraction=0.0)
        self.assertEqual(first.n_automatic_exclusions, 1)

        # The same invalid frame stays excluded, but this add created no row.
        second = self._add(store, lif, path, metas, val_fraction=0.0)
        self.assertEqual(second.n_automatic_exclusions, 0)
        self.assertEqual(len(store.active_exclusions()), 1)
        self.assertEqual(
            len([row for row in store.exclusions_log
                 if row["action"] == "exclude"]),
            1,
        )

    def test_same_csv_readd_replaces_only_its_labels(self):
        store = self._open()
        first, lif, csv_path, metas = self._valid_pair(store)
        self.assertEqual(len(store.landmarks), 28)

        # The same source path still exists; add a third frame to the LIF and
        # a label for it.  Re-adding replaces this source's labels without
        # touching any other source (there is none yet).
        metas2 = metas + [_meta(2, "fishC_1dph_1_f")]
        groups2 = {
            "fishA_1dph_1_f": _points(14),
            "fishB_1dph_1_f": _points(14),
            "fishC_1dph_1_f": _points(14),
        }
        path = self._csv("Batch3_frontal.csv", groups2)
        second = self._add(
            store, lif, path, metas2, val_fraction=0.5, seed=1
        )
        self.assertEqual(second.n_new_frames, 1)
        self.assertEqual(len(store.frames), 3)
        self.assertEqual(len(store.landmarks), 42)
        self.assertEqual(second.n_labelled_frames, 3)
        self.assertEqual(len(store.sources), 1)


class ConflictAndReplacementTest(DatasetTestBase):
    def test_different_csv_conflict_then_explicit_replace(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f")]
        path_a = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(14)}
        )
        self._add(store, lif, path_a, metas, val_fraction=0.0)

        other_points = [(50.0 + i, 30.0 + i) for i in range(14)]
        path_b = self._csv(
            "Batch3_frontal_alt.csv", {"fishA_1dph_1_f": other_points}
        )
        with self.assertRaises(DatasetConflictError):
            self._add(store, lif, path_b, metas, val_fraction=0.0)

        # A failed add leaves the persisted dataset untouched.
        reloaded = DatasetStore.open(self.data)
        self.assertEqual(len(reloaded.sources), 1)
        self.assertEqual(
            float(reloaded.landmarks[0]["x"]), _points(14)[0][0]
        )

        result = self._add(
            store, lif, path_b, metas,
            val_fraction=0.0, replace_labels=True,
        )
        self.assertEqual(result.n_labelled_frames, 1)
        self.assertEqual(len(store.sources), 2)
        self.assertEqual(len(store.landmarks), 14)
        self.assertAlmostEqual(
            float(store.landmarks[0]["x"]), other_points[0][0]
        )
        frame = next(iter(store.frames.values()))
        self.assertEqual(frame["source_id"], result.source_id)
        self.assertEqual(
            {row["source"] for row in store.landmarks}, {result.source_id}
        )


class CoordinateRegressionTest(DatasetTestBase):
    def test_decimal_comma_and_999_722_are_numbers(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_5dph_9_f", width=2000, height=400)]
        points = _points(14)
        points[0] = (999.722, 100.0)
        path = self._csv(
            "Batch3_frontal.csv",
            {"fishA_5dph_9_f": points},
            decimal_comma=True,
        )
        result = self._add(store, lif, path, metas, val_fraction=0.0)
        frame = store.frames[f"{lif.resolve()}#0000"]
        self.assertEqual(frame["status"], "usable")
        self.assertEqual(result.status_counts, {"usable": 1})
        first = next(
            row for row in store.landmarks if row["landmark_index"] == "0"
        )
        self.assertAlmostEqual(float(first["x_csv"]), 999.722)
        self.assertAlmostEqual(float(first["x"]), 999.722)
        self.assertNotIn("sentinel", frame["notes"])
        self.assertEqual(store.exclusions, [])


class CoordinateTransformTest(DatasetTestBase):
    def _one_frame(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f", width=200, height=120)]
        path = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(14)}
        )
        self._add(store, lif, path, metas, val_fraction=0.0)
        key = f"{lif.resolve()}#0000"
        return store, lif, path, metas, key

    def test_scale_overrides_and_flip_x_change_coordinates_and_transform(self):
        store, lif, path, metas, key = self._one_frame()
        frame = store.frames[key]
        frame["scale_x_override"] = "2"
        frame["scale_y_override"] = "0.5"
        self._add(store, lif, path, metas, val_fraction=0.0)

        first = next(
            row for row in store.landmarks
            if row["frame_key"] == key and row["landmark_index"] == "0"
        )
        self.assertAlmostEqual(float(first["x"]), 20.0)
        self.assertAlmostEqual(float(first["y"]), 10.0)
        self.assertEqual(first["transform"], "scale+override")

        frame = store.frames[key]
        frame["scale_x_override"] = ""
        frame["scale_y_override"] = ""
        frame["flip_x"] = "True"
        self._add(store, lif, path, metas, val_fraction=0.0)

        flipped = next(
            row for row in store.landmarks
            if row["frame_key"] == key and row["landmark_index"] == "0"
        )
        self.assertAlmostEqual(float(flipped["x"]), 190.0)
        self.assertEqual(flipped["transform"], "scale+flip_x")

    def test_readd_preserves_recorded_mirror_repair(self):
        store, lif, path, metas, key = self._one_frame()
        original = next(
            row for row in store.landmarks
            if row["frame_key"] == key and row["landmark_index"] == "0"
        )
        repaired_x = 200.0 - float(original["x"])
        for row in store.landmarks:
            if row["frame_key"] == key:
                row["transform"] = "scale+mirror"
                row["x"] = f"{200.0 - float(row['x']):.12g}"
        store.frames[key]["label_quality"] = "mirrored_repaired"

        self._add(store, lif, path, metas, val_fraction=0.0)

        frame = store.frames[key]
        self.assertEqual(frame["label_quality"], "mirrored_repaired")
        rows = [row for row in store.landmarks if row["frame_key"] == key]
        self.assertTrue(rows)
        self.assertEqual({row["transform"] for row in rows}, {"scale+mirror"})
        first = next(row for row in rows if row["landmark_index"] == "0")
        self.assertAlmostEqual(float(first["x"]), repaired_x)


class StructuralRejectionTest(DatasetTestBase):
    def _single(self, *, name="fishA_1dph_1_f", points=None, meta=None,
                csv_name="Batch3_frontal.csv", **kwargs):
        store = self._open()
        lif = self._lif()
        meta = meta or _meta(0, name)
        path = self._csv(csv_name, {name: points or _points(14)})
        result = self._add(store, lif, path, [meta], val_fraction=0.0, **kwargs)
        frame = store.frames[f"{lif.resolve()}#0000"]
        return store, result, frame

    def _assert_excluded(self, store, frame, status):
        self.assertEqual(frame["status"], status)
        active = store.active_exclusions()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["frame_key"], frame["frame_key"])
        self.assertEqual(active[0]["reason"], status)
        self.assertEqual(active[0]["automatic"], "1")
        self.assertEqual(active[0]["source"], "structural")

    def test_wrong_count_keeps_rows(self):
        store, result, frame = self._single(points=_points(13))
        self._assert_excluded(store, frame, "wrong_count")
        self.assertEqual(result.n_duplicate, 0)
        self.assertEqual(len(store.landmarks), 13)
        self.assertTrue(
            all(row["status"] == "wrong_count" for row in store.landmarks)
        )

    def test_view_mismatch_from_csv_filename(self):
        store, _result, frame = self._single(
            csv_name="Batch3_sagittal.csv"
        )
        self._assert_excluded(store, frame, "view_mismatch")

    def test_view_mismatch_from_declared_view(self):
        store, _result, frame = self._single(view="s")
        self._assert_excluded(store, frame, "view_mismatch")

    def test_declared_view_scopes_labels_without_invalidating_other_view(self):
        store = self._open()
        lif = self._lif("mixed.lif")
        metas = [
            _meta(0, "fishA_1dph_1_f"),
            _meta(1, "fishA_1dph_2_s"),
        ]
        path = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(14)}
        )
        result = self._add(
            store, lif, path, metas, view="f", val_fraction=0.0
        )
        frontal = store.frames[f"{lif.resolve()}#0000"]
        sagittal = store.frames[f"{lif.resolve()}#0001"]
        self.assertEqual(frontal["status"], "usable")
        self.assertEqual(sagittal["status"], "unlabelled")
        self.assertEqual(result.status_counts, {"unlabelled": 1, "usable": 1})
        self.assertEqual(result.n_automatic_exclusions, 0)
        self.assertEqual(store.active_exclusions(), [])
        self.assertFalse(
            any(
                row.get("reason") == "view_mismatch"
                for row in store.exclusions
            )
        )

    def test_non_finite_value(self):
        points = _points(14)
        points[3] = (math.nan, 40.0)
        store, _result, frame = self._single(points=points)
        self._assert_excluded(store, frame, "non_finite")

    def test_huge_value_is_rejected_structurally(self):
        points = _points(14)
        points[2] = (100000.0, 40.0)
        store, _result, frame = self._single(points=points)
        self._assert_excluded(store, frame, "gross_out_of_frame")

    def test_grossly_out_of_frame(self):
        points = _points(14)
        points[2] = (1000.0, 40.0)
        store, _result, frame = self._single(points=points)
        self._assert_excluded(store, frame, "gross_out_of_frame")

    def test_small_margin_outside_is_not_gross(self):
        points = _points(14)
        points[2] = (205.0, 40.0)  # width 200, 5 % margin
        store, _result, frame = self._single(points=points)
        self.assertEqual(frame["status"], "usable")

    def test_missing_scale(self):
        store, _result, frame = self._single(
            meta=_meta(0, "fishA_1dph_1_f", scale=(None, None))
        )
        self._assert_excluded(store, frame, "missing_scale")
        self.assertEqual(len(store.landmarks), 14)
        self.assertTrue(
            all(row["transform"] == "" for row in store.landmarks)
        )

    def test_zero_scale(self):
        store, _result, frame = self._single(
            meta=_meta(0, "fishA_1dph_1_f", scale=(0.0, 1.0))
        )
        self._assert_excluded(store, frame, "missing_scale")

    def test_duplicate_csv_labels_reject_frame(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_2_f")]
        path = self._csv(
            "Batch3_frontal.csv",
            {
                "fishA_1dph_2_f": _points(14),
                "fishA_1dph_02_f": _points(14, x0=20.0),
            },
        )
        result = self._add(store, lif, path, metas, val_fraction=0.0)
        frame = store.frames[f"{lif.resolve()}#0000"]
        self._assert_excluded(store, frame, "duplicate_label")
        self.assertEqual(result.n_duplicate, 1)
        self.assertEqual(len(store.landmarks), 14)
        self.assertEqual(
            [row["reason"] for row in store.unmatched_labels],
            ["duplicate_frame"],
        )

    def test_normalized_name_resolves_to_the_remaining_free_frame(self):
        store = self._open()
        lif = self._lif()
        metas = [
            _meta(0, "fishA_1dph_2_f"),
            _meta(1, "fishA_1dph_02_f"),
        ]
        path = self._csv(
            "Batch3_frontal.csv",
            {
                "fishA_1dph_2_f": _points(14),
                "FISHA_1DPH_02_F": _points(14, x0=30.0),
            },
        )
        result = self._add(store, lif, path, metas, val_fraction=0.0)
        self.assertEqual(result.n_labelled_frames, 2)
        self.assertEqual(result.status_counts, {"usable": 2})
        self.assertEqual(store.unmatched_labels, [])
        self.assertEqual(store.active_exclusions(), [])

    def test_view_suffix_with_underscore_matches_compact_frame_name(self):
        store = self._open()
        lif = self._lif("1190001.lif", subdir="Head_images")
        metas = [
            _meta(0, "11900_01_A1s"),
            _meta(1, "11900_01_A1f"),
        ]
        path = self._csv(
            "11900_01_frontal_csv.csv",
            {"11900_01_A1_f": _points(14)},
        )
        result = self._add(
            store, lif, path, metas, view="f", val_fraction=0.0
        )
        self.assertEqual(result.n_labelled_frames, 1)
        self.assertEqual(result.status_counts, {"unlabelled": 1, "usable": 1})
        self.assertEqual(
            store.frames[f"{lif.resolve()}#0000"]["status"], "unlabelled"
        )
        self.assertEqual(
            store.frames[f"{lif.resolve()}#0001"]["status"], "usable"
        )
        self.assertEqual(store.unmatched_labels, [])

    def test_view_suffix_matches_frame_without_view_token(self):
        store = self._open()
        lif = self._lif("1190301_sagittal.lif", subdir="Head_images")
        metas = [_meta(0, "11903_01_A1")]
        path = self._csv(
            "11903_01_sagittal_csv.csv",
            {"11903_01_A1_s": _points(9)},
        )
        result = self._add(
            store, lif, path, metas, view="s", val_fraction=0.0
        )
        self.assertEqual(result.n_labelled_frames, 1)
        self.assertEqual(result.status_counts, {"usable": 1})
        self.assertEqual(
            store.frames[f"{lif.resolve()}#0000"]["status"], "usable"
        )
        self.assertEqual(store.unmatched_labels, [])

    def test_ambiguous_normalized_names(self):
        store = self._open()
        lif = self._lif()
        metas = [
            _meta(0, "fishA_1dph_2_f"),
            _meta(1, "fishA_1dph_02_f"),
        ]
        path = self._csv(
            "Batch3_frontal.csv",
            {"FISHA_1DPH_2_F": _points(14)},
        )
        result = self._add(store, lif, path, metas, val_fraction=0.0)
        self.assertEqual(result.n_labelled_frames, 0)
        frames = list(store.frames.values())
        self.assertEqual(
            {frame["status"] for frame in frames}, {"ambiguous_name"}
        )
        self.assertEqual(len(store.unmatched_labels), 1)
        unmatched = store.unmatched_labels[0]
        self.assertEqual(unmatched["reason"], "ambiguous_frame")
        candidates = set(unmatched["candidates"].split("|"))
        self.assertEqual(candidates, set(store.frames))
        self.assertEqual(len(store.active_exclusions()), 2)

    def test_collapsed_points(self):
        points = _points(14)
        points[1] = points[0]
        store, _result, frame = self._single(points=points)
        self._assert_excluded(store, frame, "collapsed")

    def test_unhandled_z_stack(self):
        store, _result, frame = self._single(
            meta=_meta(0, "fishA_1dph_1_f", z=3)
        )
        self._assert_excluded(store, frame, "unhandled_z_stack")
        self.assertEqual(frame["quality"], "z_stack")

    def test_missing_green_channel(self):
        store, _result, frame = self._single(
            meta=_meta(
                0, "fishA_1dph_1_f", channels=("Blue", "Red")
            )
        )
        self._assert_excluded(store, frame, "missing_green")

    def test_missing_dimensions_gets_its_own_status(self):
        store, _result, frame = self._single(
            meta=_meta(0, "fishA_1dph_1_f", width=0)
        )
        self._assert_excluded(store, frame, "missing_dimensions")
        self.assertIn("missing_dimensions", INVALID_STATUSES)

    def test_invalid_frames_get_non_empty_quality_vocabulary(self):
        store, _result, frame = self._single(points=_points(13))
        self.assertEqual(frame["quality"], "wrong_count")
        self.assertEqual(frame["label_quality"], "unknown")

        store, _result, frame = self._single(
            meta=_meta(0, "fishA_1dph_1_f", z=3)
        )
        self.assertEqual(frame["quality"], "z_stack")
        self.assertEqual(frame["label_quality"], "unknown")

        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f"), _meta(1, "fishB_1dph_1_f")]
        path = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(14)}
        )
        self._add(store, lif, path, metas, val_fraction=0.0)
        unlabelled = store.frames[f"{lif.resolve()}#0001"]
        self.assertEqual(unlabelled["status"], "unlabelled")
        self.assertEqual(unlabelled["quality"], "unlabelled")
        self.assertEqual(unlabelled["label_quality"], "unknown")

    def test_invalid_status_set_is_known(self):
        self.assertIn("duplicate_label", INVALID_STATUSES)
        self.assertNotIn("usable", INVALID_STATUSES)
        self.assertNotIn("unlabelled", INVALID_STATUSES)


class ExclusionLifecycleTest(DatasetTestBase):
    def test_structural_exclusion_is_automatic_and_can_clear(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f")]
        wrong = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(13)}
        )
        first = self._add(store, lif, wrong, metas, val_fraction=0.0)
        self.assertEqual(first.n_automatic_exclusions, 1)
        frame_key = f"{lif.resolve()}#0000"
        self.assertTrue(store.is_excluded(frame_key))
        self.assertEqual(len(store.exclusions_log), 1)

        right = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(14)}
        )
        second = self._add(store, lif, right, metas, val_fraction=0.0)
        self.assertEqual(second.n_automatic_exclusions, 0)
        self.assertFalse(store.is_excluded(frame_key))
        self.assertEqual(store.frames[frame_key]["status"], "usable")
        self.assertEqual(
            [row["action"] for row in store.exclusions_log],
            ["exclude", "include"],
        )
        self.assertEqual(len(store.active_exclusions()), 0)

    def test_exclusions_do_not_delete_frame_or_landmark_rows(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f")]
        path = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(14)}
        )
        self._add(store, lif, path, metas, val_fraction=0.0)
        key = f"{lif.resolve()}#0000"
        frame_before = dict(store.frames[key])
        landmarks_before = [dict(row) for row in store.landmarks]

        exclude_frames(store, [key], "off_specimen")
        self.assertEqual(store.frames[key], frame_before)
        self.assertEqual(store.landmarks, landmarks_before)

    def test_manual_exclusion_is_not_duplicated_by_invalid_readd(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f")]
        path = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(14)}
        )
        self._add(store, lif, path, metas, val_fraction=0.0)
        key = f"{lif.resolve()}#0000"
        exclude_frames(store, [key], "off_specimen", source="manual")
        self.assertEqual(len(store.active_exclusions()), 1)

        # The same path now fails structurally.  The add converts the existing
        # active row to structural instead of appending a second one.
        wrong = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(13)}
        )
        self._add(store, lif, wrong, metas, val_fraction=0.0)
        active = store.active_exclusions()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["frame_key"], key)
        self.assertEqual(active[0]["reason"], "wrong_count")
        self.assertEqual(active[0]["source"], "structural")
        self.assertEqual(active[0]["automatic"], "1")

    def test_forced_include_survives_readd_with_same_reason(self):
        store = self._open()
        lif = self._lif("forced.lif")
        metas = [_meta(0, "fishA_1dph_1_f")]
        path = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(13)}
        )
        self._add(store, lif, path, metas, val_fraction=0.0)
        key = f"{lif.resolve()}#0000"
        include_frames(store, [key], force=True)
        self.assertFalse(store.is_excluded(key))
        log_before = len(store.exclusions_log)

        second = self._add(store, lif, path, metas, val_fraction=0.0)
        self.assertEqual(second.n_automatic_exclusions, 0)
        self.assertFalse(store.is_excluded(key))
        self.assertEqual(store.frames[key]["status"], "wrong_count")
        self.assertEqual(len(store.exclusions_log), log_before)

        # A changed structural reason is a new fact and is excluded again.
        changed = self._csv(
            "Batch3_frontal.csv",
            {
                "fishA_1dph_1_f": [
                    (1000.0, 40.0)
                ] + _points(14)[1:]
            },
        )
        third = self._add(store, lif, changed, metas, val_fraction=0.0)
        self.assertEqual(third.n_automatic_exclusions, 1)
        self.assertTrue(store.is_excluded(key))
        self.assertEqual(store.frames[key]["status"], "gross_out_of_frame")


class SplitTest(DatasetTestBase):
    def _fish_source(self, store, names, *, lif_name="split.lif",
                     val_fraction=0.34, seed=4, csv_name="Batch3_frontal.csv"):
        lif = self._lif(lif_name)
        metas = [_meta(i, name) for i, name in enumerate(names)]
        groups = {name: _points(14) for name in names}
        result, _path = self._add_pair(
            store, lif, csv_name, groups, metas,
            val_fraction=val_fraction, seed=seed,
        )
        return result, lif

    def test_existing_fish_inherit_and_new_fish_are_assigned(self):
        store = self._open()
        result1, _lif1 = self._fish_source(
            store,
            ["fishA_1dph_1_f", "fishB_1dph_1_f", "fishC_1dph_1_f"],
            lif_name="first.lif",
        )
        split_before = {
            row["fish_id"]: row["split"] for row in store.split.values()
        }
        self.assertEqual(len(split_before), 3)
        self.assertEqual(set(result1.split_counts), {"train", "validation"})

        result2, _lif2 = self._fish_source(
            store,
            ["fishA_1dph_2_f", "fishD_1dph_1_f"],
            lif_name="second.lif",
            val_fraction=0.5,
            seed=99,
        )
        after = {
            row["fish_id"]: row["split"] for row in store.split.values()
        }
        self.assertEqual(after["fishA"], split_before["fishA"])
        self.assertEqual(after["fishB"], split_before["fishB"])
        self.assertEqual(after["fishC"], split_before["fishC"])
        self.assertIn(after["fishD"], {"train", "validation"})
        self.assertEqual(result2.fish_overlap, 0)
        self.assertAlmostEqual(
            sum(result2.split_fractions.values()), 1.0
        )

        # Re-adding an existing fish with a different requested fraction keeps
        # the recorded split.  The CSV still contains all three fish, so no
        # frame is dropped.
        result3, _lif3 = self._fish_source(
            store,
            ["fishA_1dph_1_f", "fishB_1dph_1_f", "fishC_1dph_1_f"],
            lif_name="first.lif",
            val_fraction=0.9,
            seed=123,
        )
        self.assertEqual(
            {row["fish_id"]: row["split"] for row in store.split.values()},
            after,
        )
        self.assertEqual(result3.fish_overlap, 0)

    def test_single_fish_guard_and_frame_override(self):
        store = self._open()
        lif = self._lif("single.lif")
        metas = [
            _meta(0, "fishA_1dph_1_f"),
            _meta(1, "fishA_1dph_1_s"),
        ]
        groups = {
            "fishA_1dph_1_f": _points(14),
            "fishA_1dph_1_s": _points(9),
        }
        path = self._csv("landmarks.csv", groups)
        with self.assertRaises(DatasetError):
            self._add(store, lif, path, metas, val_fraction=0.5)

        # The failed guard leaves no source/frames behind.
        reloaded = DatasetStore.open(self.data)
        self.assertEqual(reloaded.sources, {})
        self.assertEqual(reloaded.frames, {})

        result = self._add(
            store, lif, path, metas,
            val_fraction=0.5, split_by="frame", seed=7,
        )
        self.assertEqual(len(store.split), 2)
        self.assertEqual(result.fish_overlap, 1)
        self.assertEqual(result.split_counts, {"train": 1, "validation": 1})
        self.assertTrue(any("both train and validation" in warning
                            for warning in result.warnings))

        # Fraction 0.0 or 1.0 is allowed for a whole-fish source.
        other = self._open_other_dataset("whole")
        result_all = self._add(
            other, lif, path, metas, val_fraction=1.0, split_by="fish"
        )
        self.assertEqual(result_all.split_counts, {"validation": 2})

    def _open_other_dataset(self, name: str) -> DatasetStore:
        return DatasetStore.open(self.root / name, create=True)


class ShowAndCliTest(DatasetTestBase):
    def _mixed_dataset(self):
        store = self._open()
        lif = self._lif()
        metas = [
            _meta(0, "fishA_1dph_1_f"),
            _meta(1, "fishB_1dph_1_f"),
        ]
        groups = {
            "fishA_1dph_1_f": _points(14),
            "fishB_1dph_1_f": _points(13),  # wrong_count
        }
        self._add_pair(
            store, lif, "Batch3_frontal.csv", groups, metas,
            val_fraction=0.0,
        )
        return store

    def test_summary_counts_and_show_output(self):
        store = self._mixed_dataset()
        summary = show.summarize(store)
        self.assertEqual(summary.sources, 1)
        self.assertEqual(summary.frames, 2)
        self.assertEqual(summary.labelled_frames, 2)
        self.assertEqual(summary.usable_frames, 1)
        self.assertEqual(summary.landmarks, 27)
        self.assertEqual(summary.usable_landmarks, 14)
        self.assertEqual(summary.fish, 2)
        self.assertEqual(summary.train_frames, 1)
        self.assertEqual(summary.validation_frames, 0)
        self.assertEqual(summary.rejection_counts, {"wrong_count": 1})
        self.assertEqual(summary.automatic_exclusions, 1)
        self.assertEqual(summary.unmatched_labels, 0)
        text = summary.render()
        self.assertIn("frames: 2 (labelled 2, usable 1)", text)
        self.assertIn("rejections: 1", text)
        self.assertIn("auto exclusions: 1", text)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["dataset", "show", "--data", str(self.data)])
        self.assertEqual(code, 0)
        self.assertIn("frames: 2", out.getvalue())
        self.assertIn("validation", out.getvalue())

    def test_cli_add_and_show_with_patched_metadata(self):
        lif = self._lif()
        metas = [
            _meta(0, "fishA_1dph_1_f"),
            _meta(1, "fishB_1dph_1_f"),
        ]
        csv_path = self._csv(
            "Batch3_frontal.csv",
            {
                "fishA_1dph_1_f": _points(14),
                "fishB_1dph_1_f": _points(14),
            },
        )
        out = io.StringIO()
        err = io.StringIO()
        with mock.patch(
            "fish_landmarks.dataset.add.read_lif_metadata",
            return_value=metas,
        ), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([
                "dataset", "add",
                "--data", str(self.data),
                "--lif", str(lif),
                "--csv", str(csv_path),
                "--val-fraction", "0.5",
                "--seed", "2",
            ])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("frames: 2 (2 new, 2 labelled)", out.getvalue())
        self.assertIn("split frames:", out.getvalue())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["dataset", "show", "--data", str(self.data)])
        self.assertEqual(code, 0)
        self.assertIn("sources: 1", out.getvalue())
        self.assertIn("frames: 2", out.getvalue())

    def test_show_rejects_non_dataset(self):
        missing = self.root / "missing"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["dataset", "show", "--data", str(missing)])
        self.assertNotEqual(code, 0)
        self.assertIn("not a dataset", err.getvalue())


class UnmatchedPruningTest(DatasetTestBase):
    def test_cross_lif_csv_unmatched_rows_clear_when_resolved(self):
        store = self._open()
        lif_a = self._lif("a.lif", subdir="Batch3")
        lif_b = self._lif("b.lif", subdir="Batch3")
        metas_a = [_meta(0, "fishA_1dph_1_f")]
        metas_b = [_meta(0, "fishB_1dph_1_f")]
        # One batch CSV carries labels for both LIFs.
        csv_path = self._csv(
            "Batch3_frontal.csv",
            {
                "fishA_1dph_1_f": _points(14),
                "fishB_1dph_1_f": _points(14),
            },
        )
        first = self._add(store, lif_a, csv_path, metas_a, val_fraction=0.0)
        self.assertEqual(first.n_unmatched, 1)
        self.assertEqual(len(store.unmatched_labels), 1)

        second = self._add(store, lif_b, csv_path, metas_b, val_fraction=0.0)
        self.assertEqual(second.n_unmatched, 0)
        self.assertEqual(store.unmatched_labels, [])
        self.assertEqual(len(store.frames), 2)
        self.assertEqual(len(store.landmarks), 28)


class LifIdentityTest(DatasetTestBase):
    def test_changed_lif_bytes_are_refused_even_with_replace_labels(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f")]
        path = self._csv(
            "Batch3_frontal.csv", {"fishA_1dph_1_f": _points(14)}
        )
        self._add(store, lif, path, metas, val_fraction=0.0)
        frames_before = {key: dict(row) for key, row in store.frames.items()}
        landmarks_before = [dict(row) for row in store.landmarks]

        lif.write_bytes(b"different lif bytes")
        with self.assertRaises(DatasetConflictError) as raised:
            self._add(
                store, lif, path, metas, val_fraction=0.0,
                replace_labels=True,
            )
        self.assertIn("LIF bytes changed", str(raised.exception))
        self.assertEqual(store.frames, frames_before)
        self.assertEqual(store.landmarks, landmarks_before)
        self.assertEqual(len(store.sources), 1)

    def test_readd_prunes_frames_missing_from_new_metadata(self):
        store = self._open()
        lif = self._lif()
        metas = [
            _meta(0, "fishA_1dph_1_f"),
            _meta(1, "fishB_1dph_1_f"),
        ]
        path = self._csv(
            "Batch3_frontal.csv",
            {
                "fishA_1dph_1_f": _points(14),
                "fishB_1dph_1_f": _points(14),
            },
        )
        self._add(store, lif, path, metas, val_fraction=0.0)
        stale_key = f"{lif.resolve()}#0001"
        self.assertIn(stale_key, store.frames)

        self._add(
            store, lif, path, metas[:1], val_fraction=0.0
        )
        self.assertNotIn(stale_key, store.frames)
        self.assertTrue(
            all(row["frame_key"] != stale_key for row in store.landmarks)
        )
        self.assertNotIn(stale_key, store.split)
        self.assertNotIn(
            stale_key,
            store.metadata.get("qc", {}).get("frame_fingerprints", {}),
        )
        self.assertEqual(
            store.sources[
                next(iter(store.sources))
            ]["n_frames"],
            "1",
        )

        events = [
            json.loads(line)
            for line in (self.data / "provenance.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        pruned = [
            event for event in events
            if event.get("event") == "lif_frames_pruned"
        ]
        self.assertEqual(len(pruned), 1)
        self.assertEqual(pruned[0]["frame_keys"], [stale_key])

    def test_replace_labels_prunes_superseded_unmatched_rows(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f")]
        groups_a = {
            "fishA_1dph_1_f": _points(14),
            "fishMissing_1dph_1_f": _points(14),
        }
        path_a = self._csv("Batch3_frontal.csv", groups_a)
        self._add(store, lif, path_a, metas, val_fraction=0.0)
        self.assertEqual(len(store.unmatched_labels), 1)

        groups_b = {
            "fishA_1dph_1_f": _points(14, x0=40.0),
            "fishMissing_1dph_1_f": _points(14),
        }
        path_b = self._csv("Batch3_frontal_alt.csv", groups_b)
        second = self._add(
            store, lif, path_b, metas,
            val_fraction=0.0, replace_labels=True,
        )
        self.assertEqual(second.n_labelled_frames, 1)
        self.assertEqual(len(store.sources), 2)
        self.assertEqual(len(store.unmatched_labels), 1)
        self.assertEqual(
            store.unmatched_labels[0]["source_id"], second.source_id
        )

        third = self._add(
            store, lif, path_b, metas,
            val_fraction=0.0, replace_labels=True,
        )
        self.assertEqual(third.source_id, second.source_id)
        self.assertEqual(len(store.unmatched_labels), 1)


class ResolveKeysTest(DatasetTestBase):
    def test_exact_id_and_unique_alias(self):
        store = self._open()
        lif = self._lif("13-2.lif", subdir="Batch3")
        metas = [_meta(0, "fishA_1dph_1_f")]
        self._add_pair(
            store, lif, "Batch3_frontal.csv",
            {"fishA_1dph_1_f": _points(14)}, metas,
            val_fraction=0.0,
        )
        key = f"{lif.resolve()}#0000"
        frame_id = store.frames[key]["frame_id"]
        self.assertEqual(store.resolve_keys(key), [key])
        self.assertEqual(store.resolve_keys(frame_id), [key])
        self.assertEqual(store.resolve_keys("13-2#0000"), [key])
        with self.assertRaises(UnknownKeyError):
            store.resolve_keys("missing#0000")

    def test_ambiguous_alias_lists_canonical_keys(self):
        store = self._open()
        lif_one = self._lif("same.lif", subdir="Batch3")
        metas_one = [_meta(0, "fishA_1dph_1_f")]
        self._add_pair(
            store, lif_one, "Batch3_frontal.csv",
            {"fishA_1dph_1_f": _points(14)}, metas_one,
            val_fraction=0.0,
        )
        lif_two = self._lif("same.lif", subdir="Batch5")
        metas_two = [_meta(0, "fishB_1dph_1_f")]
        self._add_pair(
            store, lif_two, "Batch5_frontal.csv",
            {"fishB_1dph_1_f": _points(14)}, metas_two,
            val_fraction=0.0,
        )
        with self.assertRaises(AmbiguousKeyError) as raised:
            store.resolve_keys("same#0000")
        self.assertEqual(
            raised.exception.matches,
            sorted({
                f"{lif_one.resolve()}#0000",
                f"{lif_two.resolve()}#0000",
            }),
        )
        self.assertIn("canonical", str(raised.exception))


class HelperTest(unittest.TestCase):
    def test_fish_group_strips_view_when_stage_is_absent(self):
        self.assertEqual(
            fish_group_id(normalize_name("11900_01_A1F"), "fallback"),
            "11900_1_a1",
        )
        self.assertEqual(fish_group_id("58-2", "fallback"), "58-2")
        self.assertEqual(fish_group_id("", "frame#0000"), "frame#0000")


if __name__ == "__main__":
    unittest.main()
