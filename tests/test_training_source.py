"""Tests for dataset-vs-legacy training source resolution (ticket 08)."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fish_landmarks import heatmaps as H
from fish_landmarks.dataset import (
    DatasetStore,
    add_source,
    exclude_frames,
)
from fish_landmarks.dataset.primitives import (
    LifFrameMeta,
    parse_fish_stage,
    parse_view,
)
from fish_landmarks.training import common as C
from fish_landmarks.training.source import (
    CacheStopped,
    TrainingDataError,
    build_training_cache,
    cache_is_current,
    cache_paths,
    resolve_training_data,
)


def _meta(index: int, name: str) -> LifFrameMeta:
    fish_id, stage = parse_fish_stage(name)
    return LifFrameMeta(
        frame_index=index,
        frame_name=name,
        view=parse_view(name),
        fish_id=fish_id,
        stage=stage,
        width=200,
        height=120,
        z=1,
        scale_x=1.0,
        scale_y=1.0,
        channels=["Blue", "Green", "Red"],
        batch="3",
    )


def _points(n: int):
    return [(10.0 + i * 5.0, 20.0 + i * 4.0) for i in range(n)]


class _Loader:
    """Deterministic fake image loader that counts/forbids rebuilds."""

    def __init__(self, *, fail: bool = False):
        self.calls = 0
        self.fail = fail

    def __call__(self, source_lif, frame_name, projection=None, flip_x=False):
        self.calls += 1
        if self.fail:
            raise AssertionError("image loader must not be called on cache reuse")
        return np.full((120, 200, 3), 128, dtype=np.uint8)


class SourceTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "dataset"
        self.cache = self.root / "cache"

    def tearDown(self):
        self._tmp.cleanup()

    def _dataset(self, names):
        lif = self.root / "fake.lif"
        lif.write_bytes(b"fake lif bytes")
        csv_path = self.root / "labels.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Label", "x", "y"])
            for name in names:
                for x, y in _points(9):
                    writer.writerow([name, f"{x:.6f}", f"{y:.6f}"])
        store = DatasetStore.open(self.data, create=True)
        add_source(
            store,
            lif,
            csv_path,
            val_fraction=0.5,
            seed=0,
            metadata=[_meta(i, name) for i, name in enumerate(names)],
            image_loader=lambda *_a, **_k: None,
        )
        return store

    def _write_legacy(self, *, split_rows, extra_frames=None):
        directory = self.root / "manifests"
        directory.mkdir(parents=True, exist_ok=True)
        names = sorted({row["frame_key"] for row in split_rows})
        frames = []
        for key in names:
            name = key.split("#")[0]
            frames.append(
                {
                    "frame_key": key,
                    "source_lif": f"{name}.lif",
                    "frame_name": name,
                    "view": "s",
                    "status": "usable",
                    "quality": "ok",
                    "label_quality": "ok",
                    "projection": "",
                    "flip_x": "False",
                    "width": "200",
                    "height": "120",
                    "scale_x": "1.0",
                    "scale_y": "1.0",
                    "batch": "3",
                    "stage": "1dph",
                    "fish_id": "",
                }
            )
        frames.extend(extra_frames or [])

        landmarks = []
        for key in names:
            for i, (x, y) in enumerate(_points(9)):
                landmarks.append(
                    {
                        "frame_key": key,
                        "landmark_index": str(i),
                        "x": f"{x:.6f}",
                        "y": f"{y:.6f}",
                        "status": "usable",
                    }
                )

        def write(name, columns, rows):
            with open(directory / name, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

        write(
            "frames.csv",
            [
                "frame_key", "source_lif", "frame_name", "view", "status",
                "quality", "label_quality", "projection", "flip_x", "width",
                "height", "scale_x", "scale_y", "batch", "stage", "fish_id",
            ],
            frames,
        )
        write(
            "split.csv",
            ["frame_key", "view", "fish_id", "split"],
            split_rows,
        )
        write(
            "landmarks.csv",
            ["frame_key", "landmark_index", "x", "y", "status"],
            landmarks,
        )
        return directory

    def _write_audit(self, rows):
        path = self.root / "audit.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["frame_key", "mirror", "bad", "best_score"]
            )
            writer.writeheader()
            writer.writerows(rows)
        return str(path)


class NewDatasetSelectionTest(SourceTestBase):
    def test_uses_recorded_split_and_applies_exclusions(self):
        self._dataset(
            ["fishA_1dph_1_s", "fishB_1dph_1_s", "fishC_1dph_1_s",
             "fishD_1dph_1_s"]
        )
        data = resolve_training_data(str(self.data))
        self.assertEqual(data.mode, "dataset")
        self.assertEqual(data.validation_mode, "split")
        self.assertTrue(data.has_validation_split)
        self.assertEqual(len(data.items("s", "train")), 2)
        self.assertEqual(len(data.items("s", "validation")), 2)

        train_key = data.items("s", "train")[0]["frame_key"]
        exclude_frames(data.store, train_key, "test exclusion")
        refreshed = resolve_training_data(str(self.data))
        train_keys = {item["frame_key"] for item in refreshed.items("s", "train")}
        self.assertNotIn(train_key, train_keys)
        self.assertEqual(len(train_keys), 1)

    def test_empty_validation_is_never_replaced_by_a_carve_out(self):
        self._dataset(
            ["fishA_1dph_1_s", "fishB_1dph_1_s", "fishC_1dph_1_s",
             "fishD_1dph_1_s"]
        )
        data = resolve_training_data(str(self.data))
        validation_keys = [
            item["frame_key"] for item in data.items("s", "validation")
        ]
        self.assertEqual(len(validation_keys), 2)
        store = DatasetStore.open(self.data)
        for key in validation_keys:
            exclude_frames(store, key, "exclude validation for test")
        refreshed = resolve_training_data(str(self.data))
        self.assertEqual(refreshed.validation_mode, "split")
        self.assertEqual(refreshed.items("s", "validation"), [])
        # The train rows must not be mined for a hidden validation set.
        self.assertEqual(len(refreshed.items("s", "train")), 2)

    def test_only_usable_frames_and_landmarks_select(self):
        self._dataset(
            ["fishA_1dph_1_s", "fishB_1dph_1_s", "fishC_1dph_1_s",
             "fishD_1dph_1_s"]
        )
        key = resolve_training_data(str(self.data)).items("s", "train")[0][
            "frame_key"
        ]
        store = DatasetStore.open(self.data)
        store.frames[key]["status"] = "wrong_count"
        for row in store.landmarks:
            if row["frame_key"] == key:
                row["status"] = "wrong_count"
        store.save()

        refreshed = resolve_training_data(str(self.data))
        self.assertNotIn(key, {item["frame_key"] for item in refreshed.items("s")})
        self.assertNotIn(key, refreshed.cache_keys("s"))

    def test_zero_validation_rows_report_an_empty_validation_mode(self):
        self._dataset(
            ["fishA_1dph_1_s", "fishB_1dph_1_s", "fishC_1dph_1_s",
             "fishD_1dph_1_s"]
        )
        store = DatasetStore.open(self.data)
        for row in store.split.values():
            row["split"] = "train"
        store.save()

        data = resolve_training_data(str(self.data))
        self.assertEqual(data.validation_mode, "empty")
        self.assertFalse(data.has_validation_split)
        self.assertEqual(data.mode, "dataset")
        self.assertEqual(data.items("s", "validation"), [])
        self.assertEqual(len(data.items("s", "train")), 4)

    def test_usable_frame_without_a_split_row_is_an_explicit_error(self):
        self._dataset(["fishA_1dph_1_s", "fishB_1dph_1_s"])
        store = DatasetStore.open(self.data)
        missing = sorted(store.frames)[0]
        del store.split[missing]
        store.save()

        with self.assertRaises(TrainingDataError) as raised:
            resolve_training_data(str(self.data))
        self.assertIn(missing, str(raised.exception))
        self.assertIn("no split row", str(raised.exception))


class LegacySelectionTest(SourceTestBase):
    def test_holdout_is_never_touched_and_old_carve_out_remains(self):
        split_rows = [
            {"frame_key": "a#0000", "view": "s", "fish_id": "A", "split": "train"},
            {"frame_key": "a#0001", "view": "s", "fish_id": "A", "split": "train"},
            {"frame_key": "b#0000", "view": "s", "fish_id": "B", "split": "train"},
            {"frame_key": "b#0001", "view": "s", "fish_id": "B", "split": "train"},
            {"frame_key": "c#0000", "view": "s", "fish_id": "C", "split": "holdout"},
        ]
        extra = [
            {
                "frame_key": "d#0000", "source_lif": "d.lif",
                "frame_name": "d", "view": "s", "status": "usable",
                "quality": "off_specimen", "label_quality": "ok",
                "projection": "", "flip_x": "False", "width": "200",
                "height": "120", "scale_x": "1.0", "scale_y": "1.0",
                "batch": "3", "stage": "1dph", "fish_id": "",
            },
            {
                "frame_key": "e#0000", "source_lif": "e.lif",
                "frame_name": "e", "view": "s", "status": "usable",
                "quality": "ok", "label_quality": "misregistered",
                "projection": "", "flip_x": "False", "width": "200",
                "height": "120", "scale_x": "1.0", "scale_y": "1.0",
                "batch": "3", "stage": "1dph", "fish_id": "",
            },
        ]
        directory = self._write_legacy(split_rows=split_rows, extra_frames=extra)
        data = resolve_training_data(str(directory), data_root=str(self.root))

        self.assertEqual(data.mode, "legacy")
        self.assertEqual(data.validation_mode, "carve_out")
        keys = {item["frame_key"] for item in data.items("s")}
        self.assertEqual(keys, {"a#0000", "a#0001", "b#0000", "b#0001"})
        self.assertNotIn("c#0000", keys)
        self.assertNotIn("d#0000", keys)
        self.assertNotIn("e#0000", keys)

        val_fish = C.val_split(data.items("s"), frac=0.5)
        self.assertTrue(val_fish)
        self.assertTrue(val_fish <= {"A", "B"})
        self.assertNotIn("C", val_fish)

        # Legacy relative LIF paths are resolved from --data-root.
        item = data.frame("a#0000")
        self.assertEqual(
            item["frame"]["source_lif"],
            os.path.normpath(str(self.root / "a.lif")),
        )

        # Cache geometry is the shipped GT-bbox + margin crop.
        loader = _Loader()
        build_training_cache(
            data, str(self.cache), "s", crop_size=64, image_loader=loader
        )
        _run_dir, _crops, meta_path = cache_paths(str(self.cache), "s", 64)
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        points = np.asarray(item["points"], dtype=np.float32)
        left, top, side = H.crop_box(points, margin=0.2)
        cached = next(
            row for row in meta["items"] if row["frame_key"] == "a#0000"
        )
        self.assertAlmostEqual(cached["left"], float(left))
        self.assertAlmostEqual(cached["top"], float(top))
        self.assertAlmostEqual(cached["side"], float(side))
        expected = H.apply_matrix(H.crop_matrix(left, top, side, size=64), points)
        np.testing.assert_allclose(
            np.asarray(cached["points_crop"]), expected, atol=1e-5
        )

    def test_legacy_validation_split_is_used_directly(self):
        split_rows = [
            {"frame_key": "a#0000", "view": "s", "fish_id": "A", "split": "train"},
            {"frame_key": "b#0000", "view": "s", "fish_id": "B",
             "split": "validation"},
            {"frame_key": "c#0000", "view": "s", "fish_id": "C", "split": "holdout"},
        ]
        directory = self._write_legacy(split_rows=split_rows)
        data = resolve_training_data(str(directory), data_root=str(self.root))
        self.assertEqual(data.mode, "legacy")
        self.assertEqual(data.validation_mode, "split")
        self.assertEqual(
            [item["frame_key"] for item in data.items("s", "validation")],
            ["b#0000"],
        )
        self.assertEqual(
            [item["frame_key"] for item in data.items("s", "train")],
            ["a#0000"],
        )

    def test_legacy_validation_mode_is_per_requested_view(self):
        # Validation rows exist only for the frontal view.  Sagittal must keep
        # the train carve-out instead of inheriting a global "split" mode.
        split_rows = [
            {"frame_key": "a#0000", "view": "s", "fish_id": "A", "split": "train"},
            {"frame_key": "b#0000", "view": "s", "fish_id": "B", "split": "train"},
            {"frame_key": "c#0000", "view": "f", "fish_id": "C", "split": "train"},
            {"frame_key": "d#0000", "view": "f", "fish_id": "D",
             "split": "validation"},
        ]
        directory = self._write_legacy(split_rows=split_rows)

        sagittal = resolve_training_data(
            str(directory), data_root=str(self.root), view="s"
        )
        self.assertEqual(sagittal.validation_mode, "carve_out")
        self.assertFalse(sagittal.has_validation_split)

        frontal = resolve_training_data(
            str(directory), data_root=str(self.root), view="f"
        )
        self.assertEqual(frontal.validation_mode, "split")
        self.assertTrue(frontal.has_validation_split)
        self.assertEqual(
            [item["frame_key"] for item in frontal.items("f", "validation")],
            ["d#0000"],
        )


class FingerprintCacheTest(SourceTestBase):
    def test_cache_reuses_on_unchanged_content_and_exclusion_only_change(self):
        self._dataset(
            ["fishA_1dph_1_s", "fishB_1dph_1_s", "fishC_1dph_1_s",
             "fishD_1dph_1_s"]
        )
        data = resolve_training_data(str(self.data))
        fingerprint = data.fingerprint("s", 64, 0.2)
        loader = _Loader()
        built = build_training_cache(
            data, str(self.cache), "s", crop_size=64, image_loader=loader
        )
        self.assertFalse(built.reused)
        self.assertEqual(built.fingerprint, fingerprint)
        self.assertEqual(loader.calls, len(data.cache_keys("s")))

        # Unchanged content: the loader must not run at all.
        forbidden = _Loader(fail=True)
        reused = build_training_cache(
            resolve_training_data(str(self.data)),
            str(self.cache),
            "s",
            crop_size=64,
            image_loader=forbidden,
        )
        self.assertTrue(reused.reused)
        self.assertEqual(reused.fingerprint, fingerprint)
        self.assertEqual(forbidden.calls, 0)

        # Excluding a frame does not change the fingerprint or rebuild.
        key = data.cache_keys("s")[0]
        exclude_frames(data.store, key, "exclusion only")
        forbidden = _Loader(fail=True)
        after_exclusion = build_training_cache(
            resolve_training_data(str(self.data)),
            str(self.cache),
            "s",
            crop_size=64,
            image_loader=forbidden,
        )
        self.assertTrue(after_exclusion.reused)
        self.assertEqual(after_exclusion.fingerprint, fingerprint)
        self.assertEqual(forbidden.calls, 0)

        _run_dir, _crops, meta_path = cache_paths(str(self.cache), "s", 64)
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        self.assertEqual(meta["fingerprint"], fingerprint)
        for item in meta["items"]:
            self.assertIn("frame_key", item)
            self.assertIn("fish_id", item)
            self.assertIn("split", item)
            self.assertIn("points_crop", item)
            self.assertEqual(len(item["points_crop"]), 9)

        # A changed label invalidates the fingerprint and rebuilds.
        store = DatasetStore.open(self.data)
        changed_key = sorted(
            {row["frame_key"] for row in store.landmarks}
        )[0]
        changed = False
        for row in store.landmarks:
            if row["frame_key"] == changed_key and row["landmark_index"] == "0":
                row["x"] = str(float(row["x"]) + 3.0)
                changed = True
                break
        self.assertTrue(changed)
        store.save()

        fresh = resolve_training_data(str(self.data))
        self.assertNotEqual(fresh.fingerprint("s", 64, 0.2), fingerprint)
        counter = _Loader()
        rebuilt = build_training_cache(
            fresh, str(self.cache), "s", crop_size=64, image_loader=counter
        )
        self.assertFalse(rebuilt.reused)
        self.assertNotEqual(rebuilt.fingerprint, fingerprint)
        self.assertEqual(counter.calls, len(fresh.cache_keys("s")))

    def test_crop_size_and_margin_are_part_of_the_fingerprint(self):
        self._dataset(["fishA_1dph_1_s", "fishB_1dph_1_s"])
        data = resolve_training_data(str(self.data))
        base = data.fingerprint("s", 64, 0.2)
        self.assertNotEqual(base, data.fingerprint("s", 96, 0.2))
        self.assertNotEqual(base, data.fingerprint("s", 64, 0.3))

    def test_frame_content_fields_invalidate_the_fingerprint(self):
        self._dataset(["fishA_1dph_1_s", "fishB_1dph_1_s"])
        data = resolve_training_data(str(self.data))
        base = data.fingerprint("s", 64, 0.2)

        store = DatasetStore.open(self.data)
        key = sorted(store.frames)[0]
        store.frames[key]["lif_sha256"] = "0123456789abcdef" * 4
        store.save()
        after_lif = resolve_training_data(str(self.data)).fingerprint(
            "s", 64, 0.2
        )
        self.assertNotEqual(after_lif, base)

        store = DatasetStore.open(self.data)
        store.frames[key]["width"] = str(int(store.frames[key]["width"]) + 1)
        store.save()
        after_width = resolve_training_data(str(self.data)).fingerprint(
            "s", 64, 0.2
        )
        self.assertNotEqual(after_width, after_lif)

    def test_explicit_audit_is_fingerprinted_and_drives_flags(self):
        self._dataset(["fishA_1dph_1_s", "fishB_1dph_1_s"])
        data = resolve_training_data(str(self.data))
        key = data.cache_keys("s")[0]
        audit_a = C.load_label_audit(
            self._write_audit(
                [{
                    "frame_key": key,
                    "mirror": "1",
                    "bad": "0",
                    "best_score": "9.5",
                }]
            )
        )
        audit_b = C.load_label_audit(
            self._write_audit(
                [{
                    "frame_key": key,
                    "mirror": "0",
                    "bad": "1",
                    "best_score": "9.5",
                }]
            )
        )
        self.assertNotEqual(
            data.fingerprint("s", 64, 0.2, label_audit=audit_a),
            data.fingerprint("s", 64, 0.2, label_audit=audit_b),
        )

        with_audit_a = build_training_cache(
            data,
            str(self.cache),
            "s",
            crop_size=64,
            image_loader=_Loader(),
            label_audit=audit_a,
        )
        self.assertFalse(with_audit_a.reused)
        self.assertEqual(with_audit_a.meta["n_mirrored"], 1)
        item = next(
            row for row in with_audit_a.meta["items"] if row["frame_key"] == key
        )
        self.assertTrue(item["mirrored"])
        self.assertFalse(item["bad"])

        counter = _Loader()
        with_audit_b = build_training_cache(
            data,
            str(self.cache),
            "s",
            crop_size=64,
            image_loader=counter,
            label_audit=audit_b,
        )
        self.assertFalse(with_audit_b.reused)
        self.assertEqual(counter.calls, len(data.cache_keys("s")))
        self.assertEqual(with_audit_b.meta["n_mirrored"], 0)
        item = next(
            row for row in with_audit_b.meta["items"] if row["frame_key"] == key
        )
        self.assertFalse(item["mirrored"])
        self.assertTrue(item["bad"])

    def test_stopped_forced_rebuild_keeps_the_previous_cache(self):
        self._dataset(["fishA_1dph_1_s", "fishB_1dph_1_s"])
        data = resolve_training_data(str(self.data))
        first = build_training_cache(
            data, str(self.cache), "s", crop_size=64, image_loader=_Loader()
        )
        self.assertFalse(first.reused)
        _run_dir, crops_path, meta_path = cache_paths(
            str(self.cache), "s", 64
        )
        with open(meta_path, encoding="utf-8") as fh:
            old_meta = json.load(fh)
        old_crops = np.load(crops_path).copy()

        with self.assertRaises(CacheStopped):
            build_training_cache(
                data,
                str(self.cache),
                "s",
                crop_size=64,
                force=True,
                image_loader=_Loader(),
                stop=lambda: True,
            )

        # The old cache is untouched and still current.
        with open(meta_path, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), old_meta)
        np.testing.assert_array_equal(np.load(crops_path), old_crops)
        self.assertTrue(
            cache_is_current(
                resolve_training_data(str(self.data)),
                str(self.cache),
                "s",
                64,
                0.2,
            )
        )
        leftovers = [
            name
            for name in os.listdir(os.path.dirname(crops_path))
            if name.startswith(".crops") or name.startswith(".meta")
        ]
        self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
