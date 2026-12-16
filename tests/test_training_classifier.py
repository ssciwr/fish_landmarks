"""Dataset-aware classifier training tests (ticket 09).

Synthetic datasets and monkeypatched proposals keep the suite CPU-only and
fast; no real LIF, weights or GPU are used.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from fish_landmarks.cli import main
from fish_landmarks.dataset import DatasetStore, add_source, exclude_frames
from fish_landmarks.dataset.primitives import (
    LifFrameMeta,
    parse_fish_stage,
    parse_view,
)
from fish_landmarks.fish_classifier import GEO_DIM, PATCH, CandidateClassifier
from fish_landmarks.selector import Proposal
from fish_landmarks.training import candidate
from fish_landmarks.training.jobs import JobRunner, RunDirError
from fish_landmarks.training.source import TrainingDataError, resolve_training_data

FEATURE_DIM = GEO_DIM + PATCH * PATCH + 2 * 16 * 16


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


def _points(view: str):
    count = 14 if view == "f" else 9
    return [(10.0 + i * 5.0, 20.0 + i * 4.0) for i in range(count)]


def fake_loader(source_lif, frame_name, projection=None, flip_x=False):
    rng = np.random.default_rng(abs(hash(frame_name)) % (2**32))
    return rng.integers(0, 255, (120, 200, 3), dtype=np.uint8)


def fake_proposals(rgb, view, scale_x=None):
    return [
        Proposal(
            box=(0.0, 0.0, 10.0, 10.0),
            features=np.full(FEATURE_DIM, 0.1, np.float32),
        ),
        Proposal(
            box=(80.0, 40.0, 100.0, 70.0),
            features=np.full(FEATURE_DIM, 0.2, np.float32),
        ),
    ]


class _AlternatingIou:
    """One positive and one negative proposal per frame."""

    def __init__(self):
        self.calls = 0

    def __call__(self, a, b):
        self.calls += 1
        return 0.9 if self.calls % 2 else 0.1


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "dataset"

    def tearDown(self):
        self._tmp.cleanup()

    def _dataset(self, names_by_view):
        created = False
        for view, names in names_by_view.items():
            lif = self.root / f"fake_{view}.lif"
            lif.write_bytes(b"fake lif bytes")
            labels = self.root / f"labels_{view}.csv"
            with open(labels, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Label", "x", "y"])
                for name in names:
                    for x, y in _points(view):
                        writer.writerow([name, f"{x:.6f}", f"{y:.6f}"])
            store = DatasetStore.open(self.data, create=not created)
            created = True
            add_source(
                store,
                lif,
                labels,
                val_fraction=0.5,
                seed=0,
                metadata=[_meta(i, name) for i, name in enumerate(names)],
                image_loader=lambda *_a, **_k: None,
                )

        # Pin the split so both views always contain one train and one
        # validation fish, independent of the deterministic add order.
        store = DatasetStore.open(self.data)
        for row in store.split.values():
            fish = row.get("fish_id", "")
            row["split"] = "train" if fish in {"fishA", "fishC"} else "validation"
        store.save()
        return resolve_training_data(str(self.data))

    def _legacy(self):
        directory = self.root / "manifests"
        directory.mkdir(parents=True, exist_ok=True)
        split_rows = [
            {"frame_key": "a#0000", "view": "s", "fish_id": "A",
             "split": "train"},
            {"frame_key": "b#0000", "view": "s", "fish_id": "B",
             "split": "train"},
            {"frame_key": "c#0000", "view": "s", "fish_id": "C",
             "split": "holdout"},
        ]
        frames = [
            {
                "frame_key": row["frame_key"],
                "source_lif": f"{row['frame_key'].split('#')[0]}.lif",
                "frame_name": row["frame_key"].split("#")[0],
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
            for row in split_rows
        ]
        landmarks = [
            {
                "frame_key": row["frame_key"],
                "landmark_index": str(i),
                "x": f"{x:.6f}",
                "y": f"{y:.6f}",
                "status": "usable",
            }
            for row in split_rows
            for i, (x, y) in enumerate(_points("s"))
        ]

        def write(name, columns, rows):
            with open(directory / name, "w", newline="",
                      encoding="utf-8") as fh:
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
        write("split.csv", ["frame_key", "view", "fish_id", "split"],
              split_rows)
        write(
            "landmarks.csv",
            ["frame_key", "landmark_index", "x", "y", "status"],
            landmarks,
        )
        return resolve_training_data(str(directory), data_root=str(self.root))

    def _legacy_with_frontal_validation(self):
        """A legacy manifest whose validation rows exist only in frontal."""
        directory = Path(self._legacy().data_dir)

        def read(name):
            with open(directory / name, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))

        def write(name, columns, rows):
            with open(directory / name, "w", newline="",
                      encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

        split_rows = read("split.csv") + [
            {"frame_key": "x#0000", "view": "f", "fish_id": "X",
             "split": "train"},
            {"frame_key": "y#0000", "view": "f", "fish_id": "Y",
             "split": "validation"},
        ]
        write("split.csv", ["frame_key", "view", "fish_id", "split"],
              split_rows)

        frame_rows = read("frames.csv")
        frame_columns = list(frame_rows[0])
        for key, name in (("x#0000", "x"), ("y#0000", "y")):
            frame_rows.append(
                {
                    "frame_key": key,
                    "source_lif": f"{name}.lif",
                    "frame_name": name,
                    "view": "f",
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
        write("frames.csv", frame_columns, frame_rows)

        landmark_rows = read("landmarks.csv")
        landmark_columns = list(landmark_rows[0])
        for key in ("x#0000", "y#0000"):
            for i, (x, y) in enumerate(_points("f")):
                landmark_rows.append(
                    {
                        "frame_key": key,
                        "landmark_index": str(i),
                        "x": f"{x:.6f}",
                        "y": f"{y:.6f}",
                        "status": "usable",
                    }
                )
        write("landmarks.csv", landmark_columns, landmark_rows)
        return str(directory)

    def _namespace(self, out=None, **overrides):
        values = {
            "data": str(self.data),
            "model": "classifier",
            "view": None,
            "epochs": 1,
            "loss": "bce",
            "out": str(out or (self.root / "run")),
            "data_root": ".",
            "checkpoint": None,
            "fit_fish": None,
            "val_fish": None,
            "fit_limit": 1,
            "val_limit": 1,
            "batch": 2,
            "lr": 2e-3,
            "wd": 1e-4,
            "seed": 0,
            "device": "cpu",
            "overwrite": False,
            "image_loader": fake_loader,
            "event_callback": None,
        }
        values.update(overrides)
        return SimpleNamespace(**values)


class SelectionTest(_Base):
    def test_dataset_split_drives_fit_and_validation_across_both_views(self):
        self._dataset(
            {
                "f": ["fishA_1dph_1_f", "fishB_1dph_1_f"],
                "s": ["fishC_1dph_1_s", "fishD_1dph_1_s"],
            }
        )
        data = resolve_training_data(str(self.data))
        selection = candidate.select_training_frames(data)

        fit = selection["fit_keys"]
        val = selection["val_keys"]
        self.assertEqual(selection["fit_selection"], "split")
        self.assertEqual(selection["val_selection"], "split")
        self.assertEqual(
            {data.frame(key)["split"] for key in fit}, {"train"}
        )
        self.assertEqual(
            {data.frame(key)["split"] for key in val}, {"validation"}
        )
        self.assertEqual(
            {data.frame(key)["view"] for key in fit}, {"f", "s"}
        )
        self.assertEqual(
            {data.frame(key)["view"] for key in val}, {"f", "s"}
        )
        self.assertEqual(selection["fit_fish"], ["fishA", "fishC"])
        self.assertEqual(selection["val_fish"], ["fishB", "fishD"])

    def test_exclusions_are_applied_before_features(self):
        self._dataset(
            {
                "f": ["fishA_1dph_1_f", "fishB_1dph_1_f"],
                "s": ["fishC_1dph_1_s", "fishD_1dph_1_s"],
            }
        )
        data = resolve_training_data(str(self.data))
        excluded_key = next(
            key for key in candidate.select_training_frames(data)["fit_keys"]
            if data.frame(key)["view"] == "f"
        )
        store = DatasetStore.open(self.data)
        exclude_frames(store, excluded_key, "test exclusion")
        refreshed = resolve_training_data(str(self.data))
        selection = candidate.select_training_frames(refreshed)
        self.assertNotIn(excluded_key, selection["fit_keys"])

        loaded = []

        def loader(source_lif, frame_name, projection=None, flip_x=False):
            loaded.append(frame_name)
            return fake_loader(source_lif, frame_name, projection, flip_x)

        with mock.patch.object(candidate, "generate_proposals",
                               fake_proposals), mock.patch.object(
            candidate, "_iou", _AlternatingIou()
        ):
            candidate.build_features(
                selection["fit_keys"] + selection["val_keys"],
                data=refreshed,
                image_loader=loader,
            )
        self.assertNotIn(refreshed.frame(excluded_key)["frame"]["frame_name"],
                         loaded)

    def test_explicit_fish_overrides_select_only_train_frames(self):
        self._dataset(
            {
                "f": ["fishA_1dph_1_f", "fishB_1dph_1_f"],
                "s": ["fishC_1dph_1_s", "fishD_1dph_1_s"],
            }
        )
        data = resolve_training_data(str(self.data))
        selection = candidate.select_training_frames(
            data, fit_fish={"fishA"}, val_fish={"fishC"}
        )
        self.assertEqual(selection["fit_selection"], "override")
        self.assertEqual(selection["val_selection"], "override")
        self.assertEqual(selection["fit_fish"], ["fishA"])
        self.assertEqual(selection["val_fish"], ["fishC"])
        for key in selection["fit_keys"] + selection["val_keys"]:
            self.assertEqual(data.frame(key)["split"], "train")


class LegacySelectionTest(_Base):
    def test_legacy_carve_out_never_touches_the_holdout(self):
        data = self._legacy()
        selection = candidate.select_training_frames(data)
        self.assertEqual(selection["fit_selection"], "split")
        self.assertEqual(selection["val_selection"], "carve_out")
        keys = selection["fit_keys"] + selection["val_keys"]
        self.assertNotIn("c#0000", keys)
        self.assertEqual(
            {data.frame(key)["split"] for key in keys}, {"train"}
        )
        self.assertFalse(set(selection["fit_keys"]) & set(selection["val_keys"]))
        self.assertTrue(selection["fit_keys"])
        self.assertTrue(selection["val_keys"])

    def test_legacy_explicit_overrides_use_train_frames_only(self):
        data = self._legacy()
        selection = candidate.select_training_frames(
            data, fit_fish={"B"}, val_fish={"A"}
        )
        self.assertEqual(selection["fit_keys"], ["b#0000"])
        self.assertEqual(selection["val_keys"], ["a#0000"])
        for key in selection["fit_keys"] + selection["val_keys"]:
            self.assertEqual(data.frame(key)["split"], "train")

    def test_legacy_validation_mode_is_per_requested_view(self):
        directory = self._legacy_with_frontal_validation()
        full = resolve_training_data(directory, data_root=str(self.root))
        self.assertEqual(full.validation_mode, "split")

        sagittal = resolve_training_data(
            directory, data_root=str(self.root), view="s"
        )
        self.assertEqual(sagittal.validation_mode, "carve_out")
        selection = candidate.select_training_frames(sagittal, view="s")
        self.assertEqual(selection["val_selection"], "carve_out")
        self.assertTrue(selection["val_keys"])

    def test_legacy_validation_split_is_used_directly(self):
        directory = self._legacy().data_dir
        # Rewrite the split with a literal validation row.
        split_path = Path(directory) / "split.csv"
        with open(split_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["frame_key", "view", "fish_id", "split"]
            )
            writer.writeheader()
            writer.writerows(
                [
                    {"frame_key": "a#0000", "view": "s", "fish_id": "A",
                     "split": "train"},
                    {"frame_key": "b#0000", "view": "s", "fish_id": "B",
                     "split": "validation"},
                ]
            )
        data = resolve_training_data(
            directory, data_root=str(self.root)
        )
        self.assertEqual(data.validation_mode, "split")
        selection = candidate.select_training_frames(data)
        self.assertEqual(selection["fit_keys"], ["a#0000"])
        self.assertEqual(selection["val_keys"], ["b#0000"])


class _RunTest(_Base):
    def setUp(self):
        super().setUp()
        self._dataset(
            {
                "f": ["fishA_1dph_1_f", "fishB_1dph_1_f"],
                "s": ["fishC_1dph_1_s", "fishD_1dph_1_s"],
            }
        )

    def _patch(self):
        return (
            mock.patch.object(candidate, "generate_proposals", fake_proposals),
            mock.patch.object(candidate, "_iou", _AlternatingIou()),
        )

    def test_one_epoch_run_writes_loadable_checkpoint_and_metrics(self):
        out = self.root / "run"
        args = self._namespace(out=out)
        proposals, iou = self._patch()
        with proposals, iou:
            meta = candidate.train(args)

        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["data_mode"], "dataset")
        self.assertEqual(meta["validation_mode"], "split")
        self.assertEqual(meta["n_fit_frames"], 1)
        self.assertEqual(meta["n_val_frames"], 1)
        self.assertEqual(meta["n_fit_proposals"], 2)
        self.assertEqual(meta["n_val_proposals"], 2)
        for name in (
            "fish_candidate_clf.pt", "run_config.json", "train_meta.json",
            "events.jsonl", "train.log",
        ):
            self.assertTrue((out / name).exists(), name)

        metrics = meta["metrics"]
        for name in (
            "val_precision_at_0.5", "val_recall_at_0.5",
            "val_positive_rate", "val_positive_score_p50",
            "val_negative_score_p95", "val_score_distribution",
        ):
            self.assertIn(name, metrics)
        distribution = metrics["val_score_distribution"]
        for group in ("positive", "negative"):
            for percentile in ("p10", "p50", "p90"):
                self.assertIn(percentile, distribution[group])
        self.assertIn("train_seconds", metrics)
        self.assertEqual(meta["epochs_completed"], 1)

        with open(out / "run_config.json", encoding="utf-8") as fh:
            config = json.load(fh)
        self.assertEqual(config["model"], "classifier")
        self.assertEqual(config["data_mode"], "dataset")
        self.assertEqual(config["validation_mode"], "split")
        self.assertEqual(config["n_fit_frames"], 1)
        self.assertEqual(config["n_val_frames"], 1)
        self.assertEqual(len(config["fit_frames"]), 1)
        self.assertEqual(len(config["val_frames"]), 1)
        self.assertIn("metrics", config)
        self.assertIn("train_seconds", config)

        classifier = CandidateClassifier(
            str(out / "fish_candidate_clf.pt"), device="cpu"
        )
        self.assertEqual(classifier.meta["geo_dim"], GEO_DIM)
        logits = classifier.score(np.zeros((2, FEATURE_DIM), np.float32))
        self.assertEqual(logits.shape, (2,))

        # The shared JobRunner refuses a non-empty run directory.
        with self.assertRaises(RunDirError):
            with proposals, iou:
                candidate.train(self._namespace(out=out))

    def test_progress_covers_features_epoch_validation_save_and_done(self):
        events = []
        args = self._namespace(
            out=self.root / "progress", event_callback=events.append
        )
        proposals, iou = self._patch()
        with proposals, iou:
            candidate.train(args)

        feature_events = [
            event for event in events
            if event["type"] == "progress" and event["phase"] == "features"
        ]
        self.assertTrue(feature_events)
        for event in feature_events:
            self.assertIn("current", event)
            self.assertIn("total", event)
            self.assertGreaterEqual(event["total"], event["current"])

        epochs = [event for event in events if event["type"] == "epoch"]
        self.assertEqual(len(epochs), 1)
        self.assertIn("loss", epochs[0])
        validations = [
            event for event in events if event["type"] == "validation"
        ]
        self.assertEqual(len(validations), 1)
        self.assertIn("val_score_distribution", validations[0])
        self.assertTrue([event for event in events if event["type"] == "save"])
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["phase"], "done")

    def test_stop_during_feature_construction_leaves_a_coherent_run(self):
        out = self.root / "stopped-features"
        events = []
        triggered = False

        def callback(event):
            nonlocal triggered
            events.append(event)
            if (
                not triggered
                and event["type"] == "progress"
                and event.get("phase") == "features"
            ):
                triggered = True
                with open(out / "STOP", "w", encoding="utf-8") as fh:
                    fh.write("stop during features\n")

        args = self._namespace(
            out=out, event_callback=callback, fit_limit=0, val_limit=0
        )
        proposals, iou = self._patch()
        with proposals, iou:
            meta = candidate.train(args)

        self.assertEqual(meta["status"], "stopped")
        self.assertEqual(meta["epochs_completed"], 0)
        self.assertFalse([event for event in events if event["type"] == "epoch"])
        for name in (
            "run_config.json", "train_meta.json", "events.jsonl", "train.log",
        ):
            self.assertTrue((out / name).exists(), name)
        # A model had been constructed, so a loadable checkpoint is written.
        self.assertTrue((out / "fish_candidate_clf.pt").exists())
        CandidateClassifier(
            str(out / "fish_candidate_clf.pt"), device="cpu"
        )
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["status"], "stopped")

    def test_stop_between_epochs_keeps_the_latest_checkpoint(self):
        out = self.root / "stopped-epoch"
        events = []

        def callback(event):
            events.append(event)
            if event["type"] == "epoch" and event["current"] == 1:
                with open(out / "STOP", "w", encoding="utf-8") as fh:
                    fh.write("stop after first epoch\n")

        args = self._namespace(
            out=out, event_callback=callback, epochs=2
        )
        proposals, iou = self._patch()
        with proposals, iou:
            meta = candidate.train(args)

        self.assertEqual(meta["status"], "stopped")
        self.assertTrue(meta["stopped"])
        self.assertEqual(meta["epochs_completed"], 1)
        self.assertTrue((out / "fish_candidate_clf.pt").exists())
        checkpoint = CandidateClassifier(
            str(out / "fish_candidate_clf.pt"), device="cpu"
        )
        # The checkpoint written during the epoch is re-saved with stopped
        # metadata so it agrees with train_meta.json.
        self.assertEqual(checkpoint.meta["status"], "stopped")
        self.assertTrue(checkpoint.meta["stopped"])
        done = [event for event in events if event["type"] == "done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["status"], "stopped")
        saves = [event for event in events if event["type"] == "save"]
        self.assertEqual(saves[-1]["reason"], "stopped")

    def test_missing_validation_fails_before_the_run_directory_is_created(self):
        store = DatasetStore.open(self.data)
        for row in store.split.values():
            row["split"] = "train"
        store.save()

        out = self.root / "missing-validation"
        with self.assertRaises(TrainingDataError) as raised:
            candidate.train(self._namespace(out=out))
        self.assertIn("no validation rows", str(raised.exception))
        self.assertFalse(out.exists())

    def test_checkpoint_path_escape_is_rejected_before_writing(self):
        out = self.root / "escape"
        args = self._namespace(out=out, checkpoint="../escaped.pt")
        with self.assertRaises(ValueError):
            candidate.train(args)
        self.assertFalse((self.root / "escaped.pt").exists())
        self.assertFalse(out.exists())

    def test_custom_checkpoint_is_replaced_with_overwrite(self):
        out = self.root / "custom"
        out.mkdir()
        stale = out / "classifier_custom.pt"
        stale.write_bytes(b"not a real checkpoint")
        args = self._namespace(
            out=out, checkpoint="classifier_custom.pt", overwrite=True
        )
        proposals, iou = self._patch()
        with proposals, iou:
            meta = candidate.train(args)
        self.assertEqual(meta["status"], "completed")
        checkpoint = out / "classifier_custom.pt"
        self.assertTrue(checkpoint.exists())
        CandidateClassifier(str(checkpoint), device="cpu")

    def test_finetune_reuses_checkpoint_weights_and_geometry_stats(self):
        proposals, iou = self._patch()
        base = self.root / "base"
        with proposals, iou:
            candidate.train(self._namespace(out=base))
        base_checkpoint = base / "fish_candidate_clf.pt"
        base_payload = candidate.torch.load(
            str(base_checkpoint), map_location="cpu", weights_only=False
        )

        out = self.root / "finetuned"
        with proposals, iou:
            meta = candidate.train(
                self._namespace(
                    out=out,
                    finetune=str(base_checkpoint),
                    lr=0.0,
                    wd=0.0,
                )
            )
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["finetune"], str(base_checkpoint))
        self.assertTrue(meta["finetune_report"]["geo_stats_reused"])
        with open(out / "run_config.json", encoding="utf-8") as fh:
            config = json.load(fh)
        self.assertEqual(config["finetune"], str(base_checkpoint))
        loaded = candidate.torch.load(
            str(out / "fish_candidate_clf.pt"),
            map_location="cpu",
            weights_only=False,
        )
        self.assertEqual(loaded["meta"]["finetune"], str(base_checkpoint))
        np.testing.assert_allclose(
            loaded["geo_mean"], base_payload["geo_mean"]
        )
        np.testing.assert_allclose(
            loaded["geo_std"], base_payload["geo_std"]
        )
        for key, value in base_payload["state_dict"].items():
            if "running_" in key or key.endswith("num_batches_tracked"):
                continue
            self.assertTrue(
                np.array_equal(
                    value.numpy(), loaded["state_dict"][key].numpy()
                ),
                key,
            )

    def test_finetune_rejects_missing_or_invalid_checkpoint_before_run_dir(self):
        out = self.root / "missing-checkpoint"
        with self.assertRaises(FileNotFoundError):
            candidate.train(
                self._namespace(
                    out=out, finetune=str(self.root / "nope.pt")
                )
            )
        self.assertFalse(out.exists())

        corrupt = self.root / "corrupt.pt"
        corrupt.write_bytes(b"not a checkpoint")
        out = self.root / "corrupt-checkpoint"
        with self.assertRaises(ValueError):
            candidate.train(self._namespace(out=out, finetune=str(corrupt)))
        self.assertFalse(out.exists())

    def test_save_checkpoint_is_atomic_on_failure(self):
        target = self.root / "atomic.pt"
        target.write_bytes(b"previous checkpoint")
        model = SimpleNamespace(state_dict=lambda: {})
        geo = np.zeros(GEO_DIM, np.float32)

        def failing_save(_payload, path):
            with open(path, "wb") as fh:
                fh.write(b"partial")
            raise RuntimeError("disk full")

        with mock.patch.object(candidate.torch, "save", failing_save):
            with self.assertRaises(RuntimeError):
                candidate._save_checkpoint(
                    str(target), model, geo, geo, {"k": 9}
                )
        self.assertEqual(target.read_bytes(), b"previous checkpoint")
        leftovers = [
            name
            for name in os.listdir(self.root)
            if name.startswith(".checkpoint")
        ]
        self.assertEqual(leftovers, [])


class ValidationMetricsTest(unittest.TestCase):
    def test_empty_validation_arrays_report_nulls_without_warnings(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            metrics = candidate._validation_metrics(
                np.array([], np.float32), np.array([], np.float32)
            )
        for name in (
            "val_precision_at_0.5", "val_recall_at_0.5",
            "val_positive_rate", "val_positive_score_p50",
            "val_negative_score_p95",
        ):
            self.assertIsNone(metrics[name], name)
        for group in ("positive", "negative"):
            for percentile in ("p10", "p50", "p90"):
                self.assertIsNone(
                    metrics["val_score_distribution"][group][percentile]
                )


class CliDispatchTest(_Base):
    def setUp(self):
        super().setUp()
        self._dataset(
            {
                "f": ["fishA_1dph_1_f", "fishB_1dph_1_f"],
                "s": ["fishC_1dph_1_s", "fishD_1dph_1_s"],
            }
        )

    def test_classifier_needs_no_view_and_defaults_to_bce(self):
        out = self.root / "cli"
        with mock.patch(
            "fish_landmarks.training.candidate.train"
        ) as fake_train:
            rc = main(
                [
                    "train", "--data", str(self.data),
                    "--model", "classifier", "--out", str(out),
                ]
            )
        self.assertEqual(rc, 0)
        args = fake_train.call_args.args[0]
        self.assertEqual(args.loss, "bce")
        self.assertEqual(args.epochs, 4)
        self.assertEqual(args.batch, 512)
        self.assertEqual(args.lr, 2e-3)
        self.assertEqual(args.checkpoint, "fish_candidate_clf.pt")
        self.assertIsNone(args.view)

    def test_classifier_rejects_mse_explicitly(self):
        rc = main(
            [
                "train", "--data", str(self.data),
                "--model", "classifier", "--loss", "mse",
                "--out", str(self.root / "bad"),
            ]
        )
        self.assertEqual(rc, 2)

    def test_heatmap_still_requires_a_view(self):
        rc = main(
            [
                "train", "--data", str(self.data),
                "--model", "heatmap", "--out", str(self.root / "bad-heatmap"),
            ]
        )
        self.assertEqual(rc, 2)

    def test_non_positive_epochs_are_rejected_for_both_models(self):
        for model, extra in (
            ("classifier", []),
            ("heatmap", ["--view", "s"]),
        ):
            with self.subTest(model=model):
                stderr = StringIO()
                with mock.patch(
                    "fish_landmarks.training.candidate.train"
                ) as fake_classifier, mock.patch(
                    "fish_landmarks.training.heatmap.train"
                ) as fake_heatmap, redirect_stderr(stderr):
                    rc = main(
                        [
                            "train", "--data", str(self.data),
                            "--model", model, *extra, "--epochs", "0",
                            "--out", str(self.root / f"epochs-{model}"),
                        ]
                    )
                self.assertEqual(rc, 2)
                self.assertIn("--epochs", stderr.getvalue())
                fake_classifier.assert_not_called()
                fake_heatmap.assert_not_called()

    def test_missing_validation_exits_two_without_creating_the_run_dir(self):
        store = DatasetStore.open(self.data)
        for row in store.split.values():
            row["split"] = "train"
        store.save()

        out = self.root / "cli-missing-validation"
        stderr = StringIO()
        with redirect_stderr(stderr):
            rc = main(
                [
                    "train", "--data", str(self.data),
                    "--model", "classifier", "--out", str(out),
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("no validation rows", stderr.getvalue())
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
