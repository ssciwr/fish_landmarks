"""End-to-end one-epoch heatmap job tests (ticket 08).

The dataset is synthetic and the image loader is fake, but the training loop,
checkpoint write and predictor load are real.  CPU only, ``--workers 0``.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from fish_landmarks.cli import main
from fish_landmarks.dataset import DatasetStore, add_source
from fish_landmarks.dataset.primitives import (
    LifFrameMeta,
    parse_fish_stage,
    parse_view,
)
from fish_landmarks.model import load_checkpoint
from fish_landmarks.pipeline import Predictor
from fish_landmarks.training import heatmap
from fish_landmarks.training.source import (
    build_training_cache,
    cache_paths,
    resolve_training_data,
)

NAMES = [
    "fishA_1dph_1_s",
    "fishB_1dph_1_s",
    "fishC_1dph_1_s",
    "fishD_1dph_1_s",
]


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


def _points(n: int = 9):
    return [(10.0 + i * 5.0, 20.0 + i * 4.0) for i in range(n)]


def fake_loader(source_lif, frame_name, projection=None, flip_x=False):
    rng = np.random.default_rng(abs(hash(frame_name)) % (2**32))
    return rng.integers(0, 255, (120, 200, 3), dtype=np.uint8)


def _namespace(root: Path, **overrides):
    values = {
        "data": str(root / "dataset"),
        "model": "heatmap",
        "view": "s",
        "epochs": 1,
        "loss": "mse",
        "out": str(root / "run"),
        "pretrained": "none",
        "data_root": ".",
        "cache_dir": str(root / "cache"),
        "crop_size": 64,
        "margin": 0.2,
        "sigma": 2.0,
        "stride": 2,
        "arch": "resnet10t",
        "batch": 1,
        "accum": 1,
        "lr": 1.5e-3,
        "wd": 1e-4,
        "coord_weight": 0.0,
        "aug": "light",
        "workers": 0,
        "device": "cpu",
        "seed": 0,
        "overwrite": False,
        "checkpoint": None,
        "no_val": False,
        "drop_bad": False,
        "label_audit": None,
        "force_cache": False,
        "image_loader": fake_loader,
        "event_callback": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class HeatmapJobTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "dataset"
        lif = self.root / "fake.lif"
        lif.write_bytes(b"fake lif bytes")
        labels = self.root / "labels.csv"
        with open(labels, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Label", "x", "y"])
            for name in NAMES:
                for x, y in _points():
                    writer.writerow([name, f"{x:.6f}", f"{y:.6f}"])
        store = DatasetStore.open(self.data, create=True)
        add_source(
            store,
            lif,
            labels,
            val_fraction=0.5,
            seed=0,
            metadata=[_meta(i, name) for i, name in enumerate(NAMES)],
            image_loader=fake_loader,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _events(self, out: Path):
        with open(out / "events.jsonl", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def test_cli_one_epoch_writes_loadable_checkpoint_and_artifacts(self):
        out = self.root / "run"
        argv = [
            "train",
            "--data", str(self.data),
            "--model", "heatmap",
            "--view", "s",
            "--epochs", "1",
            "--loss", "mse",
            "--out", str(out),
            "--arch", "resnet10t",
            "--crop-size", "64",
            "--batch", "1",
            "--workers", "0",
            "--device", "cpu",
            "--cache-dir", str(self.root / "cache"),
            "--aug", "light",
            "--seed", "0",
        ]
        with mock.patch(
            "fish_landmarks.training.source._default_loader", fake_loader
        ):
            self.assertEqual(main(argv), 0)

        for name in (
            "sagittal.pt", "run_config.json", "train_meta.json",
            "events.jsonl", "train.log",
        ):
            self.assertTrue((out / name).exists(), name)

        events = self._events(out)
        types = {event["type"] for event in events}
        self.assertTrue({"start", "progress", "cache", "epoch",
                         "validation", "save", "done"} <= types)
        self.assertTrue(
            any(
                event["type"] == "progress" and event["phase"] == "cache"
                for event in events
            )
        )
        epoch = next(event for event in events if event["type"] == "epoch")
        self.assertIn("loss", epoch)
        self.assertIn("lr", epoch)
        validation = next(
            event for event in events if event["type"] == "validation"
        )
        for field in ("median_px", "p95_px", "max_px", "improved"):
            self.assertIn(field, validation)
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["phase"], "done")

        with open(out / "run_config.json", encoding="utf-8") as fh:
            config = json.load(fh)
        self.assertEqual(config["model"], "heatmap")
        self.assertEqual(config["view"], "s")
        self.assertEqual(config["n_train"], 2)
        self.assertEqual(config["n_val"], 2)
        self.assertEqual(config["validation_mode"], "split")
        self.assertEqual(config["aug"], "light")
        self.assertTrue(config["cache_fingerprint"])

        with open(out / "train_meta.json", encoding="utf-8") as fh:
            meta = json.load(fh)
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["n_train"], 2)
        self.assertEqual(meta["n_val"], 2)
        self.assertEqual(meta["aug"], "light")
        self.assertEqual(len(meta["history"]), 1)
        self.assertEqual(meta["history"][0]["epoch"], 1)
        self.assertIsNotNone(meta["best_val_median_px"])
        self.assertIn("train_seconds", meta)
        self.assertIn("peak_vram_gb", meta)
        self.assertEqual(meta["metrics"]["epochs_completed"], 1)

        checkpoint = out / "sagittal.pt"
        loaded = load_checkpoint(str(checkpoint))
        self.assertEqual(loaded["meta"]["k"], 9)
        self.assertEqual(loaded["meta"]["arch"], "resnet10t")
        self.assertEqual(loaded["meta"]["stride"], 2)
        self.assertEqual(loaded["meta"]["crop_size"], 64)
        self.assertEqual(loaded["meta"]["margin"], 0.2)
        self.assertEqual(loaded["meta"]["aug"], "light")
        self.assertIn("sigma", loaded["meta"])

        predictor = Predictor(str(checkpoint), device="cpu")
        points, confidence, crop = predictor.predict(
            np.full((120, 200, 3), 100, dtype=np.uint8),
            (20.0, 30.0, 90.0, 100.0),
        )
        self.assertEqual(points.shape, (9, 2))
        self.assertEqual(confidence.shape, (9,))
        self.assertEqual(crop.shape, (64, 64, 3))

        # A non-empty run directory is refused without --overwrite.
        with mock.patch(
            "fish_landmarks.training.source._default_loader", fake_loader
        ):
            self.assertEqual(main(argv), 2)

    def test_stop_request_between_epochs_is_honoured(self):
        cache_dir = str(self.root / "cache")
        data = resolve_training_data(str(self.data))
        build_training_cache(
            data, cache_dir, "s", crop_size=64, image_loader=fake_loader
        )
        out = self.root / "stopped"
        events = []

        def callback(event):
            events.append(event)
            if event["type"] == "epoch" and event["current"] == 1:
                with open(os.path.join(out, "STOP"), "w", encoding="utf-8") as fh:
                    fh.write("stop after first epoch\n")

        args = _namespace(
            self.root,
            out=str(out),
            cache_dir=cache_dir,
            epochs=2,
            event_callback=callback,
        )
        meta = heatmap.train(args)

        self.assertEqual(meta["status"], "stopped")
        self.assertTrue(meta["stopped"])
        self.assertEqual(meta["epochs_completed"], 1)
        self.assertTrue((out / "sagittal.pt").exists())
        for name in ("run_config.json", "train_meta.json",
                     "events.jsonl", "train.log"):
            self.assertTrue((out / name).exists(), name)
        done = [event for event in events if event["type"] == "done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["status"], "stopped")
        with open(out / "train_meta.json", encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["status"], "stopped")
        # The checkpoint written by a stopped run is still loadable.
        self.assertEqual(load_checkpoint(str(out / "sagittal.pt"))["meta"]["k"], 9)
        self.assertEqual(
            load_checkpoint(str(out / "sagittal.pt"))["meta"]["status"],
            "stopped",
        )

    def test_stop_after_improved_checkpoint_resaves_stopped_metadata(self):
        cache_dir = str(self.root / "cache")
        data = resolve_training_data(str(self.data))
        build_training_cache(
            data, cache_dir, "s", crop_size=64, image_loader=fake_loader
        )
        out = self.root / "stopped-after-save"
        events = []

        def callback(event):
            events.append(event)
            if event["type"] == "validation" and event["current"] == 1:
                with open(os.path.join(out, "STOP"), "w", encoding="utf-8") as fh:
                    fh.write("stop after the validation save\n")

        args = _namespace(
            self.root,
            out=str(out),
            cache_dir=cache_dir,
            epochs=1,
            event_callback=callback,
        )
        meta = heatmap.train(args)

        self.assertEqual(meta["status"], "stopped")
        self.assertEqual(meta["epochs_completed"], 1)
        loaded = load_checkpoint(str(out / "sagittal.pt"))
        self.assertEqual(loaded["meta"]["status"], "stopped")
        self.assertTrue(loaded["meta"]["stopped"])
        self.assertIsNotNone(loaded["meta"]["val_median_px"])
        saves = [event for event in events if event["type"] == "save"]
        self.assertEqual(saves[-1]["reason"], "stopped")

    def test_unified_train_parser_forwards_label_audit(self):
        out = self.root / "label-audit-cli"
        argv = [
            "train", "--data", str(self.data), "--model", "heatmap",
            "--view", "s", "--out", str(out), "--epochs", "1",
            "--label-audit", str(self.root / "audit.csv"),
        ]
        with mock.patch(
            "fish_landmarks.training.heatmap.train"
        ) as fake_train:
            self.assertEqual(main(argv), 0)
        args = fake_train.call_args.args[0]
        self.assertEqual(args.label_audit, str(self.root / "audit.csv"))

    def test_stop_during_cache_still_writes_a_complete_run(self):
        out = self.root / "stopped-cache"
        events = []

        def callback(event):
            events.append(event)
            if event["type"] == "start":
                with open(os.path.join(out, "STOP"), "w", encoding="utf-8") as fh:
                    fh.write("stop before cache\n")

        meta = heatmap.train(
            _namespace(self.root, out=str(out), event_callback=callback)
        )
        self.assertEqual(meta["status"], "stopped")
        self.assertEqual(meta["epochs_completed"], 0)
        self.assertFalse(
            [event for event in events if event["type"] == "epoch"]
        )
        cache_event = next(
            event for event in events if event["type"] == "cache"
        )
        self.assertEqual(cache_event["status"], "stopped")
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["status"], "stopped")
        self.assertEqual(done["phase"], "done")
        for name in ("sagittal.pt", "run_config.json", "train_meta.json",
                     "events.jsonl", "train.log"):
            self.assertTrue((out / name).exists(), name)
        self.assertEqual(load_checkpoint(str(out / "sagittal.pt"))["meta"]["k"], 9)

    def test_no_val_run_still_writes_a_loadable_checkpoint(self):
        out = self.root / "no-val"
        args = _namespace(self.root, out=str(out), no_val=True, epochs=1)
        meta = heatmap.train(args)
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["n_val"], 0)
        self.assertIsNone(meta["best_val_median_px"])
        self.assertTrue((out / "sagittal.pt").exists())
        self.assertEqual(load_checkpoint(str(out / "sagittal.pt"))["meta"]["k"], 9)

    def test_explicit_label_audit_applies_to_dataset_mode(self):
        data = resolve_training_data(str(self.data))
        key = data.cache_keys("s")[0]
        audit = self.root / "audit.csv"
        with open(audit, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["frame_key", "mirror", "bad", "best_score"]
            )
            writer.writeheader()
            writer.writerow(
                {
                    "frame_key": key,
                    "mirror": "1",
                    "bad": "0",
                    "best_score": "9.5",
                }
            )

        cache = str(self.root / "audit-cache")
        out = self.root / "audit-run"
        meta = heatmap.train(
            _namespace(
                self.root,
                out=str(out),
                cache_dir=cache,
                label_audit=str(audit),
                epochs=1,
            )
        )
        self.assertEqual(meta["status"], "completed")
        _run_dir, _crops, meta_path = cache_paths(cache, "s", 64)
        with open(meta_path, encoding="utf-8") as fh:
            cached = json.load(fh)
        self.assertNotEqual(
            cached["fingerprint"], data.fingerprint("s", 64, 0.2)
        )
        self.assertEqual(cached["n_mirrored"], 1)
        item = next(
            row for row in cached["items"] if row["frame_key"] == key
        )
        self.assertTrue(item["mirrored"])
        self.assertFalse(item["bad"])

    def test_checkpoint_path_escape_is_rejected_before_writing(self):
        out = self.root / "escape"
        args = _namespace(
            self.root, out=str(out), checkpoint="../escaped.pt"
        )
        with self.assertRaises(ValueError):
            heatmap.train(args)
        self.assertFalse((self.root / "escaped.pt").exists())
        self.assertFalse(out.exists())

    def test_custom_checkpoint_is_replaced_with_overwrite(self):
        out = self.root / "custom"
        out.mkdir()
        stale = out / "my_model.pt"
        stale.write_bytes(b"not a real checkpoint")
        args = _namespace(
            self.root,
            out=str(out),
            checkpoint="my_model.pt",
            overwrite=True,
        )
        meta = heatmap.train(args)
        self.assertEqual(meta["status"], "completed")
        checkpoint = out / "my_model.pt"
        self.assertTrue(checkpoint.exists())
        self.assertEqual(load_checkpoint(str(checkpoint))["meta"]["k"], 9)

    def test_finetune_initialises_from_existing_checkpoint(self):
        base = self.root / "base"
        heatmap.train(_namespace(self.root, out=str(base), epochs=1))
        base_checkpoint = base / "sagittal.pt"
        base_loaded = load_checkpoint(str(base_checkpoint))

        out = self.root / "finetuned"
        meta = heatmap.train(
            _namespace(
                self.root,
                out=str(out),
                epochs=1,
                finetune=str(base_checkpoint),
                lr=0.0,
                wd=0.0,
            )
        )
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["finetune"], str(base_checkpoint))
        self.assertEqual(
            meta["finetune_report"]["source"], str(base_checkpoint)
        )
        with open(out / "run_config.json", encoding="utf-8") as fh:
            config = json.load(fh)
        self.assertEqual(config["finetune"], str(base_checkpoint))
        loaded = load_checkpoint(str(out / "sagittal.pt"))
        self.assertEqual(loaded["meta"]["finetune"], str(base_checkpoint))
        for key, value in base_loaded["state_dict"].items():
            if "running_" in key or key.endswith("num_batches_tracked"):
                continue
            self.assertTrue(
                np.array_equal(value.numpy(), loaded["state_dict"][key].numpy()),
                key,
            )

    def test_finetune_rejects_missing_or_incompatible_checkpoint_before_run_dir(self):
        base = self.root / "base"
        heatmap.train(_namespace(self.root, out=str(base), epochs=1))
        base_checkpoint = base / "sagittal.pt"

        out = self.root / "missing-checkpoint"
        with self.assertRaises(FileNotFoundError):
            heatmap.train(
                _namespace(
                    self.root,
                    out=str(out),
                    finetune=str(self.root / "nope.pt"),
                )
            )
        self.assertFalse(out.exists())

        out = self.root / "view-mismatch"
        with self.assertRaises(ValueError):
            heatmap.train(
                _namespace(
                    self.root,
                    out=str(out),
                    view="f",
                    finetune=str(base_checkpoint),
                )
            )
        self.assertFalse(out.exists())

        out = self.root / "pretrained-conflict"
        with self.assertRaises(ValueError):
            heatmap.train(
                _namespace(
                    self.root,
                    out=str(out),
                    finetune=str(base_checkpoint),
                    pretrained="timm",
                )
            )
        self.assertFalse(out.exists())

    def test_save_checkpoint_is_atomic_on_failure(self):
        target = self.root / "atomic.pt"
        target.write_bytes(b"previous checkpoint")
        model = SimpleNamespace(state_dict=lambda: {})

        def failing_save(_payload, path):
            with open(path, "wb") as fh:
                fh.write(b"partial")
            raise RuntimeError("disk full")

        with mock.patch.object(heatmap.torch, "save", failing_save):
            with self.assertRaises(RuntimeError):
                heatmap._save_checkpoint(str(target), model, {"k": 9})
        self.assertEqual(target.read_bytes(), b"previous checkpoint")
        leftovers = [
            name
            for name in os.listdir(self.root)
            if name.startswith(".checkpoint")
        ]
        self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
