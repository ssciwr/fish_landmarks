"""Guided training flow and live dashboard tests (ticket 10).

Fake handles, fake input iterators and a synthetic dataset keep this suite
fast: no subprocess, GPU, real training or terminal is used.
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fish_landmarks.cli import main
from fish_landmarks.dataset import DatasetStore
from fish_landmarks.tui import (
    SubprocessTrainingJob,
    TrainingJobHandle,
    build_train_command,
    collect_training_args,
    dataset_summary_lines,
    new_dashboard_state,
    parse_event,
    render_dashboard,
    run_dashboard,
    update_dashboard_state,
)


def _frame(key: str, view: str, fish: str, split: str) -> dict:
    stem, index = key.split("#")
    return {
        "frame_key": key,
        "frame_id": f"id-{key}",
        "source_id": "src",
        "source_lif": stem,
        "frame_index": str(int(index)),
        "frame_name": f"{fish}_1dph_{int(index) + 1}_{view}",
        "view": view,
        "fish_id": fish,
        "status": "usable",
        "quality": "ok",
        "label_quality": "ok",
        "width": "100",
        "height": "80",
        "scale_x": "1",
        "scale_y": "1",
        "flip_x": "False",
        "projection": "",
        "n_points": "2",
    }


def make_dataset(root: Path, *, name: str = "dataset") -> Path:
    """Create a tiny dataset with one train and one validation usable frame."""
    path = root / name
    store = DatasetStore.open(path, create=True)
    frames = {
        "a.lif#0000": _frame("a.lif#0000", "s", "fishA", "train"),
        "b.lif#0000": _frame("b.lif#0000", "s", "fishB", "validation"),
    }
    store.frames = dict(frames)
    store.split = {
        "a.lif#0000": {
            "frame_key": "a.lif#0000", "view": "s", "fish_id": "fishA",
            "frame_id": "id-a.lif#0000", "split": "train",
        },
        "b.lif#0000": {
            "frame_key": "b.lif#0000", "view": "s", "fish_id": "fishB",
            "frame_id": "id-b.lif#0000", "split": "validation",
        },
    }
    store.landmarks = [
        {
            "frame_key": key, "landmark_index": str(index),
            "x_csv": str(10.0 + index), "y_csv": str(20.0 + index),
            "x": str(10.0 + index), "y": str(20.0 + index),
            "status": "usable", "source": "csv", "transform": "",
        }
        for key in frames
        for index in range(2)
    ]
    store.save()
    return path


def make_legacy(root: Path) -> Path:
    path = root / "legacy"
    path.mkdir(parents=True)
    frames = []
    split = []
    landmarks = []
    for key, fish, split_name in (
        ("a.lif#0000", "A", "train"),
        ("b.lif#0000", "B", "holdout"),
    ):
        frames.append(
            {
                "frame_key": key, "source_lif": key.split("#")[0],
                "frame_name": key.split("#")[0], "view": "s",
                "status": "usable", "quality": "ok",
                "label_quality": "ok", "projection": "", "flip_x": "False",
                "width": "100", "height": "80", "scale_x": "1",
                "scale_y": "1", "batch": "1", "stage": "1dph",
                "fish_id": "",
            }
        )
        split.append(
            {"frame_key": key, "view": "s", "fish_id": fish,
             "split": split_name}
        )
        for index in range(2):
            landmarks.append(
                {
                    "frame_key": key, "landmark_index": str(index),
                    "x": str(10.0 + index), "y": str(20.0 + index),
                    "status": "usable",
                }
            )

    def write(name, columns, rows):
        with open(path / name, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    write("frames.csv", list(frames[0]), frames)
    write("split.csv", ["frame_key", "view", "fish_id", "split"], split)
    write(
        "landmarks.csv",
        ["frame_key", "landmark_index", "x", "y", "status"],
        landmarks,
    )
    return path


def _initial(**overrides):
    values = {
        "data": None,
        "model": None,
        "view": None,
        "epochs": None,
        "loss": None,
        "out": None,
        "finetune": None,
        "pretrained": "none",
        "cache_dir": "cache",
        "device": "auto",
        "workers": 6,
        "no_val": False,
        "overwrite": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class CollectArgsTest(_Base):
    def _collect(self, answers, initial):
        output = StringIO()
        iterator = iter(answers)

        def fake_input(_prompt):
            return next(iterator)

        args = collect_training_args(
            initial, input_fn=fake_input, output=output
        )
        return args, output.getvalue()

    def test_invalid_answers_are_reported_and_reprompted(self):
        data = make_dataset(self.root)
        args, output = self._collect(
            [
                "/does/not/exist",      # dataset
                str(data),
                "banana",               # model
                "heatmap",
                "",                     # no fine-tune checkpoint
                "x",                    # view
                "",                     # accept sagittal
                "0",                    # epochs must be positive
                "",                     # accept 120
                "nonsense",             # loss
                "",                     # accept mse
                "",                     # accept runs/heatmap_s
            ],
            _initial(),
        )
        self.assertGreaterEqual(output.count("error:"), 4)
        self.assertIn("dataset directory not found", output)
        self.assertIn("positive integer", output)
        self.assertEqual(args.data, str(data))
        self.assertEqual(args.model, "heatmap")
        self.assertIsNone(args.finetune)
        self.assertEqual(args.view, "s")
        self.assertEqual(args.epochs, 120)
        self.assertEqual(args.loss, "mse")
        self.assertEqual(args.out, os.path.join("runs", "heatmap_s"))

    def test_classifier_defaults_skip_view_and_use_bce(self):
        data = make_dataset(self.root)
        args, _output = self._collect(
            ["", "classifier", "", "", "", "", ""],
            _initial(data=str(data)),
        )
        self.assertIsNone(args.view)
        self.assertEqual(args.epochs, 4)
        self.assertEqual(args.loss, "bce")

    def test_classifier_rejects_mse_loss_and_recovers(self):
        data = make_dataset(self.root)
        args, output = self._collect(
            ["", "classifier", "", "", "", "mse", "bce", ""],
            _initial(data=str(data)),
        )
        self.assertIn("classifier training uses BCE", output)
        self.assertEqual(args.loss, "bce")

    def test_frontal_heatmap_default_epochs_are_150(self):
        data = make_dataset(self.root)
        args, _output = self._collect(
            ["", "heatmap", "", "f", "", "", ""],
            _initial(data=str(data)),
        )
        self.assertEqual(args.view, "f")
        self.assertEqual(args.epochs, 150)

    def test_finetune_optional_accepts_existing_checkpoint_and_rejects_missing(self):
        data = make_dataset(self.root)
        checkpoint = self.root / "existing.pt"
        checkpoint.write_bytes(b"checkpoint")
        args, output = self._collect(
            [
                "", "heatmap",
                str(self.root / "missing.pt"), str(checkpoint),
                "", "", "", "",
            ],
            _initial(data=str(data)),
        )
        self.assertIn("fine-tune checkpoint not found", output)
        self.assertEqual(args.finetune, str(checkpoint))


class SummaryTest(_Base):
    def test_dataset_summary_reports_split_exclusions_flags_and_warning(self):
        data = make_dataset(self.root)
        store = DatasetStore.open(data)
        store.exclusions = [
            {
                "frame_key": "a.lif#0000", "reason": "blurred",
                "source": "manual", "timestamp": "t", "automatic": "0",
                "active": "1",
            }
        ]
        store.flags = [
            {
                "finding_id": "finding-1", "frame_key": "b.lif#0000",
                "landmark_index": "", "code": "test", "value": "1",
                "threshold": "", "source": "qc", "needs_review": "1",
                "evidence": "{}", "created_at": "t",
            }
        ]
        store.save()

        lines = dataset_summary_lines(str(data))
        text = "\n".join(lines)
        self.assertIn("frames: train 1, validation 1", text)
        self.assertIn("fish: train 1, validation 1", text)
        self.assertIn("exclusions: 1 active", text)
        self.assertIn("flags: 1 total (1 need review, 0 diagnostic)", text)
        self.assertIn("flagged frames: 1 (1 pending review)", text)
        self.assertIn("warning:", text)
        self.assertIn("pending review", text)
        self.assertIn("dataset review --data", text)
        # The pending recommendation is *not* an exclusion.
        exclusion_lines = [line for line in lines if line.startswith("exclusions:")]
        self.assertEqual(exclusion_lines, ["exclusions: 1 active (0 automatic) "
                                           "(blurred=1)"])

    def test_legacy_summary_uses_resolved_counts_and_has_no_review_state(self):
        legacy = make_legacy(self.root)
        lines = dataset_summary_lines(str(legacy))
        text = "\n".join(lines)
        self.assertIn("legacy manifest", text)
        self.assertIn("frames: train 1, validation 1", text)
        self.assertIn("no exclusion/flag state", text)
        self.assertNotIn("warning:", text)


class EventDashboardTest(unittest.TestCase):
    def _state(self):
        state = new_dashboard_state(run_dir="/runs/demo")
        events = [
            (0.0, {
                "type": "start", "phase": "start", "model": "heatmap",
                "view": "s", "epochs": 120, "device": "cpu",
            }),
            (1.0, {
                "type": "progress", "phase": "cache", "current": 5,
                "total": 10, "message": "cache 5/10",
            }),
            (2.0, {
                "type": "cache", "phase": "cache", "current": 10,
                "total": 10, "message": "cache built",
            }),
            (10.0, {
                "type": "epoch", "phase": "train", "current": 1, "total": 120,
                "loss": 0.5, "lr": 0.001, "message": "epoch 1 loss 0.5000",
            }),
            (20.0, {
                "type": "epoch", "phase": "train", "current": 2, "total": 120,
                "loss": 0.25, "lr": 0.0005, "message": "epoch 2 loss 0.2500",
            }),
            (21.0, {
                "type": "validation", "phase": "validation", "current": 2,
                "total": 120, "median_px": 3.5, "p95_px": 6.0,
                "max_px": 9.0, "best_px": 3.5,
                "message": "validation median 3.50 px",
            }),
        ]
        for now, event in events:
            update_dashboard_state(state, event, now)
        return state

    def test_parse_event_tolerates_noise(self):
        event = parse_event('{"type": "epoch", "current": 1}\n')
        self.assertEqual(event["type"], "epoch")
        self.assertIsNone(parse_event("not json"))
        self.assertIsNone(parse_event(""))
        self.assertIsNone(parse_event('{"current": 1}'))

    def test_update_state_tracks_progress_metrics_best_eta_and_logs(self):
        state = self._state()
        self.assertEqual(state["phase"], "validation")
        self.assertEqual(state["model"], "heatmap")
        self.assertEqual(state["cache_current"], 10)
        self.assertEqual(state["epoch_current"], 2)
        self.assertEqual(state["epoch_total"], 120)
        self.assertAlmostEqual(state["train_loss"], 0.25)
        self.assertAlmostEqual(state["val_metric"], 3.5)
        self.assertEqual(state["val_metric_label"], "median px")
        self.assertAlmostEqual(state["best_value"], 3.5)
        self.assertEqual(state["elapsed_seconds"], 21.0)
        # 11s spent for epoch 2 of 120 -> 11 * 118 / 2 = 649s remaining.
        self.assertAlmostEqual(state["eta_seconds"], 649.0)
        self.assertIn("epoch 2 loss 0.2500", state["recent"])
        self.assertIn("validation median 3.50 px", state["recent"])
        self.assertFalse(state["done"])

    def test_render_shows_phase_progress_metrics_eta_and_recent_lines(self):
        text = render_dashboard(self._state(), width=100)
        self.assertIn("phase: validation", text)
        self.assertIn("epoch 2/120", text)
        self.assertIn("train loss 0.25", text)
        self.assertIn("validation median px 3.5", text)
        self.assertIn("best median px 3.5", text)
        self.assertIn("elapsed", text)
        self.assertIn("eta", text)
        self.assertNotIn("eta --:--:--", text)
        self.assertIn("recent:", text)
        self.assertIn("epoch 2 loss 0.2500", text)
        self.assertIn("status: running", text)

    def test_done_event_is_rendered_and_missing_fields_are_tolerated(self):
        state = self._state()
        update_dashboard_state(
            state,
            {"type": "done", "phase": "done", "status": "completed"},
            22.0,
        )
        self.assertTrue(state["done"])
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["eta_seconds"], 0.0)
        text = render_dashboard(state)
        self.assertIn("status: completed", text)
        self.assertIn("done (completed)", text)

        sparse = new_dashboard_state()
        update_dashboard_state(sparse, {"type": "epoch"}, 5.0)
        text = render_dashboard(sparse)
        self.assertIn("phase: train", text)
        self.assertIn("waiting for events", text)

    def test_validation_without_best_px_keeps_a_better_recorded_best(self):
        state = new_dashboard_state()
        update_dashboard_state(
            state,
            {
                "type": "validation", "phase": "validation", "current": 1,
                "total": 10, "median_px": 2.5, "best_px": 2.5,
            },
            1.0,
        )
        # A later event omits best_px; its worse median must not replace 2.5.
        update_dashboard_state(
            state,
            {
                "type": "validation", "phase": "validation", "current": 2,
                "total": 10, "median_px": 9.0,
            },
            2.0,
        )
        self.assertAlmostEqual(state["best_value"], 2.5)
        self.assertEqual(state["best_label"], "median px")

        # When no best has been recorded yet, the median is the fallback.
        fresh = new_dashboard_state()
        update_dashboard_state(
            fresh,
            {
                "type": "validation", "phase": "validation",
                "median_px": 4.25,
            },
            1.0,
        )
        self.assertAlmostEqual(fresh["best_value"], 4.25)

    def test_train_phase_hides_completed_cache_and_feature_progress(self):
        state = new_dashboard_state()
        update_dashboard_state(
            state,
            {"type": "start", "phase": "start", "epochs": 10},
            0.0,
        )
        update_dashboard_state(
            state,
            {"type": "cache", "phase": "cache", "current": 10, "total": 10},
            1.0,
        )
        self.assertIn("100.0%", render_dashboard(state, width=100))

        update_dashboard_state(
            state, {"type": "phase", "phase": "train"}, 2.0
        )
        text = render_dashboard(state, width=100)
        self.assertIn("phase: train", text)
        self.assertNotIn("100.0%", text)
        # The completed cache is still useful as a static summary line.
        self.assertIn("cache: 10/10 frames", text)

        features = new_dashboard_state()
        update_dashboard_state(
            features,
            {"type": "features", "phase": "features", "current": 5, "total": 5},
            0.0,
        )
        update_dashboard_state(
            features, {"type": "phase", "phase": "train"}, 1.0
        )
        self.assertNotIn("100.0%", render_dashboard(features, width=100))


class _FakeHandle(TrainingJobHandle):
    def __init__(self, events=(), *, done_after_stop=True, running=True):
        self.run_dir = os.path.join(tempfile.gettempdir(), "fake-run")
        self.command = []
        self.queue = list(events)
        self.done_after_stop = done_after_stop
        self._running = running
        self.stop_calls = 0
        self.detach_calls = 0
        self.started = False

    def start(self):
        self.started = True

    def events(self):
        pending = list(self.queue)
        self.queue.clear()
        return pending

    def running(self):
        return self._running

    def poll(self):
        return None if self._running else 0

    def stop(self):
        self.stop_calls += 1
        if self.done_after_stop:
            self.queue.append(
                {
                    "type": "done", "phase": "done", "status": "stopped",
                    "message": "done (stopped)",
                }
            )
            self._running = False

    def detach(self):
        self.detach_calls += 1


class DashboardLoopTest(unittest.TestCase):
    def test_done_event_exits_zero(self):
        handle = _FakeHandle(
            [{"type": "done", "phase": "done", "status": "completed"}],
            running=False,
        )
        output = StringIO()
        result = run_dashboard(
            handle, key_source=iter([]), output=output, clock=lambda: 0.0
        )
        self.assertTrue(handle.started)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.status, "completed")
        self.assertFalse(result.detached)
        self.assertIn("status: completed", output.getvalue())
        # Redirected (non-TTY) output must never get an ANSI clear/redraw.
        self.assertNotIn("\x1b[", output.getvalue())

    def test_s_requests_stop_and_keeps_watching_until_done(self):
        handle = _FakeHandle([])
        output = StringIO()
        result = run_dashboard(
            handle, key_source=iter(["s"]), output=output,
            clock=lambda: 0.0,
        )
        self.assertEqual(handle.stop_calls, 1)
        self.assertEqual(handle.detach_calls, 0)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.status, "stopped")

    def test_q_detaches_and_leaves_the_job_running(self):
        handle = _FakeHandle([])
        output = StringIO()
        result = run_dashboard(
            handle, key_source=iter(["q"]), output=output,
            clock=lambda: 0.0,
        )
        self.assertEqual(handle.detach_calls, 1)
        self.assertTrue(handle.running())
        self.assertTrue(result.detached)
        self.assertEqual(result.exit_code, 0)

    def test_enter_refreshes_without_stopping(self):
        handle = _FakeHandle([])
        output = StringIO()
        result = run_dashboard(
            handle, key_source=iter(["\n", "q"]), output=output,
            clock=lambda: 0.0,
        )
        self.assertEqual(handle.stop_calls, 0)
        self.assertTrue(result.detached)
        self.assertGreaterEqual(output.getvalue().count("fish-landmarks train"), 3)

    def test_exhausted_keys_detach_a_running_job(self):
        handle = _FakeHandle([])
        result = run_dashboard(
            handle, key_source=iter([]), output=StringIO(),
            clock=lambda: 0.0,
        )
        self.assertTrue(result.detached)
        self.assertEqual(handle.detach_calls, 1)


class GuidedFlowTest(_Base):
    def test_guided_train_starts_fake_job_and_reports_completion(self):
        data = make_dataset(self.root)
        answers = iter(["", "", "", "", "", "", ""])

        def fake_input(_prompt):
            return next(answers)

        created = {}

        def factory(command, run_dir=None):
            created["command"] = command
            created["run_dir"] = run_dir
            return _FakeHandle(
                [{"type": "done", "phase": "done", "status": "completed"}],
                running=False,
            )

        output = StringIO()
        from fish_landmarks.tui import guided_train

        rc = guided_train(
            _initial(data=str(data)),
            job_factory=factory,
            input_fn=fake_input,
            output=output,
            key_source=iter([]),
            clock=lambda: 0.0,
        )
        self.assertEqual(rc, 0)
        text = output.getvalue()
        self.assertIn("frames: train 1, validation 1", text)
        self.assertIn("started training in", text)
        self.assertIn("training completed", text)
        self.assertEqual(created["run_dir"], os.path.join("runs", "heatmap_s"))
        self.assertIn("--data", created["command"])
        self.assertIn(str(data), created["command"])

    def test_guided_train_can_finetune_from_existing_checkpoint(self):
        data = make_dataset(self.root)
        checkpoint = self.root / "existing.pt"
        checkpoint.write_bytes(b"checkpoint")
        answers = iter(["", "", str(checkpoint), "", "", "", ""])
        created = {}

        def fake_input(_prompt):
            return next(answers)

        def factory(command, run_dir=None):
            created["command"] = command
            return _FakeHandle(
                [{"type": "done", "phase": "done", "status": "completed"}],
                running=False,
            )

        output = StringIO()
        from fish_landmarks.tui import guided_train

        rc = guided_train(
            _initial(data=str(data)),
            job_factory=factory,
            input_fn=fake_input,
            output=output,
            key_source=iter([]),
            clock=lambda: 0.0,
        )
        self.assertEqual(rc, 0)
        command = created["command"]
        self.assertIn("--finetune", command)
        self.assertEqual(
            command[command.index("--finetune") + 1], str(checkpoint)
        )
        self.assertIn(f"fine-tune from: {checkpoint}", output.getvalue())

    def test_guided_train_failure_reports_the_log_outside_run_dir(self):
        data = make_dataset(self.root)
        answers = iter(["", "", "", "", "", "", ""])
        log_path = os.path.join(str(self.root), "heatmap_s.run_output.log")

        def fake_input(_prompt):
            return next(answers)

        def factory(_command, run_dir=None):
            handle = _FakeHandle([], running=False)
            handle.log_path = log_path
            return handle

        output = StringIO()
        from fish_landmarks.tui import guided_train

        rc = guided_train(
            _initial(data=str(data)),
            job_factory=factory,
            input_fn=fake_input,
            output=output,
            key_source=iter([]),
            clock=lambda: 0.0,
        )
        self.assertEqual(rc, 1)
        text = output.getvalue()
        self.assertIn(log_path, text)
        self.assertNotIn(
            os.path.join("runs", "heatmap_s", "run_output.log"), text
        )


class SubprocessLifecycleTest(_Base):
    def test_child_runner_owns_run_dir_and_log_is_a_sibling(self):
        child_run_dir = "runs/fresh"
        script = (
            "import sys\n"
            "from fish_landmarks.training.jobs import JobRunner, RunDirError\n"
            "try:\n"
            f"    runner = JobRunner({child_run_dir!r})\n"
            "except RunDirError as exc:\n"
            "    print('RUN_DIR_ERROR:', exc, file=sys.stderr)\n"
            "    raise SystemExit(3)\n"
            "runner.phase('start')\n"
            "runner.emit('start', epochs=2)\n"
            "runner.phase('done')\n"
            "runner.done('completed')\n"
            "runner.close()\n"
            "print('child finished')\n"
        )
        job = SubprocessTrainingJob(
            [sys.executable, "-c", script],
            run_dir=child_run_dir,
            cwd=self.root,
        )
        # Relative --out is resolved against the child's cwd, so parent and
        # child address exactly the same directory.
        self.assertEqual(
            job.run_dir, os.path.join(str(self.root), "runs", "fresh")
        )
        self.assertEqual(
            job.log_path, job.run_dir + ".run_output.log"
        )
        job.start()
        try:
            self.assertEqual(job.wait(timeout=30), 0)
            events = list(job.events())
        finally:
            job.detach()

        self.assertEqual(events[0]["type"], "start")
        self.assertEqual(events[-1]["type"], "done")
        self.assertTrue(os.path.isfile(job.log_path))
        self.assertGreater(os.path.getsize(job.log_path), 0)
        self.assertEqual(
            os.path.dirname(job.log_path),
            os.path.join(str(self.root), "runs"),
        )
        # JobRunner must see an empty directory: no log file inside it.
        self.assertFalse(
            os.path.exists(os.path.join(job.run_dir, "run_output.log"))
        )

    def test_env_merges_inherited_values_and_default_log_stays_outside(self):
        with mock.patch.dict(
            os.environ, {"FISH_TUI_PARENT": "inherited"}, clear=False
        ):
            job = SubprocessTrainingJob(
                ["true"],
                run_dir=self.root / "run",
                env={"FISH_TUI_CHILD": "explicit"},
            )
        self.assertEqual(job.env["FISH_TUI_PARENT"], "inherited")
        self.assertEqual(job.env["FISH_TUI_CHILD"], "explicit")
        self.assertIn("PATH", job.env)
        self.assertEqual(
            job.log_path,
            os.path.join(str(self.root), "run") + ".run_output.log",
        )

    def test_detach_is_non_blocking_and_reaps_the_finished_child(self):
        job = SubprocessTrainingJob(
            [sys.executable, "-c", "import time; time.sleep(0.6)"],
            run_dir=self.root / "reap",
        )
        job.start()
        started = time.monotonic()
        job.detach()
        self.assertLess(time.monotonic() - started, 1.0)
        reaper = job._reaper
        self.assertIsNotNone(reaper)
        reaper.join(timeout=15)
        self.assertFalse(reaper.is_alive())
        self.assertIsNotNone(job.returncode)


class CommandTest(unittest.TestCase):
    def test_command_prefix_and_only_provided_flags(self):
        args = _initial(
            data="data/ds", model="heatmap", view="s", epochs=2, loss="mse",
            out="runs/x", pretrained="timm", cache_dir="cache/x",
            device="cpu", workers=0, overwrite=True,
            label_audit="audit/label_audit.csv",
        )
        command = build_train_command(args)
        self.assertEqual(
            command[:4], [sys.executable, "-m", "fish_landmarks", "train"]
        )
        pairs = {
            command[index]: command[index + 1]
            for index in range(4, len(command) - 1, 2)
            if command[index].startswith("--")
            and not command[index + 1].startswith("--")
        }
        self.assertEqual(pairs["--data"], "data/ds")
        self.assertEqual(pairs["--model"], "heatmap")
        self.assertEqual(pairs["--view"], "s")
        self.assertEqual(pairs["--epochs"], "2")
        self.assertEqual(pairs["--loss"], "mse")
        self.assertEqual(pairs["--out"], "runs/x")
        self.assertEqual(pairs["--pretrained"], "timm")
        self.assertEqual(pairs["--cache-dir"], "cache/x")
        self.assertEqual(pairs["--device"], "cpu")
        self.assertEqual(pairs["--workers"], "0")
        self.assertEqual(pairs["--label-audit"], "audit/label_audit.csv")
        self.assertIn("--overwrite", command)
        self.assertNotIn("--no-val", command)

    def test_classifier_command_omits_view(self):
        args = _initial(
            data="d", model="classifier", view=None, epochs=4, loss="bce",
            out="r",
        )
        command = build_train_command(args)
        self.assertNotIn("--view", command)
        self.assertIn("--loss", command)

    def test_finetune_flag_is_forwarded_only_when_set(self):
        args = _initial(
            data="d", model="heatmap", view="s", epochs=1, loss="mse",
            out="r",
        )
        self.assertNotIn("--finetune", build_train_command(args))
        args.finetune = "weights/base.pt"
        command = build_train_command(args)
        self.assertEqual(
            command[command.index("--finetune") + 1], "weights/base.pt"
        )


class CliDispatchTest(_Base):
    def test_fully_specified_non_tty_runs_in_process_without_prompts(self):
        argv = [
            "train", "--data", "d", "--model", "heatmap", "--view", "s",
            "--epochs", "1", "--loss", "mse", "--out", "r",
        ]
        with mock.patch(
            "fish_landmarks.training.cli._is_interactive", return_value=False
        ), mock.patch(
            "fish_landmarks.training.cli._heatmap_train"
        ) as fake_train, mock.patch(
            "fish_landmarks.tui.guided_train"
        ) as guided:
            rc = main(argv)
        self.assertEqual(rc, 0)
        fake_train.assert_called_once()
        guided.assert_not_called()

    def test_missing_arguments_on_non_tty_exit_two_and_list_what_is_missing(self):
        stderr = StringIO()
        with mock.patch(
            "fish_landmarks.training.cli._is_interactive", return_value=False
        ), mock.patch(
            "fish_landmarks.training.cli._heatmap_train"
        ) as fake_train, redirect_stderr(stderr):
            rc = main(["train", "--data", "d", "--model", "heatmap",
                       "--out", "r"])
        self.assertEqual(rc, 2)
        fake_train.assert_not_called()
        self.assertIn("--view", stderr.getvalue())

        stderr = StringIO()
        with mock.patch(
            "fish_landmarks.training.cli._is_interactive", return_value=False
        ), redirect_stderr(stderr):
            rc = main(["train"])
        self.assertEqual(rc, 2)
        message = stderr.getvalue()
        for flag in ("--data", "--model", "--out"):
            self.assertIn(flag, message)

    def test_missing_arguments_on_tty_start_the_guided_flow(self):
        with mock.patch(
            "fish_landmarks.training.cli._is_interactive", return_value=True
        ), mock.patch(
            "fish_landmarks.tui.guided_train", return_value=0
        ) as guided:
            rc = main(["train", "--data", "d", "--model", "heatmap",
                       "--out", "r"])
        self.assertEqual(rc, 0)
        guided.assert_called_once()

    def test_finetune_option_is_parsed_for_direct_runs(self):
        argv = [
            "train", "--data", "d", "--model", "heatmap", "--view", "s",
            "--epochs", "1", "--loss", "mse", "--out", "r",
            "--finetune", "weights/base.pt",
        ]
        with mock.patch(
            "fish_landmarks.training.cli._is_interactive", return_value=False
        ), mock.patch(
            "fish_landmarks.training.cli._heatmap_train"
        ) as fake_train:
            rc = main(argv)
        self.assertEqual(rc, 0)
        args = fake_train.call_args.args[0]
        self.assertEqual(args.finetune, "weights/base.pt")


if __name__ == "__main__":
    unittest.main()
