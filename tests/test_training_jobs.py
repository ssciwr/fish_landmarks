"""Tests for the shared training job runner (ticket 08)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from fish_landmarks.training.jobs import (
    EVENTS_NAME,
    LOG_NAME,
    JobRunner,
    RunDirError,
    validate_artifact_name,
)


class JobRunnerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self._tmp.name, "run")

    def tearDown(self):
        self._tmp.cleanup()

    def _events(self):
        with open(os.path.join(self.out, EVENTS_NAME), encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def test_refuses_non_empty_output_without_overwrite(self):
        os.makedirs(self.out)
        user_file = os.path.join(self.out, "notes.txt")
        with open(user_file, "w", encoding="utf-8") as fh:
            fh.write("keep me\n")
        with self.assertRaises(RunDirError):
            JobRunner(self.out)
        self.assertTrue(os.path.exists(user_file))
        self.assertEqual(os.listdir(self.out), ["notes.txt"])

    def test_overwrite_removes_known_artifacts_and_keeps_user_files(self):
        os.makedirs(self.out)
        for name in (
            EVENTS_NAME, LOG_NAME, "run_config.json", "train_meta.json", "STOP"
        ):
            with open(os.path.join(self.out, name), "w", encoding="utf-8") as fh:
                fh.write("stale\n")
        user_file = os.path.join(self.out, "notes.txt")
        with open(user_file, "w", encoding="utf-8") as fh:
            fh.write("keep me\n")

        runner = JobRunner(self.out, overwrite=True)
        try:
            self.assertTrue(os.path.exists(user_file))
            self.assertFalse(os.path.exists(os.path.join(self.out, "STOP")))
            self.assertEqual(self._events(), [])
            self.assertEqual(os.path.getsize(os.path.join(self.out, LOG_NAME)), 0)
        finally:
            runner.close()

    def test_events_log_progress_metric_and_done(self):
        events = []
        runner = JobRunner(self.out, event_callback=events.append)
        try:
            runner.phase("cache")
            runner.progress(1, 4, message="frame 1")
            runner.metric("loss", 0.5)
            runner.emit("custom", value="x")
            runner.log("plain line")
            runner.done(status="completed", epochs=1)
        finally:
            runner.close()

        written = self._events()
        self.assertEqual(len(written), 4)
        for event in written:
            self.assertIn("ts", event)
            self.assertIn("type", event)
            self.assertIn("phase", event)
        self.assertEqual(written[0]["phase"], "cache")
        self.assertEqual(written[0]["current"], 1)
        self.assertEqual(written[0]["total"], 4)
        self.assertEqual(written[1]["type"], "metric")
        self.assertEqual(written[1]["name"], "loss")
        self.assertEqual(written[3]["type"], "done")
        self.assertEqual(written[3]["status"], "completed")
        self.assertEqual(len(events), 4)
        with open(os.path.join(self.out, LOG_NAME), encoding="utf-8") as fh:
            log = fh.read()
        self.assertIn("plain line", log)

    def test_stop_request_sets_flag_and_stop_file(self):
        runner = JobRunner(self.out)
        try:
            self.assertFalse(runner.stop_requested())
            runner.request_stop()
            self.assertTrue(runner.stop_requested())
            self.assertTrue(runner.stopped)
            self.assertTrue(os.path.exists(os.path.join(self.out, "STOP")))
        finally:
            runner.close()

        # A STOP file written by another process is honoured too.
        os.remove(os.path.join(self.out, "STOP"))
        second = JobRunner(os.path.join(self._tmp.name, "run2"))
        try:
            self.assertFalse(second.stop_requested())
            with open(os.path.join(self._tmp.name, "run2", "STOP"), "w") as fh:
                fh.write("stop\n")
            self.assertTrue(second.stop_requested())
        finally:
            second.close()

    def test_callback_errors_never_crash_the_run(self):
        def broken(_event):
            raise RuntimeError("subscriber failed")

        runner = JobRunner(self.out, event_callback=broken)
        try:
            runner.progress(1, 2, message="still here")
            runner.log("still logging")
            runner.done(status="stopped")
        finally:
            runner.close()

        written = self._events()
        self.assertEqual([event["type"] for event in written],
                         ["progress", "done"])
        with open(os.path.join(self.out, LOG_NAME), encoding="utf-8") as fh:
            self.assertIn("still logging", fh.read())

    def test_write_json_and_artifact_paths(self):
        runner = JobRunner(self.out)
        try:
            path = runner.write_json("run_config.json", {"a": 1})
            self.assertEqual(path, runner.artifact("run_config.json"))
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh), {"a": 1})
        finally:
            runner.close()

    def test_register_artifact_participates_in_overwrite_cleanup(self):
        os.makedirs(self.out)
        custom = os.path.join(self.out, "custom.pt")
        with open(custom, "w", encoding="utf-8") as fh:
            fh.write("stale\n")
        runner = JobRunner(self.out, overwrite=True)
        try:
            # The constructor only knows the fixed artifacts; registration
            # makes the chosen checkpoint removable too.
            self.assertTrue(os.path.exists(custom))
            path = runner.register_artifact("custom.pt")
            self.assertEqual(path, custom)
            self.assertFalse(os.path.exists(custom))
        finally:
            runner.close()

    def test_artifact_names_reject_path_escapes(self):
        for name in ("../escaped.pt", "/tmp/escaped.pt", "sub/model.pt", ".."):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    validate_artifact_name(name)
        self.assertEqual(validate_artifact_name("model.pt"), "model.pt")


if __name__ == "__main__":
    unittest.main()
