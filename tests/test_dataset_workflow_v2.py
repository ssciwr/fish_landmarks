"""Tests for the simplified schema-v2 dataset review workflow.

Synthetic LIF metadata, a fake image loader and a stdlib HTTP client keep the
suite free of real LIF decoding, model weights, PIL source images and GPUs.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

from fish_landmarks.cli import main
from fish_landmarks.dataset import (
    DatasetError,
    DatasetStore,
    MIRROR_AXIS_HORIZONTAL,
    MIRROR_AXIS_VERTICAL,
    add_source,
    create_dataset_review_server,
    effective_keys,
    format_flags,
    format_summary,
    pending_review_frames,
    repair_mirror,
    review_counts,
    score_mirror_registration,
    set_checked,
    set_mirror_flag,
)
from fish_landmarks.dataset.mirror import (
    MIRROR_SCORES,
    MIRROR_SOURCE,
    MIRROR_SUSPECT,
    REGISTRATION_WEAK,
)
from fish_landmarks.dataset.primitives import (
    LifFrameMeta,
    parse_fish_stage,
    parse_view,
)
from fish_landmarks.dataset.qc import run_qc
from fish_landmarks.dataset.review_state import (
    applied_mirror_axes,
    pending_mirror_axes,
)
from fish_landmarks.dataset.store import FLAG_COLUMNS, REVIEW_COLUMNS
from fish_landmarks.training.source import resolve_training_data

WIDTH = 200
HEIGHT = 120


def _meta(index: int, name: str, *, width: int = WIDTH, height: int = HEIGHT) -> LifFrameMeta:
    fish_id, stage = parse_fish_stage(name)
    return LifFrameMeta(
        frame_index=index,
        frame_name=name,
        view=parse_view(name),
        fish_id=fish_id,
        stage=stage,
        width=width,
        height=height,
        z=1,
        scale_x=1.0,
        scale_y=1.0,
        channels=["Blue", "Green", "Red"],
        batch="2",
    )


def _points(n: int = 14, *, x0: float = 30.0, y0: float = 20.0,
            dx: float = 4.0, dy: float = 5.0):
    return [(x0 + i * dx, y0 + i * dy) for i in range(n)]


def _mirror_points(n: int = 14):
    return [(WIDTH - x, y) for x, y in _points(n)]


def _blank_loader(*_args, **_kwargs):
    return None


def _support_image() -> np.ndarray:
    """A blank background whose support mask is empty."""
    return np.full((HEIGHT, WIDTH, 3), 200, dtype=np.uint8)


def _left_specimen_image() -> np.ndarray:
    image = _support_image()
    image[8:100, 20:72] = (10, 10, 200)
    return image


class WorkflowBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "dataset"
        self.images: dict[tuple[str, str], np.ndarray] = {}

    def tearDown(self):
        self._tmp.cleanup()

    def _lif(self, name: str = "fake.lif", content: bytes = b"fake lif bytes") -> Path:
        path = self.root / "Batch2" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def _csv(self, groups, name: str = "Batch2_frontal.csv") -> Path:
        path = self.root / name
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Label", "x", "y"])
            for label, points in groups.items():
                for x, y in points:
                    writer.writerow([label, f"{x:.6f}", f"{y:.6f}"])
        return path

    def _loader(self, source_lif, frame_name, projection=None, flip_x=False):
        return self.images.get((str(source_lif), str(frame_name)), _support_image())

    def _add(self, store, *, names, groups=None, images=None, lif_name="fake.lif",
             csv_name="Batch2_frontal.csv", loader=None, lif_content=None,
             **kwargs):
        lif = self._lif(
            lif_name,
            content=lif_content if lif_content is not None else f"fake {lif_name}".encode(),
        )
        metas = [_meta(index, name) for index, name in enumerate(names)]
        if groups is None:
            groups = {name: _points(14) for name in names}
        for name in names:
            if images and name in images:
                self.images[(str(lif), name)] = images[name]
        csv_path = self._csv(groups, csv_name)
        result = add_source(
            store,
            lif,
            csv_path,
            metadata=metas,
            val_fraction=0.0,
            image_loader=loader or self._loader,
            **kwargs,
        )
        keys = [f"{lif}#{index:04d}" for index in range(len(names))]
        return result, lif, csv_path, keys

    def _open(self):
        return DatasetStore.open(self.data, create=True)

    def _reload(self):
        return DatasetStore.open(self.data)

    def _one_frame(self):
        store = self._open()
        result, lif, csv_path, keys = self._add(
            store, names=["fishA_1dph_1_f"]
        )
        return store, keys[0], lif, csv_path


class SchemaTest(WorkflowBase):
    def test_schema_v2_files_and_columns(self):
        store = self._open()
        names = {path.name for path in self.data.iterdir()}
        self.assertIn("review.csv", names)
        self.assertNotIn("decisions.csv", names)
        self.assertEqual(store.metadata["schema_version"], 2)
        self.assertEqual(
            REVIEW_COLUMNS,
            [
                "frame_key", "checked", "checked_at", "mirror_vertical",
                "mirror_horizontal", "mirror_vertical_applied",
                "mirror_horizontal_applied",
            ],
        )
        self.assertEqual(
            FLAG_COLUMNS,
            [
                "finding_id", "frame_key", "landmark_index", "code", "value",
                "threshold", "source", "needs_review", "evidence", "created_at",
            ],
        )

    def test_old_schema_is_refused_explicitly_without_migration(self):
        directory = self.root / "old_dataset"
        directory.mkdir()
        (directory / "metadata.json").write_text(
            json.dumps({"schema_version": 1, "counts": {}}), encoding="utf-8"
        )
        with self.assertRaises(DatasetError) as caught:
            DatasetStore.open(directory)
        message = str(caught.exception)
        self.assertIn("unsupported dataset schema version 1", message)
        self.assertIn("Re-add the sources", message)


class AddAndFindingsTest(WorkflowBase):
    def test_add_always_runs_qc_and_writes_findings_without_tiers(self):
        store = self._open()
        result, _lif, _csv, keys = self._add(
            store,
            names=["fishA_1dph_1_f"],
            loader=lambda *_a, **_k: _support_image(),
        )
        self.assertGreater(result.n_flags, 0)
        qc_flags = [row for row in store.flags if row["source"] == "qc"]
        self.assertTrue(qc_flags)
        row = qc_flags[0]
        self.assertEqual(set(row), set(FLAG_COLUMNS))
        self.assertNotIn("tier", row)
        self.assertNotIn("severity", row)
        self.assertNotIn("recommended_action", row)
        self.assertEqual(row["needs_review"], "1")
        self.assertTrue(all(r["needs_review"] == "1" for r in qc_flags))
        # Blank image produces registration_weak, which triggers review.
        mirror_rows = [r for r in store.flags if r["source"] == MIRROR_SOURCE]
        weak = [r for r in mirror_rows if r["code"] == REGISTRATION_WEAK]
        self.assertTrue(weak)
        self.assertTrue(all(r["needs_review"] == "1" for r in weak))

    def test_structural_failure_is_auto_excluded_and_flagged_for_review(self):
        store = self._open()
        _result, _lif, _csv, keys = self._add(
            store,
            names=["fishA_1dph_1_f", "fishB_1dph_1_f"],
            groups={
                "fishA_1dph_1_f": _points(14),
                "fishB_1dph_1_f": _points(9),  # frontal needs 14 -> wrong_count
            },
            loader=_blank_loader,
        )
        bad = keys[1]
        self.assertEqual(store.frames[bad]["status"], "wrong_count")
        self.assertTrue(store.is_excluded(bad))
        structural = [
            row for row in store.flags
            if row["frame_key"] == bad and row["source"] == "structural"
        ]
        self.assertEqual(len(structural), 1)
        self.assertEqual(structural[0]["code"], "wrong_count")
        self.assertEqual(structural[0]["needs_review"], "1")

    def test_mirror_findings_review_trigger_flags(self):
        store = self._open()
        # Specimen on the left, labels mirrored to the right -> suspect.
        self._add(
            store,
            names=["fishA_1dph_1_f"],
            groups={"fishA_1dph_1_f": _mirror_points(14)},
            images={"fishA_1dph_1_f": _left_specimen_image()},
        )
        mirror = [r for r in store.flags if r["source"] == MIRROR_SOURCE]
        by_code = {}
        for row in mirror:
            by_code.setdefault(row["code"], []).append(row)
        self.assertIn(MIRROR_SUSPECT, by_code)
        self.assertTrue(all(r["needs_review"] == "1" for r in by_code[MIRROR_SUSPECT]))
        self.assertTrue(all(r["needs_review"] == "0" for r in by_code[MIRROR_SCORES]))
        self.assertNotIn("source_mirror_suspect", by_code)

    def test_checked_preserved_on_unchanged_readd_and_reopened_on_change(self):
        store = self._open()
        _result, lif, csv_path, keys = self._add(
            store, names=["fishA_1dph_1_f"], loader=_blank_loader
        )
        key = keys[0]
        set_checked(store, key, True)
        self.assertTrue(store.review[key]["checked"] == "1")
        # Unchanged re-add keeps checked.
        self._add(
            store, names=["fishA_1dph_1_f"], loader=_blank_loader
        )
        reloaded = self._reload()
        self.assertEqual(reloaded.review[key]["checked"], "1")
        # Changed evidence (wrong count -> new structural finding id) reopens.
        self._add(
            store,
            names=["fishA_1dph_1_f"],
            groups={"fishA_1dph_1_f": _points(9)},
            loader=_blank_loader,
        )
        reloaded = self._reload()
        self.assertEqual(reloaded.review[key]["checked"], "0")
        self.assertEqual(reloaded.frames[key]["status"], "wrong_count")

    def test_checked_does_not_affect_training_inclusion(self):
        store = self._open()
        _result, _lif, _csv, keys = self._add(
            store, names=["fishA_1dph_1_f"], loader=_blank_loader
        )
        key = keys[0]
        set_checked(store, key, True)
        data = resolve_training_data(str(self.data))
        self.assertIn(key, [item["frame_key"] for item in data.items("f")])
        self.assertTrue(f"{key}" in effective_keys(store) or not store.is_excluded(key))


class ReviewQueueTest(WorkflowBase):
    def test_queue_defaults_and_show_excluded_order(self):
        store = self._open()
        _result, _lif, _csv, keys = self._add(
            store,
            names=[
                "fishA_1dph_1_f",  # valid, manually excluded -> stays visible
                "fishB_1dph_1_f",  # valid, checked -> skipped
                "fishC_1dph_1_f",  # wrong_count -> auto-excluded, appended
            ],
            groups={
                "fishA_1dph_1_f": _points(14),
                "fishB_1dph_1_f": _points(14),
                "fishC_1dph_1_f": _points(9),
            },
            loader=_blank_loader,
        )
        manual, checked, auto = keys
        set_checked(store, checked, True)
        # Exclude manually (non-automatic) -> remains pending.
        from fish_landmarks.dataset import exclude_frames, include_frames
        exclude_frames(store, [manual], "manual note", source="review")
        self.assertEqual(
            pending_review_frames(store), [manual]
        )
        self.assertEqual(
            pending_review_frames(store, include_auto_excluded=True),
            [manual, auto],
        )
        counts = review_counts(store)
        self.assertEqual(counts["flagged_frames"], 3)
        self.assertEqual(counts["checked_frames"], 1)
        self.assertEqual(counts["pending_frames"], 1)
        self.assertEqual(counts["pending_frames_with_auto"], 2)

    def test_checked_frame_not_shown_even_with_auto_flag(self):
        store = self._open()
        _result, _lif, _csv, keys = self._add(
            store,
            names=["fishA_1dph_1_f"],
            groups={"fishA_1dph_1_f": _points(9)},
            loader=_blank_loader,
        )
        key = keys[0]
        self.assertTrue(store.is_excluded(key))
        self.assertEqual(pending_review_frames(store, include_auto_excluded=True), [key])
        set_checked(store, key, True)
        self.assertEqual(pending_review_frames(store, include_auto_excluded=True), [])


class ReviewServerTest(WorkflowBase):
    def setUp(self):
        super().setUp()
        self._httpd = None
        self._thread = None

    def tearDown(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5)
        super().tearDown()

    def _start(self, *, show_excluded=False):
        self._httpd, self.session = create_dataset_review_server(
            self.data,
            port=0,
            image_loader=lambda *_a, **_k: _support_image(),
            show_excluded=show_excluded,
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._httpd.server_port}"

    def _get(self, path):
        with urllib.request.urlopen(self.url + path) as res:
            return res.status, res.read()

    def _json(self, path):
        status, body = self._get(path)
        return status, json.loads(body)

    def _post(self, path, payload):
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_queue_html_checked_mirror_and_exclude_flow(self):
        store = self._open()
        _result, _lif, _csv, keys = self._add(
            store, names=["fishA_1dph_1_f", "fishB_1dph_1_f"], loader=_blank_loader
        )
        key, other = keys
        self._start()
        status, html = self._get("/")
        self.assertEqual(status, 200)
        html = html.decode()
        self.assertIn("Mark checked", html)
        self.assertIn("Mirror vertical", html)
        self.assertNotIn("Accept exclude", html)
        self.assertNotIn("Decline", html)

        status, queue = self._json("/api/queue")
        self.assertEqual([item["frame_key"] for item in queue["items"]], [key, other])
        item = queue["items"][0]
        self.assertFalse(item["mirror_vertical"])
        self.assertFalse(item["mirror_vertical_applied"])

        # Mark mirror flags without changing coordinates.
        x_before = [r["x"] for r in store.landmarks if r["frame_key"] == key]
        status, body = self._post(
            "/api/mirror",
            {"frame_key": key, "axis": "vertical", "value": True},
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["mirror_vertical"])
        status, body = self._post(
            "/api/mirror",
            {"frame_key": key, "axis": "horizontal", "value": True},
        )
        self.assertEqual(status, 200)
        reloaded = self._reload()
        self.assertEqual(
            [r["x"] for r in reloaded.landmarks if r["frame_key"] == key],
            x_before,
        )
        self.assertEqual(
            pending_mirror_axes(reloaded, key),
            {MIRROR_AXIS_VERTICAL, MIRROR_AXIS_HORIZONTAL},
        )

        # Exclude with optional reason, then include it again.
        status, body = self._post(
            "/api/exclude",
            {"frame_key": key, "action": "exclude", "reason": ""},
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["excluded"])
        status, body = self._post(
            "/api/exclude",
            {"frame_key": key, "action": "include"},
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["excluded"])

        # Mark checked -> frame disappears from queue.
        status, body = self._post(
            "/api/checked", {"frame_key": key, "checked": True}
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["checked"])
        status, queue = self._json("/api/queue")
        self.assertEqual([item["frame_key"] for item in queue["items"]], [other])

    def test_include_auto_excluded_requires_forced_confirmation(self):
        store = self._open()
        _result, _lif, _csv, keys = self._add(
            store,
            names=["fishA_1dph_1_f"],
            groups={"fishA_1dph_1_f": _points(9)},
            loader=_blank_loader,
        )
        key = keys[0]
        self._start(show_excluded=True)
        status, queue = self._json("/api/queue")
        self.assertEqual([i["frame_key"] for i in queue["items"]], [key])
        status, body = self._post(
            "/api/exclude", {"frame_key": key, "action": "include"}
        )
        self.assertEqual(status, 409)
        self.assertTrue(body["requires_force"])
        status, body = self._post(
            "/api/exclude",
            {"frame_key": key, "action": "include", "force": True},
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["excluded"])

    def test_queue_hides_and_appends_auto_excluded_with_option(self):
        store = self._open()
        _result, _lif, _csv, keys = self._add(
            store,
            names=["fishA_1dph_1_f", "fishB_1dph_1_f"],
            groups={
                "fishA_1dph_1_f": _points(14),
                "fishB_1dph_1_f": _points(9),
            },
            loader=_blank_loader,
        )
        good, bad = keys
        self._start(show_excluded=False)
        _status, queue = self._json("/api/queue")
        self.assertEqual([i["frame_key"] for i in queue["items"]], [good])
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)
        self._httpd = None
        self._start(show_excluded=True)
        _status, queue = self._json("/api/queue")
        self.assertEqual([i["frame_key"] for i in queue["items"]], [good, bad])

    def test_reopened_review_shows_applied_mirror_state_locked(self):
        store, key, _lif, _csv = self._one_frame()
        set_mirror_flag(store, key, MIRROR_AXIS_VERTICAL, True)
        set_mirror_flag(store, key, MIRROR_AXIS_HORIZONTAL, True)
        result = repair_mirror(store)
        self.assertEqual(result.repaired, [key])
        # New session (as after repair completes and review is reopened).
        self._start()
        _status, frame = self._json("/api/frame?key=" + urllib.parse.quote(key, safe=""))
        self.assertTrue(frame["mirror_vertical"])
        self.assertTrue(frame["mirror_horizontal"])
        self.assertTrue(frame["mirror_repair_applied"])
        self.assertTrue(frame["horizontal_mirror_repair_applied"])
        self.assertEqual(set(applied_mirror_axes(store, key)), {
            MIRROR_AXIS_VERTICAL, MIRROR_AXIS_HORIZONTAL
        })
        # Toggling an applied axis through the API stays locked on.
        status, body = self._post(
            "/api/mirror",
            {"frame_key": key, "axis": "vertical", "value": False},
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["locked"])
        self.assertTrue(body["mirror_vertical"])
        # Rendered image succeeds and endpoint returns JPEG bytes.
        status, image = self._get("/image?key=" + urllib.parse.quote(key, safe=""))
        self.assertEqual(status, 200)
        self.assertTrue(image.startswith(b"\xff\xd8"))


class RepairTest(WorkflowBase):
    def test_repair_applies_both_axes_marks_landmarks_and_is_idempotent(self):
        store = self._open()
        _result, _lif, _csv, keys = self._add(
            store,
            names=["fishA_1dph_1_f", "fishB_1dph_1_f"],
            loader=_blank_loader,
        )
        both, vertical_only = keys
        set_mirror_flag(store, both, MIRROR_AXIS_VERTICAL, True)
        set_mirror_flag(store, both, MIRROR_AXIS_HORIZONTAL, True)
        set_mirror_flag(store, vertical_only, MIRROR_AXIS_VERTICAL, True)
        before = {
            (r["frame_key"], r["landmark_index"]): dict(r)
            for r in store.landmarks
        }
        result = repair_mirror(store)
        self.assertEqual(sorted(result.repaired), sorted(keys))
        self.assertEqual(result.axes_applied[both], sorted([MIRROR_AXIS_VERTICAL, MIRROR_AXIS_HORIZONTAL]))
        reloaded = self._reload()
        for row in reloaded.landmarks:
            old = before[(row["frame_key"], row["landmark_index"])]
            self.assertEqual(row["x_csv"], old["x_csv"])
            self.assertEqual(row["y_csv"], old["y_csv"])
            if row["frame_key"] == both:
                self.assertAlmostEqual(float(row["x"]), WIDTH - float(old["x"]), places=5)
                self.assertAlmostEqual(float(row["y"]), HEIGHT - float(old["y"]), places=5)
                self.assertEqual(row["mirrored_vertical"], "1")
                self.assertEqual(row["mirrored_horizontal"], "1")
                self.assertIn("mirror_repair", row["transform"])
                self.assertIn("horizontal_mirror_repair", row["transform"])
            else:
                self.assertAlmostEqual(float(row["x"]), WIDTH - float(old["x"]), places=5)
                self.assertEqual(row["y"], old["y"])
                self.assertEqual(row["mirrored_vertical"], "1")
                self.assertEqual(row["mirrored_horizontal"], "0")
        self.assertEqual(reloaded.frames[both]["label_quality"], "mirrored_repaired")
        for key in keys:
            state = reloaded.review[key]
            self.assertEqual(state["mirror_vertical_applied"], "1")
        self.assertEqual(reloaded.review[both]["mirror_horizontal_applied"], "1")
        self.assertEqual(reloaded.review[vertical_only]["mirror_horizontal_applied"], "0")
        # Re-running changes nothing and reports already applied.
        x_after = [r["x"] for r in reloaded.landmarks]
        second = repair_mirror(reloaded)
        self.assertFalse(second.changed)
        self.assertEqual(sorted(second.already_applied), sorted(keys))
        self.assertEqual([r["x"] for r in reloaded.landmarks], x_after)

    def test_repair_frames_subset_only_applies_selected(self):
        store = self._open()
        _result, _life, _csv, keys = self._add(
            store, names=["fishA_1dph_1_f", "fishB_1dph_1_f"], loader=_blank_loader
        )
        first, second = keys
        set_mirror_flag(store, first, MIRROR_AXIS_VERTICAL, True)
        set_mirror_flag(store, second, MIRROR_AXIS_VERTICAL, True)
        result = repair_mirror(store, [first])
        self.assertEqual(result.repaired, [first])
        self.assertEqual(pending_mirror_axes(store, second), {MIRROR_AXIS_VERTICAL})
        self.assertEqual(pending_mirror_axes(store, first), set())

    def test_repair_no_flags_is_noop_and_provenance(self):
        store, key, _lif, _csv = self._one_frame()
        empty = repair_mirror(store)
        self.assertFalse(empty.changed)
        self.assertEqual(empty.unchanged, [])
        set_mirror_flag(store, key, MIRROR_AXIS_VERTICAL, True)
        result = repair_mirror(store)
        self.assertTrue(result.changed)
        path = self.data / "provenance.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        repair_events = [e for e in events if e.get("event") == "mirror_repair"]
        self.assertEqual(len(repair_events), 1)
        self.assertEqual(repair_events[0]["frames"], [key])
        self.assertEqual(repair_events[0]["axes"][key], [MIRROR_AXIS_VERTICAL])

    def test_readd_preserves_repaired_coordinates_and_markers(self):
        store, key, _lif, _csv = self._one_frame()
        # Need add_source params; redo via helper but reuse root files hard. Use
        # a fresh dataset for the re-add part.
        store2 = DatasetStore.open(self.root / "readd", create=True)
        _result, lif, csv_path, keys = self._add(
            store2, names=["fishA_1dph_1_f"], loader=_blank_loader
        )
        key2 = keys[0]
        set_mirror_flag(store2, key2, MIRROR_AXIS_VERTICAL, True)
        repair_mirror(store2)
        repaired = [dict(r) for r in store2.landmarks]
        add_source(
            store2,
            lif,
            csv_path,
            metadata=[_meta(0, "fishA_1dph_1_f")],
            val_fraction=0.0,
            image_loader=_blank_loader,
        )
        reloaded = self._reload() if False else DatasetStore.open(self.root / "readd")
        self.assertEqual(
            [r["x"] for r in reloaded.landmarks], [r["x"] for r in repaired]
        )
        self.assertTrue(all(r["mirrored_vertical"] == "1" for r in reloaded.landmarks))
        self.assertEqual(reloaded.review[key2]["mirror_vertical_applied"], "1")

    def test_cli_repair_reads_flags_and_show_flags_output(self):
        store, key, _lif, _csv = self._one_frame()
        set_mirror_flag(store, key, MIRROR_AXIS_VERTICAL, True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["dataset", "repair", "--data", str(self.data)])
        self.assertEqual(rc, 0)
        self.assertIn("mirrored: 1 frame(s)", out.getvalue())
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2):
            rc = main(["dataset", "repair", "--data", str(self.data)])
        self.assertEqual(rc, 0)
        self.assertIn("no pending mirror flags", out2.getvalue())
        reloaded = self._reload()
        self.assertEqual(applied_mirror_axes(reloaded, key), {MIRROR_AXIS_VERTICAL})


class CliSurfaceTest(WorkflowBase):
    def test_audit_command_is_removed(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main(["dataset", "audit", "--data", str(self.data), "--tier", "c"])
        self.assertNotEqual(caught.exception.code, 0)

    def test_review_show_excluded_option_reaches_runner(self):
        store = self._open()
        with mock.patch(
            "fish_landmarks.dataset.review.run_dataset_review", return_value=0
        ) as runner:
            rc = main(
                [
                    "dataset", "review", "--data", str(self.data),
                    "--port", "0", "--no-browser", "--show-excluded",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(runner.call_args.kwargs["show_excluded"], True)

    def test_add_review_and_show_excluded_options(self):
        lif = self._lif()
        csv_path = self._csv({"fishA_1dph_1_f": _points(14)})
        metadata = [_meta(0, "fishA_1dph_1_f")]
        with mock.patch(
            "fish_landmarks.dataset.add.read_lif_metadata", return_value=metadata
        ), mock.patch(
            "fish_landmarks.loader.load_frame_rgb", side_effect=RuntimeError("no image")
        ), mock.patch(
            "fish_landmarks.dataset.review.run_dataset_review", return_value=0
        ) as runner, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = main(
                [
                    "dataset", "add", "--data", str(self.data),
                    "--lif", str(lif), "--csv", str(csv_path),
                    "--val-fraction", "0", "--review", "--show-excluded",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(runner.call_args.kwargs["show_excluded"], True)

    def test_show_summary_and_flags_new_format(self):
        store, key, _lif, _csv = self._one_frame()
        summary = format_summary(store)
        self.assertIn("review:", summary)
        self.assertNotIn("tier", summary.lower())
        flags_text = format_flags(store)
        self.assertIn("need review", flags_text)
        self.assertNotIn("tier", flags_text.lower())
        self.assertIn(key, flags_text)


if __name__ == "__main__":
    unittest.main()
