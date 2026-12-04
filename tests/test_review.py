"""Headless tests for the two-stage review flag, selections, export and server.

Run from the repo root with::

    .venv/bin/python -m unittest tests.test_review -v

These tests use synthetic stage-1 CSVs and an injected image loader; they do
not need the dataset or model weights.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from fish_landmarks import io as FIO
from fish_landmarks.ambiguity import (
    FishPrediction,
    FramePrediction,
    frame_signals,
)
from fish_landmarks.review import (
    ReviewSession,
    create_server,
    export_review_dir,
    load_stage1,
    read_selections,
    write_selections,
)

PRIOR = {
    "s": {
        "left": {"mean": [250.0, 500.0], "std": [70.0, 100.0]},
        "right": {"mean": [1300.0, 500.0], "std": [80.0, 100.0]},
        "side_median": 300.0,
    },
    "f": {
        "left": {"mean": [280.0, 510.0], "std": [120.0, 100.0]},
        "right": {"mean": [1220.0, 510.0], "std": [150.0, 100.0]},
        "side_median": 295.0,
    },
}

THRESHOLDS = {
    "threshold": 0.5,
    "margin_low": 0.10,
    "confidence_low": 0.50,
    "fish_score_low": 0.30,
    "prior_low": 0.02,
    "side_low": 0.8,
    "side_high": 1.2,
    "aspect_low": 0.5,
    "duplicate_iou": 0.8,
    "duplicate_center_frac": 0.30,
    "weights": {"margin": 1.0, "confidence": 1.0, "fish_score": 0.5,
                "prior": 1.0, "shape": 0.75, "duplicate": 1.0},
}


def _fish(fish_id, box, fish_score, mean_conf, n=3):
    points = np.array([[box[0] + 20 + i, box[1] + 20 + i] for i in range(n)],
                      dtype=np.float64)
    confidence = np.full(n, mean_conf, dtype=np.float64)
    return FishPrediction(fish_id=fish_id, box=box, points=points,
                          confidence=confidence, fish_score=fish_score)


def _frame(fish, status="ok", key="f.lif#0000", view="s"):
    return FramePrediction(frame_key=key, source_lif="f.lif",
                           frame_name="f_1_s", view=view, fish=fish,
                           status=status)


class AmbiguityTest(unittest.TestCase):
    def test_no_fish_is_always_ambiguous(self):
        signals = frame_signals(_frame([]), THRESHOLDS, prior=PRIOR)
        self.assertEqual(signals["risk"], 1.0)
        self.assertIn("no_fish", signals["reasons"])

    def test_confident_clear_margin_is_not_flagged(self):
        fish = [
            _fish(1, (120, 400, 420, 650), 0.95, 0.85),
            _fish(2, (100, 650, 400, 900), 0.90, 0.40),
        ]
        signals = frame_signals(_frame(fish), THRESHOLDS, prior=PRIOR)
        self.assertLess(signals["risk"], THRESHOLDS["threshold"])
        self.assertGreater(signals["margin"], 0.10)

    def test_small_margin_is_flagged(self):
        fish = [
            _fish(1, (120, 400, 420, 650), 0.95, 0.85),
            _fish(2, (100, 650, 400, 900), 0.95, 0.84),
        ]
        signals = frame_signals(_frame(fish), THRESHOLDS, prior=PRIOR)
        self.assertGreaterEqual(signals["risk"], THRESHOLDS["threshold"])
        self.assertIn("margin", signals["reasons"])

    def test_low_top1_confidence_is_flagged(self):
        fish = [
            _fish(1, (120, 400, 420, 650), 0.95, 0.20),
            _fish(2, (100, 650, 400, 900), 0.90, 0.10),
        ]
        signals = frame_signals(_frame(fish), THRESHOLDS, prior=PRIOR)
        self.assertIn("confidence", signals["reasons"])
        self.assertGreaterEqual(signals["risk"], THRESHOLDS["threshold"])

    def test_duplicate_boxes_are_flagged(self):
        fish = [
            _fish(1, (120, 400, 420, 650), 0.95, 0.85),
            _fish(2, (121, 401, 419, 649), 0.95, 0.84),
        ]
        signals = frame_signals(_frame(fish), THRESHOLDS, prior=PRIOR)
        self.assertIn("duplicate", signals["reasons"])
        self.assertGreater(signals["duplicate_iou"], 0.9)

    def test_prior_violation_is_flagged(self):
        fish = [
            _fish(1, (50, 900, 350, 1150), 0.95, 0.85),
            _fish(2, (60, 600, 360, 850), 0.60, 0.60),
        ]
        thresholds = dict(THRESHOLDS)
        thresholds["prior_low"] = 0.50
        signals = frame_signals(_frame(fish), thresholds, prior=PRIOR)
        self.assertIn("prior", signals["reasons"])


def _write_stage1(directory, frames, status="ok"):
    """``frames`` maps frame_key -> (source, name, view, fish specs)."""
    rows = []
    records = []
    for key, (source, name, view, specs) in frames.items():
        for fish_id, box, score, conf in specs:
            for i in range(3):
                rows.append({
                    "label": key, "frame_key": key, "source_lif": source,
                    "frame_name": name, "view": view,
                    "fish_id": fish_id, "fish_score": score,
                    "fish_x0": box[0], "fish_y0": box[1],
                    "fish_x1": box[2], "fish_y1": box[3],
                    "landmark_index": i,
                    "x": box[0] + 20 + i, "y": box[1] + 20 + i,
                    "confidence": conf,
                })
        records.append({
            "frame_key": key, "source_lif": source, "frame_name": name,
            "view": view, "projection": "", "flip_x": "False",
            "coord_frame": "pixels",
            "status": status if specs else "no_fish", "n_fish": len(specs),
        })
    FIO.write_predictions(os.path.join(directory, "f.csv"), rows)
    FIO.write_frame_manifest(directory, records)


def _write_thresholds(directory, threshold, name="thresholds.json"):
    thresholds = dict(THRESHOLDS)
    thresholds["threshold"] = threshold
    path = os.path.join(directory, name)
    with open(path, "w") as fh:
        json.dump(thresholds, fh)
    return path


def _synthetic_image(_source, _name, projection=None, flip_x=False):
    return np.full((240, 360, 3), 210, dtype=np.uint8)


class SelectionsAndExportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = self.temp.name
        self.frames = {
            "f.lif#0000": ("f.lif", "f_1_s", "s", [
                (1, (120, 400, 420, 650), 0.95, 0.85),
                (2, (100, 650, 400, 900), 0.90, 0.60),
            ]),
            "f.lif#0001": ("f.lif", "f_2_s", "s", [
                (1, (110, 420, 410, 670), 0.90, 0.70),
            ]),
        }
        _write_stage1(self.dir, self.frames)
        self.thresholds_high = _write_thresholds(
            self.dir, 99.0, "thresholds_high.json")
        self.thresholds_zero = _write_thresholds(
            self.dir, 0.0, "thresholds_zero.json")

    def tearDown(self):
        self.temp.cleanup()

    def test_selections_roundtrip_and_resume(self):
        path = os.path.join(self.dir, "selections.csv")
        write_selections(path, {
            "f.lif#0000": {"picked_fish_id": 2, "excluded": False,
                           "status": "reviewed"},
            "f.lif#0001": {"picked_fish_id": None, "excluded": True,
                           "status": "reviewed"},
        })
        data = read_selections(path)
        self.assertEqual(data["f.lif#0000"]["picked_fish_id"], 2)
        self.assertTrue(data["f.lif#0001"]["excluded"])

    def test_session_writes_reviewed_selection(self):
        session = ReviewSession(
            self.dir, thresholds_path=self.thresholds_zero,
            image_loader=_synthetic_image)
        self.assertGreaterEqual(len(session.queue), 1)
        result = session.select("f.lif#0000", 2, False)
        self.assertTrue(result["ok"])
        data = read_selections(session.selections_path)
        self.assertEqual(data["f.lif#0000"]["picked_fish_id"], 2)
        self.assertEqual(data["f.lif#0000"]["status"], "reviewed")

    def test_export_auto_picked_and_excluded(self):
        # High threshold: no frame is ambiguous -> both auto-accepted.
        summary = export_review_dir(
            self.dir, thresholds_path=self.thresholds_high, overwrite=True)
        self.assertEqual(summary["frames_written"], 2)
        self.assertEqual(summary["auto_frames"], 2)
        self.assertFalse(summary["pending_ambiguous"])
        path = os.path.join(summary["out_dir"], "f.csv")
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertTrue(all(r["selection_status"] == "auto" for r in rows))
        self.assertEqual(len({r["frame_key"] for r in rows}), 2)

        # Review frame 0 -> fish 2, exclude frame 1.
        selections = {
            "f.lif#0000": {"picked_fish_id": 2, "excluded": False,
                           "status": "reviewed"},
            "f.lif#0001": {"picked_fish_id": None, "excluded": True,
                           "status": "reviewed"},
        }
        write_selections(os.path.join(self.dir, "selections.csv"), selections)
        summary = export_review_dir(
            self.dir, thresholds_path=self.thresholds_high, overwrite=True)
        self.assertEqual(summary["frames_written"], 1)
        self.assertEqual(summary["reviewed_frames"], 1)
        self.assertEqual(summary["excluded_frames"], 1)
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual({r["fish_id"] for r in rows}, {"2"})
        self.assertEqual({r["selection_status"] for r in rows}, {"reviewed"})

    def test_export_skips_pending_ambiguous(self):
        session = ReviewSession(
            self.dir, thresholds_path=self.thresholds_zero,
            image_loader=_synthetic_image)
        session.select("f.lif#0000", 1, False)
        # Frame 1 is ambiguous and has no decision -> skipped, not auto-included.
        summary = export_review_dir(
            self.dir, thresholds_path=self.thresholds_zero,
            selections_path=session.selections_path, overwrite=True)
        self.assertEqual(summary["frames_written"], 1)
        self.assertEqual(summary["pending_ambiguous"], 1)
        strict = export_review_dir(
            self.dir, thresholds_path=self.thresholds_zero,
            selections_path=session.selections_path, overwrite=True, strict=True)
        self.assertTrue(strict["strict_failed"])

    def test_no_fish_frame_is_queued_and_not_exported(self):
        _write_stage1(self.dir, {
            "f.lif#0002": ("f.lif", "f_3_s", "s", []),
        })
        session = ReviewSession(
            self.dir, thresholds_path=self.thresholds_high,
            image_loader=_synthetic_image)
        keys = {item["frame_key"] for item in session.queue}
        self.assertIn("f.lif#0002", keys)
        summary = export_review_dir(
            self.dir, thresholds_path=self.thresholds_high,
            selections_path=session.selections_path, overwrite=True,
            strict=False)
        self.assertGreaterEqual(summary["no_fish_frames"], 1)


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = self.temp.name
        _write_stage1(self.dir, {
            "f.lif#0000": ("f.lif", "f_1_s", "s", [
                (1, (120, 400, 420, 650), 0.95, 0.85),
                (2, (100, 650, 400, 900), 0.90, 0.60),
            ]),
        })
        self.thresholds = _write_thresholds(self.dir, 0.0)
        self.httpd, self.session = create_server(
            self.dir, host="127.0.0.1", port=0,
            thresholds_path=self.thresholds, image_loader=_synthetic_image)
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       kwargs={"poll_interval": 0.05},
                                       daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as response:
            return response.status, response.headers.get_content_type(), response.read()

    def test_pages_and_selection_endpoints(self):
        status, ctype, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"fish-landmarks review", body)

        status, _ctype, body = self._get("/api/queue")
        payload = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(payload["progress"]["total"], 1)
        self.assertEqual(payload["items"][0]["n_fish"], 2)

        key = payload["items"][0]["frame_key"]
        status, _ctype, body = self._get(
            "/api/frame?key=" + urllib.parse.quote(key, safe=""))
        frame = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(frame["n_fish"], 2)

        status, ctype, body = self._get(
            "/image?key=" + urllib.parse.quote(key, safe="") + "&fish=2")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "image/jpeg")
        self.assertGreater(len(body), 1000)

        request = urllib.request.Request(
            self.base + "/api/select",
            data=json.dumps({"frame_key": key, "picked_fish_id": 2,
                             "excluded": False}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=5) as response:
            result = json.loads(response.read())
        self.assertTrue(result["ok"])
        self.assertEqual(result["progress"]["reviewed"], 1)

        status, _ctype, body = self._get("/api/progress")
        self.assertEqual(json.loads(body)["reviewed"], 1)
        data = read_selections(self.session.selections_path)
        self.assertEqual(data[key]["picked_fish_id"], 2)

    def test_quit_endpoint_stops_server(self):
        request = urllib.request.Request(
            self.base + "/api/quit", data=b"{}", method="POST")
        with urllib.request.urlopen(request, timeout=5) as response:
            self.assertTrue(json.loads(response.read())["ok"])
        self.thread.join(timeout=3)
        self.assertFalse(self.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
