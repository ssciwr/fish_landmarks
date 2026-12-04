"""Cheap smoke tests (no model weights, no dataset).

Run from the repo root with::

    .venv/bin/python -m unittest tests.test_smoke -v

The end-to-end CLI validation is documented in README.md.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from fish_landmarks.cli import build_parser
from fish_landmarks import io as FIO
from fish_landmarks.heatmaps import crop_from_box, crop_matrix, decode_dark
from fish_landmarks.io import infer_view
from fish_landmarks.selector import (
    generate_proposals,
    nms_proposals,
    select_target_box,
)


class ViewInferenceTest(unittest.TestCase):
    def test_plain_names(self):
        self.assertEqual(infer_view("10-1_1dph_1_f"), "f")
        self.assertEqual(infer_view("58-2_5dph_32_s"), "s")

    def test_series_suffix_and_test_names(self):
        self.assertEqual(infer_view("60-1_3dph_1_zs/Series001"), "s")
        self.assertEqual(infer_view("11905_01_A1F"), "f")


class CropGeometryTest(unittest.TestCase):
    def test_square_margin_and_round_trip(self):
        left, top, side = crop_from_box((100, 200, 300, 400), margin=0.20)
        self.assertAlmostEqual(side, 280.0)
        self.assertAlmostEqual(left, 60.0)
        self.assertAlmostEqual(top, 160.0)
        m = crop_matrix(left, top, side, size=384)
        pts = np.array([[100.0, 200.0], [300.0, 400.0]])
        hom = np.c_[pts, np.ones(len(pts))]
        crop_pts = (m @ hom.T).T[:, :2]
        inv = np.linalg.inv(m)
        back = (inv @ np.c_[crop_pts, np.ones(len(crop_pts))].T).T[:, :2]
        np.testing.assert_allclose(back, pts, atol=1e-9)


class DarkDecodeTest(unittest.TestCase):
    def test_recovers_gaussian_peak(self):
        h = w = 64
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = 40.25, 20.75
        heat = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 2.0 ** 2))
        dec = decode_dark(heat[None], stride=2, sigma=2.0)[0]
        self.assertAlmostEqual(float(dec[0] / 2.0), cx, delta=0.75)
        self.assertAlmostEqual(float(dec[1] / 2.0), cy, delta=0.75)


class SelectorTest(unittest.TestCase):
    def test_finds_a_dark_blue_blob(self):
        rgb = np.full((1024, 1536, 3), 220, np.uint8)
        rgb[..., 0] = 180
        cv2.ellipse(rgb, (350, 500), (220, 150), 0, 0, 360, (30, 90, 170), -1)
        box, info = select_target_box(rgb, "f")
        self.assertGreater(info["n_candidates"], 0)
        self.assertLess(abs((box[0] + box[2]) / 2 - 350), 80)
        self.assertLess(abs((box[1] + box[3]) / 2 - 500), 80)


class ProposalTest(unittest.TestCase):
    def test_generates_and_deduplicates_head_boxes(self):
        rgb = np.full((1024, 1536, 3), 220, np.uint8)
        rgb[..., 0] = 180
        cv2.ellipse(rgb, (350, 500), (220, 150), 0, 0, 360, (30, 90, 170), -1)
        proposals = generate_proposals(rgb, "f", scale_x=0.33)
        self.assertGreater(len(proposals), 0)
        for p in proposals:
            self.assertEqual(p.features.shape[0], 1118)
            self.assertGreater(p.box[2] - p.box[0], 0)
        # Every box is inside the frame (clipped at feature time is not the box
        # itself, but the generator only keeps boxes with a positive crop).
        for p in proposals:
            self.assertLess(p.box[0], 1536)
            self.assertLess(p.box[1], 1024)
        kept = nms_proposals(proposals, iou_thr=0.5, center_dist=60.0)
        self.assertLessEqual(len(kept), len(proposals))
        self.assertGreater(len(kept), 0)


class SchemaTest(unittest.TestCase):
    def test_multifish_columns(self):
        self.assertEqual(
            FIO.COLUMNS,
            ["label", "frame_key", "source_lif", "frame_name", "view",
             "fish_id", "fish_score", "fish_x0", "fish_y0",
             "fish_x1", "fish_y1", "landmark_index", "x", "y", "confidence"],
        )
        self.assertEqual(
            FIO.FRAME_COLUMNS,
            ["frame_key", "source_lif", "frame_name", "view",
             "projection", "flip_x", "coord_frame", "status", "n_fish"],
        )


class ParserTest(unittest.TestCase):
    def test_predict_flags(self):
        args = build_parser().parse_args([
            "predict", "input.lif", "--out", "out", "--view", "s",
            "--target-box", "1,2,3,4", "--channels", "blue,green",
            "--max-fish", "5", "--min-fish-score", "0.1",
        ])
        self.assertEqual(args.command, "predict")
        self.assertEqual(args.view, "s")
        self.assertEqual(args.input, "input.lif")
        self.assertEqual(args.out, "out")
        self.assertEqual(args.max_fish, 5)
        self.assertAlmostEqual(args.min_fish_score, 0.1)
        self.assertTrue(args.candidate_model.endswith("fish_candidate_clf.pt"))

    def test_review_and_export_flags(self):
        review = build_parser().parse_args([
            "review", "out", "--port", "0", "--no-browser", "--all"])
        self.assertEqual(review.command, "review")
        self.assertEqual(review.dir, "out")
        self.assertEqual(review.port, 0)
        self.assertTrue(review.no_browser)
        self.assertTrue(review.all)
        export = build_parser().parse_args([
            "export", "out", "--strict", "--overwrite"])
        self.assertEqual(export.command, "export")
        self.assertTrue(export.strict)
        self.assertTrue(export.overwrite)


if __name__ == "__main__":
    unittest.main()
