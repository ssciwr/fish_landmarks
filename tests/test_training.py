"""Cheap training-code tests (no dataset, weights or GPU needed)."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest

import numpy as np
import torch

from fish_landmarks.fish_classifier import GEO_DIM, PATCH, CandidateNet
from fish_landmarks.training import common as C
from fish_landmarks.training.losses import (
    heatmap_loss,
    target_points_to_crop,
)


class TargetTest(unittest.TestCase):
    def test_gaussian_target_peaks_at_point(self):
        points = np.array([[[64.0, 40.0]]], np.float32)
        target = C.make_targets(points, k=1, size=128, stride=2, sigma=2.0)
        self.assertEqual(target.shape, (1, 1, 64, 64))
        y, x = np.unravel_index(int(target.argmax()), target.shape[-2:])
        self.assertAlmostEqual(x * 2.0, 64.0, delta=2.0)
        self.assertAlmostEqual(y * 2.0, 40.0, delta=2.0)

    def test_target_round_trip(self):
        target = torch.zeros(1, 1, 16, 16)
        target[0, 0, 5, 7] = 1.0
        point = target_points_to_crop(target, stride=2)
        self.assertEqual(point.tolist(), [[[14.0, 10.0]]])


class LossTest(unittest.TestCase):
    def test_mse_and_bce_are_finite(self):
        prediction = torch.zeros(1, 2, 8, 8)
        target = torch.zeros(1, 2, 8, 8)
        for kind in ("mse", "bce"):
            loss, heatmap, coord = heatmap_loss(
                prediction, target, coord_weight=0.0, stride=2, kind=kind
            )
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(heatmap))
            self.assertEqual(float(coord), 0.0)


class CandidateNetTest(unittest.TestCase):
    def test_forward_shape(self):
        model = CandidateNet(GEO_DIM)
        images = torch.zeros(2, 3, PATCH, PATCH)
        geometry = torch.zeros(2, GEO_DIM)
        self.assertEqual(model(images, geometry).shape, (2,))


class ManifestTest(unittest.TestCase):
    def _write(self, directory, name, fieldnames, rows):
        with open(os.path.join(directory, name), "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def test_manifest_filters_and_sorts_landmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            self._write(
                directory, "frames.csv",
                ["frame_key", "source_lif", "frame_name", "view", "status",
                 "projection", "flip_x"],
                [
                    {"frame_key": "a#0000", "source_lif": "a.lif",
                     "frame_name": "a", "view": "s", "status": "usable",
                     "projection": "", "flip_x": "False"},
                ],
            )
            self._write(
                directory, "split.csv",
                ["frame_key", "view", "fish_id", "split"],
                [{"frame_key": "a#0000", "view": "s", "fish_id": "a",
                  "split": "train"}],
            )
            self._write(
                directory, "landmarks.csv",
                ["frame_key", "landmark_index", "x", "y", "status"],
                [
                    {"frame_key": "a#0000", "landmark_index": "1", "x": "3",
                     "y": "4", "status": "usable"},
                    {"frame_key": "a#0000", "landmark_index": "0", "x": "1",
                     "y": "2", "status": "usable"},
                    {"frame_key": "a#0000", "landmark_index": "2", "x": "5",
                     "y": "6", "status": "unusable"},
                ],
            )
            _frames, _split, gt = C.load_manifest(directory)
            self.assertEqual(gt["a#0000"], [(1.0, 2.0), (3.0, 4.0)])

    def test_val_split_is_whole_fish_and_train_only(self):
        items = [
            {"split": "train", "fish_id": "a"},
            {"split": "train", "fish_id": "a"},
            {"split": "train", "fish_id": "b"},
            {"split": "holdout", "fish_id": "c"},
            {"split": "holdout", "fish_id": "c"},
        ]
        self.assertEqual(C.val_split(items, frac=0.3), {"a"})


if __name__ == "__main__":
    unittest.main()
