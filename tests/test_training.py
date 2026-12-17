"""Cheap training-code tests (no dataset, weights or GPU needed)."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest

import numpy as np
import torch

from fish_landmarks import heatmaps as H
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


class _ScriptedRng:
    """Deterministic RNG stub returning preset values and recording calls."""

    def __init__(self, uniforms, randoms=()):
        self._uniforms = list(uniforms)
        self._randoms = list(randoms)
        self.uniform_calls = []

    def uniform(self, low, high):
        self.uniform_calls.append((low, high))
        return self._uniforms.pop(0)

    def random(self):
        return self._randoms.pop(0) if self._randoms else 1.0

    def normal(self, mean, std, shape):
        return np.zeros(shape, dtype=np.float32)


class _RecordingRng:
    def __init__(self, seed=0):
        self._rng = np.random.default_rng(seed)
        self.uniform_calls = []

    def uniform(self, low, high):
        value = self._rng.uniform(low, high)
        self.uniform_calls.append((low, high, value))
        return value

    def random(self):
        return self._rng.random()

    def normal(self, mean, std, shape):
        return self._rng.normal(mean, std, shape)


class _ForbiddenRng:
    def __getattr__(self, name):
        raise AssertionError(f"RNG must not be used for validation: {name}")


class AugmentationTest(unittest.TestCase):
    def _dataset(self, aug, image, points):
        crops = np.asarray(image, dtype=np.uint8)[None]
        items = [
            {
                "index": 0,
                "frame_key": "a#0000",
                "split": "train",
                "points_crop": np.asarray(points, dtype=np.float64).tolist(),
            }
        ]
        return C.CropDataset(
            crops, items, k=len(points), train=True, size=image.shape[0],
            aug=aug,
        )

    def test_aug_ranges_preserve_light_and_use_full_circle_for_full(self):
        image = np.zeros((64, 64, 3), np.float32)
        points = np.array([[32.0, 32.0]], np.float32)
        expected_tail = [
            (0.85, 1.15), (-8.0, 8.0), (0.85, 1.18),
        ]
        cases = {
            "light": [
                (-6.0, 6.0), (0.94, 1.06), (-0.03, 0.03), (-0.03, 0.03),
            ],
            "full": [
                (-180.0, 180.0), (0.88, 1.14), (-0.08, 0.08), (-0.08, 0.08),
            ],
        }
        for aug, geometry in cases.items():
            dataset = self._dataset(aug, image, points)
            rng = _ScriptedRng([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
            dataset.rng = rng
            dataset._augment(image, points)
            self.assertEqual(rng.uniform_calls, geometry + expected_tail)

    def test_full_samples_the_whole_circle(self):
        image = np.zeros((16, 16, 3), np.float32)
        points = np.array([[8.0, 8.0]], np.float32)
        dataset = self._dataset("full", image, points)
        rng = _RecordingRng(seed=0)
        dataset.rng = rng
        for _ in range(100):
            dataset._augment(image.copy(), points)
        angle_calls = [
            call for call in rng.uniform_calls
            if call[0] == -180.0 and call[1] == 180.0
        ]
        self.assertEqual(len(angle_calls), 100)
        angles = np.array([value for _low, _high, value in angle_calls])
        self.assertTrue(np.all(angles >= -180.0))
        self.assertTrue(np.all(angles <= 180.0))
        self.assertLess(angles.min(), -90.0)
        self.assertGreater(angles.max(), 90.0)

    def test_full_circle_rotation_applies_same_affine_to_image_and_points(self):
        image = np.zeros((64, 64, 3), np.uint8)
        marker = np.array([44.0, 22.0], np.float32)
        x, y = int(marker[0]), int(marker[1])
        image[y - 2:y + 3, x - 2:x + 3] = 255
        points = marker[None]
        dataset = self._dataset("full", image, points)
        # angle=170, scale=1, translation=0, identity photometric, no noise/blur.
        dataset.rng = _ScriptedRng(
            [170.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0], randoms=[1.0, 1.0]
        )
        output, transformed = dataset[0]
        self.assertEqual(output.shape, (3, 64, 64))
        peak_y, peak_x = np.unravel_index(
            int(np.argmax(output[0])), output[0].shape
        )
        self.assertLessEqual(
            float(np.hypot(peak_x - transformed[0, 0],
                           peak_y - transformed[0, 1])),
            3.0,
        )
        # 170 degrees moves the marker far from its original position.
        self.assertGreater(float(np.linalg.norm(transformed[0] - marker)), 20.0)

    def test_validation_crops_are_never_augmented(self):
        rng = np.random.default_rng(4)
        image = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        points = np.array([[10.0, 20.0], [35.5, 44.25]], np.float32)
        crops = image[None]
        items = [
            {
                "index": 0,
                "frame_key": "a#0000",
                "split": "validation",
                "points_crop": points.astype(np.float64).tolist(),
            }
        ]
        dataset = C.CropDataset(
            crops, items, k=2, train=False, size=64, aug="full"
        )
        dataset.rng = _ForbiddenRng()
        output, output_points = dataset[0]
        expected = H.normalize(image.astype(np.float32)).transpose(2, 0, 1)
        self.assertTrue(np.array_equal(output, expected))
        self.assertTrue(np.array_equal(output_points, points))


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
