"""Cheap tests for dataset primitives (no real LIF or generated data required)."""

from __future__ import annotations

import math
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from unittest import mock

from fish_landmarks.dataset import primitives as P


def _image_description(name: str, width: int, height: int) -> ET.Element:
    element = ET.Element("Element", Name=name)
    description = ET.SubElement(
        ET.SubElement(ET.SubElement(element, "Data"), "Image"),
        "ImageDescription",
    )
    dimensions = ET.SubElement(description, "Dimensions")
    ET.SubElement(
        dimensions,
        "DimensionDescription",
        DimID="1",
        NumberOfElements=str(width),
        BytesInc="3",
    )
    ET.SubElement(
        dimensions,
        "DimensionDescription",
        DimID="2",
        NumberOfElements=str(height),
        BytesInc=str(width * 3),
    )
    channels = ET.SubElement(description, "Channels")
    for offset, lut in enumerate(("Blue", "Green", "Red")):
        ET.SubElement(
            channels,
            "ChannelDescription",
            LUTName=lut,
            BytesInc=str(offset),
            Resolution="8",
        )
    return element


class _FakeLif:
    """Stand-in for readlif.LifFile exposing only header metadata."""

    def __init__(self, _path):
        self.xml_root = ET.Element("LIF")
        container = ET.SubElement(self.xml_root, "Element", Name="container")
        children = ET.SubElement(container, "Children")
        children.append(_image_description("10-1_1dph_8_s", 64, 48))
        children.append(_image_description("10-1_1dph_08_f", 32, 24))
        self.image_list = [
            {
                "name": "10-1_1dph_8_s",
                "dims": SimpleNamespace(x=64, y=48, z=1),
                "scale": (0.5, 0.25, None, None),
            },
            {
                "name": "10-1_1dph_08_f",
                "dims": SimpleNamespace(x=32, y=24, z=3),
                "scale": (0.75, 0.125, None, None),
            },
        ]


class LifMetadataTest(unittest.TestCase):
    def test_reads_metadata_without_loading_frames(self):
        with mock.patch.object(P, "LifFile", _FakeLif):
            frames = P.read_lif_metadata("/tmp/Batch7/fake.lif")

        self.assertEqual(len(frames), 2)
        first, second = frames
        self.assertEqual(first.frame_index, 0)
        self.assertEqual(first.frame_name, "10-1_1dph_8_s")
        self.assertEqual(first.view, "s")
        self.assertEqual((first.fish_id, first.stage), ("10-1", "1dph"))
        self.assertEqual((first.width, first.height, first.z), (64, 48, 1))
        self.assertAlmostEqual(first.scale_x, 0.5)
        self.assertAlmostEqual(first.scale_y, 0.25)
        self.assertEqual(first.channels, ["Blue", "Green", "Red"])
        self.assertEqual(first.green_channel, 1)
        self.assertEqual(first.batch, "7")

        self.assertEqual(second.frame_index, 1)
        self.assertEqual(second.view, "f")
        self.assertEqual(second.z, 3)


class NameTest(unittest.TestCase):
    def test_normalize_zero_padding_case_and_series(self):
        self.assertEqual(
            P.normalize_name("10-1_1dph_08_s/Series001"),
            "10-1_1dph_8_s",
        )
        self.assertEqual(P.normalize_name("  ABC_02_F "), "abc_2_f")

    def test_names_equivalent_exact_and_normalized(self):
        self.assertTrue(P.names_equivalent("10-1_1dph_08_s", "10-1_1dph_08_s"))
        self.assertTrue(P.names_equivalent("10-1_1dph_08_s", "10-1_1dph_8_s"))
        self.assertTrue(
            P.names_equivalent("10-1_1dph_08_s/Series001", "10-1_1dph_8_s")
        )
        self.assertFalse(P.names_equivalent("10-1_1dph_08_s", "10-1_1dph_8_f"))


class DecimalTest(unittest.TestCase):
    def test_decimal_comma_is_a_number_not_a_sentinel(self):
        self.assertAlmostEqual(P.parse_decimal("999,722"), 999.722)
        self.assertAlmostEqual(P.parse_decimal("999.722"), 999.722)
        self.assertAlmostEqual(P.parse_decimal("-3,25"), -3.25)
        self.assertAlmostEqual(P.parse_decimal(" 12.5 "), 12.5)

    def test_non_finite_values_are_left_for_structural_checks(self):
        self.assertTrue(math.isnan(P.parse_decimal("nan")))
        self.assertTrue(math.isinf(P.parse_decimal("inf")))

    def test_rejects_malformed_values(self):
        for raw in ("", "   ", "abc", "1,2,3"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                P.parse_decimal(raw)


class ConversionTest(unittest.TestCase):
    def test_scales_both_axes_without_y_flip(self):
        meta = SimpleNamespace(
            scale_x=0.5,
            scale_y=0.25,
            width=100,
            scale_x_override=None,
            scale_y_override=None,
        )
        self.assertEqual(P.csv_point_to_pixels(10.0, 20.0, meta), (5.0, 5.0))
        self.assertEqual(
            P.csv_point_to_pixels(10.0, 20.0, meta, flip_x=True),
            (95.0, 5.0),
        )
        self.assertEqual(
            P.csv_point_to_pixels(10.0, 20.0, meta, mirror=True),
            (95.0, 5.0),
        )

    def test_horizontal_mirror_flips_y_around_height(self):
        meta = SimpleNamespace(
            scale_x=0.5,
            scale_y=0.25,
            width=100,
            height=80,
            scale_x_override=None,
            scale_y_override=None,
        )
        self.assertEqual(
            P.csv_point_to_pixels(10.0, 20.0, meta, mirror_y=True),
            (5.0, 75.0),
        )
        self.assertEqual(
            P.csv_point_to_pixels(
                10.0, 20.0, meta, mirror=True, mirror_y=True
            ),
            (95.0, 75.0),
        )
        with self.assertRaises(ValueError):
            P.csv_point_to_pixels(
                10.0,
                20.0,
                SimpleNamespace(
                    scale_x=1.0, scale_y=1.0, width=10, height=None
                ),
                mirror_y=True,
            )

    def test_per_frame_override_and_csv_row_mapping(self):
        row = {
            "scale_x": "0.5",
            "scale_y": "0.25",
            "scale_x_override": "1.0",
            "scale_y_override": "2.0",
            "width": "100",
        }
        self.assertEqual(P.csv_point_to_pixels(10.0, 20.0, row), (10.0, 40.0))

    def test_missing_scale_or_width_is_explicit(self):
        meta = SimpleNamespace(scale_x=None, scale_y=0.25, width=10)
        with self.assertRaises(ValueError):
            P.csv_point_to_pixels(1.0, 1.0, meta)
        with self.assertRaises(ValueError):
            P.csv_point_to_pixels(
                1.0,
                1.0,
                SimpleNamespace(scale_x=1.0, scale_y=1.0, width=None),
                flip_x=True,
            )


class SplitTest(unittest.TestCase):
    groups = {"fish_a": 3, "fish_b": 2, "fish_c": 2, "fish_d": 1}

    def test_whole_fish_assignments_are_deterministic(self):
        first = P.assign_whole_fish_splits(self.groups, 0.4, seed=7)
        second = P.assign_whole_fish_splits(self.groups, 0.4, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(self.groups))
        self.assertTrue(
            all(split in {"train", "validation"} for split in first.values())
        )

    def test_groups_may_be_frame_collections_or_records(self):
        by_frames = {
            "fish_a": ["a#0000", "a#0001", "a#0002"],
            "fish_b": ["b#0000", "b#0001"],
        }
        records = [
            SimpleNamespace(fish_id="fish_a"),
            SimpleNamespace(fish_id="fish_a"),
            SimpleNamespace(fish_id="fish_a"),
            SimpleNamespace(fish_id="fish_b"),
            SimpleNamespace(fish_id="fish_b"),
        ]
        expected = P.assign_whole_fish_splits(
            {"fish_a": 3, "fish_b": 2}, 0.4, seed=3
        )
        self.assertEqual(
            P.assign_whole_fish_splits(by_frames, 0.4, seed=3), expected
        )
        self.assertEqual(
            P.assign_whole_fish_splits(records, 0.4, seed=3), expected
        )

    def test_fraction_boundaries(self):
        self.assertEqual(
            set(P.assign_whole_fish_splits(self.groups, 0.0, seed=1).values()),
            {"train"},
        )
        self.assertEqual(
            set(P.assign_whole_fish_splits(self.groups, 1.0, seed=1).values()),
            {"validation"},
        )

    def test_actual_frame_fraction_is_reported(self):
        assignments = P.assign_whole_fish_splits(self.groups, 0.4, seed=7)
        per_frame = [
            split
            for fish, split in assignments.items()
            for _ in range(self.groups[fish])
        ]
        fractions = P.frame_fractions(per_frame)
        validation_frames = per_frame.count("validation")
        self.assertAlmostEqual(
            fractions["validation"], validation_frames / len(per_frame)
        )
        self.assertAlmostEqual(
            fractions["train"] + fractions["validation"], 1.0
        )
        self.assertGreaterEqual(
            fractions["validation"], 0.4
        )

    def test_frame_fractions_accepts_counts_and_rows(self):
        self.assertEqual(
            P.frame_fractions({"train": 3, "validation": 1}),
            {"train": 0.75, "validation": 0.25},
        )
        self.assertEqual(
            P.frame_fractions(
                [
                    {"split": "train"},
                    {"split": "train"},
                    {"split": "validation"},
                ]
            ),
            {"train": 2 / 3, "validation": 1 / 3},
        )


if __name__ == "__main__":
    unittest.main()
