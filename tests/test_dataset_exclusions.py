"""Tests for persistent exclusions (ticket 03).

No real LIF is required: :class:`LifFrameMeta` values are injected exactly as
in the ticket 02 tests.  The tests exercise key aliases, the exclude/include
round trip, preservation of frames/landmarks/split, forced inclusion of
automatic structural exclusions and the ``dataset show`` exclusion counts.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from fish_landmarks.cli import main
from fish_landmarks.dataset import (
    AmbiguousKeyError,
    DatasetStore,
    ExcludeRefusedError,
    IncludeRefusedError,
    UnknownKeyError,
    add_source,
    effective_keys,
    exclude_frames,
    excluded_keys,
    exclusion_summary,
    include_frames,
    is_excluded,
)
from fish_landmarks.dataset.store import (
    DEDUPE_EXCLUSION_REASON,
    is_automatic_row,
)
from fish_landmarks.dataset import show
from fish_landmarks.dataset.primitives import LifFrameMeta, parse_fish_stage, parse_view

CSV_NAME = "Batch3_frontal.csv"


def _meta(index: int, name: str, *, width: int = 200, height: int = 120):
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
        batch="3",
    )


def _points(n: int, *, x0: float = 10.0, y0: float = 20.0,
            dx: float = 5.0, dy: float = 4.0):
    return [(x0 + i * dx, y0 + i * dy) for i in range(n)]


class ExclusionTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "dataset"
        self._fake_loader = lambda *_args, **_kwargs: None

    def tearDown(self):
        self._tmp.cleanup()

    def _lif(self, name: str = "batch3.lif", subdir: str = "Batch3") -> Path:
        path = self.root / subdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake lif bytes")
        return path

    def _csv(self, groups: dict[str, list[tuple[float, float]]],
             name: str = CSV_NAME) -> Path:
        import csv

        path = self.root / name
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Label", "x", "y"])
            for label, points in groups.items():
                for x, y in points:
                    writer.writerow([label, f"{x:.6f}", f"{y:.6f}"])
        return path

    def _open(self) -> DatasetStore:
        return DatasetStore.open(self.data, create=True)

    def _add(self, store, lif, csv_path, metas, **kwargs):
        kwargs.setdefault("image_loader", self._fake_loader)
        return add_source(store, lif, csv_path, metadata=metas, **kwargs)

    def _bytes(self, name: str) -> bytes:
        return (self.data / name).read_bytes()

    def _reload(self) -> DatasetStore:
        return DatasetStore.open(self.data)

    def _two_frame_dataset(self):
        store = self._open()
        lif = self._lif()
        names = ["fishA_1dph_1_f", "fishB_1dph_1_f"]
        metas = [_meta(index, name) for index, name in enumerate(names)]
        path = self._csv({name: _points(14) for name in names})
        self._add(store, lif, path, metas, val_fraction=0.0)
        keys = [f"{lif.resolve()}#{index:04d}" for index in range(2)]
        return store, keys


class RoundTripTest(ExclusionTestBase):
    def test_exclude_include_preserves_rows_and_split(self):
        store, (key_a, key_b) = self._two_frame_dataset()
        frames_before = {key: dict(row) for key, row in store.frames.items()}
        landmarks_before = [dict(row) for row in store.landmarks]
        split_before = self._bytes("split.csv")
        frames_before_bytes = self._bytes("frames.csv")
        landmarks_before_bytes = self._bytes("landmarks.csv")

        result = exclude_frames(store, [key_a], "off_specimen")
        self.assertEqual(result.changed, [key_a])
        self.assertEqual(result.newly, [key_a])

        reloaded = self._reload()
        active = reloaded.active_exclusions()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["frame_key"], key_a)
        self.assertEqual(active[0]["reason"], "off_specimen")
        self.assertEqual(active[0]["source"], "manual")
        self.assertEqual(active[0]["automatic"], "0")
        self.assertEqual(active[0]["active"], "1")
        self.assertTrue(active[0]["timestamp"])
        self.assertEqual(
            [row["action"] for row in reloaded.exclusions_log], ["exclude"]
        )
        self.assertEqual(reloaded.frames, frames_before)
        self.assertEqual(reloaded.landmarks, landmarks_before)
        self.assertEqual(self._bytes("split.csv"), split_before)
        self.assertEqual(self._bytes("frames.csv"), frames_before_bytes)
        self.assertEqual(self._bytes("landmarks.csv"), landmarks_before_bytes)

        self.assertTrue(is_excluded(reloaded, key_a))
        self.assertEqual(effective_keys(reloaded), [key_b])
        self.assertEqual(excluded_keys(reloaded), [key_a])

        included = include_frames(reloaded, [key_a])
        self.assertEqual(included.changed, [key_a])
        after = self._reload()
        self.assertEqual(after.active_exclusions(), [])
        self.assertEqual(
            [row["action"] for row in after.exclusions_log],
            ["exclude", "include"],
        )
        self.assertFalse(is_excluded(after, key_a))
        self.assertEqual(effective_keys(after), [key_a, key_b])
        self.assertEqual(after.frames, frames_before)
        self.assertEqual(after.landmarks, landmarks_before)
        self.assertEqual(self._bytes("split.csv"), split_before)

    def test_reexclude_updates_in_place_without_duplicate_active_rows(self):
        store, (key_a, _key_b) = self._two_frame_dataset()
        exclude_frames(store, [key_a], "off_specimen", timestamp="2026-01-01T00:00:00Z")
        exclude_frames(
            store, [key_a], "poor_visibility", source="review",
            timestamp="2026-01-02T00:00:00Z",
        )
        reloaded = self._reload()
        rows = [row for row in reloaded.exclusions if row["frame_key"] == key_a]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["reason"], "poor_visibility")
        self.assertEqual(rows[0]["source"], "review")
        self.assertEqual(rows[0]["timestamp"], "2026-01-02T00:00:00Z")
        self.assertEqual(len(reloaded.active_exclusions()), 1)
        self.assertEqual(
            [row["action"] for row in reloaded.exclusions_log],
            ["exclude", "exclude"],
        )

        # A second include with nothing to include is a no-op.
        reloaded = self._reload()
        include_frames(reloaded, [key_a])
        noop = include_frames(reloaded, [key_a])
        self.assertEqual(noop.changed, [])
        self.assertEqual(noop.unchanged, [key_a])
        self.assertEqual(
            [row["action"] for row in self._reload().exclusions_log],
            ["exclude", "exclude", "include"],
        )

    def test_effective_keys_filters_split(self):
        store, (key_a, key_b) = self._two_frame_dataset()
        exclude_frames(store, [key_a], "off_specimen")
        reloaded = self._reload()
        train_keys = effective_keys(reloaded, split="train")
        self.assertEqual(train_keys, [key_b])
        self.assertEqual(effective_keys(reloaded, split="validation"), [])

    def test_stem_alias_and_frame_id_resolve_to_one_key(self):
        store, (key_a, _key_b) = self._two_frame_dataset()
        frame = store.frames[key_a]
        alias = f"{Path(frame['source_lif']).stem}#{int(frame['frame_index']):04d}"
        result = exclude_frames(
            store, [alias, frame["frame_id"]], "off_specimen"
        )
        self.assertEqual(result.keys, [key_a])
        self.assertEqual(len(self._reload().active_exclusions()), 1)


class AmbiguityAndAtomicityTest(ExclusionTestBase):
    def _ambiguous_dataset(self):
        store = self._open()
        for subdir, fish, csv_name in (
            ("Batch3", "fishA_1dph_1_f", "Batch3_frontal.csv"),
            ("Batch5", "fishB_1dph_1_f", "Batch5_frontal.csv"),
        ):
            lif = self._lif("same.lif", subdir=subdir)
            metas = [_meta(0, fish)]
            path = self._csv({fish: _points(14)}, name=csv_name)
            self._add(store, lif, path, metas, val_fraction=0.0)
        return store

    def test_ambiguous_alias_lists_keys_and_changes_nothing(self):
        store = self._ambiguous_dataset()
        exclusions_before = self._bytes("exclusions.csv")
        log_before = self._bytes("exclusions_log.csv")
        split_before = self._bytes("split.csv")

        with self.assertRaises(AmbiguousKeyError) as raised:
            exclude_frames(store, ["same#0000"], "off_specimen")
        self.assertEqual(len(raised.exception.matches), 2)
        self.assertTrue(all("same.lif#0000" in key for key in raised.exception.matches))

        self.assertEqual(self._bytes("exclusions.csv"), exclusions_before)
        self.assertEqual(self._bytes("exclusions_log.csv"), log_before)
        self.assertEqual(self._bytes("split.csv"), split_before)
        self.assertEqual(self._reload().active_exclusions(), [])

    def test_cli_ambiguous_alias_exits_nonzero_and_changes_nothing(self):
        self._ambiguous_dataset()
        exclusions_before = self._bytes("exclusions.csv")
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([
                "dataset", "exclude", "--data", str(self.data),
                "same#0000", "--reason", "off_specimen",
            ])
        self.assertEqual(code, 2)
        message = err.getvalue()
        self.assertIn("ambiguous frame key", message)
        self.assertIn("Batch3", message)
        self.assertIn("Batch5", message)
        self.assertEqual(self._bytes("exclusions.csv"), exclusions_before)

    def test_unknown_key_rolls_back_the_whole_request(self):
        store, (key_a, _key_b) = self._two_frame_dataset()
        exclusions_before = self._bytes("exclusions.csv")
        log_before = self._bytes("exclusions_log.csv")
        with self.assertRaises(UnknownKeyError):
            exclude_frames(store, [key_a, "missing#9999"], "off_specimen")
        self.assertEqual(self._bytes("exclusions.csv"), exclusions_before)
        self.assertEqual(self._bytes("exclusions_log.csv"), log_before)
        self.assertEqual(self._reload().active_exclusions(), [])

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main([
                "dataset", "exclude", "--data", str(self.data),
                "missing#9999", "--reason", "off_specimen",
            ])
        self.assertEqual(code, 2)
        self.assertIn("unknown frame key", err.getvalue())


class ForcedIncludeTest(ExclusionTestBase):
    def _structural_dataset(self):
        store = self._open()
        lif = self._lif("structural.lif")
        metas = [_meta(0, "fishA_1dph_1_f")]
        path = self._csv({"fishA_1dph_1_f": _points(13)}, name=CSV_NAME)
        self._add(store, lif, path, metas, val_fraction=0.0)
        key = f"{lif.resolve()}#0000"
        self.assertEqual(store.frames[key]["status"], "wrong_count")
        self.assertEqual(len(store.active_exclusions()), 1)
        return store, key

    def test_include_requires_force_and_records_the_override(self):
        store, key = self._structural_dataset()
        exclusions_before = self._bytes("exclusions.csv")
        with self.assertRaises(IncludeRefusedError) as raised:
            include_frames(store, [key])
        self.assertEqual(raised.exception.keys, [key])
        self.assertIn("--force", str(raised.exception))
        self.assertEqual(self._bytes("exclusions.csv"), exclusions_before)
        self.assertEqual(len(self._reload().active_exclusions()), 1)

        result = include_frames(store, [key], force=True)
        self.assertEqual(result.forced, [key])
        self.assertTrue(result.warnings)

        reloaded = self._reload()
        self.assertEqual(reloaded.active_exclusions(), [])
        self.assertEqual(
            [row["action"] for row in reloaded.exclusions_log],
            ["exclude", "include"],
        )
        forced = reloaded.exclusions_log[-1]
        self.assertEqual(forced["frame_key"], key)
        self.assertEqual(forced["reason"], "forced_include:wrong_count")
        self.assertEqual(forced["source"], "manual")
        self.assertEqual(forced["automatic"], "1")
        self.assertEqual(len(reloaded.landmarks), 13)
        self.assertEqual(reloaded.frames[key]["status"], "wrong_count")

    def test_cli_refusal_then_forced_include(self):
        _store, key = self._structural_dataset()
        exclusions_before = self._bytes("exclusions.csv")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            refused = main([
                "dataset", "include", "--data", str(self.data), key,
            ])
        self.assertEqual(refused, 1)
        self.assertIn("--force", err.getvalue())
        self.assertEqual(self._bytes("exclusions.csv"), exclusions_before)

        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            forced = main([
                "dataset", "include", "--data", str(self.data), key,
                "--force",
            ])
        self.assertEqual(forced, 0, err.getvalue())
        self.assertIn("1 frame(s) included", out.getvalue())
        self.assertIn("force-included", err.getvalue())
        self.assertEqual(self._reload().active_exclusions(), [])

    def test_manual_exclusion_includes_without_force(self):
        store = self._open()
        lif = self._lif()
        metas = [_meta(0, "fishA_1dph_1_f")]
        path = self._csv({"fishA_1dph_1_f": _points(14)}, name=CSV_NAME)
        self._add(store, lif, path, metas, val_fraction=0.0)
        key = f"{lif.resolve()}#0000"
        exclude_frames(store, [key], "off_specimen", source="review")
        result = include_frames(store, [key])
        self.assertEqual(result.changed, [key])
        self.assertEqual(result.forced, [])
        self.assertEqual(self._reload().active_exclusions(), [])


class AutomaticDowngradeTest(ExclusionTestBase):
    def _structural(self):
        store = self._open()
        lif = self._lif("structural.lif")
        metas = [_meta(0, "fishA_1dph_1_f")]
        path = self._csv({"fishA_1dph_1_f": _points(13)})
        self._add(store, lif, path, metas, val_fraction=0.0)
        key = f"{lif.resolve()}#0000"
        return store, key

    def test_manual_reexclude_refuses_and_include_still_needs_force(self):
        store, key = self._structural()
        exclusions_before = self._bytes("exclusions.csv")
        with self.assertRaises(ExcludeRefusedError) as raised:
            exclude_frames(store, [key], "manual_off_specimen")
        self.assertEqual(raised.exception.keys, [key])
        self.assertIn("--force", str(raised.exception))
        self.assertEqual(self._bytes("exclusions.csv"), exclusions_before)

        reloaded = self._reload()
        active = reloaded.active_exclusions()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["automatic"], "1")
        self.assertEqual(active[0]["source"], "structural")
        self.assertEqual(active[0]["reason"], "wrong_count")

        with self.assertRaises(IncludeRefusedError):
            include_frames(reloaded, [key])

    def test_same_reason_manual_reexclude_preserves_automatic_state(self):
        store, key = self._structural()
        result = exclude_frames(store, [key], "wrong_count")
        self.assertEqual(result.changed, [key])

        active = self._reload().active_exclusions()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["automatic"], "1")
        self.assertEqual(active[0]["source"], "structural")

    def test_cli_exclude_force_overrides_automatic_row(self):
        _store, key = self._structural()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            refused = main([
                "dataset", "exclude", "--data", str(self.data), key,
                "--reason", "manual_off_specimen",
            ])
        self.assertEqual(refused, 1)
        self.assertIn("--force", err.getvalue())

        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            forced = main([
                "dataset", "exclude", "--data", str(self.data), key,
                "--reason", "manual_off_specimen", "--force",
            ])
        self.assertEqual(forced, 0, err.getvalue())
        active = self._reload().active_exclusions()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["source"], "manual")

    def test_forced_reexclude_logs_override_and_allows_manual_include(self):
        store, key = self._structural()
        result = exclude_frames(
            store, [key], "manual_off_specimen", force=True
        )
        self.assertEqual(result.forced, [key])

        reloaded = self._reload()
        active = reloaded.active_exclusions()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["automatic"], "0")
        self.assertEqual(active[0]["source"], "manual")
        self.assertEqual(active[0]["reason"], "manual_off_specimen")
        self.assertTrue(
            any(row["action"] == "override" for row in reloaded.exclusions_log)
        )

        include_frames(reloaded, [key])
        self.assertEqual(self._reload().active_exclusions(), [])

    def test_metadata_automatic_count_uses_the_shared_helper(self):
        store, key = self._structural()
        row = next(
            item for item in store.exclusions if item["frame_key"] == key
        )
        # Legacy row: structural source but automatic flag not set.
        row["automatic"] = "0"
        self.assertTrue(is_automatic_row(row))
        store.save_exclusions()

        counts = store.metadata["counts"]
        summary = exclusion_summary(store)
        dataset_summary = show.summarize(store)
        self.assertEqual(counts["automatic_exclusions"], 1)
        self.assertEqual(summary["automatic"], 1)
        self.assertEqual(dataset_summary.automatic_exclusions, 1)

        reloaded = self._reload()
        self.assertEqual(reloaded.metadata["counts"]["automatic_exclusions"], 1)
        self.assertEqual(exclusion_summary(reloaded)["automatic"], 1)

    def test_save_normalizes_duplicate_active_rows(self):
        store, key = self._structural()
        # Simulate a legacy/manual duplicate without going through the API.
        store.exclusions.append(
            {
                "frame_key": key,
                "reason": "off_specimen",
                "source": "manual",
                "timestamp": "2026-01-01T00:00:00Z",
                "automatic": "0",
                "active": "1",
            }
        )
        store.save_exclusions()

        active = [row for row in store.exclusions if row["frame_key"] == key
                  and row["active"] == "1"]
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["source"], "structural")
        self.assertEqual(active[0]["automatic"], "1")
        self.assertTrue(
            any(
                row["action"] == "include"
                and row["reason"] == DEDUPE_EXCLUSION_REASON
                for row in store.exclusions_log
            )
        )
        reloaded = self._reload()
        self.assertEqual(len(reloaded.active_exclusions()), 1)


class ShowAndCliTest(ExclusionTestBase):
    def _mixed_dataset(self):
        store = self._open()
        lif = self._lif("mixed.lif")
        names = ["fishA_1dph_1_f", "fishB_1dph_1_f", "fishC_1dph_1_f"]
        metas = [_meta(index, name) for index, name in enumerate(names)]
        path = self._csv(
            {
                names[0]: _points(14),
                names[1]: _points(13),  # structural wrong_count
                names[2]: _points(14),
            }
        )
        self._add(store, lif, path, metas, val_fraction=0.0)
        key_a = f"{lif.resolve()}#0000"
        key_c = f"{lif.resolve()}#0002"
        exclude_frames(store, [key_a], "off_specimen", source="manual")
        exclude_frames(store, [key_c], "duplicate", source="review")
        return store, key_a, key_c

    def test_counts_by_reason_and_source(self):
        _store, key_a, key_c = self._mixed_dataset()
        store = self._reload()
        summary = exclusion_summary(store)
        self.assertEqual(summary["active"], 3)
        self.assertEqual(summary["frames"], 3)
        self.assertEqual(summary["automatic"], 1)
        self.assertEqual(
            summary["by_reason"],
            {"duplicate": 1, "off_specimen": 1, "wrong_count": 1},
        )
        self.assertEqual(
            summary["by_source"],
            {"manual": 1, "review": 1, "structural": 1},
        )

        dataset_summary = show.summarize(store)
        self.assertEqual(dataset_summary.active_exclusions, 3)
        self.assertEqual(dataset_summary.automatic_exclusions, 1)
        self.assertEqual(dataset_summary.exclusion_reasons, summary["by_reason"])
        self.assertEqual(dataset_summary.exclusion_sources, summary["by_source"])
        text = dataset_summary.render()
        self.assertIn("exclusions: 3 active", text)
        self.assertIn("off_specimen=1", text)
        self.assertIn("exclusion sources: manual=1 review=1 structural=1", text)
        self.assertIn("auto exclusions: 1", text)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["dataset", "show", "--data", str(self.data)])
        self.assertEqual(code, 0)
        self.assertIn("exclusions: 3 active", out.getvalue())
        self.assertIn("structural=1", out.getvalue())

    def test_cli_exclude_and_include_exit_codes(self):
        store, key_a, _key_c = self._mixed_dataset()
        # Excluding an already excluded frame updates it and still succeeds.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main([
                "dataset", "exclude", "--data", str(self.data), key_a,
                "--reason", "still_off_specimen", "--source", "manual",
            ])
        self.assertEqual(code, 0)
        self.assertIn("1 frame(s) excluded: 0 new, 1 updated", out.getvalue())
        self.assertEqual(
            len([row for row in self._reload().exclusions
                 if row["frame_key"] == key_a]),
            1,
        )

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main([
                "dataset", "include", "--data", str(self.data), key_a,
            ])
        self.assertEqual(code, 0)
        self.assertIn("1 frame(s) included", out.getvalue())

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main([
                "dataset", "include", "--data", str(self.data), "missing#0000",
            ])
        self.assertEqual(code, 2)
        self.assertIn("unknown frame key", err.getvalue())

    def test_cli_exclude_requires_dataset(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main([
                "dataset", "exclude", "--data", str(self.root / "missing"),
                "fish#0000", "--reason", "off_specimen",
            ])
        self.assertEqual(code, 2)
        self.assertIn("not a dataset", err.getvalue())


if __name__ == "__main__":
    unittest.main()
