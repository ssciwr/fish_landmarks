# Manifest quality flags and z-stack exclusion

Status: resolved
Type: task
Blocked by:

## Question

Add a first-class quality flag to the manifest and exclude all z-stack frames from `usable`.

Requirements:
- Add a `quality` column to `frames.csv` (and a quality status in `landmarks.csv` if useful), e.g. `ok`, `z_stack`, `off_specimen`, `multi_specimen`, `edge_points`.
- Set every `z_stack` frame to a non-usable status and exclude it from `usable`; it remains in `frames.csv` for provenance.
- Flag the known anomalies from the overlay verification: `4-2_1dph_1_f` as `off_specimen`, `32-2_5dph_1_s` as `multi_specimen`, and the minor edge cases as `edge_points`. Keep them in the manifest with the flag.
- Regenerate `frames.csv`, `landmarks.csv`, `summary.md`, and `split.csv` (the split must be built from usable, `quality == ok` frames only). Keep the same fish-level split rule and holdout fish where possible.
- Report the new counts and whether the holdout changed.

Do not change the coordinate conversion or landmark order.

## Answer

Added a first-class `quality` column to `frames.csv` and `landmarks.csv` and
regenerated all four derived files.

**Status counts (2,344 frames)**

| status | frames |
|---|---:|
| usable | 1,847 |
| unlabelled | 468 |
| z_stack | 23 |
| out_of_frame | 4 |
| sentinel | 1 |
| wrong_count | 1 |

**Quality counts**

| quality | frames |
|---|---:|
| ok | 1,843 |
| unlabelled | 468 |
| z_stack | 23 |
| out_of_frame | 4 |
| edge_points | 2 |
| multi_specimen | 1 |
| off_specimen | 1 |
| sentinel | 1 |
| wrong_count | 1 |

- All 23 multi-z image elements are now `status=z_stack` / `quality=z_stack`,
  detected from `z > 1` (the same frames carry the `z_stack=N` note). They stay
  in `frames.csv` for provenance. Ten were previously `usable`: the nine
  `60-1_3dph_*_zs/Series001` labels plus `11-1_3dph_06_f`; one was previously
  `out_of_frame` and is now `z_stack`; twelve were previously `unlabelled`.
- Quality anomalies are flagged by exact `frame_name`: `4-2_1dph_1_f`
  (`off_specimen`), `32-2_5dph_1_s` (`multi_specimen`), `49-1_3dph_1_s` and
  `33-1_stage35_2_f` (`edge_points`). They keep `status=usable` so their
  provenance and point counts are visible, but their quality is not `ok`.
- `usable` for downstream work now means `status == usable AND quality == ok`:
  **1,843** frames (frontal 1,016, sagittal 827), down from 1,857.

**Split**

`make_split.py` now filters on `status == usable AND quality == ok`. The
ticket-06 holdout fish are retained when still valid, with the existing
coverage search as fallback, so the holdout did **not** change:

- Frontal: `13-2, 38-2, 58-2` — 208 / 1,016 frames (20.5%).
- Sagittal: `11-1, 49-1, 58-2` — 166 / 827 frames (20.1%; one `49-1`
  `edge_points` frame dropped).

`split.csv` has 1,843 rows and contains only eligible frames. Coordinate
conversion and landmark order were not changed; spot checks on
`10-1_1dph_1_f` and `84-2_5dph_1_f` show identical frame metadata and
landmark coordinates (14/14 each).

