# Dataset manifest and canonicalization

Status: resolved
Type: task
Blocked by: 02

## Question

What is the canonical, reproducible dataset manifest every experiment and the CLI will use?

Build a manifest with one row per labelled frame:

- source `.lif`, frame index, frame name, view (frontal/sagittal), fish id, stage, batch;
- LIF scale (µm/px) and the resulting µm-per-training-unit factor;
- green-channel index (from ticket 02);
- landmark rows in a canonical order, with `x,y` converted to input-image pixels (CSV ÷ 2);
- a status column: usable / unmatched-label / out-of-frame / sentinel / wrong-order.

Also resolve the frontal Batch1 ordering: can it be canonicalized to match Batches 2–6 (find and record the permutation), or must it be dropped? Report usable frame counts per view, batch, and stage.

Deliverable: a manifest file plus a short report under `.scratch/fish-landmark-detection/data/`.

## Answer

Built the canonical manifest with `.venv/bin/python .scratch/fish-landmark-detection/data/build_manifest.py`. Outputs:

- `.scratch/fish-landmark-detection/data/frames.csv` — one row per LIF image element, with scale, green channel, matched label point count and status.
- `.scratch/fish-landmark-detection/data/landmarks.csv` — long format, `x = x_csv / 2`, `y = y_csv / 2`, 0-based `landmark_index`.
- `.scratch/fish-landmark-detection/data/summary.md` — full counts, exclusions, duplicate/malformed labels, ordering analysis.
- `.scratch/fish-landmark-detection/data/unmatched_labels.csv` — the 252 CSV labels with no unambiguous LIF frame.
- `.scratch/fish-landmark-detection/data/build_manifest.py` — deterministic rebuild script.

**Counts.** 2,344 LIF image elements (2,342 distinct normalized frame identities; the charting note's 2,342 came from the two name collisions). 2,116 CSV labels; 1,864 matched to exactly one LIF frame, 252 unmatched. Statuses: **1,576 usable**, 480 unlabelled, 286 out-of-frame after ÷2, 1 sentinel, 1 wrong-count, 0 wrong-order. Usable totals: **frontal 818, sagittal 758**. Per view/batch/stage tables are in `summary.md`.

**Batch1 decision.** Procrustes + Hungarian against the Batches 2–6 frontal mean recovers the **identity permutation** (`[0..13]`), so Batch1 frontal is already canonical and needs **no reordering**; all non-excluded Batch1 frontal labels remain usable. Sagittal is likewise identity-consistent (`[0..8]`). The charting note about different Batch1 frontal ordering was not reproduced after parsing the mixed decimal-comma `x` values correctly.

Notable exclusions/flags: `84-2_1dph_05_s` has 8 sagittal points (`wrong_count`); `58-2_5dph_9_f` has the raw sentinel `999,722`; 11 matched labels point at multi-z image elements and are noted `z_stack=...`. Duplicate frame names (`4-2_5dph_25_s`, `39-1_3dph_2_f`/`39-1_3dph_02_f`) are resolved and documented.
