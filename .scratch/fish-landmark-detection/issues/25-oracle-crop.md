# Oracle-crop ceiling for RoMa

Status: resolved
Type: task
Blocked by: 23

## Question

How much of the RoMa error is multi-fish ambiguity versus domain shift?

Run a ceiling experiment on the holdout:

1. **Oracle target crop**: crop each holdout frame to its GT landmark bounding box + margin.
2. **Oracle reference crop**: crop the selected reference frame to its own landmark bounding box + margin.
3. Run RoMa on the cropped pair, warp the reference landmarks, map back to full-frame coordinates, and score with `experiments/evaluate.py`.

Conditions:
- both oracle crops;
- oracle target crop only (full reference);
- oracle reference crop only (full target);
- full frame (existing `roma_clean/nearest3` baseline).

Use the same holdout split and clean references. Report median/p90/p95/max µm, PCK@10 µm, and wrong-animal counts.

Decision rule:
- If oracle cropping reaches ≤10 µm, target-fish disambiguation is the bottleneck; build a crop/selection stage.
- If it stays >20 µm, the residual is domain shift; prioritise fine-tuning or a direct detector.

## Answer

**Oracle cropping does not fix RoMa. The residual is domain shift.**

Implemented `experiments/roma_oracle_crop.py`. Holdout 374 frames (208 f, 166
s), clean train-only references from the `roma_clean/nearest3` pool (top-3,
same weighted-median fusion), RoMa `roma_outdoor` at coarse 560 / upsample 864,
`symmetric=False`, RGB composite. Crop = GT-landmark bbox padded by
`max(15% * bbox_size, 40 px)` per axis, clamped to the image; each reference is
cropped to its own GT bbox. Predictions are mapped back to full-frame pixels
before `experiments/evaluate.py`. The `full` condition reproduces
`roma_clean/nearest3` exactly (identical 4,406 predictions, median 31.13 µm,
p95 1349.77 µm, PCK@10 0.1037).

Full holdout (4,406 landmarks / 374 frames):

| condition | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | wrong-animal (frame median >100 µm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| both_crop | 34.78 | 539.82 | 725.94 | 1195.74 | 0.0876 | 0/374 | 98/374 |
| target_crop | 33.26 | 515.34 | 688.56 | 1184.33 | 0.1044 | 0/374 | 99/374 |
| ref_crop | 32.01 | 1102.30 | 1330.79 | 4166.26 | 0.1105 | 0/374 | 93/374 |
| full (baseline) | 31.13 | 1103.95 | 1349.77 | 3507.08 | 0.1037 | 0/374 | 85/374 |

By view (median / p95 / PCK@10):

| condition | f | s |
|---|---|---|
| both_crop | 31.17 / 648.51 / 0.1006 | 54.76 / 803.13 / 0.0622 |
| target_crop | 29.85 / 646.66 / 0.1150 | 46.91 / 751.00 / 0.0837 |
| ref_crop | 27.31 / 1136.56 / 0.1284 | 51.22 / 1494.04 / 0.0756 |
| full | 28.72 / 1325.28 / 0.1154 | 40.32 / 1358.80 / 0.0810 |

Latency is ~1.2–1.3 s/frame per condition, peak allocated VRAM 3.73 GiB.

**Reading:** no cropped condition reaches even the 20 µm band. The best
cropped median (32.01 µm, `ref_crop`) is *worse* than the full-frame baseline
(31.13 µm); the target-crop variants sit at 33.3–34.8 µm. Cropping does
suppress the catastrophic tail — `target_crop` cuts p95 from 1349 to 689 µm,
max from 3.5 mm to 1.2 mm, and frames with max >1 mm from 97 to 13 — but the
~30 µm floor remains and whole-frame wrong-animal counts do not improve
(85 → 93–99). Removing multi-fish ambiguity therefore does not make the
correctly-locked predictions accurate; they were already at 23–28 µm in ticket
09. Per the decision rule (**stays >20 µm**), the residual is domain shift;
prioritise fine-tuning or a direct detector rather than a crop/selection stage.

Artifacts: `.scratch/fish-landmark-detection/experiments/roma_oracle_crop/`
(`summary.md`, `summary.json`, and per-condition `metrics.csv`,
`frame_metrics.csv`, `predictions.csv`, `crops.csv`, `report.md`,
`failures.png`).
