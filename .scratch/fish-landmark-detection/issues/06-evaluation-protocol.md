# Evaluation protocol and holdout split

Status: resolved
Type: grilling
Blocked by: 01

## Question

Formalize the evaluation used to accept or reject an approach.

- Fish-grouped holdout: how many fish per view, how selected, and how near-duplicate frames are kept out of training.
- µm conversion: use the LIF scale metadata; decide how to treat frames with missing/degenerate scale.
- Metrics: per-landmark error in µm, PCK@10 µm, per-view / per-batch / per-stage breakdown, and a failure-case gallery.
- Pass/fail: 100% within 10 µm is the target; define what counts as "close enough to continue" vs "needs RoMa/fine-tuning".
- How the unlabelled `Test_dataset/1190501_firsthalf.lif` is used (smoke test only, or manual spot-check).

Deliverable: an evaluation spec plus a concrete split file (frame ids) that all experiments reuse.

## Answer

Split and protocol are fixed.

**Split** — `.scratch/fish-landmark-detection/data/split.csv` (generator: `make_split.py`).
Whole-fish holdout, ~20% of fish per view, deterministic coverage search over batches/stages.

- Frontal: holdout fish `13-2, 38-2, 58-2` (208 / 1,019 frames, 20.4%; 4 batches, all 6 stages).
- Sagittal: holdout fish `11-1, 49-1, 58-2` (167 / 838 frames, 19.9%; 3 batches, all 3 stages).
- No fish appears in both splits. References (fixed atlas and nearest search) come from `train` only.

**Metrics** — per landmark:
`dx_um = (x_pred - x_gt) / scale_x`, `dy_um = (y_pred - y_gt) / scale_y`, `err_um = hypot(dx_um, dy_um)`.
`scale` is LIF pixels per µm. A frame without scale is a hard error.

Report, per view / batch / stage / landmark: n, median/p90/p95/max µm, PCK@10 µm, and the fraction of frames with **all** landmarks ≤10 µm. Save a failure gallery.

**Acceptance** — target 100% of landmarks within 10 µm on holdout. If PCK@10 µm <0.99 or p95 >10 µm, the approach is not good enough: try 10b (global transform), then fine-tuning, then RoMa. Record the exact gap, not a rounded pass.

**Test dataset** — `Test_dataset/1190501_firsthalf.lif` is unlabelled; use it for smoke/QC only, never for scoring.

**Note** — 10 µm may be below annotation noise on some frames; inspect the failure gallery before declaring a method broken.
