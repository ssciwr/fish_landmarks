# Multi-fish detection and per-fish landmark prediction

Status: resolved
Type: task
Blocked by: 13

## Progress

**BLOCKED 2026-12-04 — host GPU driver/library mismatch, not a code or flag
problem.** Work stopped before any model run.

- `nvidia-smi` → `Failed to initialize NVML: Driver/library version mismatch`
  (`NVML library version: 580.196`).
- PyTorch → `CUDA error 804: forward compatibility was attempted on non supported
  HW`; `torch.cuda.is_available()` is `False`.
- The running kernel module is **580.178.04**
  (`/proc/driver/nvidia/version`), while the on-disk module and userspace
  libraries are **580.196.07** (`modinfo nvidia`, `libnvidia-ml.so.580.196.07`,
  `libcuda.so.580.196.07`). The module was not reloaded after the driver update.

Fix (host, requires root/reboot):
`sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia && sudo modprobe nvidia`
or a reboot. Then confirm:
`nvidia-smi` and
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -c "import torch; print(torch.cuda.is_available())"`
should both work. Resume this ticket only after that check prints `True`.

## Question

Can the CLI detect **every fish** in a frame and run the view-specific heatmap
for each, so a multi-fish well yields one landmark set per fish — and does the
GT-matched fish meet the revised **median ≤ 15 µm** bar?

Context: the shipped single-target selector reaches only **72.3%** GT hit and
**21.65 µm** median. On the 92 missed frames, giving the model the correct box
drops them to **15.43 µm / 15 wrong-animal**, so detection is the bottleneck. A
sample of 12 holdout frames produced **5–16 plausible dark/blue components**
(fragments, debris, duplicate dark/blue masks), so dedup/filtering is required.

Plan:

1. **Candidate generation.** Extend `src/fish_landmarks/selector.py` to return
   *all* fish candidates, not one. Improve the dark/blue Otsu masks with a
   train-calibrated morphology kernel to merge head/body fragments, deduplicate
   across the two masks by IoU/centre distance, and filter by side/aspect/area
   ranges measured on the train split. No holdout tuning.
2. **Candidate scoring.** Train a **train-only** classifier on crop descriptors
   (simple shape/texture features; optionally DINOv2 ViT-L/14 mean patch
   embedding, weights at `weights/dinov2_vitl14_pretrain.pth`) to separate real
   fish from debris/fragments. Report train precision/recall; the classifier is
   a filter/ranker, not the landmark model.
3. **Per-fish prediction.** Crop each retained candidate box +20% margin, run the
   view-specific W32 heatmap, and emit one row group per fish. Extend the CSV to
   `label,frame_key,fish_id,fish_x0,fish_y0,fish_x1,fish_y1,landmark_index,x,y,confidence`.
   Add `--max-fish` and `--min-fish-score`; keep `--target-box` as a
   single-box override (one fish only).
4. **Evaluate on the 332-frame holdout** (never infer with GT):
   - detection recall: fraction of frames with any predicted box IoU ≥ 0.5
     against the GT landmark bbox;
   - matched-fish accuracy: choose the best-overlap predicted box **at scoring
     only**, then score its landmarks (median/p90/p95/max, PCK@10,
     wrong-animal, frames all ≤10);
   - extra-fish count / precision, and latency vs number of fish.
5. **Decision rule:** promote if detection recall ≥ 0.95 and matched-fish median
   ≤ 15 µm. Otherwise record the gap, the operating point, and whether precision
   or recall is limiting.

Deliverable: code + report under
`.scratch/fish-landmark-detection/experiments/multifish/`, ticket Answer, and an
updated README/contract note. Do NOT edit `map.md`.

## Progress

Historical blocker (since resolved): **GPU unavailable environment-wide.** Work
stopped temporarily on 2026-12-04; the driver was restored and the ticket was
completed. The original blocker note is preserved below.

- `nvidia-smi` fails with `Failed to initialize NVML: Driver/library version
  mismatch` (NVML `580.196.07` vs kernel module `580.178.04`). PyTorch reports
  CUDA error 804 (`forward compatibility was attempted on non supported HW`);
  `torch.cuda.is_available()` is `False`. This is a host driver/module mismatch,
  not a code or flag issue. No sudo/reboot is available.
- A CPU fallback works but is ~0.5–0.7 s per 384 px crop, so the full
  train-classifier + 332-frame holdout planning was not started. All exploratory
  scripts live under `/tmp/opencode/mf/`; no `src/fish_landmarks/` file, no
  README/contract note, and no experiment report has been changed.
- Exploratory findings on train frames only (CPU, no holdout tuning): coarse
  dark/blue Otsu components + thickest-column head points give a candidate head
  point inside the GT landmark box in 191/200 frames; a fixed view-median box
  around that point reaches IoU≥0.5 in only ~75% of frames, so box calibration is
  the main detection gap. Dense head-region proposals reach ~96% IoU≥0.5
  (oracle over proposals). Running the shipped W32 predictor on each coarse
  candidate and using the predicted landmark bbox raises detection IoU≥0.5 to
  ~87% on a 60-frame train sample; failures cluster in low-alignment frames where
  the GT labels sit off the visible fish head. A cheap shape/texture + patch
  classifier over dense proposals was being prepared to rank the true box into
  top-K when the host restarted and the GPU blocker was confirmed.
- Resume prerequisite: restore a matching NVIDIA driver/kernel module (or
  provide an equivalent CUDA host). Then implement `selector.py` multi-fish
  candidates, the train-only classifier/filter, the per-fish CSV schema, and the
  332-frame holdout evaluation as specified above.
- Resume update: the GPU was restored. Multi-fish candidates, the train-only
  classifier, the per-fish schema and the 332-frame holdout run are complete;
  see `## Answer`.

## Answer

**Shipped the multi-fish path. Detection recall passes (95.78 % at IoU ≥ 0.5),
but the GT-matched median is 15.155 µm, 0.155 µm over the 15 µm bar, so the
multi-fish default is not promoted. The bar was not relaxed. The `--target-box`
single-fish path remains the accurate fallback.**

Holdout, 332 frames / 3,958 landmarks, no holdout tuning:

| metric | value |
|---|---:|
| detection recall, IoU ≥ 0.5 | **95.78 %** (318/332) |
| detection recall, IoU ≥ 0.3 | 97.59 % |
| GT centre inside a box | 96.99 % |
| candidate-proposal oracle, IoU ≥ 0.5 | 98.49 % |
| selected top-50 pool, IoU ≥ 0.5 | 97.29 % |
| matched median / p90 / p95 / max | **15.155 / 43.904 / 99.242 / 1,824.260 µm** |
| matched PCK@10 µm | 0.2842 |
| frames all ≤10 µm | 0/332 |
| wrong-animal (frame median >100 µm) | 18/332 |
| mean fish/frame | 9.99 |
| GT-specific box precision | 10.07 % |
| latency | 2.83 s/frame (selector 1.79, predict 1.03) |
| peak VRAM | 1.53 GiB |

Per view: frontal recall 97.94 %, matched median 14.644 µm, p95 51.110, PCK
0.2946, 4 wrong-animal; sagittal recall 92.75 %, median 16.481 µm, p95 403.755,
PCK 0.2617, 14 wrong-animal. On the 318 detected frames the matched frame-median
is 14.30 µm; the 14 misses are 458.7 µm and account for 14 of 18 wrong-animal
frames. **The limiter is sagittal target identity + the residual box/label
alignment, not overall recall or proposal generation** (candidate oracle
98.49 %, selected pool 97.29 %). The extra boxes are mostly other real fish, so
the GT-specific 10.07 % precision is not a debris rate.

Implementation:

- `src/fish_landmarks/selector.py`: dense dark/blue Otsu proposals at kernels
  7–21, thickest-column/head-region/bbox/thick-band centres, train-median /
  scale / thickness / wide / component boxes, IoU dedup, score NMS; legacy
  `select_target_box` kept for `--target-box`.
- `src/fish_landmarks/fish_classifier.py` + `weights/fish_candidate_clf.pt`:
  train-only fish/debris CNN (24×24 grayscale + dark/blue masks + 30 geometry
  features). Fit precision/recall at p≥0.5: 0.731 / 0.984; fish-grouped train
  validation: 0.646 / 0.628. It is used as a top-50 ranker, not a hard filter;
  validation top-50 proposal recall is 89.3 %, and heatmap refinement lifts the
  top-10 refined recall to 97.3 %.
- `src/fish_landmarks/pipeline.py`: batched `predict_batch` (16 crops).
- CSV schema now
  `label,frame_key,fish_id,fish_x0,fish_y0,fish_x1,fish_y1,landmark_index,x,y,confidence`;
  flags `--max-fish` (default 10), `--min-fish-score` (default 0),
  `--candidate-model`; `--target-box` emits one fish with the supplied box.
- `tests/test_smoke.py`: 8 tests passing (view inference, crop geometry, DARK,
  legacy selector, proposals/NMS, schema, parser).

Operating point (`--pool 50`, second-pass landmarks, `--max-fish 10`) was chosen
on the train-only fish-grouped validation carve-out (80 frames: 96.25 % recall,
8.21 µm median), not on the holdout. Report, predictions, per-frame metrics,
analysis, failure gallery and matched evaluator artefacts:
`.scratch/fish-landmark-detection/experiments/multifish/` (`report.md`,
`predictions_multifish.csv`, `predictions_matched.csv`, `per_frame.csv`,
`detection_summary.json`, `analysis.json`, `failure_gallery.png`,
`matched_eval/`). Reproduce with `run_holdout.py`, `experiments/evaluate.py`,
`analyze.py`, `make_gallery.py`; classifier retraining with
`train_candidate_classifier.py`.
