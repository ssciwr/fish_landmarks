# Implement the CLI

Status: resolved
Type: task
Blocked by: 07, 05, 11

## Question

Build the Python package and console entry point for the chosen approach.

Requirements:
- `.lif` file or directory input; per-frame prediction;
- reference modes `fixed|nearest|user` implemented modularly;
- green-channel resolution from metadata with `--channels` (default all) and `--channel` override;
- output `label,x,y,confidence` in input-image pixels (`--coord-frame training` optional);
- graceful, explicit failures (missing weights, missing scale, bad reference, unreadable frame).

Acceptance: runs end-to-end on a sample `.lif` and emits a valid CSV; no hidden global state; reusable prediction core separate from the CLI layer.

## Progress

Contract settled in ticket 11; build to it. Key additions:

- Ship the **pretrained-W32 direct heatmap** (384 crop +20% margin, stride-2,
  DARK decode) with checkpoints copied to `weights/heatmap_fish_w32/{sagittal,frontal}.pt`
  from `.scratch/fish-landmark-detection/experiments/heatmap_precision/baseline384_s2/`.
- **Target-fish selection is required** (ticket 36): classical dark/blue Otsu +
  morphology candidates, train-derived positional/shape prior, `--target-box`
  override. No holdout tuning; explicit failure if no plausible candidate.
- Drop reference modes (ticket 05); reference-free only.
- One CSV per `.lif`: `label,frame_key,landmark_index,x,y,confidence`, input pixels.
- Reusable core (`loader`, `selector`, `model`, `heatmaps`, `io`) separate from CLI.

## Answer

Shipped the `fish-landmarks` package and `predict` console command.

**Pipeline.** ImageNet HRNet-W32 direct heatmap (`arch=hrnet_w32`, K=9/14,
stride 2, σ=2, crop 384, margin 20 %, DARK decode), reference-free. The trained
checkpoints were copied, not retrained:

- `weights/heatmap_fish_w32/sagittal.pt` ← `.../baseline384_s2/sagittal/model.pt`
- `weights/heatmap_fish_w32/frontal.pt` ← `.../baseline384_s2/frontal/model.pt`

**Package.** `src/fish_landmarks/{loader,model,heatmaps,selector,pipeline,io,cli}.py`
plus `__init__.py` (`main()` → CLI), `__main__.py`, and
`selector_prior.json` (train-split-only positional/shape prior). `pyproject.toml`
keeps `fish-landmarks = "fish_landmarks:main"`. No Docker.

**Exact invocations (from the repo root).**

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# GT target box path (58-2 sagittal); 95 frames × 9 = 855 rows
fish-landmarks predict data/Images/Batch1/58-2.lif --view s \
  --out /tmp/opencode/cli_smoke \
  --target-box 75.5,391.5,363.5,562.5

# auto target-fish selector on the same file
fish-landmarks predict data/Images/Batch1/58-2.lif --view s \
  --out /tmp/opencode/cli_auto

# directory input: one CSV per .lif
fish-landmarks predict /tmp/opencode/lifdir --out /tmp/opencode/cli_dir
fish-landmarks predict /tmp/opencode/lifdir --out /tmp/opencode/cli_dir   # exits 2
fish-landmarks predict /tmp/opencode/lifdir --out /tmp/opencode/cli_dir --overwrite

# unlabelled test set (view inferred per frame)
fish-landmarks predict data/Test_dataset/1190501_firsthalf.lif \
  --out /tmp/opencode/cli_test
```

**Output schema / counts.** One CSV per input `.lif`,
`<out>/<lif-stem>.csv`, columns
`label,frame_key,landmark_index,x,y,confidence`; one row per frame × landmark;
`x,y` in input-image pixels. `label = frame_key = <lif-path>#NNNN`.

- `58-2.lif --view s`: **855 rows / 95 frames** (9 landmarks each), finite
  x/y/confidence.
- Two-file directory: `4-2_.lif` **1,325 rows / 115 frames**, `58-2.lif`
  **2,185 rows / 190 frames**, total **3,510 rows**. Re-running without
  `--overwrite` exits 2; with `--overwrite` it succeeds.
- `data/Test_dataset/1190501_firsthalf.lif`: **1,049 rows / 91 frames**
  (46 frontal × 14 + 45 sagittal × 9), no rejects. Names are `11905_01_A1F` /
  `...A1S`; view is inferred from the trailing F/S and the file has no stage
  token or manifest entry.

**Validation.** `--target-box` with per-frame GT boxes via
`fish_landmarks.pipeline.Predictor`, scored by `experiments/evaluate.py` on a
deterministic 80-frame clean-holdout sample (920 landmarks):

- **median 15.014 µm, p95 68.125, max 1,178.57, PCK@10 0.2652**, 920/920
  landmarks, 80/80 frames.
- Full clean holdout reproduces the baseline exactly: sagittal median
  **16.43 µm**, frontal **14.33 µm** (baseline overall 14.90 µm).

**Auto selector.** Model-independent dark/blue Otsu + morphology candidates,
head point (thickest column), train-derived bimodal positional/size prior. On
the 332-frame clean holdout: hit (selected box covers ≥50 % of GT landmarks)
**99/138 = 71.7 % sagittal**, **141/194 = 72.7 % frontal**; IoU ≥ 0.1
**82.6 % / 81.4 %**; median **20.93 µm (s) / 22.05 µm (f)**, p95
1,749 / 1,455 µm; PCK@10 0.2327 / 0.2036; **0 rejected frames**. On the
80-frame sample median 20.29 µm, PCK@10 0.2207. The selector is weak because
multiple fish are often present; the automatic path is the documented fallback,
and `--target-box` is the accurate path.

**Caveats.**

- `--target-box` is one box for all frames of an input in the CLI. For per-frame
  GT boxes, use the reusable `Predictor` core (as the validation script does).
- `confidence` is the raw heatmap peak, a ranking score, not calibrated.
- `--channels` subsets / `--channel` are supported; a single channel is
  replicated to RGB. The model was trained on all three channels.
- `--projection` / `--flip-x` are explicit overrides; default is the first plane
  and no mirror. z-stack recovery is not automatic.
- The accepted bar is median ≤15 µm; 10 µm is not reached and is not claimed.

**Files.** `src/fish_landmarks/*`, `weights/heatmap_fish_w32/*`,
`tests/test_smoke.py`, `README.md`. Smoke tests: `.venv/bin/python -m unittest
tests.test_smoke -v` (6 tests, passes).
