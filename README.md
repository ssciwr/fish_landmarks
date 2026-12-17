# fish-landmarks

![fish landmark review](fish_landmark_review.jpg)

Reference-free fish landmark prediction for Leica `.lif` microscopy frames,
plus a workflow that turns labelled LIF+CSV sources into a reviewable dataset
and reproducible checkpoints.

The predictor finds **every plausible fish** in a frame and predicts the fixed
**9 sagittal / 14 frontal** landmark set for each one. It writes one CSV per
input `.lif`, with one row group per fish.

**Experimental code and models** only suitable for specific data. Code AI generated, models verified manually.

## Contents

- [Overview](#overview)
- [Install](#install)
- [Quick start](#quick-start)
- [Predict](#predict)
- [Review and export](#review-and-export)
- [Dataset workflow](#training-dataset-workflow)
- [Train](#train)
- [Reproducing the shipped models](#reproducing-the-shipped-models)
- [Validation](#validation)
- [Package layout](#package-layout)

## Overview

The package has three parts that share the same landmark conventions and the
same train/validation split:

| command | purpose |
|---|---|
| `fish-landmarks predict` / `review` / `export` | predict landmarks, resolve ambiguous frames, export one fish per frame |
| `fish-landmarks dataset ...` | incremental dataset construction, QC review, exclusions, mirror repair |
| `fish-landmarks train` | train the heatmap and fish/debris models |

Model details:

- ImageNet-initialised HRNet-W32 (`timm`) with Gaussian heatmap targets.
- Crop: candidate fish bbox + 20 % margin, square, resized to 384×384.
- Multi-fish detection: dark/blue Otsu masks at several morphology scales,
  dense head-box proposals, and a train-only fish/debris CNN ranker.
- Reference-free: no atlas or reference frame is used.

## Install

1. Clone this repository and install the package. The console entry point is
   `fish-landmarks`.

   ```bash
   uv sync

   # or install in editable mode into an existing env:
   pip install -e .
   ```

2. [Download the trained weights](https://heibox.uni-heidelberg.de/d/620359634e2a40e6be3e/)
   and place them at the default paths:

   - `weights/heatmap_fish_w32/sagittal.pt`
   - `weights/heatmap_fish_w32/frontal.pt`
   - `weights/fish_candidate_clf.pt` (multi-fish candidate ranker)
  
   For **head-only images** use [these fine tuned models](https://heibox.uni-heidelberg.de/d/77ac030708cb49df8d48/).  
   Select the models during prediction with `--model-dir` and the classifier model for heads with `--candidate-model weights/fish_candidate_clf_head.pt`.
     
## Quick start

```bash
uv sync
fish-landmarks predict data/Images/Batch1/58-2.lif --out out/   # predict
fish-landmarks review out/                                      # resolve ambiguous frames
fish-landmarks export out/                                      # one fish per frame
```

## Training quick start

* Create dataset with `fish-landmarks dataset add --lif <lif> --csv <csv> --view [s/f] --val-fraction 0.1 --data my_dataset`
* Review dataset and mark images for repair `fish-landmarks dataset review --data my_dataset`
* Repair dataset (applies mirror marks) `fish-landmarks dataset repair --data my_dataset`
* Run training/finetuning `fish-landmarks train --data my_dataset --model heatmap --view s
    --finetune weights/heatmap_fish_w32/sagittal.pt --epochs 100
    --out runs/heatmap_s_finetune`

## Predict

Predict one `.lif` file:

```bash
fish-landmarks predict data/Images/Batch1/58-2.lif --out out/
```

Restrict the prediction to a box:

```bash
fish-landmarks predict data/Images/Batch1/58-2.lif \
    --view s --out out/ \
    --target-box 75.5,391.5,363.5,562.5
```

Predict a directory of `.lif` files (one CSV per file):

```bash
fish-landmarks predict data/Images/Batch1 --out out/
```

`--model-dir DIR` points at any run directory written by `fish-landmarks train`
(for example a freshly trained `frontal.pt`), so a trained run can be used for
prediction without copying weights. The default remains
`weights/heatmap_fish_w32`.

### Output format

One CSV per input `.lif`, named `<lif-stem>.csv` in `--out`. One row per
frame × fish × landmark:

```csv
label,frame_key,source_lif,frame_name,view,fish_id,fish_score,fish_x0,fish_y0,fish_x1,fish_y1,landmark_index,x,y,confidence
data/Images/Batch1/58-2.lif#0005,data/Images/Batch1/58-2.lif#0005,data/Images/Batch1/58-2.lif,58-2_5dph_1_f,f,1,0.999,75.5,391.5,363.5,562.5,0,281.6,555.4,0.941406
```

- `label` and `frame_key` are the stable manifest-style key
  `<lif-path>#<frame_index:04d>`.
- `source_lif`, `frame_name`, and `view` let the review GUI load the original
  frame without re-running the model.
- `fish_id` is `1..N` within a frame, ranked by `fish_score` + mean landmark
  confidence (top-1 is `fish_id 1`). The `fish_x0..fish_y1` box is the per-fish
  box used for the final crop (the model-refined head box).
- `fish_score` is the train-only fish/debris classifier probability. It is a
  ranking score, not a calibrated identity probability. The rank weight is
  train-calibrated: 0.85 × mean landmark confidence + 0.15 × `fish_score`.
- `landmark_index` is 0-based: 9 rows for sagittal, 14 for frontal.
- `x,y` are in **input-image pixels**, top-left origin, no y-flip.
- `confidence` is the **raw heatmap peak**. It is a ranking score, not a
  calibrated probability. `--min-confidence` drops rows below a threshold.
- Frames that fail are omitted from the prediction CSV and logged; the run
  exits non-zero if any frame failed. There is no silent best-effort output.

`<out>/stage1_frames.csv` is a sidecar manifest with every attempted frame
(`frame_key,source_lif,frame_name,view,projection,flip_x,coord_frame,status,n_fish`),
including `status=no_fish` frames with zero rows. `review` uses it to queue
no-fish frames and to reload the exact projection/flip used by stage 1.

`--coord-frame training` writes coordinates in the 384×384 model crop frame
instead of input-image pixels. `review`/`export` require the default pixel
coordinates and reject a training-coordinate manifest.

### Prediction flags

| flag | meaning |
|---|---|
| `--out DIR` | required output directory, one `<lif-stem>.csv` per input |
| `--view {f,s}` | force a view and keep only matching frames; otherwise inferred per frame |
| `--channels LIST` | comma-separated LUT names to keep; default `all` (Blue, Green, Red) |
| `--channel NAME` | single-channel override (e.g. `Green`); resolved from `ChannelDescription/@LUTName` |
| `--target-box X0,Y0,X1,Y1` | single-fish bbox in input pixels; bypasses multi-fish selection |
| `--max-fish N` | cap retained fish per frame (default `10`; `<=0` means no cap) |
| `--min-fish-score P` | drop candidates below this fish/debris probability (default `0`) |
| `--candidate-model PATH` | train-only fish/debris classifier (default `weights/fish_candidate_clf.pt`) |
| `--coord-frame {pixels,training}` | output coordinate frame (default `pixels`) |
| `--min-confidence FLOAT` | drop rows below the raw heatmap peak (default `0`) |
| `--overwrite` | replace existing `<lif-stem>.csv` files |
| `--model-dir DIR` | trained inference checkpoints (default `weights/heatmap_fish_w32`) |
| `--projection {max,mean}` | z projection for multi-plane frames (default: first plane) |
| `--flip-x` | mirror input width |

Explicit non-zero failures: missing weights, missing/invalid scale metadata,
bad `--target-box`, unreadable frame, undetectable target fish, existing output
without `--overwrite`, missing/empty stage-1 directory, training-coordinate
stage-1 manifest, or `export --strict` with a pending ambiguous frame.

### Multi-fish selection

The model needs a crop around each fish head, not the whole well. By default the
selector is model-independent and returns every plausible fish:

1. dark (inverse-green) and blue-stain (`B − G`) Otsu masks at morphology
   kernels 7–21 px, connected components;
2. for each component, dense head hypotheses: thickest column, head-region
   centroids, component bbox centre, and columns in the thick head band;
3. each hypothesis gets a train-median, scale-based, thickness-based and
   component-bbox box; near-duplicates are removed by IoU;
4. a **train-only** fish/debris CNN (`weights/fish_candidate_clf.pt`) scores
   each proposal using a 24×24 grayscale crop, the dark/blue masks and 30
   geometry features. Proposals are NMS-ranked into distinct heads;
5. the view-specific heatmap runs on the top candidates, its predicted landmark
   bbox refines each head, and the refined boxes are NMS-deduplicated again.

`--max-fish` caps the retained fish (default 10). `--min-fish-score` filters
the classifier probability (default 0, i.e. keep all plausible heads); it is a
ranking score, not a calibrated probability. `--target-box` bypasses the whole
multi-fish path and emits one fish with the supplied box.

The selector and classifier are trained on the train split only; thresholds are
not tuned on the holdout. On the train-only fish-grouped validation carve-out,
the top-10 refined boxes reach **97.3 %** detection recall at IoU ≥ 0.5 with a
median box IoU of 0.97; the final 80-frame operating-point comparison chose
pool 50 + second-pass landmarks (**96.25 %** recall, **8.21 µm** median). The
full 332-frame holdout measurement is in
`.scratch/fish-landmark-detection/experiments/multifish/report.md`.

## Review and export

Stage 1 predicts every fish; stage 2 asks a human to resolve only the frames
the ambiguity flag cannot auto-accept; stage 3 exports one fish per frame.

```bash
# 1. predict all fish and write <stem>.csv + stage1_frames.csv
fish-landmarks predict data/Images/Batch1/58-2.lif --out out/

# 2. review only the auto-flagged ambiguous frames in a local web app
fish-landmarks review out/
#    opens http://127.0.0.1:8000/; use --port 0 for a free port,
#    --no-browser in SSH/headless sessions, --all to review every frame

# 3. export only the picked fish (reviewed exclusions and no-fish frames skipped)
fish-landmarks export out/
#    writes out/export/<stem>.csv and out/export/export_summary.json
```

`review` works locally or through SSH port-forwarding. The page shows the full
frame with numbered fish boxes and the selected fish's predicted landmarks.
Top-1 is pre-selected.

Keyboard and mouse:

| input | action |
|---|---|
| click a fish box, or `1`..`9` / `0` | choose fish (`0` = fish 10) |
| `Enter` | accept the current fish and advance |
| `X` | mark the frame excluded downstream and advance |
| `←` / `→` | previous / next queued frame |
| `S` | save the current choice, stop the server and quit |

Choices are written incrementally to `out/selections.csv`:

```csv
frame_key,picked_fish_id,excluded,status
data/Images/Batch1/58-2.lif#0000,2,0,reviewed
data/Images/Batch1/58-2.lif#0001,,1,reviewed
```

`status` is `reviewed` for a human decision and `auto` for a frame the flag
auto-accepted. Non-ambiguous frames are filled in as `auto` when `review`
starts, so a session can resume. Frames with no detected fish are always
queued as exclude candidates.

`export` keeps only the selected fish. A reviewed exclusion is skipped, a
no-fish frame is skipped, and a non-ambiguous frame is included as
`selection_status=auto`. An **ambiguous frame with no review decision is
skipped, not silently auto-included**; `export` warns and `--strict` makes that
a non-zero failure. `--out DIR` overrides the export directory and
`--overwrite` replaces existing files.

The ambiguity flag is calibrated on the **train split only** (no holdout
tuning). It combines top-1/top-2 score margin, top-1 mean landmark confidence,
distance from the nearest train positional mode, box shape, and duplicate
top-1/top-2 boxes. The calibrated thresholds live in
`src/fish_landmarks/review_thresholds.json`; `--thresholds PATH` overrides
them. The calibrated default targets roughly a 10 % review queue. The
diagnostic holdout capture and the limits of that target are in the review
report (`.scratch/fish-landmark-detection/experiments/review_gui/report.md`).

### Review and export flags

`review` flags:

| flag | meaning |
|---|---|
| `--host HOST` | bind host (default `127.0.0.1`) |
| `--port PORT` | bind port (default `8000`; `0` picks a free port) |
| `--no-browser` | do not try to open a browser window |
| `--all` | queue every frame instead of only auto-flagged ambiguous frames |
| `--thresholds PATH` | override the calibrated ambiguity thresholds JSON |
| `--selections PATH` | override `DIR/selections.csv` |

`export` flags:

| flag | meaning |
|---|---|
| `--out DIR` | output directory (default `DIR/export`) |
| `--overwrite` | replace existing export CSVs |
| `--strict` | fail if an ambiguous frame has no review decision |
| `--thresholds PATH` / `--selections PATH` | as for `review` |


## Training Dataset workflow

A dataset directory used for preprocessing and
training. `dataset add` stores **references and metadata only**: the LIF and
CSV paths (plus their hashes), frame and landmark rows, split assignments,
exclusions, diagnostic findings, per-frame review state and mirror markers. No
LIF or decoded image is copied.

Schema version 2 files: `metadata.json`, `sources.csv`, `frames.csv`,
`landmarks.csv`, `split.csv`, `unmatched_labels.csv`, `exclusions.csv`,
`exclusions_log.csv`, `flags.csv`, `review.csv` and `provenance.jsonl`. Old
schema datasets (including `decisions.csv` / tier columns) are refused with an
explicit error and must be re-added; there is no migration.

### `dataset add`

```bash
fish-landmarks dataset add --data data/my_dataset \
    --lif data/Images/Batch2/mikk_expand_embryo_1.lif \
    --csv data/Landmarks/Batch2_embryos_1_filtered_csv.csv \
    --view f --val-fraction 0.5 --seed 3
```

- Every LIF image element is recorded, labelled or not.
- CSV labels are matched by exact frame name, then by the normalized
  equivalence used by the existing manifests (including zero-padded numbers).
  An ambiguous match is rejected and the candidate names are listed.
- Structural validation runs immediately. Failures stay as frame/landmark rows
  with an invalid `status`, get an automatic exclusion, and are recorded as
  structural review findings; they are never silently dropped.
- The source view can be declared with `--view f|s`; it declares the view of
  the CSV labels. Labelled frames that conflict with it become
  `view_mismatch`; unlabelled frames of the other view simply stay
  `status=unlabelled` and are not excluded.
- QC **always** runs during `add`: the newly added source is decoded once for
  frame QC and mirror/registration scoring. Findings never block the add; they
  mark frames for review and never exclude usable frames or change coordinates.
- `--replace-labels` is required when a different CSV would replace labels
  already recorded for the same frame. Re-adding the same LIF never duplicates
  frames. Repaired mirror axes and checked state survive a re-add; new or
  changed findings reopen a checked frame.
- `--review` launches the local review app after a successful add;
  `--show-excluded` (with `--review`) appends auto-excluded frames to the end
  of the queue.

The command prints new/updated frame counts, landmark and unmatched label
counts, status counts, the actual split, automatic exclusion counts, QC finding
counts and mirror/registration finding counts.

### `dataset show`

```bash
fish-landmarks dataset show --data data/my_dataset
fish-landmarks dataset show --data data/my_dataset --flags
```

The summary reports source, frame, labelled/usable, landmark, fish, train and
validation counts, status/rejection counts, unmatched labels, active and
automatic exclusions (by reason and source), flagged/checked/pending review
frames, and per-view frame counts. `--flags` appends finding counts by code and
source plus the canonical keys of pending review frames.

### Split semantics

- New datasets record `train` and `validation` rows in `split.csv`.
- Splits are **whole-fish groups** by default. Existing fish keep their split;
  new fish are assigned deterministically from `--val-fraction` and `--seed`.
  The actual frame fraction is reported because a fish can contribute a
  different number of frames.
- A source containing exactly one fish requires `--val-fraction 0.0` or
  `1.0`. Use `--split-by frame` only as a deliberate override; it reports how
  many fish then overlap the two sets.
- Training reads the recorded split directly. A new dataset never invents a
  hidden validation carve-out from train. If a dataset records no validation
  rows, validation is empty and a job that requires validation fails
  explicitly.
- Exclusions are **separate from splits**. `exclude`/`include` never delete
  landmarks and never rewrite `split.csv`; an excluded validation frame remains
  a validation frame, it is simply filtered out of training/evaluation.
- Training uses **every frame that is not excluded**; review findings and
  checked state never affect training inclusion.

### `dataset exclude` / `dataset include`

```bash
fish-landmarks dataset exclude --data data/my_dataset \
    mikk_expand_embryo_1#0000 --reason "bad focus"
fish-landmarks dataset include --data data/my_dataset \
    mikk_expand_embryo_1#0000
```

Keys can be a canonical frame key (`<stored source_lif>#<index:04d>`), a stable
`frame_id`, or a unique `<lif-stem>#<index:04d>` alias. An ambiguous alias fails
and lists every matching canonical key. Exclusions record reason, source and
timestamp; `dataset show` reports counts by reason/source, including automatic
structural exclusions.

`include` restores manual and review exclusions. Including a frame that was
excluded automatically (structural failure) warns and requires `--force`; the
override is logged. Excluding a frame that is already excluded updates its
reason in place; when the existing exclusion is automatic, a declassifying
change is refused without `--force` and the automatic classification is
preserved for an idempotent same-reason update.

### `dataset review`

```bash
fish-landmarks dataset review --data data/my_dataset --port 0 --no-browser
fish-landmarks dataset review --data data/my_dataset --show-excluded
```

There is one review command; `dataset audit` and all tier/model/apply flags are
gone. Findings are written by `add` and `review` only serves stored state.

The queue shows frames that have a finding with `needs_review=1` and are not
checked, excluding auto-excluded structural-failure frames by default. Frames
excluded manually in review stay in the queue until checked. `--show-excluded`
appends auto-excluded frames **at the end** of the list so ambiguous/fixable
frames are reviewed first. Checked frames are skipped permanently in later
sessions (no queue filter); there is no live reload needed while a repair runs.
Including an auto-excluded frame asks one confirmation in the UI.

Each frame has frame-level controls:
- **Mark checked** writes `checked`/`checked_at` in `review.csv`; it does not
  change exclusions or training inclusion.
- **Exclude / Include** toggles a frame exclusion (`source=review`, optional
  reason; defaults to `excluded in review`). Auto-excluded structural frames
  can be included after confirming.
- **Mirror vertical** / **Mirror horizontal** flags the frame's landmarks for
  a later repair along `x -> W - x` and/or `y -> H - y`. Both may be set on one
  frame. The preview buttons show the mirrored view without changing stored
  coordinates.

Findings are diagnostic context only (code/value/threshold/source/evidence);
there are no accept/decline/force decisions and no tiers. Duplicate findings
link to the matched frame.

`review.csv` columns:
`frame_key,checked,checked_at,mirror_vertical,mirror_horizontal,mirror_vertical_applied,mirror_horizontal_applied`.

### Flag codes

Every finding in `flags.csv` has columns
`finding_id,frame_key,landmark_index,code,value,threshold,source,needs_review,evidence,created_at`.
Only the `needs_review` boolean drives queue logic; no code-based branching is
used.

Structural findings (`source=structural`, `needs_review=1`) use the structural
statuses: `wrong_count`, `view_mismatch`, `non_finite`, `gross_out_of_frame`,
`missing_scale`, `missing_dimensions`, `duplicate_label`, `ambiguous_name`,
`collapsed`, `unhandled_z_stack`, `missing_green`, `misregistered`.

QC findings (`source=qc`, `needs_review=1`):

| code | meaning |
|---|---|
| `border_point` | a landmark lies within 2 % of the frame border |
| `weak_mask_support` | the dark/blue mask does not support enough landmark neighbourhoods |
| `degenerate_bbox` | GT landmark bbox has (near) zero area |
| `bbox_aspect` | GT bbox aspect ratio is extreme |
| `bbox_size` | GT bbox is implausibly small or covers almost the frame |
| `landmark_distance_outlier` | an inter-landmark distance is far outside the source distribution |
| `duplicate_frame` | perceptual/pixel hash matches another frame |
| `duplicate_lif` | source LIF hash matches another source |
| `image_unreadable` | the frame could not be decoded for QC |

Mirror/registration findings (`source=mirror`):

| code | needs_review | meaning |
|---|---|---|
| `mirror_scores` | 0 | diagnostic per-frame identity/mirror scores/margin |
| `mirror_suspect` | 1 | strong frame-level evidence that labels are mirrored |
| `mirror_ambiguous` | 1 | mirrored and identity support are too close, or a known ambiguous quality |
| `registration_weak` | 1 | landmarks do not register strongly to the image |

Source-level aggregates (`source_mirror_suspect`) and manual approval flags are
removed.

### `dataset repair`

```bash
fish-landmarks dataset repair --data data/my_dataset
fish-landmarks dataset repair --data data/my_dataset --frames '<frame_key>'
```

`repair` reads the mirror flags in `review.csv` for every selected frame (all
frames with pending mirror flags when `--frames` is omitted) and applies each
pending axis unconditionally: vertical `x -> W - x`, horizontal `y -> H - y`.
Both axes can be applied in one run. There is no `--mirror`,
`--mirror-horizontal`, `--source`, `--force` or evidence gate.

Applied axes are permanent: every landmark row records
`mirrored_vertical`/`mirrored_horizontal` booleans plus `mirror_repair` /
`horizontal_mirror_repair` transform tokens, and `review.csv` marks
`mirror_*_applied=1`. The frame's `label_quality` becomes `mirrored_repaired`;
`x_csv`/`y_csv` keep raw CSV values. Re-running repair reports already-applied
frames and changes no coordinates, preventing double mirroring. Applied axes
are locked in the review UI; reopening review after repair renders repaired
landmarks and shows applied axes checked/locked. Each applied repair appends a
`mirror_repair` event to `provenance.jsonl`. Splits and exclusions are
untouched.

### Migration: legacy manifests

An existing manifest directory (`frames.csv`, `split.csv`, `landmarks.csv`,
without `metadata.json`) is still read by passing it to `train --data DIR`.
Detection is automatic; the new dataset schema is not required for legacy
manifests.

- Legacy `holdout` rows are **never trained on and never evaluated**. They may
  be loaded for provenance/display but are excluded from selectable items.
- A legacy manifest with a literal `validation` split uses it directly.
  Manifests with only `train`/`holdout` keep the shipped behaviour: the heatmap
  and classifier recipes carve a whole-fish validation set out of `train` so
  the shipped recipes remain reproducible. This carve-out applies only to
  legacy manifests; a new dataset with no validation rows stays empty.
- `<manifest-dir>/label_audit.csv` is read automatically when present.
  `--label-audit PATH` is honoured in **both** legacy and dataset mode and
  overrides the source audit. `--drop-bad` drops legacy training frames flagged
  in the effective audit.
- The old module entry points (`python -m fish_landmarks.training.heatmap`,
  `python -m fish_landmarks.training.candidate`) remain compatibility helpers
  for reproducing historical runs. They are not the product path:
  `fish-landmarks train` is.

## Train

```bash
# one frontal heatmap model
fish-landmarks train --data data/my_dataset --model heatmap --view f \
    --epochs 1 --loss mse --out runs/heatmap_f \
    --batch 2 --workers 0 --device auto --overwrite

# the fish/debris candidate classifier (both views by default)
fish-landmarks train --data data/my_dataset --model classifier \
    --epochs 1 --out runs/classifier --workers 0 --device auto --overwrite

# fine-tune an existing model checkpoint on new data
fish-landmarks train --data data/my_dataset --model heatmap --view s \
    --finetune runs/heatmap_s/sagittal.pt --epochs 10 --lr 1e-4 \
    --out runs/heatmap_s_finetune --overwrite
```

`train` resolves `--data` as a dataset directory or a legacy manifest (see
Migration). It fits only `train` frames, validates only `validation` frames,
and applies active dataset exclusions before items, proposals or features are
built. For a new dataset there is no hidden validation carve-out.

Important flags:

| flag | meaning |
|---|---|
| `--data DIR` | dataset directory or legacy manifest directory |
| `--model heatmap\|classifier` | model to train |
| `--view f\|s` | required for heatmap; optional for classifier (default: both) |
| `--epochs N` | heatmap default 120 sagittal / 150 frontal; classifier default 4 |
| `--loss mse\|bce` | heatmap default `mse`; classifier always `bce` |
| `--out RUN_DIR` | run directory (checkpoint + artifacts) |
| `--batch N` | heatmap default 16; classifier default 512 |
| `--workers N` | data-loader workers |
| `--device auto\|cpu\|cuda` | default `auto` |
| `--overwrite` | replace known artifacts in a non-empty run directory |
| `--pretrained none\|timm\|auto\|PATH` | backbone warm start; default `none` |
| `--finetune PATH` | initialise the full model from an existing checkpoint and fine-tune it; incompatible with `--pretrained` |
| `--cache-dir DIR` | crop cache (default `data/cache/heatmap_oracle`, env `FISH_LANDMARK_CACHE`) |
| `--crop-size`, `--margin` | crop geometry (default 384 px, 20 % margin) |
| `--checkpoint NAME` | checkpoint filename inside `--out` |
| `--aug full\|light` | heatmap training augmentation preset (default `full`); `full` uses full-circle rotation `uniform(-180°, 180°)`, scale `0.88–1.14`, translation `±8 %`; `light` uses rotation `±6°`, scale `0.94–1.06`, translation `±3 %` |
| `--fit-fish`, `--val-fish` | classifier overrides for reproducing the shipped split |
| `--label-audit PATH`, `--drop-bad` | legacy audit handling (also honoured in dataset mode for an explicit audit) |

The crop cache is fingerprinted by dataset content (frames, labels, split),
view, crop size, margin and schema version. Exclusions are **not** in the
fingerprint: excluding a frame filters it at load time and never forces a cache
rebuild. Changed labels or frames invalidate the cache.

### Run artifacts and checkpoint naming

A completed run directory contains:

| file | purpose |
|---|---|
| `frontal.pt` / `sagittal.pt` | heatmap checkpoint, named from the view |
| `fish_candidate_clf.pt` | classifier checkpoint (default name) |
| `run_config.json` | resolved command/config, dataset mode, split mode, device, counts |
| `train_meta.json` | status, history, metrics, checkpoint path, timing/VRAM, `k` |
| `events.jsonl` | one JSON object per line: `ts`, `type`, `phase`, progress/metric fields |
| `train.log` | human-readable log |

`--checkpoint NAME` overrides the default checkpoint filename. Heatmap runs
write `sagittal.pt` for `--view s` and `frontal.pt` for `--view f`; the
classifier writes `fish_candidate_clf.pt`. The existing predictor loads any
heatmap run checkpoint directly via `--model-dir RUN_DIR`.

`--finetune PATH` loads an existing checkpoint into the selected model before
training and records the source path in `run_config.json`, `train_meta.json`
and the checkpoint metadata. Heatmap checkpoints must match the selected view,
architecture, stride and landmark count; classifier checkpoints must match the
candidate network geometry and reuse the stored geometry normalisation when
present. An incompatible or missing checkpoint fails before the run directory
is created.

### Output safety and stopping

A non-empty run directory is refused without `--overwrite`. `--overwrite`
removes only known run artifacts (the checkpoint, config/metadata, event log
and log); unrelated user files are left alone. A run that stops early still
writes a checkpoint plus metadata with `status=stopped`.

`request_stop()` sets the in-process flag and creates a `STOP` file; the job
checks it during cache construction and between epochs and ends with
`status=stopped`. In the guided dashboard `s` requests this graceful stop and
keeps watching until the job finishes.

### Guided training TUI

Running `fish-landmarks train` with a missing core argument (`--data`,
`--model`, heatmap `--view`, or `--out`) starts the guided flow **only when
stdin is a TTY**. It prompts for the dataset, model, an optional existing
checkpoint to fine-tune from, view, epochs, loss and output directory, validates
every answer and re-prompts on invalid input. Blank input accepts the shown
default; leaving the fine-tune prompt blank trains from scratch.

Defaults are model/view aware: heatmap defaults to sagittal, 120 epochs and
`mse` (frontal defaults to 150); the classifier defaults to both views, 4
epochs and `bce`. Before starting, the flow prints train/validation frame and
fish counts, exclusion counts, flag counts, and a warning when recommended
exclusions are pending review. Pending recommendations do not block training.

A fully specified invocation runs without prompts even when stdin is not a
TTY. Missing arguments on a non-TTY exit with a usage error listing what is
missing; there is no prompt and no interactive fallback.

While the job runs, the live dashboard shows phase, cache/epoch progress, train
loss, validation metric, best value, elapsed time, ETA and recent log lines.
Keys: `s` requests a graceful stop, `q` closes the dashboard while leaving the
job running, `Enter` refreshes. Detaching never kills training.

## Reproducing the shipped models

The shipped checkpoints are reproducible from a legacy manifest directory with
the same recipes; the product entry point is `fish-landmarks train`. These long
schedules and the legacy module entry points remain available for exact
reproduction; the unified CLI is the supported path for new datasets.

### Heatmap models

This is the shipped recipe: 384 px oracle crop, 20 % margin, Gaussian targets
(σ=2, stride 2), AP-10K HRNet-W32 backbone initialisation, MSE loss, AdamW +
cosine, bf16 autocast, and a whole-fish validation carve-out of the train split
for legacy manifests. The model is saved as `sagittal.pt` / `frontal.pt` in
`--out`.

```bash
# sagittal, 9 landmarks (legacy manifest, shipped schedule)
fish-landmarks train --data data/manifests --model heatmap --view s \
    --pretrained weights/hrnet_w32-36af842e.pth \
    --epochs 120 --loss mse --coord-weight 0 --drop-bad \
    --out weights/heatmap_fish_w32

# frontal, 14 landmarks
fish-landmarks train --data data/manifests --model heatmap --view f \
    --pretrained weights/hrnet_w32-36af842e.pth \
    --epochs 150 --loss mse --coord-weight 0 --drop-bad \
    --out weights/heatmap_fish_w32
```

The legacy module form remains available for compatibility:

```bash
python -m fish_landmarks.training.heatmap --view f \
    --manifest-dir data/manifests \
    --pretrained weights/hrnet_w32-36af842e.pth \
    --epochs 150 --loss mse --coord-weight 0 --drop-bad \
    --out weights/heatmap_fish_w32
```

The checkpoints currently shipped in `weights/` were trained with the older
`--aug full` preset that rotated only `±12°`. The current `--aug full` preset
uses full-circle rotation (`uniform(-180°, 180°)`), so the recipes above
reproduce the current training code rather than the exact previously shipped
weights; reproducing those old checkpoints requires the earlier `±12°`
implementation (the commit before full-circle rotation was introduced).
`--aug light` is unchanged. Both `fish-landmarks train` and the legacy module
entry point use the same `--aug` presets.

`--label-audit PATH` supplies an explicit mirror-repair/bad-label audit; when
omitted, `<manifest-dir>/label_audit.csv` is used if present. The canonical
split already excludes bad labels and bakes the mirror repair into
`landmarks.csv`, so training also works without that file. `--epochs` defaults
to the shipped 120/150 schedule per view. Use `--epochs 1 --no-val` for a quick
smoke run; a full run took ~10 min (sagittal) / ~14 min (frontal) on an RTX
4090.

### Fish/debris candidate classifier

This reproduces `weights/fish_candidate_clf.pt` with the defaults: 350 train
frames from 12 train fish for fitting, 150 train frames from three other train
fish for fish-grouped validation, 4 epochs, seed 0. Proposals come from
`fish_landmarks.selector.generate_proposals`; positives have IoU ≥ 0.5 against
the GT landmark box. Using a legacy manifest through
`fish-landmarks train --data ...` keeps that carve-out; `--fit-fish`/`--val-fish`
override the fish lists explicitly.

```bash
fish-landmarks train --data data/manifests --model classifier \
    --out weights --checkpoint fish_candidate_clf.pt
```

The legacy module form is also kept:

```bash
python -m fish_landmarks.training.candidate \
    --manifest-dir data/manifests \
    --out weights/fish_candidate_clf.pt
```

Both paths print their validation metrics and write a metadata sidecar
(`train_meta.json` / `fish_candidate_clf_train_meta.json`) next to the
checkpoint.

## Validation

### Multi-fish holdout (332 frames, 3,958 landmarks)

The default multi-fish path, scored without GT during inference:

| metric | value |
|---|---:|
| detection recall, IoU ≥ 0.5 | **95.78 %** |
| detection recall, IoU ≥ 0.3 | 97.59 % |
| GT centre inside a predicted box | 96.99 % |
| candidate-proposal oracle, IoU ≥ 0.5 | 98.49 % |
| selected-pool recall (top 50), IoU ≥ 0.5 | 97.29 % |
| matched median / p90 / p95 / max | **15.155 / 43.904 / 99.242 / 1,824.260 µm** |
| matched PCK@10 µm | 0.2842 |
| frames all ≤10 µm | 0/332 |
| wrong-animal frames (median >100 µm) | 18/332 |
| mean fish per frame | 9.99 |
| GT-box precision (boxes with IoU ≥0.5) | 10.1 % |
| latency | **2.83 s/frame** (selector 1.79, predictor 1.03) |
| peak VRAM | 1.53 GiB |

Per view: frontal recall **97.94 %**, matched median **14.64 µm**, p95 51.11,
PCK 0.2946; sagittal recall **92.75 %**, matched median **16.48 µm**, p95
403.75, PCK 0.2617. On the 318 detected frames the matched frame-median is
**14.30 µm**; the 14 misses have a frame-median of 458.7 µm and account for 14
of the 18 wrong-animal frames.

**recall passes (95.78 % ≥ 95 %), but the median 15.155 µm misses the 15 µm bar
by 0.155 µm.** The limiter is the sagittal view (92.75 % recall / 16.48 µm) and
the residual target-fish identity on 14 frames; the candidate oracle (98.49 %)
shows proposal generation is not the bottleneck. The extra boxes are mostly
other real fish in the well, not debris, so the GT-specific 10.1 % box
precision is expected in a multi-fish assay. Full report:
`.scratch/fish-landmark-detection/experiments/multifish/report.md`.

### `--target-box` single-fish path

The `--target-box` path reproduces the ticket-30/34 baseline on the clean
holdout: **median 14.90 µm, p90 43.17, p95 92.28, max 1,171.26, PCK@10 µm
0.2895** (per view: sagittal 16.43 µm, frontal 14.33 µm). It remains the
accurate single-fish fallback.

### Dataset/training tests

Headless tests (fake loaders, no GPU, no weights) cover the dataset primitives,
add/show, exclusions, QC/mirror findings, schema v2 review state and web app,
mirror repair, dataset-aware training jobs, the TUI and the legacy
prediction/review/export surface:

```bash
.venv/bin/python -m pytest tests -q
```

The historical real-data acceptance run lives under
`.scratch/training-interface/acceptance/`; its schema-v1 dataset is not migrated
by schema v2 and must be re-added.

## Package layout

```
src/fish_landmarks/
  loader.py     fixed channel-interleaved LIF reader (Green from LUTName)
  model.py      HRNet-W32 + heatmap head matching the checkpoints
  heatmaps.py   crop affine, normalisation, DARK sub-pixel decode
  selector.py   multi-fish dense proposals + NMS + legacy target-box selector
  fish_classifier.py  train-only fish/debris candidate CNN
  pipeline.py   reusable Predictor core (single/batched predicts, stage-1 fish)
  ambiguity.py  fish ranking + train-calibrated ambiguity risk
  review.py     stage-1 loading, selections I/O, export, stdlib web review app
  review_thresholds.json  calibrated flag thresholds (train split only)
  io.py         LIF discovery, frame keys, multi-fish CSV + manifest writing
  dataset/      incremental dataset, QC, review and repair
    primitives.py  LIF metadata, names, parsing, conversion, split helpers
    add.py         add source, structural validation, split update
    show.py        dataset summary / --flags
    store.py       dataset schema, atomic load/save, aliases, exclusions
    exclusions.py  persistent exclude/include state
    qc.py          frame QC findings
    mirror.py      mirror/registration scoring
    review_state.py per-frame checked/mirror state helpers
    repair.py      review-flag-driven mirror repair
    review.py      frame-level review web app
  training/
    source.py      dataset-vs-legacy resolution, crop-cache fingerprint
    jobs.py        shared job runner: output safety, events, logs, STOP
    heatmap.py     dataset-aware HRNet-W32 heatmap job (legacy entry kept)
    candidate.py   dataset-aware fish/debris classifier job (legacy entry kept)
    cli.py         `fish-landmarks train` argument surface and dispatch
    common.py      manifest loading, oracle-crop cache, augmentation
    losses.py      Gaussian targets, MSE/BCE heatmap loss
    pretrained.py  HRNet backbone warm-start
  tui.py        guided training flow + live dashboard (stdlib only)
  cli.py        argparse `predict`, `review`, `export`, `dataset`, `train`
  __init__.py   main() -> cli
```
