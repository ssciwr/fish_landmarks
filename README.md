# fish-landmarks

![fish landmark review](fish_landmark_review.jpg)

Reference-free fish landmark prediction for Leica `.lif` microscopy frames.
The CLI detects **every plausible fish** in a frame and predicts the fixed
**9 sagittal / 14 frontal** landmark set for each one with a pretrained
ImageNet HRNet-W32 heatmap model. It writes one CSV per input `.lif`, with one
row group per fish.

The shipped operating point is the ticket-30/34/36/38 crop pipeline:

- ImageNet-initialised HRNet-W32 (`timm`), Gaussian heatmap targets (σ=2,
  stride 2), DARK sub-pixel decoding.
- Crop: candidate fish bbox + 20 % margin, square, resized to 384×384.
- Multi-fish detection: dark/blue Otsu masks at several morphology scales,
  dense head-box proposals, and a train-only fish/debris CNN ranker.
- Reference-free: no atlas/reference frame is used.
- Trained checkpoints are in `weights/heatmap_fish_w32/{sagittal,frontal}.pt`
  and `weights/fish_candidate_clf.pt`.

## Install

Download/clone this repository, install the package with `uv` or `pip`

```bash
uv sync

# or install the package in editable mode into an existing env:
pip install -e .
```

[Download the trained weights](https://heibox.uni-heidelberg.de/d/620359634e2a40e6be3e/)
and put them in `weights/heatmap_fish_w32`.

The console entry point is `fish-landmarks`.
The trained checkpoints must exist at `weights/heatmap_fish_w32/sagittal.pt`,
`weights/heatmap_fish_w32/frontal.pt`, and the multi-fish candidate ranker at
`weights/fish_candidate_clf.pt` (the defaults).

## Commands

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

### Two-stage review workflow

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

`review` works locally or through
SSH port-forwarding. The page shows the full frame with numbered fish boxes and
the selected fish's predicted landmarks. Top-1 is pre-selected.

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

`export` keeps only the selected fish. A
reviewed exclusion is skipped, a no-fish frame is skipped, and a non-ambiguous
frame is included as `selection_status=auto`. An **ambiguous frame with no
review decision is skipped, not silently auto-included**; `export` warns and
`--strict` makes that a non-zero failure. `--out DIR` overrides the export
directory and `--overwrite` replaces existing files.

The ambiguity flag is calibrated on the **train split only** (no holdout
tuning). It combines top-1/top-2 score margin, top-1 mean landmark confidence,
distance from the nearest train positional mode, box shape, and duplicate
top-1/top-2 boxes. The calibrated thresholds live in
`src/fish_landmarks/review_thresholds.json`; `--thresholds PATH` overrides
them. The calibrated default targets roughly a 10 % review queue. The
diagnostic holdout capture and the limits of that target are in the review
report (`.scratch/fish-landmark-detection/experiments/review_gui/report.md`).

## Output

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

## Flags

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

Explicit non-zero failures: missing weights, missing/invalid scale metadata,
bad `--target-box`, unreadable frame, undetectable target fish, existing output
without `--overwrite`, missing/empty stage-1 directory, training-coordinate
stage-1 manifest, or `export --strict` with a pending ambiguous frame.

## Multi-fish selection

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

## Training the shipped models

The training recipes are in `fish_landmarks.training` and not not
CLI subcommands. They reproduce the two checkpoints the predictor consumes:
the view-specific HRNet-W32 heatmap models and the fish/debris proposal
classifier. Both fit on the `train` split only; the holdout is never read by
training.

Training expects the canonical dataset manifests in one directory:
`frames.csv` (image metadata), `split.csv` (fish-grouped train/holdout split)
and `landmarks.csv` (long-format usable landmarks). Pass it with
`--manifest-dir DIR`; relative `source_lif` paths are resolved from
`--data-root` (default: the repository root). The training scripts create a
crop cache under `--cache-dir` (default `data/cache/heatmap_oracle`).

### Heatmap models

This is the shipped recipe: 384 px oracle crop, 20 % margin, Gaussian targets
(σ=2, stride 2), AP-10K HRNet-W32 backbone initialisation, MSE loss, AdamW +
cosine, bf16 autocast, and a whole-fish validation carve-out of the train split.
The model is saved as `sagittal.pt` / `frontal.pt` in `--out`.

```bash
# sagittal, 9 landmarks
python -m fish_landmarks.training.heatmap --view s \
    --manifest-dir data/manifests \
    --pretrained weights/hrnet_w32-36af842e.pth \
    --epochs 120 --loss mse --coord-weight 0 --drop-bad \
    --out weights/heatmap_fish_w32

# frontal, 14 landmarks
python -m fish_landmarks.training.heatmap --view f \
    --manifest-dir data/manifests \
    --pretrained weights/hrnet_w32-36af842e.pth \
    --epochs 150 --loss mse --coord-weight 0 --drop-bad \
    --out weights/heatmap_fish_w32
```

`--label-audit PATH` can supply the mirror-repair/bad-label audit; when omitted,
`<manifest-dir>/label_audit.csv` is used if present. The canonical split
already excludes bad labels and bakes the mirror repair into `landmarks.csv`,
so training also works without that file. `--epochs` defaults to the shipped
120/150 schedule per view. Use `--epochs 1 --no-val` for a quick smoke run; a
full run took ~10 min (sagittal) / ~14 min (frontal) on an RTX 4090.

### Fish/debris candidate classifier

This reproduces `weights/fish_candidate_clf.pt` exactly with the defaults:
350 train frames from 12 train fish for fitting, 150 train frames from three
other train fish for fish-grouped validation, 4 epochs, seed 0. Proposals come
from `fish_landmarks.selector.generate_proposals`; positives have IoU ≥ 0.5
against the GT landmark box.

```bash
python -m fish_landmarks.training.candidate \
    --manifest-dir data/manifests \
    --out weights/fish_candidate_clf.pt
```

Both scripts print their validation metrics and write a metadata sidecar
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

**recall passes (95.78 % ≥ 95 %), but the median
15.155 µm misses the 15 µm bar by 0.155 µm.** The limiter is the
sagittal view (92.75 % recall / 16.48 µm) and the residual target-fish identity
on 14 frames; the candidate oracle (98.49 %) shows proposal generation is not
the bottleneck. The extra boxes are mostly other real fish in the well, not
debris, so the GT-specific 10.1 % box precision is expected in a multi-fish
assay. Full report:
`.scratch/fish-landmark-detection/experiments/multifish/report.md`.

### `--target-box` single-fish path

The `--target-box` path reproduces the ticket-30/34 baseline on the clean
holdout: **median 14.90 µm, p90 43.17, p95 92.28, max 1,171.26, PCK@10 µm
0.2895** (per view: sagittal 16.43 µm, frontal 14.33 µm). It remains the
accurate single-fish fallback.

### Review GUI and export

Headless tests (no weights/GPU needed) cover the ambiguity flag, selections
I/O, export and the HTTP server:

```bash
.venv/bin/python -m unittest tests.test_smoke tests.test_review -v
```

The train-only calibration, holdout diagnostic, simulated post-review accuracy
and the 20-frame real-server end-to-end run are reproducible from
`.scratch/fish-landmark-detection/experiments/review_gui/`; see its
`report.md`.

## Package layout

```
src/fish_landmarks/
  loader.py     fixed channel-interleaved LIF reader (Green from LUTName)
  model.py      HRNet-W32 + heatmap head matching the checkpoints
  heatmaps.py   crop affine, normalisation, DARK sub-pixel decode
  selector.py   multi-fish dense proposals + NMS + legacy target-box selector
  fish_classifier.py  train-only fish/debris candidate CNN
  training/     reproducible heatmap + candidate-classifier training
    common.py     manifest loading, oracle-crop cache, augmentation
    heatmap.py    HRNet-W32 heatmap recipe (sagittal/frontal)
    candidate.py  fish/debris proposal classifier recipe
    losses.py     Gaussian targets, MSE/BCE heatmap loss
    pretrained.py HRNet backbone warm-start
  pipeline.py   reusable Predictor core (single/batched predicts, stage-1 fish)
  ambiguity.py  fish ranking + train-calibrated ambiguity risk
  review.py     stage-1 loading, selections I/O, export, stdlib web review app
  review_thresholds.json  calibrated flag thresholds (train split only)
  io.py         LIF discovery, frame keys, multi-fish CSV + manifest writing
  cli.py        argparse `predict`, `review`, `export` commands
  __init__.py   main() -> cli
```
