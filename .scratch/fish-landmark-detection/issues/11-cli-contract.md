# CLI contract and UX

Status: resolved
Type: grilling
Blocked by: 05, 07

## Question

Finalize the `fish-landmarks` command surface and output contract.

- Commands and core flags: input (`.lif` file or directory), `--reference-mode fixed|nearest|user`, `--reference`, `--channels` (default all; each channel carries information), `--channel` (single-channel override), `--coord-frame pixels|training`, output path, overwrite policy.
- Output CSV schema `label,x,y,confidence`: one file per input `.lif`? naming? row order? how are frames with no prediction represented?
- Confidence semantics: what number is emitted and how should a user threshold it?
- Determinism, logging, exit codes, and behaviour when a model/weight is missing.
- Package layout, `uv` setup, and console entry point name.

Deliverable: a short CLI spec recorded on this ticket, with example invocations.

## Progress

Settled with the user (2026-12-03):

- **Reference modes: dropped from v1** (ticket 05). The shipped path is the
  reference-free direct heatmap.
- **Output: one CSV per input `.lif`**, schema `label,x,y,confidence`, rows per
  frame × landmark with `frame_key` and `landmark_index`, `x,y` in input-image
  pixels (optional `--coord-frame training`).
- **Target-fish crop: required (ticket 36).** Full-frame fails (15.73–15.89 µm
  median, p95 849–894 µm, 24–25 wrong-animal), so v1 ships **auto selection +
  `--target-box` override**. The selector must be model-independent: candidate
  fish components (dark/blue Otsu + morphology), then a train-derived
  positional/shape prior; `--target-box X0,Y0,X1,Y1` bypasses it. No holdout
  tuning. If no plausible candidate, fail explicitly (do not emit best-effort
  points silently).
- Channels: all 3 by default; `--channels` subset, `--channel` single-channel
  override.
- Package: `uv`, `fish-landmarks` console entry point, no Docker.
- Confidence: raw heatmap peak plus `--min-confidence` filter, documented as a
  ranking score not a calibrated probability.
- Failures: explicit non-zero exit for missing weights, missing scale, bad
  target box, unreadable frame.

## Answer

The contract is settled and now feeds ticket 12.

**Command:** `fish-landmarks predict INPUT [options]`

- `INPUT`: a `.lif` file or a directory of `.lif` files.
- `--out DIR` (required): one CSV per input `.lif`, named `<lif-stem>.csv`.
- `--view {f,s}` (optional; inferred from the LIF metadata/name when possible,
  required when ambiguous).
- `--channels LIST` (default `all`: Blue/Green/Red) and `--channel NAME`
  (single-channel override). Green is resolved from `ChannelDescription/@LUTName`
  when a single channel is requested.
- `--target-box X0,Y0,X1,Y1` (optional): bypasses auto target-fish selection.
- `--coord-frame {pixels,training}` (default `pixels`): output in input-image
  pixels.
- `--min-confidence FLOAT` (default `0`): drop rows below the raw heatmap peak.
- `--overwrite` (default off): refuse to clobber existing CSVs.
- `--model-dir DIR` (default `weights/heatmap_fish_w32/`): trained inference
  checkpoints `sagittal.pt` / `frontal.pt` (copied from the ticket-30/34
  `baseline384_s2` run). `--weights PATH` is the ImageNet backbone init and is
  only used for training, not inference.
- `--projection {max,mean}` / `--flip-x` overrides; otherwise use the manifest
  defaults per frame family.

**Output schema:** `label,frame_key,landmark_index,x,y,confidence`, one row per
frame × landmark, `x,y` in input-image pixels (top-left origin, no y-flip),
`label` = the LIF frame key. Frames with no prediction are omitted and logged;
the run exits non-zero if any frame fails.

**Confidence:** raw heatmap peak (0–1 ranking score, not a calibrated
probability). Document it as a ranking signal; `--min-confidence` filters rows.

**Failures:** explicit non-zero exit with a one-line reason for missing weights,
missing scale, bad target box, unreadable frame, undetectable target fish, or
existing output without `--overwrite`. No silent best-effort.

**Package:** `uv`, `src/fish_landmarks/`, console entry point `fish-landmarks`
in `pyproject.toml`; reusable prediction core (`selector`, `model`, `heatmaps`,
`io`) separate from the CLI; no Docker.

## Revision 2026-12-04 — multi-fish output

The selector must detect **all** fish in the frame and predict one landmark set
per fish. Default output is one row group per detected fish:

`label,frame_key,fish_id,fish_x0,fish_y0,fish_x1,fish_y1,landmark_index,x,y,confidence`

- `label` remains the frame key; `fish_id` is 1..N within a frame.
- `--target-box` now restricts the run to the single supplied box (one fish).
- `--max-fish` caps the number of retained candidates; `--min-fish-score` filters
  the train-calibrated fish/debris score.
- Scoring on the holdout matches the GT fish to the best-overlap predicted box
  **at evaluation time only**; inference never sees GT.
- Implemented/evaluated under ticket 38.

### Implementation note 2026-12-04 (ticket 38)

The multi-fish schema is now the shipped output. `io.COLUMNS` and the CLI emit:

`label,frame_key,fish_id,fish_x0,fish_y0,fish_x1,fish_y1,landmark_index,x,y,confidence`

- `label == frame_key`; `fish_id` is `1..N` within a frame.
- `fish_x0..fish_y1` is the model-refined per-fish head box used for the final
  crop, in input-image pixels.
- Defaults: `--max-fish 10`, `--min-fish-score 0.0` (a fish/debris ranking
  score, not a calibrated probability), `--candidate-model
  weights/fish_candidate_clf.pt`.
- `--target-box` remains the single-fish override and emits `fish_id=1` with
  the supplied box.
- The classifier is trained on train-split proposals only; the 332-frame
  holdout is scored without GT and the best-overlap box is chosen at scoring
  time only.
- Holdout outcome (ticket 38): detection recall **95.78 %** (IoU ≥ 0.5), matched
  median **15.155 µm** — recall passes, median misses the 15 µm bar by 0.155 µm.
  The multi-fish default is **not promoted**; `--target-box` remains the
  accurate single-fish path.

## Revision 2026-12-04 — two-stage review workflow (ticket 40)

The command surface is now `predict` → `review` → `export`.

- **Stage-1 CSV** keeps the ticket-38 multi-fish rows and adds
  `source_lif,frame_name,view,fish_score`:
  `label,frame_key,source_lif,frame_name,view,fish_id,fish_score,fish_x0,fish_y0,fish_x1,fish_y1,landmark_index,x,y,confidence`.
  `fish_id` is ranked by `0.85 × mean landmark confidence + 0.15 × fish_score`
  (train-calibrated weight, top-1 = `fish_id 1`). `fish_score` is the
  train-only fish/debris classifier probability, not an identity probability.
- **`<out>/stage1_frames.csv`** is a sidecar with every attempted frame
  (`frame_key,source_lif,frame_name,view,projection,flip_x,coord_frame,status,n_fish`),
  including `status=no_fish`. It lets `review` queue no-fish frames and reload
  the exact projection/flip.
- **`fish-landmarks review DIR`** runs a local stdlib web app (PIL overlays).
  It queues only auto-flagged ambiguous frames by default (`--all` reviews every
  frame), pre-selects top-1, supports click/number selection, `Enter` accept,
  `X` exclude, arrows, `S` save/quit, and writes `DIR/selections.csv` with
  `frame_key,picked_fish_id,excluded,status` incrementally. `status` is
  `reviewed` or `auto`.
- **`fish-landmarks export DIR`** writes one CSV per stage-1 `.lif` under
  `DIR/export/` (or `--out`): picked fish only, reviewed exclusions and no-fish
  frames skipped, auto-accepted frames marked `selection_status=auto`.
  Ambiguous frames without a decision are skipped and reported (`--strict`
  fails). It never silently includes an unselected ambiguous fish.
- **Ambiguity flag**: train-only calibration of top-1/top-2 margin, top-1 mean
  confidence, nearest train positional mode, box shape and duplicate boxes. The
  calibrated thresholds ship in `src/fish_landmarks/review_thresholds.json`
  (`--thresholds PATH` overrides). The default targets a ~10 % review queue; the
  holdout is diagnostic only. See
  `.scratch/fish-landmark-detection/experiments/review_gui/report.md`.
- `review`/`export` require stage-1 `--coord-frame pixels` and reject a
  training-coordinate manifest.
