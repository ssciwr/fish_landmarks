# Build the two-stage multi-fish review GUI

Status: resolved
Type: task
Blocked by: 38, 39

## Question

Implement the UX settled in ticket 39: stage 1 predicts all fish, a local web
GUI reviews only the auto-flagged ambiguous frames, and export keeps only the
picked fish.

Requirements:

1. **Stage-1 context.** `fish-landmarks predict` must keep enough information for
   review: add `frame_name` and `view` to the CSV, and expose a per-fish score
   (selector/ranker score) so the GUI can order fish and detect ambiguity.
2. **Ambiguity flag (train-only).** Rank fish per frame (fish score + mean
   landmark confidence). Flag a frame when the top-1/top-2 margin is small,
   top-1 confidence is low, the top-1 box violates the dominant prior mode, or
   top-1/top-2 boxes are duplicates. Calibrate thresholds on the train split to
   a target review rate of ~10% while capturing >=95% of top-1 errors. Never
   tune on holdout. Frames with no fish are automatically review/exclude
   candidates.
3. **`fish-landmarks review DIR`** — local web app using Python stdlib only
   (`http.server`, `json`, `PIL` for overlay rendering). It should:
   - queue the ambiguous frames, top-1 pre-selected;
   - render the full frame with numbered fish boxes and the selected fish's
     predicted landmarks;
   - support click-to-select and keyboard: number keys choose fish, `Enter`
     accept, `X` exclude the frame downstream, arrows navigate, `S` save/quit;
   - show progress (reviewed / queued) and allow resuming;
   - write/update `selections.csv` incrementally with
     `frame_key,picked_fish_id,excluded,status`.
4. **`fish-landmarks export DIR`** — write the final one-fish-per-frame CSVs
   from the stage-1 predictions and `selections.csv`: picked fish only, excluded
   frames skipped, auto-accepted frames marked `auto`. Do not silently include
   unselected fish.
5. **Validation.** Headless tests for the ambiguity flag, selections I/O and
   export; a small end-to-end run on ~10–20 holdout frames with the GUI server
   started/stopped (no display needed). Report:
   - train ambiguity rate and top-1 error capture;
   - holdout diagnostic review rate (not tuned);
   - simulated post-review accuracy: oracle pick (best-overlap fish) and
     top-1-accept-plus-review policy, labelled as simulations;
   - CLI latency and tests.
6. Keep `tests/test_smoke.py` passing; update README with the three-command
   workflow and GUI usage.

Deliverable: code + report under
`.scratch/fish-landmark-detection/experiments/review_gui/`, ticket Answer, and
README/contract notes. Do NOT edit `map.md`.

## Answer

**Shipped the `predict -> review -> export` workflow.** Stage 1 persists the
review context (`source_lif,frame_name,view,fish_score` and a
`stage1_frames.csv` sidecar including no-fish frames); `review DIR` is a local
stdlib `http.server` app that queues only auto-flagged ambiguous frames,
pre-selects top-1, renders numbered fish boxes + the selected fish's landmarks,
supports click/number selection, `Enter`/`X`/arrows/`S`, resumes, and writes
`DIR/selections.csv` incrementally (`frame_key,picked_fish_id,excluded,status`,
`reviewed`/`auto`). `export DIR` writes one picked fish per frame under
`DIR/export/`, skips reviewed exclusions and no-fish frames, marks auto-accepted
frames `selection_status=auto`, and skips (never silently auto-includes)
pending ambiguous frames (`--strict` fails).

**Ambiguity flag: train-only, fish-grouped CV.** Signals: top-1/top-2 margin,
top-1 mean landmark confidence, nearest train positional mode, box shape and
duplicate top-1/top-2 boxes. Calibrated on four train-only LIFs (`10-1`,
`29-1`, `4-2_`, `60-1`; 355 GT frames, 21 top-1 errors, 10 reviewable).
Fish-grouped CV at a ~10% target selected margin/confidence/prior/shape/
duplicate weights (quantile 0.05); CV mean review rate 9.0%, reviewable-error
capture 41.7%. The frozen threshold gives 7.9% train review, 33.3% all-error /
40.0% reviewable-error capture.

**Holdout diagnostic (frozen threshold; no holdout parameter fitting):** 332 frames, top-1
accuracy 93.07% (309/332; any-fish GT hit 95.78%), review rate **12.35%**
(41 frames), capture **30.4% of all top-1 errors** (7/23) and **66.7% of
reviewable top-1 errors** (6/9). Simulated post-review (oracle best-overlap pick
in reviewed frames, labelled simulation): median **15.186 µm**, p90 44.05,
p95 **104.29**, PCK@10 0.2835, wrong-animal 18/332, versus auto top-1 15.257 /
45.005 / 345.134 / 0.2825 / 20 and oracle-all-frames 15.155 / 43.904 / 99.242 /
0.2842 / 18. Review removes the tail; the median barely moves.

**The requested >=95% capture of all top-1 errors at ~10% review is not
achieved and is not claimed.** Only 10/21 train and 9/23 holdout top-1 errors
are reviewable (a different detected fish is a correct pick); the rest are
box-alignment/detection misses or a confident prior-consistent top-1 with no
separable signal. The holdout curve plateaus at 66.7% reviewable capture from
~10% to 20% review; 95% of all errors requires threshold 0 -> 100% review.
`review --all` is the documented high-coverage mode. This is a triage aid, not
a guarantee; the ticket-38 promotion decision is unchanged.

**Validation:** 22 tests pass (`tests.test_smoke` 9 + `tests.test_review` 13:
flag, selections I/O, export, HTTP endpoints/quit, plus existing smoke tests).
Headless real-server run: 41 queued holdout frames, 20 pages/JPEGs fetched, 5
selections, progress 5/41, JPEG render 77.6 ms median / 86.7 ms p95, frame JSON
1.2 ms. Stage-1 latency 2.94 s/frame mean (2.81 median); export 1.35 s for 291
frames.

**Paths:** code in `src/fish_landmarks/{ambiguity,review,pipeline,io,cli}.py`
and `src/fish_landmarks/review_thresholds.json`; tests in
`tests/{test_smoke,test_review}.py`; README updated with the three-command
workflow, GUI keys and schemas; ticket-11 contract revision noted. Full report
and artefacts:
`.scratch/fish-landmark-detection/experiments/review_gui/report.md` (plus
`calibration.json`, `holdout_eval.json`, `server_e2e.json`, `stage1_train/`,
`stage1_holdout/`, `run_stage1_holdout.py`, `calibrate_eval.py`,
`server_e2e.py`). `map.md` was not edited.
