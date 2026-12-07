# Evaluation harness and reference selector

Status: resolved
Type: task
Blocked by: 06, 17, 18

## Question

Implement the weight-free half of the baseline so ticket 07 can run immediately once model checkpoints exist.

1. **Metrics** (`experiments/evaluate.py`): read predictions in `label,x,y,confidence` form plus the manifest ground truth; compute per-landmark µm error using LIF px/µm scale, PCK@10 µm, and aggregates per view/batch/stage/landmark. Emit a CSV + Markdown report and a failure gallery. Follow ticket 06 exactly.
2. **Reference selector** (`experiments/references.py`):
   - `fixed`: choose a small reference set per view from the **train** split only (e.g. one medoid per view/stage), with landmark coordinates.
   - `nearest`: rank train frames for a query by a cheap descriptor (downscaled all-channel thumbnail + stage/scale prior) and return top-k frame keys.
   - Never select holdout fish as references.
3. **Validation**: feed oracle predictions (equal to GT) and confirm zero error / 100% PCK; feed a known perturbation (e.g. 10 µm offset) and confirm the metric crosses the threshold. Verify no holdout fish leak into the reference sets.
4. No model weights required. Use `.venv/bin/python` and `experiments/loader.py` for images.

Deliverable: the two scripts, a short report under `.scratch/fish-landmark-detection/experiments/`, and a resolved ticket 19.

## Answer

Both scripts exist and are validated without weights. Report:
[`experiments/19-report.md`](../experiments/19-report.md).

**`experiments/evaluate.py`** reads `label,x,y,confidence` (manifest `frame_key`
or unique `frame_name`; row order or optional `landmark_index`), converts to µm
with the frame's LIF px/µm scale, and writes `metrics.csv`,
`frame_metrics.csv`, `report.md`, and `failures.png`. Aggregates cover
overall/view/batch/stage/view+stage/per-landmark: n, mean/median/p90/p95/max µm,
PCK@10 µm, and frames with all landmarks ≤10 µm. Unknown labels are fatal,
out-of-split rows ignored, and partial coverage is reported as **INCOMPLETE**
instead of a pass. `--selftest` runs the five-case oracle/perturbation suite.

**`experiments/references.py`** builds a `fixed` atlas (one 24×24 all-channel
thumbnail medoid per view/stage over train frames only) and a `nearest` top-k
ranker (thumbnail cosine distance + stage/scale prior, train frames of the query
view only). Fixed output is
`.scratch/fish-landmark-detection/experiments/references_fixed.json` (8
references with landmark coordinates; frontal `7dph` has no train frames, so it
cannot have a fixed reference). Descriptors are cached in
`thumbnail_index.npz`. Every selected reference is asserted train-only and its
`(view, fish_id)` re-checked against the holdout; `references.py validate`
re-runs that audit for fixed and nearest.

Validation on 375 holdout frames / 4,415 landmarks: oracle = 0 µm, PCK 1.0,
375/375 frames; +5 and +10 µm shifts stay within threshold; +10 px (≈13–42 µm)
and +12 µm shifts give PCK 0.0 and 0/375 frames. Reference audit: 8/8 groups,
no duplicate/bad-count refs, 0 holdout leaks over 375 queries × k=3, 0/1,482
self-query misses, 94.3% stage match, `VALIDATION PASS`.

Invoke:

```bash
.venv/bin/python experiments/evaluate.py --predictions preds.csv
.venv/bin/python experiments/evaluate.py --selftest
.venv/bin/python experiments/references.py fixed
.venv/bin/python experiments/references.py nearest --query-frame-key '<frame_key>' -k 3
.venv/bin/python experiments/references.py validate
```

