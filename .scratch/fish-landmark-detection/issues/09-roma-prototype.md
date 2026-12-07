# RoMa prototype and comparison

Status: resolved
Type: task
Blocked by: 07, 04, 15

## Question

Does RoMa transfer the landmark constellation more accurately than LightGlue, especially on frames where LightGlue fails?

Prototype dense matching against the same references and evaluation frames used in ticket 07, warp the reference landmarks, and score identically. Report per-view metrics, failure modes, latency, and a clear promotion decision.

Only start if ticket 07 is unsatisfactory or the comparison is needed to choose the final approach.

## Answer

Implemented in `experiments/roma_baseline.py`. Full 375-frame holdout, 4,415
landmarks, `roma_outdoor` 560/864, `symmetric=False`, RGB composite from
`load_frame_rgb`, references train-only via `references.py`. Three modes:

- `fixed` — medoid per `(view, stage)`; frontal `7dph` has no train group, so it
  falls back to the nearest train reference (recorded per frame).
- `nearest1` — top-1 nearest train frame.
- `nearest3` — top-3, fused per landmark by a **certainty/stability-weighted
  median** (robust to one bad reference), with confidence damped by
  cross-reference disagreement.

Confidence per landmark = `certainty × 1/(1 + ring_spread_px/2)`, where
`ring_spread_px` is the largest target-pixel deviation over a ±2-output-pixel
warp ring.

Outputs: `.scratch/fish-landmark-detection/experiments/roma/{fixed,nearest1,nearest3}/`
(`predictions.csv`, `diagnostics`, `references.csv`, `latency.csv`,
`metrics.csv`, `frame_metrics.csv`, `report.md`, `failures.png`) and
`experiments/roma/summary.md`.

### Results

| mode | view | n | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | frames max>100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | all | 4415 | 41.48 | 1255.94 | 1593.16 | 4456.76 | 0.076 | 0/375 | 193/375 |
| fixed | f | 2912 | 41.77 | 1340.63 | 1903.02 | 4456.76 | 0.076 | 0/208 | 117/208 |
| fixed | s | 1503 | 40.57 | 1188.24 | 1327.78 | 2676.41 | 0.077 | 0/167 | 76/167 |
| nearest1 | all | 4415 | 48.86 | 1234.16 | 1467.31 | 3719.32 | 0.073 | 0/375 | 202/375 |
| nearest1 | f | 2912 | 42.15 | 1212.04 | 1479.62 | 3577.82 | 0.077 | 0/208 | 102/208 |
| nearest1 | s | 1503 | 87.90 | 1267.63 | 1382.63 | 3719.32 | 0.066 | 0/167 | 100/167 |
| nearest3 | all | 4415 | 31.39 | 1102.34 | 1351.28 | 3849.15 | 0.104 | 0/375 | 202/375 |
| nearest3 | f | 2912 | 28.72 | 986.67 | 1325.28 | 3507.08 | 0.115 | 0/208 | 103/208 |
| nearest3 | s | 1503 | 42.38 | 1260.89 | 1362.82 | 3849.15 | 0.081 | 0/167 | 99/167 |

Latency / memory: 0.363 s/frame (fixed, p95 0.529), 0.366 (nearest1), 1.065
(nearest3, p95 1.457); peak 3.74 GiB allocated / 6.42 GiB reserved. All modes
well inside the ≤2 s and ≤12 GiB gate. Confidence AUROC vs "error ≤10 µm":
0.637 (fixed), 0.685 (nearest1), 0.588 (nearest3); top-80%-confidence PCK is
8.9–11.2%, so the confidence signal is not usable for gating.

LightGlue comparison (same split, same fixed references, ticket 07
`fixed/10a`): median 1410.45 µm, p95 3747.45 µm, PCK@10 0.0002, 0/375 frames.
RoMa is ahead by +7.6 PCK points overall and wins on 89% of paired landmarks,
but both are far from the 10 µm bar.

### Failure mode

The dominant failure is **wrong-animal lock-on**, not a coordinate bug. These
wells contain several fish; with a reference from a different (train) fish,
RoMa often maps the reference head onto a neighbouring animal. Worst fixed
frame `data/Images/Batch1/58-2.lif#0089`: GT x≈300 px but every predicted
x≈1500 px, i.e. the second fish in the same field; 90/375 frames have max
error >1 mm. Even when the lock is correct (<100 µm), the residual is still
23–28 µm median and only 11–14% of those landmarks are within 10 µm, so domain
shift is a second independent problem.

### Decision

**RoMa is not promoted to primary** under the ticket 04 gate: it fails the tail
(p95 1593 µm ≫ 10), failure reduction (100% of frames have a >10 µm landmark,
same as LightGlue), and confidence (AUROC <0.80, top-80% PCK <95%).

**A LightGlue-first cascade is also rejected.** LightGlue is worse on every
metric (median 1410 µm vs 41 µm, PCK 0.02% vs 7.6%) and only ~4× faster per
matcher pass, so a cascade would invoke RoMa on essentially every frame while
adding a failure-prone branch. RoMa strictly dominates LightGlue as the
reference-transfer base.

Neither zero-shot method is close to acceptance. The next step is not another
matcher swap: first disambiguate the target animal (detect/crop the labelled
fish so references cannot lock onto neighbours), then fine-tune on this domain.
Confidence gating alone caps PCK at ~16% even on the most-confident 25%.


## Clean-reference rerun

Ticket 23 re-ran all three modes from the regenerated split with references
restricted to `status == usable AND quality == ok` (1,469 train frames; 208
frontal + 166 sagittal holdout, 4,406 landmarks). Results are in
`.scratch/fish-landmark-detection/experiments/roma_clean/`.

`fixed` is unchanged (its medoid references were already clean). `nearest1`
median moves 48.6 → 47.3 µm, `nearest3` 31.3 → 31.1 µm; PCK@10 stays at
0.074/0.104 and no frame meets the all-≤10 µm bar. The wrong-animal frame rate
(frames with max error >100 µm) falls only 201 → 198 (`nearest1`) and
201 → 194 (`nearest3`), i.e. 1.5–3.5% relative. Reference quality was not the
bottleneck: the decision above stands.
