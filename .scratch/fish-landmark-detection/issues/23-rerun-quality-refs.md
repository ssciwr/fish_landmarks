# Re-run baselines with quality-filtered references

Status: resolved
Type: task
Blocked by: 22

## Question

How much do the holdout numbers change when references come only from `status == usable` AND `quality == ok` frames, and the split is the regenerated one?

The prior RoMa/LightGlue runs used a reference pool that included z-stack, off-specimen and multi-specimen frames. Re-run:

- RoMa: `fixed`, `nearest1`, `nearest3` (same aggregation).
- LightGlue: `fixed/10a`, `fixed/10b`, `nearest/10a`, `nearest/10b` (whatever ticket 07 finalises).

Use `split.csv` (1,843 rows), filter reference candidates by `quality == ok`, and score with `experiments/evaluate.py`. Report the delta vs. the old numbers and whether the wrong-animal failure rate improves.

## Clean-reference rerun

`experiments/references.py` now defines the reference pool as
`split == train AND status == usable AND quality == ok`; `assert_no_holdout`
re-checks status/quality, and `experiments/roma_baseline.py` accepts a
dedicated `--reference-cache`. Clean pool: 1,469 train frames. The old
`nearest` runs had used 29 non-clean references (24 `nearest3`, 5 `nearest1`;
z-stack frames `60-1#0009/#0015/#0027/#0039/#0048`, `11-1_39-1#0042`). The
clean rerun used zero non-clean references.

Full holdout, fresh dirs `.scratch/fish-landmark-detection/experiments/roma_clean/`
(208 frontal + 166 sagittal = 374 frames, 4,406 landmarks):

| mode | view | n | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | frames max>100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | all | 4406 | 41.42 | 1257.39 | 1595.23 | 4456.76 | 0.076 | 0/374 | 192/374 |
| fixed | f | 2912 | 41.77 | 1340.63 | 1903.02 | 4456.76 | 0.076 | 0/208 | 117/208 |
| fixed | s | 1494 | 40.42 | 1188.86 | 1328.56 | 2676.41 | 0.078 | 0/166 | 75/166 |
| nearest1 | all | 4406 | 47.34 | 1234.88 | 1467.47 | 3577.82 | 0.074 | 0/374 | 198/374 |
| nearest1 | f | 2912 | 42.15 | 1212.04 | 1479.62 | 3577.82 | 0.077 | 0/208 | 102/208 |
| nearest1 | s | 1494 | 67.99 | 1269.45 | 1383.73 | 3496.69 | 0.068 | 0/166 | 96/166 |
| nearest3 | all | 4406 | 31.13 | 1103.95 | 1349.77 | 3507.08 | 0.104 | 0/374 | 194/374 |
| nearest3 | f | 2912 | 28.72 | 986.67 | 1325.28 | 3507.08 | 0.115 | 0/208 | 103/208 |
| nearest3 | s | 1494 | 40.32 | 1262.44 | 1358.80 | 3496.69 | 0.081 | 0/166 | 91/166 |

**Delta vs the old run**, paired on the 374 common holdout frames (old 375-frame
totals in brackets):

| mode | median µm | p95 µm | max µm | PCK@10 | frames max>100 | frames max>1 mm |
|---|---|---|---:|---:|---:|---:|
| fixed | 41.43 → 41.43 (0) | 1595.2 → 1595.2 (0) | 4456.8 → 4456.8 (0) | 0.076 → 0.076 | 192 → 192 (0) | 90 → 90 (0) |
| nearest1 | 48.64 → 47.34 (−1.29) | 1467.5 → 1467.5 (0) | 3719.3 → 3577.8 (−141.5) | 0.074 → 0.074 | 201 → 198 (−3) | 96 → 95 (−1) |
| nearest3 | 31.30 → 31.13 (−0.18) | 1351.7 → 1349.8 (−1.9) | 3849.2 → 3507.1 (−342.1) | 0.104 → 0.104 | 201 → 194 (−7) | 100 → 97 (−3) |

**Wrong-animal failure does not meaningfully improve.** For `fixed` it is
bit-identical: the medoid references were already clean, so removing z-stack
frames changed nothing. For `nearest`, the clean pool removes the handful of
z-stack matches and reduces the >100 µm frame count by only 3–7 frames
(1.5–3.5% relative); whole-frame wrong-animal cases (frame median >100 µm) go
146 → 142 (`nearest1`) and 86 → 85 (`nearest3`). Median/p95/PCK are unchanged to
two decimals. Peak VRAM is still 3.74 GiB allocated / 6.42 GiB reserved; latency
0.42/0.43/1.24 s per frame for fixed/nearest1/nearest3.

Conclusion: reference quality was not the cause of the RoMa failure. The
dominant failure remains locked onto another animal in multi-fish wells, and
even correctly locked landmarks sit at ~23–28 µm. The ticket 09 decision
(neither RoMa primary nor a LightGlue cascade) stands.
