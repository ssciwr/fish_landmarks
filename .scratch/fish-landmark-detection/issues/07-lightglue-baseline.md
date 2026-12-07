# LightGlue baseline prototype

Status: resolved
Type: task
Blocked by: 01, 03, 06, 14

## Question

Does a zero-shot LightGlue reference-based transfer meet the bar on the holdout?

Implement the smallest credible pipeline: for each evaluation frame, select a reference, match, transfer the 9/14 landmarks using per-landmark matching (10a), and score in µm + PCK@10 µm.

Report:
- per-view metrics and per-landmark breakdown;
- failure cases and their cause (no matches, wrong correspondences, scale/pose, low contrast);
- latency per frame and reference-search cost;
- whether 10b (global transform) or fine-tuning is the next step.

Deliverable: runnable script under `.scratch/fish-landmark-detection/experiments/` plus a results report. Do not modify the manifest or evaluation spec.

## Partial result (stopped)

Run stopped at the user's request. `nearest3/10b` was **not** completed and is
excluded; all other configurations finished on the current holdout
(**374 frames / 4,406 landmarks** — the regenerated split differs by one frame
from the 375/4,415 quoted in ticket 06).

Implementation: `experiments/lightglue_baseline.py` (DISK + `LightGlue("disk")`,
RGB via `load_frame_rgb`, train-only references, 4096 target keypoints).
Per-config outputs: `.scratch/fish-landmark-detection/experiments/lightglue/<mode>_<method>/`
(`predictions.csv`, `diagnostics.csv`, `metrics.csv`, `frame_metrics.csv`,
`report.md`, `failures.png`); cross-config table in
`.scratch/fish-landmark-detection/experiments/lightglue/summary.md`.

| config | view | n | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | failures | latency med/p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| fixed/10a | all | 4406 | 1409.36 | 3387.78 | 3747.68 | 5147.14 | 0.0002 | 0/374 | 0 | 101/142 |
| fixed/10a | f | 2912 | 1174.20 | 3231.75 | 3637.27 | 4717.57 | 0.0003 | 0/208 | 0 | 101/142 |
| fixed/10a | s | 1494 | 1963.10 | 3582.96 | 3928.75 | 5147.14 | 0.0000 | 0/166 | 0 | 101/142 |
| fixed/10b | all | 4406 | 394.06 | 1460.55 | 1910.17 | 4817.81 | 0.0030 | 0/374 | 48 | 3619/6675 |
| fixed/10b | f | 2912 | 355.19 | 1431.71 | 1976.65 | 4817.81 | 0.0031 | 0/208 | 48 | 3619/6675 |
| fixed/10b | s | 1494 | 503.60 | 1501.34 | 1739.06 | 3779.61 | 0.0027 | 0/166 | 48 | 3619/6675 |
| nearest/10a | all | 4406 | 1291.66 | 3102.22 | 3612.81 | 4728.11 | 0.0005 | 0/374 | 0 | 99/129 |
| nearest/10a | f | 2912 | 1203.74 | 2866.54 | 3515.58 | 4696.53 | 0.0003 | 0/208 | 0 | 99/129 |
| nearest/10a | s | 1494 | 1523.22 | 3391.17 | 3781.09 | 4728.11 | 0.0007 | 0/166 | 0 | 99/129 |
| nearest/10b | all | 4406 | 357.18 | 1417.17 | 1803.80 | 4591.81 | 0.0075 | 0/374 | 34 | 3206/5867 |
| nearest/10b | f | 2912 | 256.72 | 1364.04 | 1829.05 | 4591.81 | 0.0106 | 0/208 | 34 | 3206/5867 |
| nearest/10b | s | 1494 | 533.40 | 1506.91 | 1762.79 | 4417.09 | 0.0013 | 0/166 | 34 | 3206/5867 |
| nearest3/10a | all | 4406 | 1227.19 | 2390.02 | 2778.65 | 4935.31 | 0.0002 | 0/374 | 0 | 135/173 |
| nearest3/10a | f | 2912 | 1137.02 | 2274.10 | 2664.14 | 4935.31 | 0.0003 | 0/208 | 0 | 135/173 |
| nearest3/10a | s | 1494 | 1391.75 | 2592.55 | 2965.32 | 4493.03 | 0.0000 | 0/166 | 0 | 135/173 |

Coverage is complete (4,406/4,406 landmarks, 374/374 frames) for every config.
Failures are explicit: 10a emits every landmark but leaves 718–783 unmatched
(confidence 0); 10b rejects 48/374 (fixed) and 34/374 (nearest) frames with
`no model with ≥8 inliers` (22 / 25) or a warp outside the image margin
(26 / 9).

Findings:

- **10b > 10a, decisively.** Per-landmark injection of 9/14 DISK queries into
  LightGlue is out of distribution: assignment scores are ~1e-3 and matches
  scatter over the whole field. Median error is ~1.3–1.4 mm, PCK@10 ≈ 0.
- **Best configuration: `nearest/10b`** (median 357 µm, p95 1.80 mm,
  PCK@10 0.75%, 34/374 failures). `fixed/10b` is slightly worse (394 µm);
  `nearest3/10a` median 1.23 mm.
- **The 10 µm bar is missed by ~35×** (best median 357 µm vs 10 µm; p95 1.8 mm).
  Zero-shot LightGlue is not viable for this target, even ignoring catastrophic
  frames.
- Runtime: 10a 0.10–0.14 s/frame; 10b 3.2–3.6 s/frame median (6.7 s p95), of
  which most is 4096×4096 LightGlue attention plus DISK on both sides.

**Recommendation:** park LightGlue zero-shot. `nearest/10b` is the best
reference-selection/transfer pair to keep for comparison only. Proceed to RoMa
(ticket 09) as the primary route; revisit LightGlue fine-tuning (ticket 08) only
if RoMa and direct detectors also fail. Do not invest further in 10a or in
top-3 10b for zero-shot LightGlue.
