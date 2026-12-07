# Heatmap precision push (higher resolution / stride-1 decode)

Status: resolved
Type: task
Blocked by: 30

## Question

Given the pretrained W32 result (median **14.90 µm**, p90 43.17, p95 92.28,
max 1,171.26, PCK@10 **0.2895**, 0/332 frames all ≤10), is the remaining ~5 µm
gap a **resolution/decoding limit** that a higher-resolution run can close, or is
10 µm below the practical ceiling?

Plan:

1. Baseline: reuse ticket 30's pretrained-W32 384 px / stride-2 result
   (14.90 µm) or reproduce it exactly if the cache changed.
2. **512 px crops** (same fish bbox + 20% margin), pretrained W32, stride-2
   decode (256×256 heatmaps).
3. **Stride-1 decode** (full-resolution heatmaps, DARK) at 384 or 512 px,
   pretrained W32.
4. Optional capacity control: W48 at 384 px / stride-2 if time allows.
5. Evaluate every config on the same 332-frame clean holdout with
   `predict.py --score` + `score_all.py`: median/p90/p95/max µm, PCK@10,
   frames all ≤10, wrong-animal, per view, latency and VRAM.
6. Error decomposition: report µm per output pixel for each config and compare
   the residual to the output-grid quantisation, so the verdict distinguishes
   decoding resolution from model/label error.

Decision rule: promote only if a config reaches median ≤ 10 µm and p95 ≤ 10 µm.
If it improves but remains > 10 µm, record the best config and stop model
tuning — do not relax the 10 µm bar.

Deliverable: code + report under
`.scratch/fish-landmark-detection/experiments/heatmap_precision/`, and the Answer
on this ticket.

## Answer

**No — the remaining ~5 µm gap is not a resolution/decoding limit, and 10 µm is
not reachable with this direct-heatmap pipeline.** Making the output grid finer
or the model larger does not move the clean-holdout error.

Configs completed on the repaired 332-frame clean holdout (baseline reused from
ticket 30; both views trained for all new runs):

| config | median µm | p90 µm | p95 µm | max µm | PCK@10 | all ≤10 | wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline 384 / stride 2 (reused) | **14.90** | **43.17** | **92.28** | 1,171.3 | **0.2895** | 0/332 | 19 |
| 512 / stride 2 | 15.13 | 43.43 | 93.34 | 1,314.7 | 0.2820 | 0/332 | 17 |
| 384 / stride 1 (sagittal converged) | 17.46 (s) | 291.2 (s) | 646.8 (s) | 1,214.4 | 0.2593 (s) | 0/332 | 162 |
| 512 / stride 1 (sagittal converged) | 16.89 (s) | 303.5 (s) | 549.6 (s) | 1,309.2 | 0.2665 (s) | 0/332 | 210 |
| 384 / stride 2, HRNet-W48 | 14.94 | 43.39 | 98.72 | 1,147.2 | 0.2870 | 0/332 | 18 |

- Delta vs 14.90 µm: 512 px **+0.23 µm**, W48 **+0.04 µm**; the converged
  stride-1 sagittal views are **+1.02 µm** (384 px) and **+0.45 µm** (512 px)
  worse than the 16.44 µm stride-2 baseline for that view. No config improves.
- Stride-1 frontal did not converge at either geometry: 384 px MSE gave 221 µm
  (BCE rescue 758.7 µm), and 512 px gave 680.9 µm (PCK@10 0.0007). Failed recipe,
  not a precision win.
- Error decomposition: one output cell is **6.47 µm** (baseline), **4.86 µm**
  (512 px) and **3.24 µm** (stride 1). A conservative nearest-cell floor
  (`0.52 × cell`) is only 3.37 / 2.52 / 1.68 µm, while the medians are 2.3–5.4
  cells. Median error is flat vs cell size (r ≈ 0.05; no trend across scale
  bins), so **output-grid quantisation <~3.4 µm**; the remaining **~11–13 µm is
  model/label residual**.
- Latency/VRAM: 512 32.9 ms/frame, 2.48 GiB; stride-1 35.7–46.9 ms, 5.0 GiB;
  W48 19.7–20.9 ms, 1.86 GiB; baseline 15.9–17.6 ms uncontended, 1.53 GiB.
  The ~1 mm tail, p95 and wrong-animal count are unchanged in every config.

Verdict: **10 µm is below the practical ceiling of this pipeline.** The binding
residual is label/registration/target-selection error, not decoding resolution or
model capacity. Per the decision rule, the baseline stays the best config and the
10 µm bar is not relaxed; further work must attack label noise and target-fish
selection, not the heatmap head.

All code is under `experiments/heatmap_oracle/` (`data.py`, `model.py`,
`train.py`, `predict.py`, `score_all.py`, `analysis.py`, new `compare_runs.py`);
run roots (`baseline384_s2`, `crops512_s2`, `crops384_s1`, `crops512_s1`,
`crops384_s2_w48`, `crops384_s1_bce`), `comparison.md/json` and full tables are
in `.scratch/fish-landmark-detection/experiments/heatmap_precision/`.
