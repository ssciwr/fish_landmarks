# Revise the 10 µm acceptance target

Status: resolved
Type: grilling
Blocked by: 30, 34

## Question

10 µm was set before any detector was trained. Tickets 30 and 34 now bound the
practical ceiling of the best direct-heatmap pipeline. Should the acceptance
target stay at 10 µm, move to the measured ~15 µm ceiling, or move elsewhere?

Evidence:

| run | median µm | p90 | p95 | PCK@10 |
|---|---:|---:|---:|---:|
| pretrained W32, 384/stride-2 (best) | **14.90** | 43.17 | 92.28 | 0.2895 |
| 512/stride-2 W32 | 15.13 | 43.43 | 93.34 | 0.2820 |
| 384/stride-2 W48 | 14.93 | 43.39 | 98.72 | 0.2870 |
| stride-1 W32 (sagittal) | 17.46 | 291.22 | 646.84 | 0.2593 |

The ~5 µm gap is not resolution/decoding-limited: output cells fall 6.47 → 4.86
→ 3.24 µm while error stays ~15 µm, and per-frame error is uncorrelated with
cell size (r≈0.05). The ~11.5–12.6 µm excess is model/label residual; the ~1 mm
tail and ~19 wrong-animal frames are unchanged.

## Answer

**User decision (2026-12-03): revise the bar to ~15 µm and build the CLI.**

- Acceptance: **median ≤ 15 µm** on the 332-frame fish-grouped holdout, with
  p90, p95, max, PCK@10 µm and wrong-animal counts reported in full.
- **10 µm remains documented as unreached and below the practical ceiling** of
  this pipeline; it is not silently relaxed.
- Model tuning stops here. The remaining levers are label/registration repair
  and target-fish selection, not a finer or higher-capacity head.
- Tickets 30/34 carry the evidence; ticket 10 (DINOv3 fallback) is out of scope.
