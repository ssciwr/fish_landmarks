# RoMa feasibility for reference-based landmark transfer

Status: resolved
Type: research
Blocked by:

## Question

What would a RoMa-based landmark-transfer pipeline look like, and when should it replace LightGlue?

Cover, against primary sources:
- `Parskatt/RoMa`: model variants, weights, input assumptions, licence, GPU memory.
- Dense matching outputs (dense warp, certainty map) and how to warp a reference frame's 9/14 landmark coordinates into a new frame.
- Expected robustness vs LightGlue for large pose/scale changes and low-texture regions.
- A minimal prototype script and the exact model files/URLs to download.
- A promotion criterion: on which metric/condition should RoMa be preferred over LightGlue?

Deliverable: research note with a recommended prototype and comparison plan.

## Answer

RoMa is feasible and worth prototyping, but it should replace LightGlue only on a paired
holdout win, not by default. Recommendation: `roma_outdoor`, `coarse_res=560`,
`upsample_res=864`, `symmetric=False`, `upsample_preds=True`, 8-bit RGB inputs. Pass PIL
images/paths, sample `warp[..., 2:4]` at the reference landmarks' normalized coordinates,
and convert back with the target image size. Do not use the default symmetric warp layout
or `match_keypoints` without slicing first.

- **Weights/licence:** `roma_outdoor.pth` (445,647,516 B) plus
  `dinov2_vitl14_pretrain.pth` (~1.2 GB). RoMa code MIT (weights have no separate
  licence; treat as MIT under the repo statement); DINOv2 Apache-2.0. Optional
  `roma_indoor.pth`; Tiny RoMa is a low-memory fallback only.
- **Outputs/confidence:** dense normalized warp plus sigmoid certainty. Use certainty at
  the landmark, local warp stability, and constellation consistency; calibrate with
  AUROC against the ≤10 µm event.
- **Cost:** about 0.4-0.5 s/pair and ~7.5 GB peak on the measured default
  `match()+sample()` path; our `symmetric=False`, no-sample path should be lower, but
  measure it.
- **Robustness:** better than LightGlue on large pose/scale and low texture (WxBS 80.1 vs
  41.7 mAA@10px; ScanNet 70.9 vs 51.8 AUC@20°), and it handles non-rigid bending because
  the warp is dense. Those benchmarks are not microscopy, so this is a prior, not proof.
- **Promotion:** RoMa becomes primary only if paired PCK@10 µm improves by ≥5 points
  overall with no view regression, p95 error is ≤10 µm, catastrophic frames are halved
  when the LightGlue rate is ≥10%, certainty AUROC is ≥0.80, and it fits ≤2 s/frame and
  ≤12 GB. If accuracy passes but cost does not, use a LightGlue-first cascade with RoMa
  fallback.

Full note with source citations, prototype code, exact download URLs, and the comparison
protocol: [`research/04-roma-feasibility.md`](../research/04-roma-feasibility.md).
