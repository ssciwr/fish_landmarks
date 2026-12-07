# DINOv2 reference matching

Status: resolved
Type: task
Blocked by:

## Question

Do **DINOv2 ViT-L/14** features (weights at `weights/dinov2_vitl14_pretrain.pth`)
transfer reference landmarks accurately enough to beat RoMa (~31.1 µm median)
and approach the 10 µm bar?

Plan:

1. Load the local ViT-L/14 pretrain weights. No internet; do not fetch weights
   or code. If the state dict needs the DINOv2 model definition, inline the
   minimal ViT-L/14 module rather than adding a network dependency.
2. Use the fixed loader (`experiments/loader.py`) and the 332-frame holdout
   (194 frontal / 138 sagittal) from `split.csv`. References come only from the
   train split via `experiments/references.py` (`nearest`, `nearest3`).
3. Crop target and reference to the fish bounding box with the same geometry as
   the existing oracle-crop / heatmap code, resize to a multiple of 14 (for
   example 518 or 630), and extract patch tokens from one or more layers.
   Choose layers/thresholds on a train-only validation carve-out, never on the
   holdout.
4. **10a:** map each reference landmark to its patch cell, match it to target
   cells by cosine similarity with a mutual-nearest / ratio test, and convert the
   matched cell back to full-frame pixels.
5. **10b:** build dense patch correspondences, RANSAC a global affine /
   homography, and map all reference landmarks into the target.
6. Evaluate both with `experiments/evaluate.py`. Report median/p90/p95/max µm,
   PCK@10 µm, frames all ≤10, wrong-animal counts, latency and VRAM.

Decision rule: promote only if PCK@10 ≥ 0.90, p95 ≤ 10 µm, and the median beats
RoMa's 31.1 µm. Otherwise record the negative and the best operating point.
Note that DINOv2 is Apache-2.0.

Deliverable: code + report under
`.scratch/fish-landmark-detection/experiments/dinov2_matcher/`, and the Answer on
this ticket.

## Answer

**No — zero-shot DINOv2 ViT-L/14 patch matching is not promoted.** It does not
approach the 10 µm bar and, on a split-matched RoMa re-run, only ties RoMa's
median while winning the tail. It is the most tail-robust zero-shot matcher
measured so far, not a better central predictor.

Implemented in `experiments/dinov2_matcher/` (inlined ViT-L/14 from the local
Apache-2.0 `weights/dinov2_vitl14_pretrain.pth`, no downloads): square
GT-landmark crop +20% margin → 518 px (37×37 patches), layer 15 patch tokens,
L2-normalised cosine matching, train-only `ReferenceSelector.nearest3`,
weighted-median fusion. **10a** matches each reference landmark to its best
target patch with mutual-NN + ratio test and quadratic sub-patch refinement;
**10b** builds dense mutual patch correspondences and RANSACs a global
homography. Both were scored over the full repaired 332-frame / 3,958-landmark
holdout with `experiments/evaluate.py`.

Best operating point (`nearest3` / 10a / layer 15 / oracle crop):

| method | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | wrong-animal (frame median >100 µm) | s/frame | peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DINOv2 nearest3 / 10a** | **26.78** | **78.49** | **117.03** | **1092.79** | **0.1309** | 0/332 | **12/332** | 0.246 | 1.54 |
| DINOv2 nearest3 / 10b | 32.51 | 84.22 | 121.73 | 9590.92 | 0.0970 | 0/332 | 17/332 | 0.309 | 1.54 |
| DINOv2 nearest1 / 10a | 34.65 | 138.20 | 222.47 | 1158.65 | 0.0882 | 0/332 | 39/332 | 0.126 | 1.54 |
| RoMa nearest3 (re-run, same split) | 26.62 | 568.68 | 1214.85 | 4466.72 | 0.1241 | 0/332 | 32/332 | 0.695 | 3.74 |

By view for the best condition: frontal median 25.95 µm / p95 97.90 / PCK 0.1344;
sagittal 28.36 / 149.46 / 0.1232.

Config chosen on a **train-only validation carve-out** (two most frequent train
fish per view excluded from the reference pool): layer 15 was the best single
layer, `nearest3` beat `nearest1` (25.6 vs 30.8 µm median), and full-frame tiles
were unusable (62–74 µm median) versus oracle crops. The global transform (10b)
was systematically worse; dense correspondences are dominated by untextured
background.

Decision:
- PCK@10 **0.1309**, not ≥0.90 → fail.
- p95 **117 µm**, not ≤10 µm → fail.
- 0/332 frames all ≤10 µm → fail.
- Median **26.78 µm**: beats RoMa's ticket-quoted 31.1 µm (pre-repair 374-frame
  split), but a RoMa re-run on the same repaired 332-frame split is 26.62 µm, so
  DINOv2 is 0.16 µm worse (a tie). It does win PCK (+0.7 pt), p90 (78 vs 569),
  p95 (117 vs 1215), max (1093 vs 4467), wrong-animal (12 vs 32/332), latency
  (2.8× faster) and VRAM (2.4× lower).

Caveat: the target crop is an **oracle** GT-landmark box (same as ticket 25), so
this is not deployable without a fish detector/crop stage; RoMa's oracle-crop
conditions were also 32–35 µm median / ~690–1330 µm p95, so the crop-matched
comparison still favours DINOv2's tail. The 12.9% label-noise floor means the
10 µm/100% gate is unreachable even with a perfect matcher.

Recommendation: keep DINOv2 as a tail-robust zero-shot baseline or a
fine-tuning/backbone initialisation; do not ship the fixed cosine matcher, and
drop the 10b global-transform branch. Full report:
`.scratch/fish-landmark-detection/experiments/dinov2_matcher/report.md`;
commands in `experiments/dinov2_matcher/README.md`.

