# Fine-tune RoMa on fish landmark pairs

Status: resolved
Type: task
Blocked by: 23, 24

## Question

Can fine-tuning RoMa close the ~23–28 µm correct-lock floor and reach the 10 µm target?

Steps:
1. Investigate the RoMa training path in `Parskatt/RoMa` / `romatch`: training scripts, loss, data format, whether the DINOv2 backbone can be frozen, and GPU/time cost on a 4090.
2. Build training pairs from **train fish only**, same fish + same view: reference/target frames with landmark-derived correspondences. Use augmentation (scale, rotation, flip, crop) and the recovered z-stack frames. Exclude all holdout fish.
3. Fine-tune (full or a lightweight adapter/refinement head) and evaluate on the holdout with `experiments/evaluate.py` against the clean RoMa baseline (nearest3: 31.1 µm median, PCK@10 0.104).
4. If full fine-tuning is infeasible in time/memory, propose and prototype the smallest change that could work (e.g. frozen backbone + trained refinement head, or test-time local refinement).
5. Report the delta, overfitting signs, runtime, and whether RoMa fine-tuning is worth shipping.

Deliverable: training/eval script + report. Do not touch the holdout split.

## Answer

**Verdict: fine-tuning exists, but it is not worth shipping here.** The clean
nearest3 baseline is not beaten by the smallest viable alternative; a
frozen-backbone local refinement head is slightly worse on the full holdout.

**Training path.** `romatch==0.1.2` does ship one: `romatch/train/train.py`
(`train_step`/`train_k_steps`/`train_k_epochs`, AMP, clipping, EMA),
`romatch/losses/robust_loss.py`, and MegaDepth/ScanNet dataset readers. It is
not a fish fine-tune out of the box: the trainer is hard-wired to `wandb` and to
the MegaDepth/ScanNet sample format, and there is no generic image-pair dataset.
A full DINOv2 ViT-L + VGG19 + decoder backprop also does not fit the ~10 GB that
was free on the shared 4090. So the prototype freezes RoMa (inference only) and
trains a 19,313-parameter correlation CNN that predicts the warp residual.

**Pairs.** `experiments/roma_refine.py build` uses train fish only, same
fish + same view, shared GT landmark indices, independent scale/rotation/flip/
crop/photometric augmentation per side, and the 11 recovered z-stack train
frames (7 sampled pairs contain one). 600 pairs (335 frontal / 265 sagittal),
1,200 frozen RoMa forwards, **0 holdout leaks**. Patches are normalised in µm
(80 µm reference / 120 µm target), and only residuals within ±60 µm are kept
for training (3,911 samples; 72% rejected as gross). Data generation took
766 s; 40 head epochs took 48 s.

**Does it learn?** Yes in the narrow sense: train loss `0.098 → 0.073`, val
`0.095 → 0.093` at epoch 11 then `0.111` by epoch 40 (overfitting). But the
predicted correction is weak: val residual std ≈12 µm vs true ≈24/20 µm, and
per-axis correlation 0.18 (x) / 0.01 (y). It does not sharpen inliers.

**Holdout delta** (374 frames / 4,406 landmarks, `evaluate.py`, nearest3):

| variant | median µm | p95 µm | PCK@10 |
|---|---:|---:|---:|
| clean RoMa nearest3 | 31.13 | 1349.77 | 0.1037 |
| + refined head | 31.78 | 1351.18 | 0.0946 |

Per view: frontal `28.72 → 28.86 µm`, PCK `0.1154 → 0.1061`; sagittal
`40.32 → 41.23 µm`, PCK `0.0810 → 0.0723`. On a 60-frame nearest1 subset the
best variant moved median `48.0 → 46.4 µm` / PCK `0.0775 → 0.0789` (noise),
while the 600-pair head was worse (`48.6 µm`, PCK `0.0676`). A training-free
local NCC refinement also degraded the subset (`48.0 → 116.4 µm`).

**Why.** The baseline error is bimodal: 65.3% of holdout landmarks are ≤50 µm
but **22.2% are >250 µm** (20.4% >500 µm). Local refinement cannot repair the
gross tail, and the learned head could not improve the inliers either. Latency
also rises from 1.24 to 2.00 s/frame (nearest3, +61%).

**Recommendation.** Do not ship fine-tuning/local refinement. The remaining gap
is a global matching/verification problem (multi-reference consensus, global
registration, or a microscopy-domain matcher), not a sub-pixel warp residual.

Deliverables: `experiments/roma_refine.py` and
`.scratch/fish-landmark-detection/experiments/roma_refine/report.md`. Full
refined holdout predictions/metrics:
`.scratch/fish-landmark-detection/experiments/roma_refine_tight/nearest3/`.
Scaled dataset/checkpoint:
`.scratch/fish-landmark-detection/experiments/roma_refine_big/`.
