# Fine-tune LightGlue with glue-factory

Status: resolved
Type: task
Blocked by: 07

## Question

If the zero-shot baseline misses the bar, does fine-tuning LightGlue on same-fish/same-view pairs recover the accuracy?

Build pairs from labelled frames of the same fish and view (exact landmark correspondences), excluding holdout fish. Use `cvg/glue-factory`. Evaluate with the same protocol as ticket 07 and report the delta, overfitting signs, and cost.

Only start if ticket 07 fails the bar. Record the decision either way.

## Progress

Started after ticket 07 missed the bar (best `nearest/10b`: median 357 µm, PCK@10 0.75%).

- Cloned `cvg/glue-factory` into `third_party/glue-factory` (Apache-2.0). Installed its missing Python deps (`omegaconf`, `tensorboard`, `seaborn`, `joblib`); `scikit-learn~=1.3.0` is pinned in glue-factory but cannot build on Python 3.13, so it is not installed (only needed by the evaluation benchmarks, not by the trainer).
- Exported 1,283 fish-centred 512×512 crops from the **train split only** (clean labels; LIF z-projection / flip overrides applied) to `.scratch/fish-landmark-detection/experiments/lightglue_finetune/homography_data/images/` with `train.txt`.
- Plan: fine-tune the DISK+LightGlue matcher on synthetic homography pairs from these fish crops with glue-factory's `homographies` dataset, initialised from `weights/disk_lightglue.pth`; then compare 10a/10b on the 332-frame holdout against ticket 07.

The data/preprocessing contract and exact commands are in `.scratch/fish-landmark-detection/specs/lightglue-finetune.md`.

## Answer

Fine-tuning helps but does **not** reach the bar.

- **Synthetic homography fine-tune** (1,283 train-only fish crops, 12 epochs):
  best `nearest3/10b` median **188.63 µm**, p95 1,253.93 µm, PCK@10 µm **0.01**,
  0/332 frames fully ≤10 µm. This is ~1.9× better than zero-shot
  (`nearest/10b` 357 µm) but still ~19× above target and worse than RoMa
  (31.1 µm) and the direct heatmap (15.9 µm).
- **Real same-fish/same-view pairs** (1,670 pairs, 8 epochs): best median
  **201.70 µm**, PCK@10 0.0000. The landmark-derived global homography
  under-fits non-rigid stage changes; validation recall stayed ~1.6%.
- **10a stays unusable** (1.4–1.6 mm): DISK keypoints are 7–22 px
  (20–70 µm) from the landmarks, so contract-based transfer cannot be
  sub-pixel.
- Catastrophic tail is unchanged (p95 ~1.2 mm, max ~4.8 mm), i.e. wrong-animal
  lock-on persists.

**Decision:** LightGlue fine-tuning is exhausted and parked again. Do not build
the CLI around it. The direct heatmap detector on target-fish crops remains the
primary route; ticket 30 is the next step. Checkpoints are in `weights/`
(`lightglue_fish_homog.pth`, `lightglue_fish_pairs.pth`); reports in
`.scratch/fish-landmark-detection/experiments/lightglue_finetune/`.
