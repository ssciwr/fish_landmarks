# LightGlue fine-tune contract (ticket 08)

Status: resolved — negative for 10 µm.

## Purpose

Fine-tune the DISK + LightGlue matcher on fish-domain pairs and test whether it
closes the ~35× gap left by the zero-shot baseline (ticket 07: best
`nearest/10b` median 357 µm, PCK@10 µm 0.75%).

## Data contract

- **Source frames.** Only rows in `.scratch/fish-landmark-detection/data/split.csv`
  with `split == train` and clean labels (`label_quality` in `ok`, `mirror_fixed`).
- **No holdout.** Holdout fish (frontal `13-2/38-2/58-2`, sagittal
  `11-1/49-1/58-2`) never enter training, augmentation, or reference sets.
- **Loading.** Always use `experiments/loader.load_frame_rgb` with the
  `projection` and `flip_x` overrides from `frames.csv`; do not use raw
  `readlif.get_frame`.
- **Crops.** Square crop around the ground-truth landmark bbox with 25% margin,
  resized to 512×512. Saved as PNG plus `train.txt` under
  `.scratch/fish-landmark-detection/experiments/lightglue_finetune/homography_data/`.
- **Pairs.** Synthetic homography pairs generated from each crop by
  glue-factory's `homographies` dataset (difficulty 0.7, max angle 30°,
  patch 512×512, LG photometric augmentation).
- **Split.** 1,219 train crops / 64 validation crops, deterministic seed 0.

## Training

- Model: glue-factory `two_view_pipeline` with frozen
  `extractors.disk_kornia` (1,024 forced keypoints) and trainable
  `matchers.lightglue` initialised from `weights/disk_lightglue.pth`.
- Loss: NLL assignment, positive/negative thresholds 3 px.
- Optimiser: AdamW/Adam, lr 1e-4, 12 epochs, batch 12, bf16 optional.
- Code/config: `experiments/lightglue_finetune/configs/fish_homography.yaml`.
- Command (from repo root):
  ```
  PYTHONPATH=third_party/glue-factory \
    .venv/bin/python -m gluefactory.train fish_lg_homog \
      --conf experiments/lightglue_finetune/configs/fish_homography.yaml \
      data.data_dir=$PWD/.scratch/fish-landmark-detection/experiments/lightglue_finetune/homography_data \
      model.matcher.weights=$PWD/weights/disk_lightglue.pth
  ```

## Evaluation

- Same 332-frame holdout and `experiments/references.py` selectors as tickets
  06/07/09.
- Methods: 10a (per-landmark transfer) and 10b (global homography/affine).
- Score with `experiments/evaluate.py`; report median/p90/p95/max µm,
  PCK@10 µm, frames all ≤10 µm, wrong-animal count, latency.
- Compare against ticket 07's `nearest/10b` (357 µm, PCK@10 0.75%) and the
  direct-heatmap baseline (ticket 28: 15.9 µm clean median).

## Decision rule

- If fine-tuning reaches PCK@10 ≥ 0.90 and p95 ≤ 10 µm, promote it and build
  the CLI around it.
- If it improves but stays >10 µm, record the delta and keep the direct
  heatmap as the primary route.
- If it does not improve, stop LightGlue work and report the negative result.

## Reproducibility / artifacts

- Crops + list: `.../lightglue_finetune/homography_data/`
- Checkpoints: `third_party/glue-factory/outputs/training/fish_lg_homog/` and
  `.../fish_lg_pairs/`; copies in `weights/lightglue_fish_homog.pth` and
  `weights/lightglue_fish_pairs.pth`.
- Holdout predictions/metrics: `.../lightglue_finetune/eval_synth/<mode>_<method>/`
  and `.../eval_pairs/`.
- Result: best synthetic `nearest3/10b` median **188.63 µm**, PCK@10 0.01;
  real pairs `201.70 µm`, PCK@10 0.0000. LightGlue is parked; direct heatmap
  remains primary. Full table in
  `.../lightglue_finetune/report.md`.
