# Direct heatmap keypoints on oracle crops (ticket 28)

Measures the direct-detector ceiling with GT-derived crops: the target-fish
selection problem is removed, only keypoint localisation remains.

## Pipeline

| stage | file | output |
|---|---|---|
| label audit / mirror repair | `audit_labels.py` | `label_audit.csv` |
| oracle crop cache (384x384) | `data.py` | `<view>/crops_fixed.npy`, `<view>/meta_fixed.json` |
| coarse heatmap model | `train.py`, `model.py` | `<view>/model.pt`, `train_meta.json` |
| stage-2 refiner (tested, not used) | `refiner.py` | `<view>/refiner.pt` |
| inference + per-view scoring | `predict.py` | `<view>/predictions.csv`, `report.md`, ... |
| combined scoring | `score_all.py` | `overall/`, `overall_clean/`, `predictions_all.csv` |
| scale-bin / per-fish table | `analysis.py` | `summary.json` |

Crops: GT landmark bbox + 20% margin, made square, resized to 384x384
(`BORDER_REPLICATE` outside the frame). Two view-specific models (9 sagittal,
14 frontal landmarks). No horizontal flips. Augmentation: rotation ±12°,
scale 0.88–1.14, translation ±8%, brightness/contrast/gamma/noise/blur.

Model: timm `hrnet_w18` from scratch (ImageNet weights are blocked by the
sandbox proxy), heatmap head fusing the stride-2 and stride-4 branches,
K heatmaps at stride 2 (192x192), Gaussian targets sigma 2, MSE loss, AdamW,
batch 16, bf16 autocast. DARK (Gaussian-smoothed log) sub-pixel decoding.

## Label audit

Part of the corpus was annotated on horizontally mirrored exports: the CSV
landmark x is in the mirrored frame, so the corrected coordinate is
`1536 - x` (the same defect ticket 21 found for 60-1). Every frame is scored
under identity and x-mirror against the image gradient map; the winner is
applied when building the cache.

| view | frames | mirrored (repaired) | bad (excluded) |
|---|---:|---:|---:|
| sagittal | 837 | 77 | 120 (14.3%) |
| frontal | 1017 | 104 | 119 (11.7%) |

Holdout only: 8 mirrored / 42 bad of 374 frames (11.2% bad). A bad frame's
landmarks do not sit on its fish under any translation tested, so it cannot be
used either for training or for an honest ceiling measurement. The `clean`
reports exclude them.

## Results (holdout, 374 frames)

See `overall_clean/report.md` for the full clean report and `summary.json` for
scale-bin and per-fish breakdowns.

## Reproduce

```
.venv/bin/python -m experiments.heatmap_oracle.audit_labels
HEATMAP_CACHE=fixed .venv/bin/python -c "from experiments.heatmap_oracle import data as D; D.build_cache('s', True); D.build_cache('f', True)"
.venv/bin/python -m experiments.heatmap_oracle.train --view s --epochs 120 --loss mse --coord-weight 0 --drop-bad
.venv/bin/python -m experiments.heatmap_oracle.train --view f --epochs 150 --loss mse --coord-weight 0 --drop-bad
.venv/bin/python -m experiments.heatmap_oracle.predict --view s --no-refine --score
.venv/bin/python -m experiments.heatmap_oracle.predict --view f --no-refine --score
.venv/bin/python -m experiments.heatmap_oracle.score_all
.venv/bin/python -m experiments.heatmap_oracle.analysis
```

## Pretrained initialisation (ticket 30)

`experiments/heatmap_oracle/pretrained.py` warm-starts the HRNet backbone and
leaves the heatmap head random. Keys are de-prefixed (`module.` / `backbone.`)
and matched by name+shape; the loader prints loaded/missing/unexpected counts and
records them in `train_meta.json` (`pretrained`, `pretrained_report`).

Canonical weights (place under `weights/`):

| source | file | URL |
|---|---|---|
| ImageNet timm W18 | `hrnet_w18.ms_aug_in1k.safetensors` | `https://huggingface.co/timm/hrnet_w18.ms_aug_in1k/resolve/main/model.safetensors` |
| timm config | `hrnet_w18.ms_aug_in1k_config.json` | `https://huggingface.co/timm/hrnet_w18.ms_aug_in1k/resolve/main/config.json` |
| AP-10K pose W32 backbone | `hrnet_w32_ap10k_backbone.pth` | `https://download.openmmlab.com/mmpose/pretrain_models/hrnet_w32-36af842e.pth` |
| AP-10K pose W48 backbone | `hrnet_w48_ap10k_backbone.pth` | `https://download.openmmlab.com/mmpose/pretrain_models/hrnet_w48-8ef0771d.pth` |

Commands:

```
# AP-10K W32 / W48 backbone (preferred)
.venv/bin/python -m experiments.heatmap_oracle.train --view s \
    --arch hrnet_w32 --pretrained weights/hrnet_w32_ap10k_backbone.pth \
    --epochs 120 --loss mse --coord-weight 0 --drop-bad

# ImageNet timm W18 (falls back to the HF name when no local file exists)
.venv/bin/python -m experiments.heatmap_oracle.train --view s \
    --arch hrnet_w18 --pretrained timm --epochs 120 \
    --loss mse --coord-weight 0 --drop-bad

# canonical local file if present, else the timm/hub name
.venv/bin/python -m experiments.heatmap_oracle.train --view f \
    --arch hrnet_w18 --pretrained auto --epochs 150 \
    --loss mse --coord-weight 0 --drop-bad
```

## Full-frame input path (ticket 36)

`fullframe.py`, `fullframe_train.py`, `fullframe_predict.py` and
`fullframe_compare.py` feed the whole 1536x1024 frame instead of a GT target-fish
crop, to test whether the multi-stage crop/selector is necessary. Two canvases:

| tag | input (H×W) | stride-2 output | frame px / cell |
|---|---|---|---:|
| `ff768` | 512×768 | 256×384 | ~4 |
| `ff1024` | 672×1024 | 336×512 | ~3 |

`ff1024` is 672 tall (not 683) because HRNet's stride-32 fusion needs sides
divisible by 32. Caches live in
`$HEATMAP_FULLFRAME_ROOT/cache/<tag>/{s,f}.npy` (default under
`.scratch/fish-landmark-detection/experiments/heatmap_fullframe/`). Everything
else (pretrained W32, Gaussian MSE σ=2, DARK, AdamW+cosine, bf16, augmentations,
`--drop-bad`, whole-fish train-only validation) matches the crop recipe.

Commands (441×441 caches are not involved; no ground-truth crop anywhere):

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=.scratch/fish-landmark-detection/experiments/heatmap_fullframe
W32=weights/hrnet_w32-36af842e.pth

.venv/bin/python -m experiments.heatmap_oracle.fullframe --view both --tag ff768
.venv/bin/python -m experiments.heatmap_oracle.fullframe_train --view s --tag ff768 \
  --arch hrnet_w32 --pretrained $W32 --epochs 120 --batch 8 --accum 2 \
  --loss mse --coord-weight 0 --drop-bad --out $R/ff768_s2/sagittal
.venv/bin/python -m experiments.heatmap_oracle.fullframe_predict --view s \
  --out $R/ff768_s2/sagittal
# repeat for --view f --epochs 150 --out $R/ff768_s2/frontal
.venv/bin/python -m experiments.heatmap_oracle.score_all --out $R/ff768_s2
.venv/bin/python -m experiments.heatmap_oracle.analysis  --out $R/ff768_s2
.venv/bin/python -m experiments.heatmap_oracle.fullframe_compare \
  --run baseline384_s2=.scratch/fish-landmark-detection/experiments/heatmap_precision/baseline384_s2 \
  --run ff768_s2=$R/ff768_s2 \
  --out $R/comparison.md --json $R/comparison.json
```

Result and verdict (2026-12-03): full-frame does **not** clear the revised bar;
the target-fish crop/selector stays. See
`.scratch/fish-landmark-detection/experiments/heatmap_fullframe/report.md`.

Status (2026-12-03): **completed with the ImageNet HRNet-W32 checkpoint**
(`weights/hrnet_w32-36af842e.pth`). The loader matched 1830/1926 backbone
tensors (96 missing = classification-only `incre_modules.*`, 0 shape
mismatches). Repaired-label clean holdout (332 frames): **14.90 µm median,
p90 43.17, p95 92.28, max 1,171.26, PCK@10 0.2895, 0/332 frames all ≤10,
19/332 wrong-animal** — vs from-scratch W18 **15.94 / 45.60 / 92.62 / 0.2645**.
10 µm is still not reached; full tables in
`.scratch/fish-landmark-detection/experiments/heatmap_pretrained/report.md`.
