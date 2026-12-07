# DINOv2 ViT-L/14 reference matching (ticket 33)

Dense patch-feature reference matching for the fish landmark task. No training:
DINOv2 features are used zero-shot, with train-only references.

## Code

| file | purpose |
|---|---|
| `model.py` | inlined DINOv2 ViT-L/14 (patch 14, width 1024, depth 24, 16 heads) and patch-token extraction from 1–4 layers |
| `crops.py` | square GT-landmark crop (+20% margin) and full-frame resize matrices; same geometry as `experiments/heatmap_oracle/data.py` |
| `matching.py` | per-landmark matching (10a), dense mutual/ratio correspondences, RANSAC partial-affine / affine / homography (10b) |
| `refs.py` | manifest access, train-only `ReferencePool`, and the fish-grouped validation carve-out |
| `run.py` | full holdout / validation runner, resumable JSONL, calls `experiments/evaluate.py` |
| `tune.py` | train-only validation sweep over layers / crops / transforms / references |
| `summarize.py` | aggregates the per-condition reports into `summary.md` / `summary.json` |

The checkpoint is `weights/dinov2_vitl14_pretrain.pth` (Apache-2.0). Nothing is
downloaded; only the local state dict is read.

## Exact commands

From the repo root, always with the thread limits:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. Train-only validation carve-out (two most frequent train fish per view,
#    references from the remaining train fish only).
.venv/bin/python experiments/dinov2_matcher/tune.py --stage layers --subset 32

# 2. Full 332-frame holdout, best config (10a, nearest3, layer 15).
.venv/bin/python experiments/dinov2_matcher/run.py \
  --split holdout --crop oracle --refs nearest3 --method 10a --layers 15 \
  --out-dir .scratch/fish-landmark-detection/experiments/dinov2_matcher/nearest3_10a \
  --evaluate

# 3. Global-transform variant (10b, dense correspondences + RANSAC homography).
.venv/bin/python experiments/dinov2_matcher/run.py \
  --split holdout --crop oracle --refs nearest3 --method 10b --layers 15 \
  --transform homography --ratio-min 1.3 \
  --out-dir .scratch/fish-landmark-detection/experiments/dinov2_matcher/nearest3_10b \
  --evaluate

# 4. Single-reference per-landmark variant.
.venv/bin/python experiments/dinov2_matcher/run.py \
  --split holdout --crop oracle --refs nearest1 --method 10a --layers 15 \
  --out-dir .scratch/fish-landmark-detection/experiments/dinov2_matcher/nearest1_10a \
  --evaluate

# 5. Aggregate.
.venv/bin/python experiments/dinov2_matcher/summarize.py
```

Each condition directory holds `predictions.csv`, `predictions.jsonl`,
`latency.csv`, `metrics.csv`, `frame_metrics.csv`, `report.md`, `failures.png`,
`config.json` and `result.json`.

## Notes

- Input resolution is 518 px (37x37 patches) for square crops; the pretrained
  37x37 position embedding is used without interpolation. Full-frame tiles are
  518x350 (37x25 patches, interpolated position embedding).
- Coordinates are mapped frame → crop tile → matched patch → tile → frame, so
  predictions are full-frame input pixels and `experiments/evaluate.py` scores
  them without changes.
- 10a applies the quadratic sub-patch peak offset, so outputs are not quantised
  to the 14 px patch grid. `--window N` optionally switches to a local
  (2N+1)² feature-template correlation; it suppresses the tail but does not
  improve the median (see `report.md`).
- Multiple references are fused per landmark with the weighted median from
  `experiments/roma_baseline.fuse_predictions`.
