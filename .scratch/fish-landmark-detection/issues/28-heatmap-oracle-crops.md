# Direct heatmap keypoint prototype on oracle crops

Status: resolved
Type: task
Blocked by: 27

## Question

Can a direct heatmap keypoint model on **oracle target-fish crops** reach 10 µm?

This isolates the direct-detector ceiling from the target-fish selection problem.

- Build crops from the GT landmark bbox + margin (e.g. 20%), resized to 384×384. Use train fish only; evaluate on the 374 holdout frames.
- Two view-specific models (sagittal 9 points, frontal 14 points).
- Use `timm`/`torchvision` with ImageNet-pretrained init (HRNet if available, otherwise a strong encoder + heatmap decoder). Gaussian heatmaps, UDP/DARK or soft-argmax decoding.
- Map predictions back to full-frame pixels and score with `experiments/evaluate.py` under the standard protocol.
- Report median/p90/p95/max µm, PCK@10 µm, all-landmarks frames, training time/VRAM, and failure cases.
- If a full run is too slow, first train on one view / a subset to get a signal, then scale.

Decision: if oracle-crop heatmaps reach ~10 µm, the remaining work is target-fish cropping + the CLI; if they plateau well above, 10 µm may be below the practical ceiling and the target must be revisited.

## Answer

**Oracle-crop direct heatmaps plateau at ~16 µm median; 10 µm is not reached.**
Not a single holdout frame has all landmarks within 10 µm, and even on
high-confidence labels only ~27% of landmarks pass. The strict target is below
the practical ceiling of this pipeline, and ~11% of the holdout labels are
mis-registered independently of the model.

### Setup

- Crops: GT landmark bbox + 20 % margin, square, resized to 384×384
  (`BORDER_REPLICATE` outside the frame). Two view-specific models, 9 / 14
  landmark channels. Train fish only (`split.csv` unchanged); no horizontal
  flips. Augmentation: rotation ±12°, scale 0.88–1.14, translation ±8 %,
  brightness/contrast/gamma/noise/blur.
- Model: `timm` HRNet-W18 **from scratch** — the sandbox proxy blocks
  download.pytorch.org and huggingface.co (403), so no ImageNet/AP-10K init was
  available. Head fuses the stride-2 + stride-4 branches and outputs K heatmaps
  at stride 2 (192×192), Gaussian targets σ=2, DARK sub-pixel decoding.
- Loss: MSE on raw heatmaps; AdamW, cosine, batch 16, bf16, 120 (s) / 150 (f)
  epochs. BCE and a 0.05-weighted soft-argmax coordinate loss were tried; BCE
  collapsed to a constant heatmap and the coordinate term dominated the loss,
  so both were dropped. A stage-2 96×96 patch refiner was trained and did not
  improve the offset (6.1 px vs 6.0 px coarse), so it is not used.

### Results (holdout, 374 frames)

| set | n frames | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all holdout | 374 | 17.6 | 327 | 673 | 1291 | 0.241 | 0/374 |
| clean labels | 332 | 15.9 | 45.6 | 92.6 | 1181 | 0.265 | 0/332 |
| — sagittal | 138 | 18.7 | 94.4 | 364 | 1181 | 0.245 | 0/138 |
| — frontal | 194 | 15.1 | 37.2 | 50.3 | 939 | 0.274 | 0/194 |

Median error is 5.1 frame px. Best scale bin (0.36–0.45 px/µm) is 13.9 µm
median; the 0.28–0.32 bin is 16.8 µm. Even the top per-landmark PCK is only
0.43 (sagittal index 8, trunk); the worst are sagittal 5/6 (34–38 µm) and
frontal 10/12 (~20 µm), i.e. fin tips and the least contrasty head edges.

### Data-quality finding (dominant tail term)

The corpus has two label defects, both verified on image overlays:

1. **10.8 % of frames were annotated on horizontally mirrored exports**
   (sagittal 77/837, frontal 104/1017). Correct coordinate is `1536 − x`; this
   is the same defect ticket 21 found in 60-1. Detected per frame by scoring
   the landmark cluster under identity vs mirror against the image gradient
   map (`label_audit.csv`) and repaired in the crop/eval manifests.
2. **~13 % of frames are mis-registered even after the mirror fix** (sagittal
   120/837, frontal 119/1017; holdout 42/374 = 11.2 %). The cluster sits on
   background or on a neighbouring fish and no translation/scale recovers it.
   These frames cannot be fixed from metadata; they are excluded from training
   and from the `clean` scores.

Consequence: on the raw holdout the "all frames ≤10 µm" metric is capped at
~89 % by label errors alone. Filtering by label confidence (`best_score ≥ 4.5`,
106 sagittal frames) still gives a 16.6 µm median, so the remaining gap is
model-limited too.

### Cost

| view | train frames | epochs | wall time | peak VRAM |
|---|---:|---:|---:|---:|
| sagittal | 500 (after dropping 92 bad + 76 repaired) | 120 | 13.5 min | 4.7 GiB |
| frontal | 535 | 150 | 15.7 min | 4.7 GiB |

Batch 16; reduced from a possible 24 to stay under the shared-GPU budget.

### Failure cases

- Catastrophic frame failures (~1 % of clean frames, up to >1000 µm) are
  leftover mis-registered labels: GT sits on another fish/background while the
  prediction lands on the fish head (see `sagittal/clean/failures.png`).
- Fin-tip and jaw-edge landmarks dominate the clean tail; the 10 µm tolerance
  at the low end is 2.4 px, i.e. one heatmap cell at stride 2 before decoding.
- Some crops contain a neighbouring fish; a few errors snap to the wrong head.

### Verdict

The oracle-crop ceiling of this direct heatmap pipeline is **~16 µm median,
~46 µm p90, PCK@10 ≈ 0.27, zero frames fully within 10 µm**. That is roughly
2× better than the RoMa oracle-crop result (32 µm median, ticket 25), but far
from the target. Per this ticket's decision rule, **10 µm is below the
practical ceiling** of the approach as implemented.

Two caveats bound the conclusion: (a) the backbones are trained from scratch
because pretrained ImageNet/AP-10K weights are unreachable from this sandbox;
an AP-10K HRNet-W48 might roughly halve the median (→ 8–12 µm) but would not
fix the tail, which is label-limited; (b) the corpus needs the mirror/registration
repair above before any 100 %-within-10-µm claim is meaningful. Recommended
next step: repair the label set first, then re-run with pretrained pose weights
before deciding whether to revisit the 10 µm target.

Artifacts: `.scratch/fish-landmark-detection/experiments/heatmap_oracle/`
(per-view `report.md`, `predictions.csv`, `failures.png`; `overall/` and
`overall_clean/` combined reports; `summary.json` scale-bin/per-fish table;
`label_audit.csv`). Code: `experiments/heatmap_oracle/` (README + scripts).
