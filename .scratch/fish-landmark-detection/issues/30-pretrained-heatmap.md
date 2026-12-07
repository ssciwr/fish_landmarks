# Pretrained heatmap retest on repaired labels

Status: resolved
Type: task
Blocked by: 29

## Required pretrained weights

Only the **backbone** is needed; the 9/14-channel heatmap head is trained from
scratch. Any one of these is enough to start; the AP-10K W32 backbone is the
preferred init.

**A. ImageNet HRNet-W18 (timm, easiest to load, MIT).** HF repo
`timm/hrnet_w18.ms_aug_in1k`:
- `https://huggingface.co/timm/hrnet_w18.ms_aug_in1k/resolve/main/model.safetensors` (85.6 MB)
- `https://huggingface.co/timm/hrnet_w18.ms_aug_in1k/resolve/main/config.json`

Place as `weights/hrnet_w18.ms_aug_in1k.safetensors` +
`weights/hrnet_w18.ms_aug_in1k_config.json`, or simply run
`timm.create_model("hrnet_w18.ms_aug_in1k", pretrained=True)` once with network.

**B. AP-10K animal-pose HRNet backbone (MMPose, preferred).**
- W32: `https://download.openmmlab.com/mmpose/pretrain_models/hrnet_w32-36af842e.pth`
- W48: `https://download.openmmlab.com/mmpose/pretrain_models/hrnet_w48-8ef0771d.pth`

Place as `weights/hrnet_w32_ap10k_backbone.pth` /
`weights/hrnet_w48_ap10k_backbone.pth`. Alternatively the full AP-10K pose
checkpoints (backbone + 17-keypoint head) can be fetched with:

```
mim download mmpose --config td-hm_hrnet-w32_8xb64-210e_ap10k-256x256 --dest weights/
mim download mmpose --config td-hm_hrnet-w48_8xb64-210e_ap10k-256x256 --dest weights/
```

The W32 download is `hrnet_w32_ap10k_256x256-18aac840_20211029.pth`; only its
backbone keys are used.

## Question

With the labels repaired and a pretrained pose backbone, does the oracle-crop heatmap reach 10 µm?

Current from-scratch result: 16 µm median / 46 µm p90, PCK@10 0.27, zero fully-correct frames. The main bound is label noise (10.8% mirrored, ~13% misregistered) plus no pretrained initialisation.

Plan:
1. Use the repaired manifest/split from ticket 29.
2. Initialise from pretrained weights: `timm/hrnet_w18.ms_aug_in1k`, or an MMPose AP-10K HRNet-W32/W48 checkpoint if available.
3. Retrain the same oracle-crop heatmap pipeline (384×384, two views) and evaluate on the repaired holdout.
4. Report the delta vs 16 µm, tail behaviour, and whether 10 µm is reachable. If still short, state whether the gap is label-limited, model-limited, or below the practical resolution ceiling.

## Progress

Weights arrived as `weights/hrnet_w32-36af842e.pth` and
`weights/hrnet_w48-8ef0771d.pth` (plain ImageNet classification OrderedDicts).
The loader warm-starts only the backbone: W32 loads **1830/1926** tensors
(96 missing = classification-only `incre_modules.*`; 170 unexpected =
`head.*`/`fc.*`; 0 shape mismatches). W48 was not run (W32 already leaves the
tail unchanged; W48 loads only 1525/1926 with 401 missing).

Found and fixed a scoring bug: ticket 29 bakes the mirror repair into
`landmarks.csv`, but `predict.py`, `score_all.py` and `data.py` were still
applying `x → 1536 − x` a second time (the last also for the four `flip_x=True`
z-stacks). All now copy repaired coordinates verbatim; oracle caches rebuilt
with `force=True`.

Full schedule completed on the repaired split:

| view | init | epochs | train frames | wall time | peak VRAM | best val median |
|---|---|---:|---:|---:|---:|---:|
| sagittal | ImageNet HRNet-W32 | 120 | 500 | 10.1 min | 6.08 GiB | 5.78 px |
| frontal | ImageNet HRNet-W32 | 150 | 535 | 14.3 min | 6.11 GiB | 4.17 px |

Clean holdout (332 frames / 3,958 landmarks): **median 14.90 µm, p90 43.17,
p95 92.28, max 1,171.26, PCK@10 0.2895, wrong-animal 19/332, 0/332 frames all
≤10**. Per view: sagittal 16.44 / 86.72 / 223.16 / PCK 0.2681 / 15 wrong;
frontal 14.30 / 36.42 / 50.51 / PCK 0.2993 / 4 wrong. Inference 15.9–17.6
ms/frame, 1.87 GiB.

Full tables and stage/per-landmark breakdown:
`.scratch/fish-landmark-detection/experiments/heatmap_pretrained/report.md`.

## Answer

**Pretrained init gives a small central gain but does not reach 10 µm.**
ImageNet HRNet-W32 backbone init on the repaired labels gives **14.90 µm
median / 43.17 p90 / 92.28 p95 / PCK@10 0.2895 / 0/332 frames all ≤10**, vs the
from-scratch W18 **15.94 µm / 45.60 / 92.62 / 0.2645**. That is **−1.04 µm
(−6.5%) median**, p90 −2.43 µm, p95 effectively unchanged (−0.34),
PCK +0.0250, still zero fully-correct frames. The delta also conflates
W18 → W32 capacity with random → ImageNet init (no from-scratch W32 control).

Verdict: the tail is **label/registration-limited** — 19/332 wrong-animal frames
and the ~1.17 mm maximum are unchanged, i.e. the same frames snap to the wrong
fish and pretraining does not repair them. The ~15 µm centre is
**model/resolution-limited** (≈4–5 px at corpus scales; 10 µm = 2.4–7.8 px,
stride-2 decode on 384 crops). The 10 µm bar is not relaxed: this pipeline is
still ~1.5× above it with 0 % frame coverage, so a different strategy
(target-fish selection / stage-2 refinement / sub-pixel or higher-resolution
head) is required, not simply more pretraining.

Artifacts: `experiments/heatmap_oracle/{sagittal,frontal}/` (predictions,
reports), `.../overall_clean/report.md`, `.../summary.json`;
from-scratch evidence preserved in
`.scratch/fish-landmark-detection/experiments/heatmap_pretrained/baseline_fromscratch/`;
logs in `.../experiments/heatmap_pretrained/logs/`.
