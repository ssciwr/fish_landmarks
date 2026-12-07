# HardNet (KeyNet + HardNet) reference matcher

Status: resolved
Type: task
Blocked by:

## Question

Does a classical learned local-feature matcher — **KeyNetDetector + HardNet**
descriptors from kornia (32×32 grayscale patches, 128-d L2-normalised) — transfer
reference landmarks accurately enough to beat RoMa (~31.1 µm median) and
approach the 10 µm bar?

The runnable example is at `/tmp/opencode/hardnet.txt`.

Plan:

1. Use the fixed loader (`experiments/loader.py`) and the 332-frame holdout
   (194 frontal / 138 sagittal) in `.scratch/fish-landmark-detection/data/split.csv`.
   References come only from the train split via `experiments/references.py`
   (`nearest` and `nearest3`).
2. **10b (global transform):** run pretrained `KeyNetDetector` on the reference
   and target frames, describe the detected LAFs with `HardNet`, match with
   `match_snn(th≈0.9)`, RANSAC a partial-affine / affine / homography, and map
   all reference landmarks into the target.
3. **10a (per-landmark):** treat each reference landmark as a LAF centre
   (scale from the median neighbour distance, identity rotation), extract a
   32×32 patch, describe it with HardNet, and match it against the target
   KeyNet descriptors with SNN. Map each landmark to its matched target point.
4. Evaluate both with `experiments/evaluate.py` under the ticket 06 protocol.
   Report median/p90/p95/max µm, PCK@10 µm, frames all ≤10, wrong-animal
   counts, latency and VRAM.
5. Confirm the licence of the kornia KeyNet/HardNet weights and whether the
   pretrained checkpoints need a network download (internet is restricted).

Decision rule: promote only if PCK@10 ≥ 0.90, p95 ≤ 10 µm, and the median
beats RoMa's 31.1 µm. Otherwise record the negative and park the route.

Deliverable: code + report under
`.scratch/fish-landmark-detection/experiments/hardnet_matcher/`, and the Answer
on this ticket.

## Answer

**KeyNet + HardNet is negative for the 10 µm target. Route parked.**

Implemented in `experiments/hardnet_matcher/run.py` (report:
`.scratch/fish-landmark-detection/experiments/hardnet_matcher/report.md`).
Full 332-frame holdout (194 frontal / 138 sagittal), 3,958 landmarks.
References are train-only `ReferenceSelector.nearest` top-1 / top-3; all three
LIF channels are reduced to ITU-R BT.601 luminance for the grayscale
KeyNet/HardNet. 10b uses KeyNet + HardNet + `match_snn(th=0.9)` + OpenCV RANSAC
(partial-affine / affine / homography) and warps all reference landmarks. 10a
treats each reference landmark as an upright LAF (scale = median
nearest-neighbour landmark distance), HardNet-describes it, and SNN-matches it
against the target KeyNet descriptors. Both arms were scored with
`experiments/evaluate.py`.

Best config is **`nearest3`/10b**:

| config | n | frames | median µm | p90 µm | p95 µm | max µm | PCK@10 | frames all ≤10 | wrong-animal (frame median >100 µm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nearest/10a | 3958 | 332 | 195.90 | 979.81 | 1244.69 | 4525.71 | 0.0051 | 0/332 | 276/332 |
| nearest/10b | 3958 | 332 | 144.27 | 1203.37 | 1787.52 | 6771.39 | 0.0195 | 0/332 | 197/332 |
| nearest3/10a | 3958 | 332 | 186.63 | 1007.10 | 1278.43 | 4525.71 | 0.0056 | 0/332 | 270/332 |
| **nearest3/10b** | 3958 | 332 | **70.88** | 1094.12 | **1405.49** | 7038.39 | **0.0437** | 0/332 | 143/332 |

By view for the best config: frontal median 55.66 µm / p95 1343.35 µm /
PCK@10 0.0512; sagittal 133.83 µm / 1746.17 µm / 0.0274.

Failure modes: 10a is unusable (86–94% of landmarks fall back; even a
self-match reaches only 7/14 and 39.6 µm median). 10b often has no transform
(54.9% fallback for `nearest`, 25.4% for `nearest3`), and wrong-animal lock-on
dominates. Even the 189/332 frames with a frame median ≤100 µm sit at 36.7 µm
median and only 7.1% of landmarks within 10 µm.

Cost is not the issue: 0.04–0.16 s/frame, 1.35 GiB peak reserved. Confidence is
not usable for gating (best AUROC 0.89, top-80% PCK 0.024–0.054).

Versus the RoMa reference (`nearest3`/10b: median **31.13 µm**, PCK@10
**0.104**, 85/374 wrong-animal in the ticket-23 artifact), KeyNet + HardNet is
~2.3× worse on median and ~2.4× worse on PCK@10, with a higher wrong-animal
rate. The ticket decision rule (PCK@10 ≥0.90, p95 ≤10 µm, median <31.1 µm)
fails on all criteria. **Do not promote; park KeyNet + HardNet. The direct
heatmap detector on target-fish crops remains the primary route.**

Weights/licence: KeyNet (`axelBarroso/Key.Net-Pytorch`) and HardNet
(`DagnyT/hardnet`) checkpoints are both **MIT**, downloaded on first use
(kornia tries HuggingFace mirrors first — 403 in this sandbox — then the GitHub
URLs, which succeed) and now cached under
`/tmp/opencode/cache/xdg/torch/hub/checkpoints/`.

Artifacts: `.scratch/fish-landmark-detection/experiments/hardnet_matcher/`
(`report.md`, `summary.md`, `summary.json`, `references.csv`, `model.json`,
and per-config `predictions.csv`, `diagnostics.csv`, `latency.csv`,
`metrics.csv`, `frame_metrics.csv`, `failures.png`).
