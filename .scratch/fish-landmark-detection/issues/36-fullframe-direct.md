# Full-frame direct heatmap vs target-fish crops

Status: resolved
Type: task
Blocked by: 34, 35

## Question

Is the multi-stage path (detect/select the target fish → crop → heatmap) actually
necessary, or can a single full-frame heatmap predict the 9/14 landmarks directly
at the revised **median ≤ 15 µm** bar?

What is known:

- The 14.90 µm result is on **oracle target-fish crops** (GT bbox + 20% margin,
  384×384, stride-2). It is not a full-frame result.
- At full-frame 384 input (1536×1024 letterboxed), one model pixel is ~10 µm and
  a stride-2 cell ~20 µm, too coarse for 15 µm. At 768 it is ~6.4 µm/px and
  ~13 µm/cell; at 1024, ~4.8 µm/px and ~9.7 µm/cell.
- The precision run (ticket 34) showed the ~15 µm residual is **not**
  resolution/decoding-limited, so full-frame may still land near 15 µm.
- Full-frame regression is single-instance: multiple fish per well means it must
  learn the target-fish positional prior rather than relying on a selector.

Plan:

1. Reuse the pretrained-W32 heatmap core and repaired manifest/split.
2. Add a full-frame input path: letterbox 1536×1024 to 768×512 (aspect preserved,
   pad), keep 3 channels, stride-2 heatmaps (384×256), UDP/DARK decode. If memory
   allows, also run 1024×683 (batch reduced).
3. Train both views on the train split only; evaluate on the same 332-frame clean
   holdout with `predict.py --score` + `score_all.py`.
4. Report median/p90/p95/max µm, PCK@10, frames all ≤10, wrong-animal (frame
   median >100 µm), per view/stage, latency, VRAM, and the µm-per-output-cell at
   each resolution.
5. Compare directly to the crop baseline **14.90 µm / PCK@10 0.2895 / 19-332
   wrong-animal**.

Decision rule: if full-frame reaches **median ≤ 15 µm** and does not increase the
wrong-animal count versus the crop baseline, the multi-stage selector can be
dropped from v1. Otherwise the crop/selector path is required and this ticket
records why, with the full-frame operating point.

Deliverable: code + report under
`.scratch/fish-landmark-detection/experiments/heatmap_fullframe/`, and the Answer
on this ticket.

## Answer

**Yes — the multi-stage target-fish crop/selector is necessary for v1.** A
single full-frame heatmap does not clear the revised median ≤ 15 µm bar, and it
increases the wrong-animal tail versus the crop baseline, so the selector cannot
be dropped.

Two full-frame canvases were trained on the train split only (no GT crop, no
holdout fish) with the ticket-30/34 recipe (ImageNet HRNet-W32, Gaussian MSE
σ=2, DARK, AdamW+cosine, bf16, effective batch 16, 120/150 epochs) and scored on
the same 332-frame clean holdout:

| configuration | median µm | p90 µm | p95 µm | max µm | PCK@10 | all ≤10 | wrong-animal |
|---|---:|---:|---:|---:|---:|---|---:|
| **baseline: oracle crop 384 / stride 2** | **14.90** | **43.17** | **92.28** | 1,171.26 | **0.2895** | 0/332 | **19/332** |
| full frame 512×768 / stride 2 | 15.73 | 48.34 | 848.55 | 4,765.78 | 0.2739 | 0/332 | 24/332 |
| full frame 672×1024 / stride 2 | 15.89 | 47.05 | 894.44 | 4,775.09 | 0.2643 | 0/332 | 25/332 |

- **Median fails:** 15.73 / 15.89 µm vs the 14.90 µm baseline and the ≤15 µm
  bar.
- **Wrong-animal increases:** 24 / 25 of 332 vs 19. p95 rises from 92.3 to
  848.6 / 894.4 µm and max from 1.17 to 4.77 mm — the full-frame model locks
  onto neighbouring fish (sagittal p90 792–937 µm vs 86.7 µm for crops).
- **Not resolution-limited:** the finer 1024 grid (8.9 µm/cell vs 11.8) is
  slightly worse, reproducing ticket 34. Grid quantisation can explain at most
  4.6–6.1 µm; the rest is model/label + target-fish ambiguity.
- Cost: 89.0 / 99.2 min train (vs 24.4), 50–93 ms/frame (vs 15.9–25.9),
  8.0 / 13.6 GiB train VRAM.

Verdict: the crop/selector stage removes a real ~0.8–1.0 µm centre penalty plus
the multi-fish tails; it stays in v1. Full frame is recorded as a failed
operating point, not a replacement.

Code: `experiments/heatmap_oracle/{fullframe,fullframe_train,fullframe_predict,fullframe_compare}.py`.
Report: `.scratch/fish-landmark-detection/experiments/heatmap_fullframe/report.md`
(comparison in `.../comparison.md` / `comparison.json`, logs in `.../logs/`).
