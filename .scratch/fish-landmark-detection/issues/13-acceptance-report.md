# Acceptance report on holdout and test set

Status: resolved
Type: task
Blocked by: 12, 06

## Question

Does the shipped CLI meet the destination?

Run it on the fish-grouped holdout and on `data/Test_dataset/1190501_firsthalf.lif`. Report per-view µm error, PCK@10 µm, per-landmark breakdown, latency, and failure cases. **Revised acceptance (ticket 35): median ≤ 15 µm**, with p90/p95/max/PCK@10/wrong-animal reported in full; 10 µm is documented as below the practical ceiling, not silently relaxed.

Deliverable: a results report linked from the map, plus the exact commands used.

## Progress

Ticket 12 shipped the CLI. Acceptance must now be measured on the shipped path,
separating the two operating modes:

1. **Auto selector** — the default `fish-landmarks predict` path, no GT box.
2. **Manual box** — the documented `--target-box` fallback; because the CLI box is
   a single box per input file, use the `Predictor` core with per-frame GT boxes
   to measure the accurate upper bound and label it as such.

Report both, plus the unlabelled `data/Test_dataset/1190501_firsthalf.lif`
(coverage/latency only, no GT). Do not tune on holdout and do not silently relax
the median ≤15 µm bar.

## Answer

**The default auto-selector CLI fails the revised bar; the model with a correct
box per frame passes, barely. The selector is the bottleneck.**

Report:
`.scratch/fish-landmark-detection/experiments/cli_acceptance/report.md`.
Measured on the canonical 332-frame fish-grouped holdout, 3,958 landmarks, no
holdout tuning and no threshold change.

| mode | median µm | gap to 15 µm | p95 µm | PCK@10 | wrong-animal | frames all ≤10 |
|---|---:|---:|---:|---:|---:|---|
| **Auto selector** (default CLI) | **21.647** | **+6.647** | 1,480.741 | 0.2127 | 84/332 | 0/332 |
| **Manual per-frame GT box** (oracle-box upper bound, `Predictor` core) | **14.876** | **−0.124** | 91.314 | 0.2890 | 19/332 | 0/332 |

Per view. Auto: f median 22.051 (p95 1,455.193, PCK 0.2036, 51 wrong), s median
20.934 (p95 1,749.266, PCK 0.2327, 33 wrong). Manual GT box: f median 14.325
(p95 50.199, PCK 0.2990, 4 wrong), s median 16.430 (p95 220.934, PCK 0.2673, 15
wrong). So even with GT boxes the sagittal view is above 15 µm and the ~1 mm
tail / 19 wrong-animal frames remain; 10 µm is confirmed below the ceiling.
Mean confidence: auto 0.4938 overall (f 0.3208 / s 0.7369); manual 0.6101
(f 0.4715 / s 0.8048).

**Selector.** 240/332 = **72.29 %** hits (selected box covers ≥50 % of GT
landmarks), 272/332 = **81.93 %** at IoU ≥0.1, **0 rejects**; per view f 72.68 %
/ s 71.74 %. On the 240 hit frames the auto path has a per-frame median of
15.80 µm (8 wrong); on the 92 misses it is 816.92 µm with **76 of the 84
wrong-animal frames**. Giving the model the GT box on those same 92 frames drops
the frame-median to 15.43 µm and wrong-animal to 15. The selector, not the
model, causes the automatic-path failure. The model/label residual
(sagittal 16.43 µm, ~1 mm tail) is the remaining upper-bound limiter.

**Test set** `data/Test_dataset/1190501_firsthalf.lif`: 91/91 frames, **1,049
rows** (46 frontal × 14 + 45 sagittal × 9), **0 rejects**, 13.59 s = 149.4
ms/frame. No GT, so coverage/latency only. Issues: the CSV keeps only
`<lif>#NNNN` and loses the original `11905_01_A1F`/`A1S` names and view; the
file has no stage metadata; confidence is low (median raw peak 0.110).

**CLI latency.** Per-file process wall time 148.48 s for 847 frames = **175.3
ms/frame** (156–226 ms/frame per file; each file is a new process). Peak VRAM
sampled ≈2.00 GiB used (≈0.93 GiB above idle). The reusable core (GT boxes) runs
at **99.9 ms/frame**, `torch.cuda.max_memory_allocated` **0.397 GiB**.

**Validation.** CSV header is exactly
`label,frame_key,landmark_index,x,y,confidence`; coordinates are input-image
pixels. The manual GT-box run reproduces the ticket-30/34 baseline
(14.90 µm / p95 92.28 / PCK 0.2895 / 19 wrong), which rules out a double
mirror/flip. Spot check on `58-2.lif#0000` and `#0004`: auto medians 12.8 /
13.5 µm, manual 10.9 / 14.1 µm; overlay in
`experiments/cli_acceptance/spotcheck.png`.

**Operational note.** `Batch3/13-2.lif` contains an unlabelled `overview` frame
with no view token. The default whole-file run exits 1 with no CSV; `--view f`
works (and also predicts `overview` as frontal). All six holdout source `.lif`
files were run, including `Batch2/mikk_expand_embryo_{2,4}.lif`, which carry 21
of the 332 holdout frames.
