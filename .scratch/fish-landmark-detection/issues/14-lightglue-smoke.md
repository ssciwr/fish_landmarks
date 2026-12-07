# LightGlue / DISK weights and single-pair smoke test

Status: resolved
Type: task
Blocked by:

## Question

Do the LightGlue + DISK weights load in the project `uv` env, and does the 10a landmark-injection path run on one real image pair?

- Use `.venv/bin/python` (torch 2.15+cu132, kornia 0.9.2).
- Load DISK dense descriptors and `kornia.feature.LightGlue("disk")`; sample descriptors at the reference landmark pixels (CSV ÷ 2), match to a nearby frame of the same fish/view, and read `matches0` / `matching_scores0`.
- Try the default weight download paths. If the network blocks them, report the exact missing file, URL, and expected cache location. Do not silently substitute a different model.
- Report: weights loaded (y/n), device, match count, per-landmark scores for one pair, runtime, peak GPU memory.
- No accuracy benchmark yet; that is ticket 07.

Deliverable: `experiments/lightglue_smoke.py` plus a short note. Update only ticket 14. Use **all channels** (composite/RGB) as model input, not green only.

## Answer

**Yes: both weights load and the 10a landmark-injection path runs on one real pair.**
`experiments/lightglue_smoke.py` now uses `experiments/loader.load_frame_rgb` (fixed
interleaved LIF reader) and feeds all three channels as RGB.

Setup: `data/Images/Batch3/13-2.lif`, frames `13-2_1dph_5_s` (index 9) -> `13-2_1dph_6_s`
(index 11), both 1024x1536x3 uint8 RGB; CSV labels `13-2_1dph_05_s` / `13-2_1dph_06_s`
(zero-padding normalized), 9 landmark rows with coordinates divided by 2. Device: CUDA,
NVIDIA GeForce RTX 4090. Weights loaded: **yes** (`depth-save.pth` from the torch hub cache;
`disk_lightglue_v0-1_arxiv-pth` symlinked to `weights/disk_lightglue.pth`, 47,631,405 B).
Matcher config: `depth_confidence=-1`, `width_confidence=-1`, `filter_threshold=0.0`;
4096 DISK keypoints on the target.

`matches0`: `[1050, 1803, 2502, 438, 1147, 109, 61, 690, 1888]` — match count **9/9**.
`matching_scores0`: `[0.0015, 0.0004, 0.0006, 0.0027, 0.0061, 0.0080, 0.0094, 0.0010, 0.0008]`.

| csv_idx | ref (x, y) | matches0 | target (x, y) | score |
|---:|---:|---:|---:|---:|
| 2470 | 403.03, 746.97 | 1050 | 1220.0, 292.0 | 0.0015 |
| 2471 | 264.39, 617.42 | 1803 | 623.0, 460.0 | 0.0004 |
| 2472 | 552.27, 699.24 | 2502 | 1393.0, 580.0 | 0.0006 |
| 2473 | 84.09, 729.55 | 438 | 725.0, 193.0 | 0.0027 |
| 2474 | 141.67, 773.49 | 1147 | 784.0, 317.0 | 0.0061 |
| 2475 | 255.30, 840.15 | 109 | 1254.0, 96.0 | 0.0080 |
| 2476 | 375.00, 814.39 | 61 | 1265.0, 66.0 | 0.0094 |
| 2477 | 535.61, 628.03 | 690 | 851.0, 234.0 | 0.0010 |
| 2478 | 268.94, 579.55 | 1888 | 518.0, 472.0 | 0.0008 |

Runtime (reference dense DISK + target DISK + LightGlue, CUDA-synchronized): **569.4 ms**.
Peak GPU memory: **4541.0 MiB allocated**, 6238.0 MiB reserved. `log_assignment` shape
`(1, 10, 4097)`.

Caveat for ticket 07: although all 9 landmarks receive an assignment, every score is very
low (<= 0.0094) and the target coordinates imply implausibly large displacements for this
pair, so these matches should be treated as largely uninformative. The smoke test establishes
that the weights and API path work; accuracy and confidence calibration remain ticket 07.

## Correction

The run above used `x, y = x_csv / 2`, which is wrong. The confirmed conversion is
`x_px = x_csv * scale_x`, `y_px = y_csv * scale_y`, with `scale_x`/`scale_y` from
`frames.csv` in pixels per µm (Fiji µm coordinates, top-left origin, no y-flip).
`experiments/lightglue_smoke.py` now reads the already-converted `x`, `y` from
`.scratch/fish-landmark-detection/data/landmarks.csv`, keyed by
`data/Images/Batch3/13-2.lif#0009`. This supersedes the numbers above.

Corrected reference pixels (landmark_index 0-8):
`(266.0,493.0) (174.5,407.5) (364.5,461.5) (55.5,481.5) (93.5,510.5) (168.5,554.5) (247.5,537.5) (353.5,414.5) (177.5,382.5)`.
These land on the fish body in frame `13-2_1dph_5_s`, unlike the old ÷2 coords.

- `matches0`: `[159, 4, -1, 50, 1799, 487, 207, 1366, 1369]` — match count **8/9**.
- `matching_scores0`: `[0.0009, 0.0037, 0.0, 0.0040, 0.0057, 0.0021, 0.0006, 0.0036, 0.0024]`.
- Runtime: **545.6 ms**. Peak GPU: **4541.0 MiB allocated**, 6238.0 MiB reserved.

Plausibility, comparing each matched target coordinate with that landmark's own manifest
coordinate in the target frame `13-2_1dph_6_s`:

| lm_idx | target (x, y) | score | label (x, y) | distance (px) |
|---:|---:|---:|---:|---:|
| 0 | 781.0, 117.0 | 0.0009 | 263.0, 518.0 | 655.1 |
| 1 | 653.0, 19.0 | 0.0037 | 187.5, 428.5 | 620.0 |
| 2 | unmatched | 0.0000 | 375.5, 486.5 | — |
| 3 | 1416.0, 61.0 | 0.0040 | 81.5, 523.5 | 1412.4 |
| 4 | 426.0, 460.0 | 0.0057 | 106.5, 548.5 | 331.5 |
| 5 | 673.0, 202.0 | 0.0021 | 183.5, 595.5 | 628.1 |
| 6 | 864.0, 135.0 | 0.0006 | 245.5, 576.5 | 759.9 |
| 7 | 355.0, 403.0 | 0.0036 | 358.5, 433.5 | 30.7 |
| 8 | 343.0, 404.0 | 0.0024 | 186.5, 406.5 | 156.5 |

Median distance **624.0 px**, mean 574.3 px. Only landmark 7 is close; the other target
coordinates are **not plausible**. The weights and injection path work (status stays
`resolved`), but this pair shows the method is not yet usable for landmark transfer; that
accuracy question belongs to ticket 07.
