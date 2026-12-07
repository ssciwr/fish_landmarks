# Rebuild manifest with confirmed µm conversion

Status: resolved
Type: task
Blocked by: 16

## Question

Rebuild the canonical manifest with the confirmed coordinate conversion:

`x_px = x_csv * scale_x`, `y_px = y_csv * scale_y` (Fiji µm × LIF px/µm; top-left origin; no y-flip).

Work from `.scratch/fish-landmark-detection/data/build_manifest.py` and the existing frame/label matching. Do not change the label↔frame matching or landmark order unless a bug is found. Recompute:

- `landmarks.csv` coordinates;
- frame `status` (out-of-frame now ~0.4%, not 13%);
- `summary.md` counts by view/batch/stage and exclusions;
- keep the sentinel / wrong-count / duplicate / z-stack flags.

Acceptance: `usable` count increases, out-of-frame drops to the expected ~few frames, and spot-checking confirms in-frame coordinates on both views. Update only ticket 18.

## Answer

Rebuilt `frames.csv`, `landmarks.csv`, and `summary.md` with the confirmed conversion. `build_manifest.py` now converts `x_px = x_csv * scale_x`, `y_px = y_csv * scale_y` (top-left, no y-flip); the in-frame test uses the unrounded result. Label↔frame matching, landmark order, and the sentinel / wrong-count / duplicate / z-stack flags are unchanged.

Counts (2,344 LIF elements, 1,864 matched labels, 21,885 landmark rows):

| status | before | after |
|---|---:|---:|
| usable | 1576 | **1857** |
| unlabelled | 480 | 480 |
| out_of_frame | 286 | **5** |
| sentinel | 1 | 1 |
| wrong_count | 1 | 1 |

Usable by view/batch — frontal 1,019 (B1 174, B2 164, B3 242, B4 200, B5 160, B6 79); sagittal 838 (B1 157, B3 238, B4 198, B5 166, B6 79). By stage — frontal: 1dph 267, 3dph 269, 5dph 302, 7dph 17, stage35 26, stage37 138; sagittal: 1dph 263, 3dph 268, 5dph 307.

The 5 remaining out-of-frame frames are genuinely below/outside the canvas after scaling (2 frontal, 3 sagittal): `60-1_3dph_1_zs`, `4-2_3dph_1_f`, `4-2_3dph_2_f`, `4-2_3dph_1_s`, `4-2_3dph_2_s` (45 points, mostly `y > height`). Spot checks on both views show usable landmarks comfortably inside 1536×1024 (e.g. `7-2_stage37_21_f` x 556–812, y 743–915; `58-2_3dph_9_s` x 33–340, y 75–250). Green-channel intensity at converted points also ranks above the frame median (~0.53 vs 0.46 for the old `/2` mapping), consistent with the points landing on specimen rather than background.
