# RoMa weights and single-pair smoke test

Status: resolved
Type: task
Blocked by:

## Question

Does RoMa load and warp reference landmarks in the project `uv` env on one real image pair?

- Use `.venv/bin/python` (torch 2.15+cu132, `romatch` installed).
- Load `roma_outdoor` with the research-recommended settings (560/864, `symmetric=False`, RGB).
- Warp the reference frame's landmark pixels (CSV ÷ 2) into a nearby frame of the same fish/view; read the dense warp and certainty at those points.
- Try the default weight download paths. If the network blocks them, report the exact missing file, URL, and expected cache location. Do not substitute a different model silently.
- Report: weights loaded (y/n), device, warp/certainty values for one pair, runtime, peak GPU memory.
- No accuracy benchmark yet; that is ticket 09.

Deliverable: `experiments/roma_smoke.py` plus a short note. Update only ticket 15. Use **all channels** (RGB composite) as model input, not green only.

## Answer

Smoke test passed on `13-2_1dph_5_s` -> `13-2_1dph_6_s` (same fish, sagittal).
Weights loaded: yes. Device: `cuda` (RTX 4090). Model: `roma_outdoor`,
coarse 560 / upsample 864, `symmetric=False`, all three LIF channels as RGB.

| # | ref x | ref y | warped x | warped y | certainty |
|---:|---:|---:|---:|---:|---:|
| 1 | 266.00 | 493.00 | 260.48 | 509.89 | 0.0025 |
| 2 | 174.50 | 407.50 | 150.20 | 431.44 | 0.0207 |
| 3 | 364.50 | 461.50 | 374.95 | 472.80 | 0.0251 |
| 4 | 55.50 | 481.50 | 70.67 | 527.11 | 0.1080 |
| 5 | 93.50 | 510.50 | 104.44 | 554.09 | 0.0355 |
| 6 | 168.50 | 554.50 | 173.49 | 599.26 | 0.0058 |
| 7 | 247.50 | 537.50 | 251.74 | 577.57 | 0.0036 |
| 8 | 353.50 | 414.50 | 346.77 | 434.53 | 0.0083 |
| 9 | 177.50 | 382.50 | 161.80 | 413.24 | 0.2784 |

Warp/certainty shapes `(1, 864, 864, 4)` / `(1, 864, 864)`. First-inference
runtime 1665 ms; peak GPU memory 5.30 GiB allocated, 7.86 GiB reserved. No
accuracy claim; that remains ticket 09.

## Correction

The earlier run divided raw CSV coordinates by 2, which was wrong. The correct
mapping is `x_px = x_csv * scale_x`, `y_px = y_csv * scale_y`, with
`scale_x`/`scale_y` from `data/frames.csv` in pixels per µm (top-left origin, no
y-flip). `data/landmarks.csv` already contains the converted pixel `x,y`; the
script now reads the manifest and the table above is the corrected run.
