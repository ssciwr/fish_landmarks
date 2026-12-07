# Residual data-quality audit (ticket 37)

Estimate-only audit of the residual label/image quality after the ticket-29
mirror repair and mis-registration exclusion. No canonical manifest or split is
changed.

## Pipeline

| stage | file | output |
|---|---|---|
| per-landmark image support | `landmark_features.py` | `landmark_features.csv` |
| view+stage neighbour geometry | `geometry_features.py` | `geometry_features.csv` |
| same-fish neighbour geometry | `fish_shape_features.py` | `fish_shape_features.csv` |
| features for the 239 known mis-registrations | `proxy_features.py` | `misregistered_features.csv` |
| rule calibration + report | `audit.py` | `frame_rules.csv`, `landmark_rules.csv`, `thresholds.json`, `report.md` |
| contact sheets | `overlays.py` | `flagged_contact_sheet.png`, `wrong_animal_contact_sheet.png`, `tail_contact_sheet.png` |

Thresholds are calibrated on `split == train` only. The 332-frame clean holdout
is used only for diagnostic overlap with `baseline384_s2` errors.

## Reproduce

Run from the repo root:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m experiments.data_quality_audit.landmark_features
.venv/bin/python -m experiments.data_quality_audit.geometry_features
.venv/bin/python -m experiments.data_quality_audit.fish_shape_features
.venv/bin/python -m experiments.data_quality_audit.proxy_features
.venv/bin/python -m experiments.data_quality_audit.audit
.venv/bin/python -m experiments.data_quality_audit.overlays
```

All outputs land in
`.scratch/fish-landmark-detection/experiments/data_quality_audit/`.

## Signals

- Local gradient magnitude, patch contrast/std, structure-tensor coherence,
  distance to the nearest strong edge.
- Dark-foreground and blue-stain (`B − G`) Otsu masks; `on_big_blue` is 1 when
  a landmark lies on any connected blue component >=10 % of the largest.
- Leave-one-out similarity residual to the train-only view+stage mean shape,
  pairwise-distance z-scores, and a tighter same-fish leave-one-out shape prior.
- Frame-level `alignment_score` plus per-frame aggregates of the above.

## Main result

The 239 mis-registered frames have alignment 0.86–2.50, while every eligible
frame is >=2.51: there is no residual whole-frame mis-registration of that type.
The best model-independent residual candidate rule (dual mask, <=8 % of
landmarks on any fish-like component) flags 8 / 1,615 frames (0.5 %, 87 rows);
the strict 3-signal consensus flags 2 / 1,615. The 19 wrong-animal holdout frames
are target-fish selection failures with valid GT labels, not label noise.
Recommendation: keep the canonical split unchanged; a soft quality flag is safe.
