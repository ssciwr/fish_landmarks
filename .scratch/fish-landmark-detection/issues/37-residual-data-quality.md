# Residual data-quality audit after label repair

Status: resolved
Type: task
Blocked by: 29, 34

## Question

After the mirror repair (177 frames) and misregistration exclusion (239 frames /
2,746 landmark rows), **how many remaining low-quality frames and landmark rows
can be identified by model-independent evidence, and how much of the ~1 mm tail
and 19 wrong-animal holdout frames do they explain?**

Context (verified from the current manifest):

- Split-eligible: **1,615** frames (1,283 train / 332 holdout; 3,958 holdout
  landmarks), defined as `status == usable`, `quality in (ok, recovered_z_stack)`,
  `label_quality in (ok, mirror_fixed)`.
- Already excluded/repaired: 239 misregistered (2,746 rows), 177 mirror-fixed,
  23 z-stack, 4 out-of-frame, 1 sentinel, 1 wrong-count, plus edge/multi/off
  specimen flags.
- Residual clean alignment scores: min **2.51**, p5 3.00, median 5.86; 81/1,615
  (5.0%) < 3.0, 297 (18.5%) < 4.0. No duplicate or near-duplicate (<5 µm) landmark
  pairs.
- The 19 wrong-animal holdout frames are **not** low-alignment cases: their
  scores span 2.57–6.22, overlapping the clean distribution. That tail looks like
  target-fish selection, not label noise.

Plan (estimate only — do NOT change `frames.csv`, `landmarks.csv`, or
`split.csv`):

1. Frame-level signals: `alignment_score`, `quality`, `label_quality`, stage,
   scale, `n_points`. Calibrate thresholds on train only.
2. Landmark-level, model-independent signals: local image-gradient /
   structure-tensor support, distance to the nearest strong edge, local patch
   contrast, agreement with neighbour geometry (inter-landmark distances and
   bone angles vs stage priors), duplicate/collapsed points, and whether the
   landmark sits on the same connected fish mask as the rest of the set.
3. Diagnostic overlap only: compare flagged frames/landmarks with the
   `baseline384_s2` holdout errors (19 wrong-animal, median >100 µm; the ~1 mm
   tail). Never use holdout errors to set a threshold.
4. Report each rule's ROC/PR and counts at a **train-calibrated** false-positive
   budget (1% / 2% / 5%), the estimated number of low-quality landmark rows, and
   how much of the tail each explains.
5. Separate **label error** from **target-fish ambiguity**. State whether an
   exclusion rule can improve training, whether it would shrink the honest
   holdout, and whether it would have removed any of the 19 wrong-animal frames.
6. Recommend exclude vs keep, with a proposed global rule; do not tune on holdout.

Deliverable: code + report under
`.scratch/fish-landmark-detection/experiments/data_quality_audit/`, and the Answer
on this ticket. Do NOT edit `map.md`.

## Answer

**Estimate: ~0.5 % of the split-eligible corpus (8 frames / 87 landmark rows) is
residual label-error candidate; the defensible range is 2–16 frames (23–169
rows, 0.1–1.0 %). None of the 19 wrong-animal holdout frames is fixed by such
an exclusion, and label error explains at most ~1–3 of the 16 frames with
>500 µm max error. The 19 are target-fish selection failures, not label noise.
Recommendation: keep the canonical manifest/split unchanged; no hard exclusion
rule.**

### Already excluded / repaired (unchanged)

| item | frames / rows |
|---|---:|
| audited / labelled frames | 1,854 |
| mirror repaired (`label_quality=mirror_fixed`) | 177 |
| mis-registered excluded (`label_quality=misregistered`) | 239 |
| recovered z-stack, usable | 11 |
| z-stack excluded | 12 |
| out_of_frame / sentinel / wrong_count | 4 / 1 / 1 |
| quality off_specimen / multi_specimen / edge_points | 1 / 1 / 2 |
| split-eligible | 1,615 (train 1,283 / holdout 332) |
| holdout landmark rows | 3,958 |

The 239 mis-registered frames have `alignment_score` **0.86–2.50**; every
split-eligible frame is **≥2.51**. There is no residual whole-frame
mis-registration of the ticket-29 type.

### Model-independent signals

Computed per landmark from the GT-bbox+20 % crop, with train-only calibration:
normalised gradient support, patch contrast/std, structure-tensor coherence,
distance to the nearest strong edge; dark-foreground and blue-stain (`B−G`)
Otsu masks (`on_big_blue` = landmark on a fish-like component, not
background/stem); leave-one-out similarity residual to the train-only
view+stage mean shape and to a tighter same-fish prior; pairwise-distance
z-scores. Full tables: `frame_rules.csv`, `landmark_rules.csv`.

### Residual rules at train-calibrated false-positive budgets

`alignment_score` is the strongest gross-registration signal (proxy ROC AUC
1.00 on the 239 known mis-registrations), but it is also a target-difficulty
score: low alignment enriches wrong-animal frames. The classical fish-mask
signal is the most useful *new* label-error signal (proxy ROC AUC 0.93,
PR AUC 0.75).

| rule | budget | flags (all eligible) | rows | of 19 wrong | of 16 tail >500 |
|---|---:|---:|---:|---:|---:|
| dual mask, ≤8 % landmarks on any fish component | train FPR 0.5 % | **8** | **87** | 1 | 0 |
| strict 3-signal consensus | train p1/p2 | **2** | **23** | 1 | 0 |
| 2-of-3 consensus | train p5 | 65 | 710 | 6 | 2 |
| alignment ≤ train p1 | 1 % | 16 | 169 | 2 | 1 |
| alignment ≤ train p5 | 5 % | 78 | 892 | 6 | 3 |
| low local support (grad/contrast) | 5 % | 121 | 1,304 | 14 | 7 |

The 5 % low-support set is a **candidate** set, not a label-error estimate:
most of it is low contrast or a valid target fish that is not the dominant fish
in the crop. The dual-mask rule is the most specific: 8 frames, 87 rows, train
false-positive 6/1,283 = 0.5 %, and it flags **0/16** of the >500 µm tail.

### Label error vs target-fish ambiguity

- The 19 holdout wrong-animal frames span alignment **2.57–6.22**, overlapping
  the clean range. Overlays show GT landmarks correctly on the target fish and
  predictions on a neighbouring fish. Their landmark sets pass the same-fish
  shape prior. This **confirms target-fish selection, not label noise**.
- The >1 mm tail is a mixture: at most 1/16 (alignment p1) to 3/16
  (alignment p5) tail frames carry a residual label-error signature; the rest
  are model errors and target selection.
- A hard exclusion rule would shrink the honest holdout (e.g. the dual-mask
  rule removes 2 holdout frames and 1 of the 19 wrong-animal frames; the
  strict rule removes 1 holdout frame, which is a wrong-animal case) and would
  hide the failure mode the selector must fix. Do not apply an exclusion to
  the holdout.

### Recommendation

1. **Keep** `frames.csv`, `landmarks.csv` and `split.csv` unchanged.
2. Add a **soft quality flag** per frame (`alignment_score`, `grad_med`,
   `patch_contrast_min`, `frac_on_big_blue`) and optionally downweight the
   strict/dual-mask candidates during training; do not drop them.
3. Do **not** drop the 19 wrong-animal frames. They are valid labels and the
   target-fish-selection test case.
4. If a hard rule is ever required, use the dual-mask or strict consensus and
   record it in the manifest build; neither is recommended for v1.

### Files

- Code: `experiments/data_quality_audit/` (README + `landmark_features.py`,
  `geometry_features.py`, `fish_shape_features.py`, `proxy_features.py`,
  `audit.py`, `overlays.py`).
- Report and artefacts:
  `.scratch/fish-landmark-detection/experiments/data_quality_audit/`
  (`report.md`, `frame_rules.csv`, `landmark_rules.csv`, `thresholds.json`,
  `flagged_contact_sheet.png`, `wrong_animal_contact_sheet.png`,
  `tail_contact_sheet.png`, `off_fish_contact_sheet.png`).

Reproduce:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m experiments.data_quality_audit.landmark_features
.venv/bin/python -m experiments.data_quality_audit.geometry_features
.venv/bin/python -m experiments.data_quality_audit.fish_shape_features
.venv/bin/python -m experiments.data_quality_audit.proxy_features
.venv/bin/python -m experiments.data_quality_audit.audit
.venv/bin/python -m experiments.data_quality_audit.overlays
```
