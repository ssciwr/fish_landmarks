# Repair mirrored and mis-registered labels

Status: resolved
Type: task
Blocked by: 28

## Question

Propagate the label audit into the canonical manifest.

The heatmap prototype found, with overlays:
- **10.8% of frames** were annotated on horizontally mirrored exports: correct `x_px → 1536 − x_px` (sagittal 77/837, frontal 104/1017).
- **~13% of frames** are mis-registered even after the mirror fix (sagittal 120/837, frontal 119/1017); the cluster sits on background/another fish and no transform recovers it. These are unusable labels.

Use `experiments/heatmap_oracle/label_audit.csv` and `audit_labels.py` (gradient-map scoring) as the source of truth.

Requirements:
1. Add `label_quality` / `alignment_score` to `frames.csv`.
2. Apply the mirror repair to mirrored frames (`x → 1536 − x`) in `landmarks.csv`; mark `quality=mirror_fixed` (or keep `ok` plus a `mirror_fixed=True` flag).
3. Mark mis-registered frames `quality=misregistered` and exclude them from `usable` and from `split.csv`. Keep them in `frames.csv` for provenance.
4. Regenerate `frames.csv`, `landmarks.csv`, `summary.md`, `split.csv`. Keep the same holdout fish; report how many holdout frames are removed.
5. Verify the repaired frames with overlays (a sample of ~10 mirrored and ~10 mis-registered) under `overlays/label_repair/`.
6. Report new counts, the evaluation-set size, and the label-noise ceiling.

Do not change the coordinate conversion, z-stack overrides, or landmark order.

## Answer

The audit is now baked into the canonical manifest. `build_manifest.py` loads
`experiments/heatmap_oracle/label_audit.csv`, adds `label_quality` and
`alignment_score` (the audit's `best_score`) to `frames.csv`, and repairs the
mirrored annotations at coordinate-conversion time.

### Repairs

- **Mirror (`x_px → 1536 − x_px`)**: 181 frames flagged (frontal 104,
  sagittal 77). **177 repaired** with `label_quality=mirror_fixed`. The other
  **4** are recovered z-stacks that already carry `flip_x=True` (60-1
  `4/6/8/10_zs`); their override handles orientation, so the mirror was
  deliberately skipped to avoid a double flip. The repair is applied in
  `point_px`, so `landmarks.csv` holds raw-image coordinates.
- **Mis-registered**: **239 frames** (frontal 119, sagittal 120) marked
  `label_quality=misregistered` and `status=misregistered`. They remain in
  `frames.csv` for provenance, are non-usable, and are absent from
  `split.csv`. One is a recovered z-stack (`60-1_3dph_1_zs`, edge score 1.94).
- `quality` is unchanged and still describes the frame; `label_quality`
  describes registration. The split now requires `status=usable`,
  `quality in (ok, recovered_z_stack)` **and**
  `label_quality in (ok, mirror_fixed)`.

### Counts

| item | frames |
|---|---:|
| audited frames | 1854 |
| mirror detected | 181 |
| mirror repaired | 177 |
| mirror skipped (override) | 4 |
| mis-registered | 239 |
| new usable (status + quality + label_quality) | **1615** (f 898, s 717) |
| new split total | 1615 (train 1283, holdout 332) |
| new holdout | **332** (f 194, s 138) |
| old holdout | 374 |
| holdout frames removed | **42** (f 14, s 28) |

Holdout fish are unchanged: frontal `13-2, 38-2, 58-2`; sagittal
`11-1, 49-1, 58-2`. The ticket-06 fixed set remained valid after the removals
(holdout fractions 0.216 frontal, 0.192 sagittal).

### Label-noise ceiling

239/1854 = **12.9%** of audited frames are irrecoverable mis-registrations
(frontal 11.7%, sagittal 14.3%). Any frame-level metric run on the unrepaired
corpus is therefore capped near **87.1%**. Dropping those frames leaves the
clean split with only the ~1% residual catastrophic failures already noted for
clean frames in ticket 28, i.e. a **~99%** frame-level ceiling.

### Verification

Contact sheets and 20 individual full-frame overlays (numbered points, fixed
loader, corrected manifest coordinates):

- `.scratch/fish-landmark-detection/overlays/label_repair/mirror_fixed_contact_sheet.png`
- `.scratch/fish-landmark-detection/overlays/label_repair/misregistered_contact_sheet.png`
- 10 `mirror_fixed_*.png` and 10 `misregistered_*.png` in the same directory.

Mirror samples land on the specimen with the numbered landmark order intact;
mis-registered samples visibly sit on background/neighbouring fish. Repro:
`data/make_label_repair_overlays.py`.

### Files

Regenerated: `data/frames.csv`, `data/landmarks.csv`, `data/summary.md`,
`data/split.csv`, `data/split_summary.md`. Also guarded
`experiments/heatmap_oracle/data.py` so the oracle cache does not re-apply the
mirror to already-repaired labels. `map.md` and other tickets were not touched.
