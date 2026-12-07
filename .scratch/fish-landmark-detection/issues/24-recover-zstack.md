# Recover z-stack frames with calibration and projection overrides

Status: resolved
Type: task
Blocked by: 21, 22

## Question

Re-enable the recoverable z-stack frames and make the loader support them.

Per ticket 21:
- The ten `60-1_3dph_{1,2,3,4,5,6,7,8,9,10}_zs/Series001` frames use the derived-image calibration **0.4450 px/µm**, not the Series001 scale.
- Even acquisitions (`4_zs`, `6_zs`, `8_zs`, `10_zs`) need `x_px → 1536 − x_px`.
- A **max projection across z** is the right 2D image.
- `11-1_3dph_06_f` uses its own **0.5892 px/µm** scale; max projection is safe.
- All 11 are train; the holdout is unaffected.

Implement:
1. `experiments/loader.py`: add `projection="max"|"mean"|None` and `flip_x: bool` support (defaults preserve current behaviour). Read all z planes from the interleaved buffer and project.
2. Manifest: add per-frame override columns (`scale_x_override`, `scale_y_override`, `flip_x`, `projection`, `calibration_source`) and recompute the 11 frames' landmark pixels with the overrides. Set them `status=usable`, `quality=recovered_z_stack`.
3. Keep the other z-stack elements excluded (`quality=z_stack`).
4. Regenerate `frames.csv`, `landmarks.csv`, `summary.md`, `split.csv`; allow `recovered_z_stack` as split-eligible. Holdout fish stay the same.
5. Verify by overlaying the 9 points on the recovered frames with the new loader; save under `overlays/recovered_zstack/`. All 90 points across the ten 60-1 frames should land on tissue.

Deliverable: updated code + manifest + a short verification report.

## Answer

Implemented the loader and manifest overrides and re-ran the build/split.

**Loader** (`experiments/loader.py`): `load_frame_planes` / `load_frame_rgb`
now take `projection="max"|"mean"|None` and `flip_x: bool`. For `nz > 1` the
full interleaved stack is reshaped `(nz, H, W, C)`, projected across z, then
de-interleaved; `None` keeps the historical first-plane output. Checked
bit-exact against the ticket-21 reference: max/mean projection and `flip_x`
match `read_stack(...).max(0)` and `img[:, ::-1]`, and the default single-plane
path is unchanged.

**Manifest** (`build_manifest.py`): added `scale_x_override`,
`scale_y_override`, `flip_x`, `projection`, `calibration_source`. The ten
`60-1_3dph_{1..10}_zs/Series001` frames use 0.4450 px/µm + max projection,
with `flip_x` for even acquisitions 4/6/8/10; `11-1_3dph_06_f` uses 0.5892 +
max projection, no flip. Landmark `x,y` are recomputed from those overrides
(the even-frame `x` is already `1536 − x_csv·0.445`). All 11 are
`status=usable`, `quality=recovered_z_stack`. The other 12 multi-z elements
remain `status=z_stack`/`quality=z_stack`.

**Counts**

| item | before | after |
|---|---:|---:|
| image elements | 2344 | 2344 |
| `quality=z_stack` | 23 | 12 |
| `quality=recovered_z_stack` | 0 | 11 |
| `quality=ok` | 1843 | 1843 |
| `status=usable` | 1847 | 1858 |
| split-eligible frames | 1843 | 1854 |

**Split impact:** `split.csv` grows by exactly the 11 recovered frames, all
`train`; no existing assignment changed (0 relabelled). Holdout fish are
unchanged: frontal `13-2, 38-2, 58-2`, sagittal `11-1, 49-1, 58-2`.
`11-1_3dph_06_f` is a frontal frame, so its fish `11-1` is train on the
frontal split as before.

**Verification:** `overlays/recovered_zstack/verify_recovered.py` loads each
frame with the new max projection and scores the manifest points with the
ticket-21 darkness map (`(p70−L)/p70`, σ=4, on-tissue = darkness > 0.1).

| frame | points on tissue |
|---|---:|
| `60-1_3dph_1_zs` | 9/9 |
| `60-1_3dph_2_zs` | 9/9 |
| `60-1_3dph_3_zs` | 9/9 |
| `60-1_3dph_4_zs` (flip) | 9/9 |
| `60-1_3dph_5_zs` | 9/9 |
| `60-1_3dph_6_zs` (flip) | 9/9 |
| `60-1_3dph_7_zs` | 9/9 |
| `60-1_3dph_8_zs` (flip) | 9/9 |
| `60-1_3dph_9_zs` | 9/9 |
| `60-1_3dph_10_zs` (flip) | 9/9 |

**90/90** points on tissue. `11-1_3dph_06_f` also checks out: 14/14 on tissue
(min darkness 0.117). No recovered frame fails.

Overlays: `.scratch/fish-landmark-detection/overlays/recovered_zstack/*.png`
(one per `60-1.lif#NNNN`), `contact_sheet.png`, and
`recovered_zstack_metrics.csv`.

Regenerated: `frames.csv`, `landmarks.csv`, `summary.md`, `split.csv`,
`split_summary.md`, `unmatched_labels.csv`.
