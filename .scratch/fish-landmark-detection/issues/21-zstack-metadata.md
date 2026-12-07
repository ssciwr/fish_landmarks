# Investigate z-stack metadata for annotation alignment

Status: resolved
Type: research
Blocked by:

## Question

Is there metadata that can explain or fix the z-stack annotation misalignment?

Observed: for `60-1_3dph_2_zs/Series001`, the 9 labelled points sit above/left of the fish on the z=0 plane, a max projection, and Leica's `Multi Focus Image`; the label does not appear to match the image. Similar `*_zs` frames exist in `60-1.lif`.

Investigate against the actual LIF metadata and files:
- LIF XML for each z-stack frame: z positions/count, stage position, acquisition timestamp, channel settings, derived images (`Multi Focus Image`, `DepthMap Image`), series names.
- Whether the CSV label (`60-1_3dph_02_zs`) maps to a different series/derived image than the one currently used, or to a different z-plane.
- Whether any z-plane, projection, or metadata-derived transform aligns the labels; score candidate planes/images by landmark local intensity/gradient and/or feature alignment.
- Whether the same issue affects every usable `*_zs` frame or only some.
- Whether metadata (stage position, z-position, series path) could select the correct image automatically.

Deliverable: a research note with evidence and a clear verdict: fixable via metadata/z-plane, or exclusion is correct. Do not modify the manifest.

## Answer

Verdict: **not a z-plane problem, and exclusion is not required** — the
`60-1_3dph_*_zs` labels use the **derived-image calibration (0.4450 px/µm,
`Multi Focus Image`/`DepthMap Image`), not the raw `Series001` scale** that the
manifest uses.

Evidence (note: [`research/21-zstack-metadata.md`](../research/21-zstack-metadata.md),
script: `research/analyze_zstack.py`, scores: `research/zstack_candidate_scores.csv`):

- All 10 labelled `_zs` frames are recoverable: at `x_px = x_csv * 0.4450`,
  **9/9 points land on head tissue on every frame**, versus 0–3/9 with the
  current Series001 scale. A scale sweep peaks at 0.440–0.452.
- The even-numbered acquisitions (`4_zs`, `6_zs`, `8_zs`, `10_zs`) additionally
  need a horizontal mirror (`x_px = 1536 − x`); `FlipX/FlipY` are `0` for every
  series, so this half of the fix is **not in metadata** (it is predicted by
  acquisition parity in this file, or by an image-content orientation check).
- **No z-plane fixes the offset.** Every plane shares the same x/y registration.
  Ranking candidates by local darkness + gradient at the label pixels: the
  **max projection wins 9/10** (mean projection second), the best individual
  plane changes per frame (z00/z03/z05/z06/z08/z10/z12/z13), and the
  `DepthMap Image` is worst in all 10.
- SIFT registration shows `Multi Focus Image` is pixel-identical to
  `Series001` (scale 0.995–1.004); the derived image's reported
  `Length` (3.449 mm vs 4.512 mm) is inconsistent with the shared pixel grid.
  So the label↔frame name match (`_zs/Series001`) is correct; only the
  calibration used for the CSV points is wrong.
- Stage position/timestamp/zoom are present but do not explain the mirror.
  Metadata can supply the 0.4450 scale and the max-projection choice, but not
  the per-frame orientation.
- `11-1_3dph_06_f` (7 planes) is already aligned at its own 0.5892 scale on z0,
  the projections and the `_EDF001` derived image; its `z_stack` exclusion is
  also over-broad.

Recommendation: keep the `z_stack` exclusion for now (manifest out of scope),
but treat it as temporary. A follow-up manifest task should re-convert the ten
`60-1_3dph_*_zs` frames with 0.4450 + orientation check and un-exclude
`11-1_3dph_06_f`.
