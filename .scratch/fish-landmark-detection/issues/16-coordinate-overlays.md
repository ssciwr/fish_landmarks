# Verify CSV coordinate provenance with overlays

Status: resolved
Type: prototype
Blocked by: 01

## Question

Which conversion maps the Fiji landmark `x,y` onto the LIF image?

Facts: Fiji was used; the physical unit is most likely µm. LIF `scale` is **pixels per µm** (readlif computes it as pixels / (Length·10⁶)). The current manifest uses `x_px = x_csv / 2`, which leaves 286 frames partly outside the image.

Produce full-resolution overlays for representative frames (both views, several batches/stages/scales, including at least one out-of-frame frame) for these candidates:

- A: `x_px = x_csv / 2` (current)
- B: `x_px = x_csv * scale` (CSV in µm, scale in px/µm)
- C: `x_px = x_csv / scale` (CSV in µm, scale inverted)
- D: `x_px = x_csv * scale` with `y_px = H - y_csv * scale` (bottom origin)
- E: `x_px = x_csv / scale` with `y_px = H - y_csv / scale`

Use a contrast-stretched composite of **all channels** as the background, label each panel with the formula and the image scale, and save under `.scratch/fish-landmark-detection/overlays/` with a `README.md` and a table of in-frame percentages.

Do not rebuild the manifest and do not mark this ticket resolved; the user must visually confirm the correct candidate first.

## Artifacts

- Overlays: `.scratch/fish-landmark-detection/overlays/` — seven full-resolution 2×3 panels (A–F), `README.md`, `overlay_metrics.csv`, `contact_sheet.png`, and `make_overlays.py`.
- Most informative: `39-1_3dph_05_f.png`, `72-2_1dph_5_s.png`, `58-2_5dph_32_f.png`.
- In-frame fractions over all labelled frames (frontal / sagittal / all): A `0.9435 / 0.9703 / 0.9528`; B `0.9982 / 0.9975 / 0.9979`; C `0.0152 / 0.0263 / 0.0191`; D same as B; E same as C; F same as A.
- B and D tie exactly on in-frame count (flipping `y` preserves inside points), as do A and F; the y orientation must be judged visually.
- Requested `32-2_1dph_05_f` is absent from `frames.csv`; used its actual name `32-2_1dph_5_f` (`Batch4/32-2_33-1.lif#0008`).


## Answer

**Candidate B confirmed by the user:** `x_px = x_csv * scale`, `y_px = y_csv * scale`, with no y-flip. The CSV coordinates are Fiji µm; LIF `scale` is pixels per µm; Fiji's origin is top-left. In-frame rate is 99.79% overall (frontal 99.82%, sagittal 99.75%), versus 95.28% for the provisional `/2`.

Caveat: the overlays were rendered with the broken `readlif` loader (ticket 17), so the anatomy shown was distorted. The in-frame metric is independent of image content, and B/D tie on it; the user chose B on the stated unit/origin grounds. Re-run a visual overlay after ticket 17 as a sanity check.
