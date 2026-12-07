# Verify image and landmark loading with overlays

Status: claimed
Type: task
Blocked by: 17, 18

## Question

Do the fixed loader and the manifest landmarks line up on real frames across the corpus?

Produce a verification set that covers:

- both views (frontal/sagittal);
- every batch (1–6) and stage (1dph, 3dph, 5dph, 7dph, stage35, stage37);
- low and high LIF scale (high and low zoom);
- train and holdout fish;
- at least one frame from each LIF file.

For each frame:

1. Load all three channels with `experiments/loader.py::load_frame_rgb` (no tiling).
2. Load the manifest landmark pixels from `data/landmarks.csv` (converted `x,y`).
3. Produce a full-frame RGB overlay with each landmark drawn as a numbered circle.
4. Produce a 2× zoomed crop around the landmark bounding box so the anatomy is checkable.
5. Produce a channel panel (R/G/B/composite) for at least a few frames to confirm channels are not swapped.

Also include the `58-2` frame next to the reference TIFF for a direct final check.

Deliverable: `.scratch/fish-landmark-detection/overlays/verify/` with a README, contact sheet, per-frame PNGs, and a short list of any frame where points do not land on the specimen. Keep this ticket `claimed` until the user confirms.

## Artifacts

Verification set is in `.scratch/fish-landmark-detection/overlays/verify/`
(19 frames; start with `contact_sheet.png`, `zoom_contact_sheet.png` and
`README.md`).

- `full_<frame>.png` — full-frame RGB with numbered manifest landmarks.
- `zoom_<frame>.png` — 2× crop around the landmark bounding box.
- `channels_<frame>.png` — R/G/B/composite panels for three frames; channel
  order is correct (Blue→B, Green→G, Red→R).
- `compare_58-2_reference.png` — fixed loader vs
  `overlays/58-2.tiff`; **bit-identical** (`max|diff| = 0`).
- `verify_frames.csv` — frame metadata, in-frame counts, bbox and notes.

Anomalies: no tiling in any frame. Points off the specimen on
`60-1_3dph_2_zs/Series001` (z-stack; loader reads one z-plane, 5/9 points on
background), `4-2_1dph_1_f` (cluster offset, ~6/14 points on background), and
`32-2_5dph_1_s` (two embryos; points split, 4/9 on background). Minor edge
points on `49-1_3dph_1_s` and `33-1_stage35_2_f`. Status stays `claimed`
pending user confirmation.
