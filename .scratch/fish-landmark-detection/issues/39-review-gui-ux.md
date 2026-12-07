# Multi-fish review GUI UX

Status: resolved
Type: grilling
Blocked by: 38

## Question

How should the two-stage multi-fish workflow present ambiguous frames and capture
the reviewer's choice or exclusion with a **very simple GUI**?

Context from ticket 38 (332-frame holdout):

- Stage 1 emits ~10 fish/frame. Top-ranked fish (`fish_id 1`) is the GT fish in
  **306/332 = 92.2%**; any detected fish is the GT fish in **318/332 = 95.8%**.
- Only **26/332 = 7.8%** have the top-1 choice wrong, so auto-accept + review of
  a small ambiguous subset is the natural UX.
- The 318 detected frames already have a **14.30 µm** frame-median, so the
  reviewer's pick is the missing piece, not the landmark model.

Proposed shape:

1. `fish-landmarks predict INPUT --out DIR` — stage 1, writes all fish + boxes +
   landmarks (existing multi-fish schema).
2. `fish-landmarks review DIR` — stage 2, opens a simple GUI. For each flagged
   frame, show the full frame with numbered fish boxes and that fish's predicted
   landmarks; top-1 is pre-selected. The reviewer can:
   - click a fish / press its number to choose the wanted fish;
   - press Enter to accept the current choice;
   - press X (or a button) to mark the frame **excluded downstream**;
   - navigate previous/next and resume later; choices save incrementally.
3. `fish-landmarks export DIR` — writes the final one-fish-per-frame CSV from
   `selections.csv`, skipping excluded frames.

Ambiguity flag (to avoid reviewing all frames): top-1 vs top-2 score margin,
top-1 confidence, prior mode (left/right) and box shape, calibrated on **train
only** to a target review rate (~10%) while capturing ≥95% of top-1 errors.

Open decisions:

- **GUI form:** local web app (Python stdlib + one HTML page, browser/SSH
  friendly) vs Tkinter desktop window vs static HTML export. Which is “simple”
  for the actual user?
- **Review scope:** only auto-flagged ambiguous frames, all multi-fish frames, or
  every frame (with fast accept)?
- **Selection semantics:** exactly one wanted fish per included frame? Should the
  unselected fish stay in the output for downstream use, or only the picked one?
- **Exclusion semantics:** drop the frame from every downstream export, or keep a
  status column?
- **Frame identity:** the current CSV loses `frame_name`/view; the GUI needs the
  original name and a thumbnail path. Add those columns first?

Deliverable: a short UX decision + either a throwaway prototype or a build
ticket. No holdout tuning.

## Answer

**User decisions (2026-12-04).** Build the two-stage review as follows:

- **GUI:** local web app, Python stdlib only (`http.server` + one HTML/canvas
  page). No new dependencies; works locally or via SSH port-forwarding.
- **Review queue:** auto-flagged **ambiguous frames only** (~10% target);
  auto-accept top-1 everywhere else. A "review all" toggle is optional, not the
  default.
- **Export:** only the **picked fish** per included frame; excluded frames are
  skipped downstream.
- **Commands:** `fish-landmarks predict INPUT --out DIR`, then
  `fish-landmarks review DIR`, then `fish-landmarks export DIR`.
- **Ambiguity flag:** train-only calibration using top-1/top-2 score margin,
  top-1 confidence, prior mode and box shape; target ~10% review rate while
  capturing >=95% of top-1 errors. The holdout is diagnostic only.
- **Selection file:** `selections.csv` with `frame_key`, `picked_fish_id`,
  `excluded`, `status` (reviewed/auto), updated incrementally so a session can
  resume.
- Frame identity must survive: add `frame_name` and `view` to the stage-1 CSV
  so the GUI and export can label frames properly.

Build under ticket 40.
