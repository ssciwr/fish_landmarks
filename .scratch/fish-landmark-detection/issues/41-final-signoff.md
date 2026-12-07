# Final acceptance sign-off

Status: resolved
Type: grilling
Blocked by: 38, 40, 35

## Question

Given the shipped CLI and the measured operating points, what is the accepted
release?

## Answer

**User decision (2026-12-04): accept and ship.**

Accepted operating points on the 332-frame fish-grouped holdout:

| mode | median µm | p95 µm | PCK@10 | wrong-animal | note |
|---|---:|---:|---:|---:|---|
| manual per-frame box | **14.876** | 91.31 | 0.2890 | 19/332 | passes nominal ≤15 µm |
| multi-fish default + review (oracle pick) | **15.186** | 104.29 | 0.2835 | 18/332 | 0.186 µm over nominal; accepted with residual documented |
| auto top-1, no review | 15.257 | 345.13 | 0.2825 | 20/332 | review fixes the tail |

- **10 µm** is below the practical ceiling of this pipeline (tickets 30/34/36)
  and is not silently relaxed.
- **Ambiguity flag:** holdout review rate 12.35% (41/332); captures 30.4% of all
  top-1 errors and 66.7% of reviewable errors. The requested ≥95% capture at a
  ~10% review rate is not achievable with stage-1 signals; `review --all` is the
  supported high-coverage mode.
- **Shipped surface:** `fish-landmarks predict`, `review`, `export`; local
  stdlib web app; resumable `selections.csv`; picked-fish-only export.
- **Verification:** 22 tests pass; checkpoints in
  `weights/heatmap_fish_w32/{sagittal,frontal}.pt` and
  `weights/fish_candidate_clf.pt`.
- Remaining accuracy work is **box alignment/detection**, not fish choice; that is
  out of scope for this release.
