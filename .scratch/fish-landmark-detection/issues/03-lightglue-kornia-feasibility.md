# LightGlue / Kornia feasibility for reference-based landmark transfer

Status: resolved
Type: research
Blocked by:

## Question

What is the most practical way to use LightGlue to transfer the fixed ordered landmark set (9 sagittal / 14 frontal) from a labelled reference frame to a new frame?

Cover, against primary sources (repos, API docs, source):
- Original `cvg/LightGlue` vs the `kornia` implementation: feature extractors, model variants, weights, input requirements (channels, resize, keypoint limits), GPU memory, licence.
- How reference landmarks become matchable keypoints, and how per-landmark matching would work (user's first choice: 10a).
- Outputs available for confidence (match scores, inlier counts, cycle consistency), and known failure modes on low-contrast brightfield / fluorescence microscopy.
- What a minimal prototype needs: install, weights, a single-image-pair script.

Deliverable: research note with a recommended first prototype and the exact model files/URLs to download.

## Answer

LightGlue accepts arbitrary keypoints and descriptors, so the 9/14 reference landmarks can be injected directly as
image-0 keypoints; `matches0[i]` / `matching_scores0[i]` then give each landmark's target index and confidence, with
no reference-side association step. Use **DISK dense descriptors sampled at the landmark pixels + `LightGlue("disk")`**
(kornia 0.9.2, already installed) for 10a, and full-frame DISK+LightGlue with kornia RANSAC (homography/affine) for
10b. DISK/ALIKED avoid SuperPoint's non-commercial-only licence; LightGlue itself is Apache-2.0. Set
`depth_confidence=-1, width_confidence=-1` to get the full `log_assignment` for confidence, and calibrate
`filter_threshold` (default 0.1 can be too strict for a 9/14-query side). Expected inference memory is ~2 GB
(4 GB GPU sufficient); no official figure exists. Main risks are the MegaDepth training-domain gap, weak-texture
landmarks, the 1024-long-edge default resize, and non-rigid fish deformation breaking 10b.

Full note with API details, code skeleton, failure modes, and exact weights/cache names:
[research/03-lightglue-kornia-feasibility.md](../research/03-lightglue-kornia-feasibility.md).
