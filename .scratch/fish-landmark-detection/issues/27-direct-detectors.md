# Direct landmark detector options

Status: resolved
Type: research
Blocked by:

## Question

What is the best direct (reference-free) landmark detector/regressor for this data, and what would it take to reach 10 µm?

Context: 1,854 usable frames (1,016 frontal / 827 sagittal), 9 or 14 ordered landmarks per view, 1536×1024, varying scale, multiple fish per well, 4090 GPU.

Survey against primary sources:
- heatmap regression (HRNet, ViTPose, SimpleBaseline, UDP),
- animal pose toolkits (DeepLabCut, SLEAP, SuperAnimal),
- general keypoint detectors (Keypoint R-CNN, RTMPose),
- DINOv3 / foundation features + a lightweight keypoint head,
- hybrid detector/regressor on target-fish crops.

For each: data requirements, expected accuracy at 10 µm, multi-fish handling, training cost on 1,854 frames, licence, and implementation effort. Recommend one primary route and one fallback, with a minimal prototype plan (input, output, loss, augmentation, split). Note whether a detector would need the target-fish disambiguation step.

Deliverable: research note + recommendation.

## Answer

**Primary: top-down heatmap regression on target-fish crops — HRNet-W48 (W32 first),
AP-10K init, UDP/DARK decoding, 384×384 crop.** **Fallback: RTMPose-m on the same
crops** (SimCC, AP-10K init, 210 epochs), which is a drop-in head swap.

10 µm is only **2.4–7.8 px (median 3.4 px)** at the observed 0.24–0.78 px/µm, about
1% of the ~300 px fish. Full-frame regression at 256–384 input maps one output pixel
to ~12 µm and cannot reach the bar; crops are mandatory. With 1:1 crops, HRNet's
high-resolution branch plus sub-pixel decoding should give ~1.5–3 µm median and
PCK@10 ≈0.95–0.99 (estimate; no training run yet). The strict 100% coverage tail is
the risk and may need a stage-2 local refinement or a per-landmark matcher fallback.

1,854 frames is ample (DLC recommends 100–200, SLEAP 100–500); the constraint is
fish-grouped generalisation, with only 3 holdout fish per view. Expected training cost
on a 4090: HRNet ~1–3 h, RTMPose ~1–2 h, ViTPose ~3–8 h, Keypoint R-CNN ~4–12 h,
DLC/SLEAP ~1–3 h. Licences: HRNet/SimpleBaseline MIT, MMPose/RTMPose/ViTPose
Apache-2.0, Keypoint R-CNN BSD-3, DeepLabCut LGPL-3.0, SLEAP Clear BSD with an
academic/research-only sentence, SuperAnimal weights without an OSI licence, DINOv3 a
custom non-OSI licence. Avoid AGPL YOLO in a shipped CLI.

Rejected as primary: Keypoint R-CNN (56×56 ROI heatmap is too coarse for ~3 px),
SuperAnimal (no fish model), DINOv3+head (no pose init, custom licence, high effort),
DLC/SLEAP (workflow-heavy for independent still frames).

**Target-fish disambiguation is required.** No direct method knows which fish was
annotated: heatmap regressors are single-instance, and instance detectors still need a
selection rule. GT centroids show a strong positional prior (96% of frontal and 99% of
sagittal target fish in the left half; only 1.2% near frame centre), so a candidate
detector + positional/shape selector may suffice, with a `--target-box` override.
Validate with ticket 25's oracle-crop experiment; the prototype should first use GT
crops to bound the keypoint ceiling, then add detector + selector.

**Ordered landmarks:** fixed channel index per view, two view-specific models initially
(14 and 9 channels; masked 14-channel single model later). Frontal horizontal flip
must swap the empirically inferred bilateral pairs `(2,4)(3,5)(6,10)(7,11)(8,13)(9,12)`;
sagittal flip reverses the 9-point chain (or skip it — orientation is consistent).

**Minimal prototype:** GT-bbox + 15% crop → 384×384, all 3 channels; HRNet-W48 →
K heatmaps at 96×96; Gaussian MSE (σ=2 output px); scale/rotation/translation/photometric
augmentation plus distractors; existing fish-grouped split (809/671 train, 208/166
holdout) with a whole-fish validation carve-out from train; 100 epochs, ~1–3 h. Gate:
median ≤3 µm, p95 ≤8 µm, PCK@10 ≥0.99, zero wrong-fish frames.

Full survey and sources: [`research/27-direct-detectors.md`](../research/27-direct-detectors.md).
