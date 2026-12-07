# Verify all three channels in the LightGlue fine-tune

Status: resolved
Type: task
Blocked by:

## Question

Did the ticket 08 LightGlue fine-tune actually consume **all three LIF channels**,
and if the extractor is single-channel, does retraining on a channel-combined
image improve the holdout result?

Audit:

1. Trace the path: `experiments/lightglue_finetune/export_crops.py` →
   `experiments/lightglue_finetune/pairs_dataset.py` → glue-factory
   `homographies` dataset (`grayscale` setting) → the DISK extractor input.
2. Instrument one training batch and record the tensor that reaches DISK
   (shape, per-channel mean/std, pairwise channel differences). This proves
   whether R/G/B are distinct and all used, rather than assuming it.
3. Confirm the source crops are the RGB frames from
   `experiments/loader.load_frame_rgb`, not a single channel or a green-only
   export.

If already 3-channel: resolve as **verified, no retrain needed**; record the
evidence and note that ticket 08's 188.6 µm result stands.

If single-channel: combine the channels into one 3-channel tensor (for example
stack R/G/B, or replicate a luminance/channel-combined image) and retrain with
the ticket 08 config. Then evaluate `nearest` and `nearest3` 10b on the
332-frame holdout and report the delta versus 188.6 µm median.

Decision rule: no promotion unless the retrain materially beats 188.6 µm and
moves PCK@10 µm. Otherwise close with the audit evidence.

Deliverable: audit note in the Answer, plus an optional retrain report under
`.scratch/fish-landmark-detection/experiments/lightglue_finetune/`.

## Answer

**Verified: the ticket-08 fine-tune consumed all three LIF channels (Blue,
Green, Red) as three distinct RGB input channels. No retrain was run, and the
188.6 µm result stands.**

Evidence (runtime, not config-reading) is in
`.scratch/fish-landmark-detection/experiments/lightglue_finetune/channel_audit/`:
`README.md` has the trace, `evidence.json` has the numbers, and
`audit_channels.py` reproduces it against the exact run config saved at
`third_party/glue-factory/outputs/training/fish_lg_homog/config.yaml`.

Path trace:
1. `export_crops.py` calls `experiments.loader.load_frame_rgb`, which returns
   `(H, W, 3)` RGB (Blue/Green/Red LUTs mapped to B/G/R slots), and saves a
   3-channel PNG. All 1,283 exported PNGs are `RGB`; the checked PNG is
   bit-identical to the recomputed loader crop, and glue-factory's
   `read_image` reads it back unchanged (BGR→RGB swap only).
2. `HomographyDataset` (`grayscale: false` in the saved config) keeps all
   three channels; the `if self.conf.grayscale` branch is not taken and the
   `lg` augmentation has no grayscale transform.
3. `TwoViewPipeline.extract_view` hands `(B, 3, 512, 512)` `float32` tensors
   directly to DISK. A forward hook on `extractors.disk_kornia.model` shows the
   exact DISK input is `(8, 3, 512, 512)` and equals the dataset batch; kornia
   DISK's U-Net has `in_features=3` (first conv `(16, 3, 5, 5)`) and does not
   collapse channels internally.

The channels are distinct but correlated: on one source frame the R/G/B means
are 127.2/129.4/132.8 with pairwise mean |diff| 5.19/6.29/3.76 (0–255 scale),
and on a real training batch (0–1 scale) 0.280/0.309/0.325 with pairwise mean
|diff| 0.045/0.058/0.023; `channels_identical` is false everywhere. This rules
out a green-only or grayscale export.

Decision: already 3-channel → no retrain, no re-evaluation. Ticket 08's best
`nearest3/10b` median **188.63 µm**, p95 1,253.93 µm, PCK@10 µm **0.01**
remains valid, and LightGlue stays parked.
