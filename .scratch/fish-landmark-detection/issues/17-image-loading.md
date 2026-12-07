# Fix image loading: readlif vs alternative

Status: resolved
Type: task
Blocked by:

## Question

Which image loader should the CLI use, and how do we fix the tiled/garbled frames?

Symptom: `readlif` returns a frame where multiple tiles / repeated structures appear projected into one image. For `Batch1/58-2.lif` frame `58-2_5dph_32_f`, `readlif`'s channel 0 has near-zero correlation with the correct reference TIFF. The LIF XML shows channel-interleaved storage: `ChannelDescription` bytes 0/1/2 (Blue/Green/Red), x stride 3, y stride 4608. `readlif` reads `width*height` contiguous bytes per channel, i.e. planar, so it slices the interleaved stream incorrectly.

Evaluate two options:

1. **Keep readlif and fix loading**: read the full interleaved buffer (`W*H*C`) at the image offset, reshape to `(H, W, C)`, de-interleave, and map LIF channel order to RGB. Verify against the reference TIFF.
2. **Switch to another library**: evaluate `liffile`, `bioio`/`aicsimageio`, or `python-bioformats` (prefer pure-Python, maintained, permissive licence). Verify against the same TIFF, and compare install weight and speed.

Reference: `.scratch/fish-landmark-detection/overlays/58-2.tiff` (1536×1024 RGB, correct spatial content; white balance differs).

Acceptance:
- correct frame matches the TIFF structurally (high correlation after per-channel normalisation; no tiling);
- works on several LIFs/frames, not just 58-2;
- preserves all channels;
- loads one 1536×1024×3 frame in reasonable time;
- licence and dependency footprint recorded.

Deliverable: a reusable loader module + comparison note + recommendation. Do not rebuild the manifest.

## Answer

**Root cause:** `readlif` 0.6.6 assumes planar channels and reads channel `c`
at `image_offset + c*W*H`. These LAS X files are channel-interleaved (x stride
3, y stride 4608, bytes 0/1/2 = Blue/Green/Red), so it slices every third byte
and garbles the frame. Best-permutation correlation with the reference TIFF is
~0.0004.

**Fix (option 1, implemented):** `experiments/loader.py` →
`load_frame_rgb(lif_path, image_name)` reads the `H*W*C` block at
`image.offsets[0]`, reshapes `(H, W, C)`, de-interleaves by XML `BytesInc`, and
maps LUT names to RGB. For `58-2_5dph_32_f` the output is **bit-identical** to
`overlays/58-2.tiff` (Pearson 1.0 per channel, normalised MAE 0, edge Pearson
1.0). Verified coherent on 5 frames across 5 LIFs
(`13-2_1dph_5_s`, `72-2_1dph_5_s`, `39-1_3dph_05_f`, `129-1_stage37_5_f`).

**Alternative (option 2):** `liffile` 2026.11.12 installs cleanly from PyPI
and matches both the fixed loader and the TIFF byte-for-byte on all test
frames. It is BSD-3-Clause, pure Python, depends only on `numpy`; `readlif` is
GPLv3 with `numpy`/`pillow`/`beautifulsoup4`. Benchmark (10 frames, 3 reps):
fixed readlif 35.1 ms/frame, liffile 40.4 ms/frame.

**Recommendation:** ship the `experiments/loader.py` fix now (no dependency
change); migrate to `liffile` at the next dependency update for the permissive
licence and simpler dependency tree.

Full comparison: [`research/17-image-loading.md`](../research/17-image-loading.md).
