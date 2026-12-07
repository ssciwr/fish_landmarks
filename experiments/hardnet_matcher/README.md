# HardNet matcher (ticket 31)

Runnable experiment for kornia `KeyNetDetector` + `HardNet` reference-based
landmark transfer. See the full report at
`.scratch/fish-landmark-detection/experiments/hardnet_matcher/report.md`.

## Commands

From the repository root:

```bash
# full 332-frame holdout, all four configs (nearest/nearest3 x 10a/10b)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
  experiments/hardnet_matcher/run.py

# stratified smoke
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
  experiments/hardnet_matcher/run.py --subset 40

# one config only
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
  experiments/hardnet_matcher/run.py --modes nearest3 --methods 10b
```

The runner writes `predictions.csv` per configuration and invokes
`experiments/evaluate.py` automatically (ticket 06 protocol). Use
`--out-root` to write somewhere other than
`.scratch/fish-landmark-detection/experiments/hardnet_matcher`.

## Notes

- Images: `experiments.loader.load_frame_rgb(..., projection=..., flip_x=...)`
  with the per-frame manifest overrides.
- Grayscale: ITU-R BT.601 (`0.299 R + 0.587 G + 0.114 B`).
- References: `ReferenceSelector.nearest` top-1 / top-3, train-only
  (`status == usable`, `quality == ok`).
- 10b: KeyNet + HardNet + `match_snn(th=0.9)` + OpenCV RANSAC
  partial-affine/affine/homography.
- 10a: reference landmarks as upright LAFs (scale = median nearest-neighbour
  landmark distance), HardNet patch descriptors, SNN-matched to target
  KeyNet descriptors.
- Weights are MIT (KeyNet: `axelBarroso/Key.Net-Pytorch`,
  HardNet: `DagnyT/hardnet`) and are downloaded on first use.
