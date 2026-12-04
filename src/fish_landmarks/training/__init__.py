"""Reproducible training entry points for the shipped models.

The package is intentionally separate from the prediction CLI.  It contains
the two recipes needed to recreate the checkpoints in ``weights/``:

* :mod:`fish_landmarks.training.heatmap` trains the view-specific HRNet-W32
  heatmap models (``sagittal.pt`` / ``frontal.pt``).
* :mod:`fish_landmarks.training.candidate` trains the train-only fish/debris
  proposal classifier (``fish_candidate_clf.pt``).

Both scripts consume the canonical dataset manifests (``frames.csv``,
``split.csv``, ``landmarks.csv``) and never fit on the holdout split.
"""
