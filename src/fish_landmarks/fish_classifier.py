"""Train-only fish-vs-debris candidate classifier.

The multi-fish selector proposes far more head hypotheses than there are fish
(fragments, body boxes, duplicates).  This module scores every proposal with a
small CNN over a 24x24 grayscale crop plus the dark/blue ``Otsu`` masks and a
30-D handcrafted geometry vector.  The model is trained only on the ``train``
split (see ``experiments/multifish/train_candidate_classifier.py``); the
checkpoint at ``weights/fish_candidate_clf.pt`` stores the state dict and the
geometry standardisation.

The score is a raw logit.  :class:`CandidateClassifier` exposes it as a
probability via ``sigmoid`` for the CLI's ``--min-fish-score`` filter.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

__all__ = ["CandidateNet", "CandidateClassifier", "default_candidate_checkpoint"]

PATCH = 24
GEO_DIM = 30
DEFAULT_CHECKPOINT = os.path.join("weights", "fish_candidate_clf.pt")


def default_candidate_checkpoint(model_dir: str | None = None) -> str:
    if model_dir is None:
        return DEFAULT_CHECKPOINT
    return os.path.join(model_dir, "fish_candidate_clf.pt")


class CandidateNet(nn.Module):
    """Same architecture used to train ``fish_candidate_clf.pt``."""

    def __init__(self, ngeo: int = GEO_DIM):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.geo = nn.Sequential(
            nn.Linear(ngeo, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(192, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.cnn(x), self.geo(g)], dim=1)).squeeze(1)


class CandidateClassifier:
    """Load and score fish candidates.

    ``features`` is ``(N, 1118)`` float32: 30 geometry values followed by a
    24x24 standardised grayscale patch, a 16x16 dark-mask patch and a 16x16
    blue-mask patch.  The checkpoint stores the geometry mean/std.
    """

    def __init__(self, checkpoint: str, device: str | None = None):
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(
                f"candidate classifier checkpoint not found: {checkpoint}"
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.geo_mean = np.asarray(ck["geo_mean"], dtype=np.float32)
        self.geo_std = np.asarray(ck["geo_std"], dtype=np.float32)
        self.meta = ck.get("meta", {})
        self.model = CandidateNet(int(self.meta.get("geo_dim", GEO_DIM))).to(self.device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def score(self, features: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        """Return raw logits for ``(N, 1118)`` candidate features."""
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != GEO_DIM + PATCH * PATCH + 2 * 16 * 16:
            raise ValueError(
                f"candidate features must be (N, {GEO_DIM + PATCH * PATCH + 512}), "
                f"got {features.shape}"
            )
        n = len(features)
        out = np.empty(n, dtype=np.float32)
        for i in range(0, n, batch_size):
            chunk = features[i:i + batch_size]
            geo = (chunk[:, :GEO_DIM] - self.geo_mean) / self.geo_std
            patch = chunk[:, GEO_DIM:GEO_DIM + PATCH * PATCH].reshape(
                -1, 1, PATCH, PATCH)
            dark = chunk[:, GEO_DIM + PATCH * PATCH:GEO_DIM + PATCH * PATCH + 256].reshape(
                -1, 16, 16)
            blue = chunk[:, GEO_DIM + PATCH * PATCH + 256:].reshape(-1, 16, 16)
            # Match the cv2.INTER_LINEAR up-sampling used when the checkpoint
            # was trained.
            import cv2
            dark = np.stack([cv2.resize(d, (PATCH, PATCH),
                                        interpolation=cv2.INTER_LINEAR)
                             for d in dark])[:, None]
            blue = np.stack([cv2.resize(b, (PATCH, PATCH),
                                        interpolation=cv2.INTER_LINEAR)
                             for b in blue])[:, None]
            x = torch.from_numpy(np.concatenate([patch, dark, blue], axis=1)).to(self.device)
            g = torch.from_numpy(geo).to(self.device)
            out[i:i + batch_size] = self.model(x, g).cpu().numpy()
        return out

    def probability(self, logits: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
