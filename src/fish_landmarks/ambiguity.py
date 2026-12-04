"""Per-fish ranking and the train-calibrated ambiguity flag.

Stage 1 emits several fish per frame.  Review only needs the frames where the
top-ranked fish is plausibly not the wanted fish, so this module turns the raw
multi-fish output into a small set of anomaly signals:

* top-1 / top-2 score margin;
* top-1 mean landmark confidence;
* top-1 classifier fish score;
* distance of the top-1 box from the nearest train positional mode (left/right);
* box side/aspect outside the train range;
* duplicate top-1/top-2 boxes.

The signals are combined into a non-negative risk score.  ``review_thresholds.json``
stores the train-only signal parameters, the calibrated risk threshold and the
train review-rate/capture measured when the file was produced.  The holdout is
never read here.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "FishPrediction",
    "FramePrediction",
    "combined_fish_score",
    "box_iou",
    "box_center",
    "box_side",
    "box_aspect",
    "load_prior",
    "load_thresholds",
    "frame_signals",
    "ambiguity_risk",
    "is_ambiguous",
    "DEFAULT_THRESHOLDS_PATH",
]

_PRIOR_PATH = os.path.join(os.path.dirname(__file__), "selector_prior.json")
DEFAULT_THRESHOLDS_PATH = os.path.join(
    os.path.dirname(__file__), "review_thresholds.json"
)

# Train-only ranking weight.  The fish/debris classifier separates real fish
# from debris but is nearly constant among real fish, so a small weight is
# enough for the tie-break while mean landmark confidence stays dominant.
# On the 154-frame train subset, weights <=0.15 keep the mean-confidence top-1
# accuracy (92.86 %); weight 0.5 drops it to 90.91 %.
FISH_SCORE_WEIGHT = 0.15


@dataclass
class FishPrediction:
    """One detected fish with its per-landmark prediction."""

    fish_id: int
    box: tuple[float, float, float, float]
    points: np.ndarray = field(repr=False)
    confidence: np.ndarray = field(repr=False)
    fish_score: float = 0.0

    @property
    def mean_confidence(self) -> float:
        if len(self.confidence) == 0:
            return 0.0
        return float(np.nanmean(self.confidence))

    @property
    def combined_score(self) -> float:
        return combined_fish_score(self.fish_score, self.mean_confidence)


@dataclass
class FramePrediction:
    """Stage-1 output for one frame (possibly zero fish)."""

    frame_key: str
    source_lif: str
    frame_name: str
    view: str
    fish: list[FishPrediction] = field(default_factory=list)
    status: str = "ok"          # ok | no_fish | failed
    projection: str | None = None
    flip_x: bool = False

    @property
    def top_fish(self) -> FishPrediction | None:
        return self.fish[0] if self.fish else None


def combined_fish_score(fish_score: float, mean_confidence: float) -> float:
    """Rank score used for review: fish score + mean landmark confidence.

    Both inputs are in ``[0, 1]`` (the classifier probability and the raw
    heatmap peak).  The classifier is a fish/debris ranker, not a target-fish
    discriminator, so it gets the small train-calibrated weight
    ``FISH_SCORE_WEIGHT`` and mean landmark confidence supplies the rest (an
    effective sum of the two signals).  Stage 1 sorts fish by this score so
    ``fish_id == 1`` is the review top-1.
    """
    fs = 0.0 if fish_score is None or not math.isfinite(float(fish_score)) else float(fish_score)
    mc = 0.0 if mean_confidence is None or not math.isfinite(float(mean_confidence)) else float(mean_confidence)
    fs = max(0.0, min(1.0, fs))
    mc = max(0.0, min(1.0, mc))
    return (1.0 - FISH_SCORE_WEIGHT) * mc + FISH_SCORE_WEIGHT * fs


def box_center(box) -> tuple[float, float]:
    x0, y0, x1, y1 = (float(v) for v in box)
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def box_side(box) -> float:
    x0, y0, x1, y1 = (float(v) for v in box)
    return max(x1 - x0, y1 - y0)


def box_aspect(box) -> float:
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    return min(w, h) / max(w, h)


def box_iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(ix1 - ix0, 0.0) * max(iy1 - iy0, 0.0)
    ua = ((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
    return inter / ua if ua > 0 else 0.0


def load_prior(path: str = _PRIOR_PATH) -> dict:
    with open(path) as fh:
        return json.load(fh)["views"]


def load_thresholds(path: str | None = None) -> dict:
    """Load the calibrated threshold file (or a built-in fallback)."""
    path = path or DEFAULT_THRESHOLDS_PATH
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return {
        "version": 0,
        "threshold": 0.5,
        "margin_low": 0.05,
        "confidence_low": 0.45,
        "fish_score_low": 0.35,
        "prior_low": 0.20,
        "side_low": 0.65,
        "side_high": 1.45,
        "aspect_low": 0.40,
        "duplicate_iou": 0.70,
        "duplicate_center_frac": 0.40,
        "weights": {
            "margin": 1.0,
            "confidence": 1.0,
            "fish_score": 0.0,
            "prior": 1.0,
            "shape": 0.5,
            "duplicate": 0.5,
        },
        "calibration": {},
    }


def _prior_score(center: tuple[float, float], prior: dict) -> float:
    """Nearest-mode Gaussian prior score for a box centre (0..1)."""
    cx, cy = center
    best = 0.0
    for name in ("left", "right"):
        mode = prior.get(name)
        if not mode:
            continue
        mx, my = mode["mean"]
        sx = max(3.0 * mode["std"][0], 400.0)
        sy = max(2.0 * mode["std"][1], 200.0)
        g = math.exp(-0.5 * (((cx - mx) / sx) ** 2 + ((cy - my) / sy) ** 2))
        best = max(best, g)
    return float(best)


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def frame_signals(frame: FramePrediction, thresholds: dict,
                  prior: dict | None = None) -> dict:
    """Return the raw ambiguity signals and their normalised risk components."""
    prior = prior or load_prior()
    view_prior = prior.get(frame.view, {})
    signals: dict[str, float | str | bool | None] = {
        "n_fish": len(frame.fish),
        "status": frame.status,
    }
    if not frame.fish:
        signals.update({
            "margin": 0.0,
            "top1_fish_id": None,
            "top1_combined": 0.0,
            "top1_mean_confidence": 0.0,
            "top1_fish_score": 0.0,
            "top1_prior": 0.0,
            "top1_side": 0.0,
            "top1_aspect": 0.0,
            "duplicate_iou": 0.0,
            "duplicate_center_frac": 0.0,
            "risk": 1.0,
            "reasons": ["no_fish"],
        })
        return signals

    ranked = sorted(frame.fish, key=lambda f: f.combined_score, reverse=True)
    top1 = ranked[0]
    top2 = ranked[1] if len(ranked) > 1 else None
    margin = (top1.combined_score - top2.combined_score) if top2 else top1.combined_score
    top1_prior = _prior_score(box_center(top1.box), view_prior) if view_prior else 1.0
    side = box_side(top1.box)
    aspect = box_aspect(top1.box)
    side_ref = float(view_prior.get("side_median", max(side, 1.0)))
    side_frac = side / max(side_ref, 1e-6)

    dup_iou = 0.0
    dup_center_frac = 0.0
    if top2 is not None:
        dup_iou = box_iou(top1.box, top2.box)
        cx1, cy1 = box_center(top1.box)
        cx2, cy2 = box_center(top2.box)
        ref = max(0.5 * (side + box_side(top2.box)), 1.0)
        dup_center_frac = math.hypot(cx1 - cx2, cy1 - cy2) / ref

    w = thresholds.get("weights", {})
    margin_low = max(float(thresholds.get("margin_low", 0.05)), 1e-6)
    conf_low = max(float(thresholds.get("confidence_low", 0.45)), 1e-6)
    fish_low = max(float(thresholds.get("fish_score_low", 0.35)), 1e-6)
    prior_low = max(float(thresholds.get("prior_low", 0.20)), 1e-6)
    side_low = max(float(thresholds.get("side_low", 0.65)), 1e-6)
    side_high = max(float(thresholds.get("side_high", 1.45)), side_low + 1e-6)
    aspect_low = max(float(thresholds.get("aspect_low", 0.40)), 1e-6)
    duplicate_iou_thr = float(thresholds.get("duplicate_iou", 0.70))
    duplicate_center_thr = max(
        float(thresholds.get("duplicate_center_frac", 0.40)), 1e-6)

    risks = {
        "margin": _clip01((margin_low - margin) / margin_low),
        "confidence": _clip01((conf_low - top1.mean_confidence) / conf_low),
        "fish_score": _clip01((fish_low - top1.fish_score) / fish_low),
        "prior": _clip01((prior_low - top1_prior) / prior_low),
        "shape": max(
            _clip01((side_low - side_frac) / side_low),
            _clip01((side_frac - side_high) / side_high),
            _clip01((aspect_low - aspect) / aspect_low),
        ),
        "duplicate": max(
            _clip01((dup_iou - duplicate_iou_thr) /
                    max(1.0 - duplicate_iou_thr, 1e-6)),
            _clip01((duplicate_center_thr - dup_center_frac) /
                    duplicate_center_thr),
        ),
    }
    risk = sum(float(w.get(name, 1.0)) * value for name, value in risks.items())
    reasons = [name for name, value in risks.items() if value > 0.0]

    signals.update({
        "margin": float(margin),
        "top1_fish_id": int(top1.fish_id),
        "top1_combined": float(top1.combined_score),
        "top1_mean_confidence": float(top1.mean_confidence),
        "top1_fish_score": float(top1.fish_score),
        "top1_prior": float(top1_prior),
        "top1_side": float(side),
        "top1_aspect": float(aspect),
        "top1_side_frac": float(side_frac),
        "duplicate_iou": float(dup_iou),
        "duplicate_center_frac": float(dup_center_frac),
        "risks": {name: float(value) for name, value in risks.items()},
        "risk": float(risk),
        "reasons": reasons,
    })
    return signals


def ambiguity_risk(frame: FramePrediction, thresholds: dict,
                   prior: dict | None = None) -> float:
    return float(frame_signals(frame, thresholds, prior=prior)["risk"])


def is_ambiguous(frame: FramePrediction, thresholds: dict,
                 prior: dict | None = None) -> bool:
    if not frame.fish:
        return True
    return ambiguity_risk(frame, thresholds, prior=prior) >= float(
        thresholds.get("threshold", 0.5))
