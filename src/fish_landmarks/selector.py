"""Model-independent target-fish and multi-fish candidate selection.

Two paths live here:

* :func:`select_target_box` — the shipped v1 single-target fallback.  It uses
  the train-derived positional/shape prior in ``selector_prior.json`` and is
  kept for ``--target-box``-style single-fish use and the smoke tests.
* :func:`generate_proposals` / :func:`select_fish` — the multi-fish path.  It
  proposes *every* plausible fish head with dark/blue Otsu masks at several
  morphology scales, deduplicates the resulting head boxes, and ranks them with
  a train-only CNN fish/debris classifier
  (:mod:`fish_landmarks.fish_classifier`).

Candidate generation is deliberately model-independent.  The classifier is
trained on the train split only; the holdout is never used to fit thresholds or
weights.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

__all__ = [
    "TargetFishNotFound",
    "Candidate",
    "Proposal",
    "select_target_box",
    "find_candidates",
    "generate_proposals",
    "select_fish",
    "nms_proposals",
    "VIEW_BOX",
]

_PRIOR_PATH = os.path.join(os.path.dirname(__file__), "selector_prior.json")
MIN_AREA = 2000
MIN_SIDE = 150
MAX_SIDE = 1000
MIN_ASPECT = 0.15
MORPH_KERNEL = 9
AREA_POWER = 0.75

# Train-only GT landmark-bbox medians (pixels) used by the dense proposal
# generator.  These are the same values used to train the candidate classifier.
VIEW_BOX = {"f": (295.0, 208.0), "s": (304.0, 171.0)}
PROPOSAL_KERNELS = (7, 9, 11, 13, 15, 21)
PROPOSAL_MIN_AREA = 1200
PROPOSAL_PATCH = 24
PROPOSAL_GEO_DIM = 30


class TargetFishNotFound(RuntimeError):
    """No plausible target-fish component was found."""


@dataclass
class Candidate:
    x: int
    y: int
    w: int
    h: int
    area: int
    kind: str
    head_x: float
    head_y: float

    @property
    def side(self) -> int:
        return max(self.w, self.h)

    @property
    def aspect(self) -> float:
        return min(self.w, self.h) / max(self.w, self.h)

    def box(self, side: float) -> tuple[float, float, float, float]:
        s = float(side)
        return (self.head_x - s / 2.0, self.head_y - s / 2.0,
                self.head_x + s / 2.0, self.head_y + s / 2.0)


@dataclass
class Proposal:
    """One fish-head hypothesis and its classifier features."""

    box: tuple[float, float, float, float]
    features: np.ndarray = field(repr=False)
    kind: str = ""
    center_kind: str = ""
    size_kind: str = ""
    score: float = 0.0
    fish_score: float = 0.0

    @property
    def area(self) -> float:
        x0, y0, x1, y1 = self.box
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _load_prior() -> dict:
    with open(_PRIOR_PATH) as fh:
        return json.load(fh)["views"]


# --------------------------------------------------------------------------- #
# v1 single-target selector (unchanged behaviour)
# --------------------------------------------------------------------------- #
def _head_point(mask: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[float, float]:
    """Return the thickest-column head point of one binary component."""
    cols = mask.sum(axis=0)
    if not np.any(cols):
        return x + w / 2.0, y + h / 2.0
    hx = int(np.argmax(cols))
    ys = np.flatnonzero(mask[:, hx])
    hy = float(ys.mean()) if len(ys) else float(y + h / 2)
    return float(hx), hy


def _components(mask: np.ndarray, kind: str) -> list[Candidate]:
    n, lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    out: list[Candidate] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_AREA:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        comp = (lab == i).astype(np.uint8)
        hx, hy = _head_point(comp, x, y, w, h)
        out.append(Candidate(x=x, y=y, w=w, h=h, area=area, kind=kind,
                             head_x=hx, head_y=hy))
    return out


def _otsu_mask(plane: np.ndarray) -> np.ndarray:
    chan = np.clip(plane, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(chan, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL, MORPH_KERNEL))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    return mask


def find_candidates(rgb: np.ndarray) -> list[Candidate]:
    """Return dark/blue connected components as target-fish candidates."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("target-fish selection expects an RGB image")
    dark = _otsu_mask(255 - rgb[..., 1])
    blue = _otsu_mask(rgb[..., 2].astype(np.int16) - rgb[..., 1].astype(np.int16))
    return _components(dark, "dark") + _components(blue, "blue")


def _plausible(c: Candidate) -> bool:
    return (
        MIN_SIDE <= c.side <= MAX_SIDE
        and c.aspect >= MIN_ASPECT
        and c.area >= MIN_AREA
    )


def _score(c: Candidate, prior: dict) -> float:
    modes = []
    for name in ("left", "right"):
        mode = prior[name]
        mx, my = mode["mean"]
        sx = max(3.0 * mode["std"][0], 400.0)
        sy = max(2.0 * mode["std"][1], 200.0)
        g = np.exp(-0.5 * (((c.head_x - mx) / sx) ** 2 +
                           ((c.head_y - my) / sy) ** 2))
        if name == "right":
            g *= max(prior["right"]["n"] / prior["left"]["n"], 0.15)
        modes.append(g)
    return float(c.area) ** AREA_POWER * float(max(modes))


def select_target_box(
    rgb: np.ndarray, view: str, prior: dict | None = None
) -> tuple[tuple[float, float, float, float], dict]:
    """Select a single target-fish bbox ``(x0, y0, x1, y1)`` in input pixels."""
    if view not in {"s", "f"}:
        raise ValueError(f"unknown view {view!r}; expected 'f' or 's'")
    if prior is None:
        prior = _load_prior()[view]

    candidates = find_candidates(rgb)
    plausible = [c for c in candidates if _plausible(c)]
    pool = plausible or candidates
    if not pool:
        raise TargetFishNotFound("no dark/blue fish component found in the frame")
    chosen = max(pool, key=lambda c: _score(c, prior))
    side = float(prior["side_median"])
    box = chosen.box(side)
    return box, {
        "candidate": {
            "x": chosen.x, "y": chosen.y, "w": chosen.w, "h": chosen.h,
            "area": chosen.area, "kind": chosen.kind,
            "head_x": chosen.head_x, "head_y": chosen.head_y,
            "score": _score(chosen, prior),
        },
        "n_candidates": len(candidates),
        "n_plausible": len(plausible),
        "side": side,
    }


# --------------------------------------------------------------------------- #
# Multi-fish proposal generation
# --------------------------------------------------------------------------- #
def _proposal_mask(plane: np.ndarray, kernel: int) -> np.ndarray:
    chan = np.clip(plane, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(chan, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    return mask


def _iou(a, b) -> float:
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    iw = max(ix1 - ix0, 0.0); ih = max(iy1 - iy0, 0.0)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _proposal_components(mask: np.ndarray, kind: str,
                         min_area: int = PROPOSAL_MIN_AREA) -> list[dict]:
    n, lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = (lab == i)
        cols = comp.sum(0)
        mx = int(cols.max())
        if mx <= 0:
            continue
        hx = int(np.argmax(cols))
        ys = np.flatnonzero(comp[:, hx])
        hy = float(ys.mean()) if len(ys) else 0.0
        hreg = {}
        for alpha in (0.3, 0.5):
            lo = hx
            while lo > 0 and cols[lo - 1] >= alpha * mx:
                lo -= 1
            hi = hx
            while hi < len(cols) - 1 and cols[hi + 1] >= alpha * mx:
                hi += 1
            sub = comp[:, lo:hi + 1]
            yy, xx = np.nonzero(sub)
            hreg[alpha] = (float(xx.mean() + lo) if len(xx) else float(hx),
                           float(yy.mean()) if len(yy) else hy)
        out.append(dict(x=int(stats[i, cv2.CC_STAT_LEFT]),
                        y=int(stats[i, cv2.CC_STAT_TOP]),
                        w=int(stats[i, cv2.CC_STAT_WIDTH]),
                        h=int(stats[i, cv2.CC_STAT_HEIGHT]), area=area,
                        kind=kind, hx=float(hx), hy=hy, thick=float(mx),
                        hr3=hreg[0.3], hr5=hreg[0.5], comp=comp, cols=cols))
    return out


def _proposal_feature_vector(g: np.ndarray, dark: np.ndarray, blue: np.ndarray,
                             grad: np.ndarray, box, comp: dict, view: str,
                             scale_x: float | None, dark_mass: float,
                             blue_mass: float, width: int, height: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    xi0 = max(0, int(round(x0))); yi0 = max(0, int(round(y0)))
    xi1 = min(width, int(round(x1))); yi1 = min(height, int(round(y1)))
    sg = g[yi0:yi1, xi0:xi1]
    sd = dark[yi0:yi1, xi0:xi1]
    sb = blue[yi0:yi1, xi0:xi1]
    sgr = grad[yi0:yi1, xi0:xi1]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    f = [w / 300., h / 200., min(w, h) / max(w, h), w * h / 1e5,
         cx / width, cy / height,
         np.log(max(scale_x, 1e-3)) if scale_x else 0.,
         1. if view == "f" else 0.,
         float(sd.mean()), float(sb.mean()), float(sg.mean()) / 255.,
         float(sg.std()) / 255., float(sgr.mean()) / 255.,
         float((sgr > 30).mean()),
         float(sd.sum()) / (dark_mass + 1.0),
         float(sb.sum()) / (blue_mass + 1.0)]
    ys, xs = np.nonzero(sd)
    f += [float(xs.mean()) / (xi1 - xi0) - .5 if len(xs) else 0.,
          float(ys.mean()) / (yi1 - yi0) - .5 if len(ys) else 0.]
    f += [comp["area"] / 1e5, comp["thick"] / 300., comp["w"] / 500.,
          comp["h"] / 300.,
          min(comp["w"], comp["h"]) / max(comp["w"], comp["h"]),
          (comp["hx"] - cx) / w, (comp["hy"] - cy) / h,
          (comp["hr3"][0] - cx) / w, (comp["hr3"][1] - cy) / h,
          (comp["x"] + comp["w"] / 2 - cx) / w,
          (comp["y"] + comp["h"] / 2 - cy) / h,
          1. if comp["kind"] == "blue" else 0.]
    gp = cv2.resize(sg, (PROPOSAL_PATCH, PROPOSAL_PATCH),
                    interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    gp = (gp - gp.mean()) / (gp.std() + 1e-6)
    dp = cv2.resize(sd, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    bp = cv2.resize(sb, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    f += list(gp.ravel()) + list(dp.ravel()) + list(bp.ravel())
    return np.asarray(f, dtype=np.float32)


def generate_proposals(rgb: np.ndarray, view: str,
                       scale_x: float | None = None) -> list[Proposal]:
    """Return all deduplicated fish-head proposals with classifier features."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("multi-fish selection expects an RGB image")
    if view not in {"f", "s"}:
        raise ValueError(f"unknown view {view!r}; expected 'f' or 's'")
    h_img, w_img = rgb.shape[:2]
    dark9 = _proposal_mask(255 - rgb[..., 1], 9)
    blue9 = _proposal_mask(
        rgb[..., 2].astype(np.int16) - rgb[..., 1].astype(np.int16), 9)
    comps: list[dict] = []
    for k in PROPOSAL_KERNELS:
        comps += _proposal_components(_proposal_mask(255 - rgb[..., 1], k), "dark")
        comps += _proposal_components(
            _proposal_mask(rgb[..., 2].astype(np.int16) - rgb[..., 1].astype(np.int16), k),
            "blue")
    dark_mass = float(dark9.sum())
    blue_mass = float(blue9.sum())
    g = rgb[..., 1].astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    vw, vh = VIEW_BOX[view]
    raw = []
    for comp in comps:
        th = max(float(comp["thick"]), 20.0)
        centers = [("thick", comp["hx"], comp["hy"]),
                   ("hr3", comp["hr3"][0], comp["hr3"][1]),
                   ("hr5", comp["hr5"][0], comp["hr5"][1]),
                   ("bbox", comp["x"] + comp["w"] / 2, comp["y"] + comp["h"] / 2)]
        cols = comp["cols"]
        good = np.flatnonzero(cols >= 0.35 * cols.max())
        for x in good[::30]:
            ys = np.flatnonzero(comp["comp"][:, int(x)])
            if len(ys):
                centers.append(("dense", float(x), float(ys.mean())))
        sizes = [("view", vw, vh), ("thick", 1.34 * th, .85 * th)]
        if scale_x is not None and np.isfinite(scale_x) and scale_x > 0:
            sizes.append(("scale", 105.0 / scale_x, 68.0 / scale_x))
        sizes.append(("wide", vw * 1.15, vh * 1.15))
        sizes.append(("comp", min(comp["w"], vw * 1.5), min(comp["h"], vh * 1.5)))
        for cname, cx, cy in centers:
            for sname, w, h in sizes:
                w = max(60.0, min(700.0, w))
                h = max(40.0, min(500.0, h))
                raw.append(((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                            comp, cname, sname, w, h))
    # Deduplicate near-identical boxes; keep the largest source component first
    # so a compact head is not discarded in favour of a body fragment.
    raw.sort(key=lambda t: t[1]["area"], reverse=True)
    keep = []
    for item in raw:
        if any(_iou(item[0], kept[0]) > 0.9 for kept in keep):
            continue
        keep.append(item)
    proposals: list[Proposal] = []
    for box, comp, cname, sname, w, h in keep:
        x0, y0, x1, y1 = box
        xi0 = max(0, int(round(x0))); yi0 = max(0, int(round(y0)))
        xi1 = min(w_img, int(round(x1))); yi1 = min(h_img, int(round(y1)))
        if xi1 - xi0 < 40 or yi1 - yi0 < 30:
            continue
        feat = _proposal_feature_vector(
            g, dark9, blue9, grad, box, comp, view, scale_x,
            dark_mass, blue_mass, w_img, h_img)
        proposals.append(Proposal(box=(float(x0), float(y0), float(x1), float(y1)),
                                  features=feat, kind=comp["kind"],
                                  center_kind=cname, size_kind=sname))
    return proposals


def _box_center(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def nms_proposals(proposals: list[Proposal], iou_thr: float = 0.5,
                  center_dist: float = 60.0) -> list[Proposal]:
    """Greedy score NMS used to convert fine proposals into distinct heads."""
    order = sorted(proposals, key=lambda p: p.score, reverse=True)
    keep: list[Proposal] = []
    for p in order:
        cx, cy = _box_center(p.box)
        ok = True
        for q in keep:
            qx, qy = _box_center(q.box)
            same_scale = 0.6 < (p.box[2] - p.box[0]) / max(q.box[2] - q.box[0], 1e-6) < 1.6
            if _iou(p.box, q.box) > iou_thr or (
                    np.hypot(cx - qx, cy - qy) < center_dist and same_scale):
                ok = False
                break
        if ok:
            keep.append(p)
    return keep


def select_fish(rgb: np.ndarray, view: str, classifier,
                scale_x: float | None = None,
                min_score: float = 0.0,
                pool: int = 50) -> list[Proposal]:
    """Return up to ``pool`` distinct fish-head proposals, best first.

    ``min_score`` is a probability threshold on the train-only fish/debris
    classifier.  Pass ``0.0`` to keep every plausible head.
    """
    proposals = generate_proposals(rgb, view, scale_x=scale_x)
    if not proposals:
        raise TargetFishNotFound("no dark/blue fish component found in the frame")
    logits = classifier.score(np.stack([p.features for p in proposals]))
    probs = classifier.probability(logits)
    for p, s in zip(proposals, probs):
        p.score = float(s)
        p.fish_score = float(s)
    candidates = [p for p in proposals if p.score >= min_score]
    if not candidates:
        candidates = proposals
    return nms_proposals(candidates)[:pool]
