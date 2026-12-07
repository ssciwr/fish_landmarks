"""Contact sheets for the residual data-quality audit (ticket 37).

Produces three PNGs under the audit run root:

* ``flagged_contact_sheet.png`` - strict / consensus / lowest-support frames,
  GT only (numbered);
* ``wrong_animal_contact_sheet.png`` - the 19 holdout wrong-animal frames, GT
  (green circles) vs baseline384_s2 prediction (red crosses);
* ``tail_contact_sheet.png`` - the 16 holdout frames with max > 500 µm, GT vs
  prediction.
"""

from __future__ import annotations

import io
import csv
import json
import math
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
CACHE = os.path.join(SCRATCH, "experiments", "heatmap_oracle")
AUDIT = os.path.join(SCRATCH, "experiments", "data_quality_audit")
FM = os.path.join(
    SCRATCH, "experiments", "heatmap_precision", "baseline384_s2",
    "overall_clean", "frame_metrics.csv",
)
PRED = os.path.join(
    SCRATCH, "experiments", "heatmap_precision", "baseline384_s2",
    "predictions_all.csv",
)


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def cache_index():
    out = {}
    for view in ("s", "f"):
        meta = json.load(open(os.path.join(CACHE, view, "meta_fixed.json")))["items"]
        for it in meta:
            out[it["frame_key"]] = (view, it)
    return out


def crop_matrix(it, size=384):
    s = size / it["side"]
    return np.array(
        [
            [s, 0.0, -it["left"] * s],
            [0.0, s, -it["top"] * s],
            [0.0, 0.0, 1.0],
        ]
    )


def draw_panel(fig, ax, frame_key, idx, gt, pred, title):
    view, it = idx[frame_key]
    crops = np.load(os.path.join(CACHE, view, "crops_fixed.npy"), mmap_mode="r")
    im = np.asarray(crops[it["index"]])[..., ::-1].copy()
    ax.imshow(im)
    ax.axis("off")
    if gt is not None:
        for j, (x, y) in enumerate(gt):
            ax.plot(x, y, "o", ms=6.0, mfc="none", mec="#00e676", mew=1.2)
            ax.text(x + 2.5, y - 2.5, str(j), color="#00e676", fontsize=4.5)
    if pred is not None:
        ax.plot(pred[:, 0], pred[:, 1], "x", ms=5.0, c="#ff3d00", mew=1.1)
    ax.set_title(title, fontsize=5.2)


def contact_sheet(items, path, title, cols=6, panel=2.8):
    rows = math.ceil(len(items) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(panel * cols, panel * rows),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, item in zip(axes.flat, items):
        draw_panel(fig, ax, *item)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("wrote", path)


def main():
    frames = {r["frame_key"]: r for r in read_csv(os.path.join(SCRATCH, "data", "frames.csv"))}
    fm = {r["frame_key"]: r for r in read_csv(FM)}
    pred = defaultdict(dict)
    for r in read_csv(PRED):
        pred[r["label"]][int(r["landmark_index"])] = (float(r["x"]), float(r["y"]))
    idx = cache_index()
    fr_rows = {r["frame_key"]: r for r in read_csv(os.path.join(AUDIT, "frame_features.csv"))}
    thresholds = json.load(open(os.path.join(AUDIT, "thresholds.json")))

    # Flagged frames: strict consensus + 2-of-3 consensus, de-duplicated.
    strict = [
        k for k, r in fr_rows.items()
        if r["split"] in ("train", "holdout")
        and fnum(r["alignment_score"]) <= thresholds["strict_alignment_p1"]
        and (fnum(r["grad_med"]) <= thresholds["strict_grad_p1"]
             or fnum(r["patch_contrast_min"]) <= thresholds["strict_patch_contrast_p1"])
        and fnum(r["frac_on_big_blue"]) <= thresholds["strict_on_big_blue_p2"]
    ]
    cons = [
        k for k, r in fr_rows.items()
        if r["split"] in ("train", "holdout")
        and sum(
            [
                fnum(r["alignment_score"]) <= thresholds["consensus_alignment_p5"],
                fnum(r["grad_med"]) <= thresholds["consensus_grad_p5"]
                or fnum(r["patch_contrast_min"]) <= thresholds["consensus_patch_contrast_p5"],
                fnum(r["frac_on_big_blue"]) <= thresholds["consensus_on_big_blue_p5"],
            ]
        ) >= 2
    ]
    flagged = sorted(set(strict) | set(cons),
                     key=lambda k: fnum(fr_rows[k]["alignment_score"]))[:30]
    items = []
    for k in flagged:
        it = idx[k][1]
        gt = np.asarray(it["points_crop"], float)
        items.append((
            k, idx, gt, None,
            f"{k.split('/')[-1]} {fr_rows[k]['split']}\n"
            f"align={fnum(fr_rows[k]['alignment_score']):.2f} "
            f"grad={fnum(fr_rows[k]['grad_med']):.2f} "
            f"onBblue={fnum(fr_rows[k]['frac_on_big_blue']):.2f}",
        ))
    contact_sheet(items, os.path.join(AUDIT, "flagged_contact_sheet.png"),
                  "Residual low-support candidates — GT on target fish", cols=6)

    # Dual-mask (off-fish) candidates.
    dm = thresholds.get("dual_mask_frac_max", 0.08)
    dual_keys = [
        k for k, r in fr_rows.items()
        if r["split"] in ("train", "holdout")
        and fnum(r["frac_on_big_blue"]) <= dm
        and fnum(r["frac_on_big"]) <= dm
    ]
    dual_items = []
    for k in sorted(dual_keys, key=lambda k: fnum(fr_rows[k]["alignment_score"])):
        it = idx[k][1]
        gt = np.asarray(it["points_crop"], float)
        dual_items.append((
            k, idx, gt, None,
            f"{k.split('/')[-1]} {fr_rows[k]['split']}\n"
            f"align={fnum(fr_rows[k]['alignment_score']):.2f} "
            f"grad={fnum(fr_rows[k]['grad_med']):.2f} "
            f"onB={fnum(fr_rows[k]['frac_on_big']):.2f} "
            f"onBblue={fnum(fr_rows[k]['frac_on_big_blue']):.2f}",
        ))
    contact_sheet(dual_items, os.path.join(AUDIT, "off_fish_contact_sheet.png"),
                  "Dual-mask off-fish candidates — GT only", cols=4)

    # Wrong-animal and tail holdout frames.
    wrong = [k for k, r in fm.items() if float(r["median_um"]) > 100.0]
    tail = [k for k, r in fm.items() if float(r["max_um"]) > 500.0]
    for name, keys, title in (
        ("wrong_animal_contact_sheet.png", wrong,
         "Holdout wrong-animal frames (19) — GT green o, prediction red x"),
        ("tail_contact_sheet.png", tail,
         "Holdout tail frames (max > 500 µm) — GT green o, prediction red x"),
    ):
        items = []
        for k in sorted(keys):
            it = idx[k][1]
            gt = np.asarray(it["points_crop"], float)
            m = crop_matrix(it)
            ph = np.c_[np.asarray([pred[k][i] for i in range(len(gt))], float),
                       np.ones(len(gt))]
            pc = (m @ ph.T).T[:, :2]
            items.append((
                k, idx, gt, pc,
                f"{k.split('/')[-1]}\nmed {float(fm[k]['median_um']):.0f} µm, "
                f"max {float(fm[k]['max_um']):.0f} µm",
            ))
        contact_sheet(items, os.path.join(AUDIT, name), title, cols=5)


if __name__ == "__main__":
    main()
