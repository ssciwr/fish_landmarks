#!/usr/bin/env python3
"""Ticket 26: frozen-RoMa + a lightweight learned local refinement head.

The installed ``romatch`` package *does* ship a training harness
(``romatch/train/train.py``, ``romatch/losses``, MegaDepth/ScanNet datasets),
but it is hard-wired to those datasets and to ``wandb`` and would require a
full matcher/dataset adapter plus multi-day GPU time.  This script instead
freezes the clean RoMa baseline and trains only a small correlation CNN that
corrects the residual at each transferred landmark.

Pipeline
--------
1. ``build``  sample same-fish / same-view training pairs (train split only,
   recovered z-stack frames included), independently augment each side
   (scale / rotation / flip / crop / photometric), run frozen RoMa, and cache
   physical-scale reference/target patches plus the residual in microns.
2. ``train``  fit the correlation head on cached patches (pair-disjoint
   train/val split) and record the loss curve.
3. ``eval``   run the baseline transfer on the holdout, refine every
   per-reference landmark prediction, fuse exactly like
   ``experiments/roma_baseline.py`` and score with ``experiments/evaluate.py``.

Patch geometry is normalised in **microns** (not pixels), so the 0.31-0.51
px/µm scale range and the augmentation scale changes do not change what the
network sees.  The head predicts a residual in µm directly.

Usage::

    .venv/bin/python experiments/roma_refine.py build  --pairs 400 --augs 2
    .venv/bin/python experiments/roma_refine.py train  --epochs 30
    .venv/bin/python experiments/roma_refine.py eval   --subset 60 --mode nearest1
    .venv/bin/python experiments/roma_refine.py eval   --mode nearest3
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DEFAULT_DATA = os.path.join(SCRATCH, "data")
DEFAULT_OUT = os.path.join(SCRATCH, "experiments", "roma_refine")

LANDMARK_COUNT = {"f": 14, "s": 9}
PATCH = 96
REF_HALF_UM = 80.0
TGT_HALF_UM = 120.0


# --------------------------------------------------------------------------- #
# Manifest / images
# --------------------------------------------------------------------------- #
def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_manifest(data_dir: str):
    frames = {r["frame_key"]: r for r in _read_csv(os.path.join(data_dir, "frames.csv"))}
    split = {r["frame_key"]: r for r in _read_csv(os.path.join(data_dir, "split.csv"))}
    gt: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for r in _read_csv(os.path.join(data_dir, "landmarks.csv")):
        if r["status"] == "usable":
            gt[r["frame_key"]][int(r["landmark_index"])] = (
                float(r["x"]),
                float(r["y"]),
            )
    return frames, dict(gt), split


def make_image_loader(frames: dict[str, dict[str, str]], cache_size: int = 48):
    from experiments.loader import load_frame_rgb

    @functools.lru_cache(maxsize=cache_size)
    def load(frame_key: str) -> np.ndarray:
        fr = frames[frame_key]
        return load_frame_rgb(fr["source_lif"], fr["frame_name"])

    return load


def train_pair_groups(frames, gt, split):
    """(view, fish) -> usable train frame keys with a full landmark set."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key, row in split.items():
        if row["split"] != "train":
            continue
        fr = frames[key]
        if fr["status"] != "usable":
            continue
        if len(gt.get(key, {})) < LANDMARK_COUNT.get(row["view"], 0):
            continue
        groups[(row["view"], row["fish_id"])].append(key)
    for keys in groups.values():
        keys.sort()
    return {k: v for k, v in groups.items() if len(v) >= 2}


def sample_pairs(groups, n_pairs: int, rng: np.random.Generator):
    pool = []
    for keys in groups.values():
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                pool.append((keys[i], keys[j]))
    if n_pairs >= len(pool):
        return pool
    idx = rng.choice(len(pool), size=n_pairs, replace=False)
    return [pool[int(i)] for i in idx]


# --------------------------------------------------------------------------- #
# Augmentation / patches
# --------------------------------------------------------------------------- #
def augment_image(rgb: np.ndarray, pts: np.ndarray, rng: np.random.Generator,
                  max_rot=12.0, scale_lo=0.85, scale_hi=1.15, flip_p=0.5,
                  shift=0.035):
    """Independent geometric + photometric augmentation of one side.

    Returns ``(image, points, scale_multiplier)``.  ``scale_multiplier`` is the
    extra px/µm factor introduced by the resize, so
    ``effective_scale = original_scale * scale_multiplier``.
    """
    import cv2

    h, w = rgb.shape[:2]
    pts = np.asarray(pts, dtype=np.float64).copy()
    if rng.random() < flip_p:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
        pts[:, 0] = (w - 1) - pts[:, 0]

    angle = float(rng.uniform(-max_rot, max_rot))
    s = float(rng.uniform(scale_lo, scale_hi))
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, s)
    m[0, 2] += float(rng.uniform(-shift, shift)) * w
    m[1, 2] += float(rng.uniform(-shift, shift)) * h
    rgb = cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    pts = pts @ m[:, :2].T + m[:, 2]

    # Photometric jitter (per channel gain + global bias/gamma).
    a = np.asarray(rgb, dtype=np.float32) / 255.0
    gain = rng.uniform(0.90, 1.10, size=3).astype(np.float32)
    bias = rng.uniform(-0.04, 0.04)
    gamma = rng.uniform(0.90, 1.10)
    a = np.clip(a, 0, 1) ** gamma
    a = np.clip(a * gain + bias, 0, 1)
    return (a * 255.0).astype(np.uint8), pts, s


def extract_patch(img: np.ndarray, x: float, y: float, half_um: float,
                  scale_x: float, scale_y: float, out: int = PATCH) -> np.ndarray:
    """Square patch covering ``+/- half_um`` in physical units, resized to out²."""
    import cv2

    hw = max(2, int(round(2.0 * half_um * scale_x)))
    hh = max(2, int(round(2.0 * half_um * scale_y)))
    patch = cv2.getRectSubPix(img, (hw, hh), (float(x), float(y)))
    if patch is None:
        patch = np.zeros((hh, hw, 3), dtype=np.uint8)
    interp = cv2.INTER_AREA if (hw > out or hh > out) else cv2.INTER_LINEAR
    patch = cv2.resize(patch, (out, out), interpolation=interp)
    return patch


def norm_coord_grid(res: int, device):
    import torch

    g = (torch.arange(res, dtype=torch.float32, device=device) + 0.5) / res * 2.0 - 1.0
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    return xx, yy


# --------------------------------------------------------------------------- #
# RoMa helpers
# --------------------------------------------------------------------------- #
def build_model(device_str: str, coarse_res: int = 560, upsample_res: int = 864):
    import torch
    from romatch import roma_outdoor

    torch.set_float32_matmul_precision("highest")
    device = torch.device(device_str)
    model = roma_outdoor(
        device=device,
        coarse_res=coarse_res,
        upsample_res=upsample_res,
        symmetric=False,
        upsample_preds=True,
        use_custom_corr=False,
    )
    return model, device


def predict_landmarks(model, device, ref_pil, tgt_pil, ref_xy):
    """RoMa A->B target coordinates for reference landmark pixels."""
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        warp, _cert = model.match(ref_pil, tgt_pil, device=device)
    if warp.ndim == 4:
        warp = warp[0]
    warp_ab = warp[..., 2:4]
    W_ref, H_ref = ref_pil.size
    xy = np.asarray(ref_xy, dtype=np.float32)
    uv = np.stack((2.0 * xy[:, 0] / W_ref - 1.0,
                   2.0 * xy[:, 1] / H_ref - 1.0), -1)
    uv_t = torch.as_tensor(uv, dtype=torch.float32, device=device)
    sampled = F.grid_sample(
        warp_ab.permute(2, 0, 1)[None], uv_t[None, None],
        mode="bilinear", align_corners=False,
    )[0, :, 0, :].T
    W_tgt, H_tgt = tgt_pil.size
    out = torch.stack(
        ((sampled[:, 0] + 1.0) * W_tgt / 2.0,
         (sampled[:, 1] + 1.0) * H_tgt / 2.0), dim=-1
    )
    return out.cpu().numpy()


# --------------------------------------------------------------------------- #
# Dataset build
# --------------------------------------------------------------------------- #
def build_dataset(args) -> dict:
    from PIL import Image

    frames, gt, split = load_manifest(args.data_dir)
    groups = train_pair_groups(frames, gt, split)
    rng = np.random.default_rng(args.seed)
    pairs = sample_pairs(groups, args.pairs, rng)
    load = make_image_loader(frames)
    model, device = build_model(args.device, args.coarse_res, args.upsample_res)

    x_ref, x_tgt, y_um, y_px, pair_id = [], [], [], [], []
    t0 = time.perf_counter()
    n_valid = n_reject = 0
    for pi, (a, b) in enumerate(pairs):
        img_a, img_b = load(a), load(b)
        pts_a = np.asarray([[gt[a][i][0], gt[a][i][1]] for i in sorted(gt[a])])
        pts_b = np.asarray([[gt[b][i][0], gt[b][i][1]] for i in sorted(gt[b])])
        idx_a, idx_b = sorted(gt[a]), sorted(gt[b])
        shared = sorted(set(idx_a) & set(idx_b))
        if not shared:
            continue
        ia_of = {v: k for k, v in enumerate(idx_a)}
        ib_of = {v: k for k, v in enumerate(idx_b)}
        sx_a, sy_a = float(frames[a]["scale_x"]), float(frames[a]["scale_y"])
        sx_b, sy_b = float(frames[b]["scale_x"]), float(frames[b]["scale_y"])
        for _aug in range(args.augs):
            ia, pta, sa = augment_image(img_a, pts_a, rng)
            ib, ptb, sb = augment_image(img_b, pts_b, rng)
            sxa, sya = sx_a * sa, sy_a * sa
            sxb, syb = sx_b * sb, sy_b * sb
            pred = predict_landmarks(
                model, device, Image.fromarray(ia), Image.fromarray(ib), pta
            )
            for lm in shared:
                ia_i, ib_i = ia_of[lm], ib_of[lm]
                dx = (ptb[ib_i, 0] - pred[ia_i, 0]) / sxb
                dy = (ptb[ib_i, 1] - pred[ia_i, 1]) / syb
                if abs(dx) > args.max_offset_um or abs(dy) > args.max_offset_um:
                    n_reject += 1
                    continue
                rp = extract_patch(ia, pta[ia_i, 0], pta[ia_i, 1],
                                   REF_HALF_UM, sxa, sya)
                tp = extract_patch(ib, pred[ia_i, 0], pred[ia_i, 1],
                                   TGT_HALF_UM, sxb, syb)
                x_ref.append(rp)
                x_tgt.append(tp)
                y_um.append((dx, dy))
                y_px.append(((ptb[ib_i, 0] - pred[ia_i, 0]),
                             (ptb[ib_i, 1] - pred[ia_i, 1])))
                pair_id.append(pi)
                n_valid += 1
        if (pi + 1) % 25 == 0 or pi + 1 == len(pairs):
            print(f"[build] {pi + 1}/{len(pairs)} pairs, {n_valid} samples, "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    path = os.path.join(args.out_root, "train_patches.npz")
    np.savez_compressed(
        path,
        x_ref=np.asarray(x_ref, dtype=np.uint8),
        x_tgt=np.asarray(x_tgt, dtype=np.uint8),
        y_um=np.asarray(y_um, dtype=np.float32),
        y_px=np.asarray(y_px, dtype=np.float32),
        pair_id=np.asarray(pair_id, dtype=np.int32),
    )
    meta = {
        "pairs": len(pairs),
        "augs": args.augs,
        "samples": n_valid,
        "rejected_outside_window": n_reject,
        "max_offset_um": args.max_offset_um,
        "ref_half_um": REF_HALF_UM,
        "tgt_half_um": TGT_HALF_UM,
        "patch": PATCH,
        "seed": args.seed,
        "groups": len(groups),
        "train_frames": sum(len(v) for v in groups.values()),
        "recovered_z_stack_train_frames": sum(
            1 for k, f in frames.items()
            if f.get("quality") == "recovered_z_stack"
            and split.get(k, {}).get("split") == "train"
        ),
        "holdout_fish": {
            v: sorted({r["fish_id"] for r in split.values()
                       if r["split"] == "holdout" and r["view"] == v})
            for v in sorted({r["view"] for r in split.values()})
        },
        "seconds": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(args.out_root, "dataset.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))
    return meta


# --------------------------------------------------------------------------- #
# Refinement model
# --------------------------------------------------------------------------- #
def make_model(feat: int = 24):
    import torch
    import torch.nn as nn

    def conv(cin, cout, k=3, s=1, p=1):
        return nn.Conv2d(cin, cout, k, s, p, bias=False)

    class CorrRefiner(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(
                conv(3, 16), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                conv(16, 16), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                conv(16, feat, s=2), nn.BatchNorm2d(feat), nn.ReLU(inplace=True),
                conv(feat, feat), nn.BatchNorm2d(feat), nn.ReLU(inplace=True),
                conv(feat, feat),
            )
            self.logit = nn.Sequential(
                conv(1, 16), nn.ReLU(inplace=True),
                conv(16, 16), nn.ReLU(inplace=True),
                conv(16, 1),
            )
            self.temperature = nn.Parameter(torch.tensor(10.0))

        def forward(self, ref, tgt):
            import torch
            import torch.nn.functional as F

            fr = self.trunk(ref)
            ft = self.trunk(tgt)
            c = fr.shape[-1] // 2
            r = fr[:, :, c - 1:c + 2, c - 1:c + 2].mean(dim=(2, 3))
            r = F.normalize(r, dim=1)
            ft = F.normalize(ft, dim=1)
            corr = torch.einsum("bc,bchw->bhw", r, ft) * self.temperature
            logits = self.logit(corr[:, None])
            b, _, h, w = logits.shape
            prob = torch.softmax(logits.reshape(b, -1), dim=-1).reshape(b, 1, h, w)
            gx, gy = norm_coord_grid(h, logits.device)
            dxn = (prob[:, 0] * gx).sum(dim=(1, 2))
            dyn = (prob[:, 0] * gy).sum(dim=(1, 2))
            return torch.stack((dxn * TGT_HALF_UM, dyn * TGT_HALF_UM), -1), logits

    return CorrRefiner()


def _dataset_arrays(path: str):
    with np.load(path) as z:
        return (z["x_ref"], z["x_tgt"], z["y_um"], z["pair_id"])


def train_head(args) -> dict:
    import torch
    import torch.nn.functional as F

    path = os.path.join(args.out_root, "train_patches.npz")
    x_ref, x_tgt, y_um, pair_id = _dataset_arrays(path)
    rng = np.random.default_rng(args.seed + 1)
    uniq = np.unique(pair_id)
    rng.shuffle(uniq)
    n_val = max(1, int(round(args.val_frac * len(uniq))))
    val_pairs = set(uniq[:n_val].tolist())
    is_val = np.asarray([p in val_pairs for p in pair_id])
    tr = np.where(~is_val)[0]
    va = np.where(is_val)[0]
    print(f"[train] {len(tr)} train / {len(va)} val samples, "
          f"{len(uniq) - n_val} / {n_val} pairs")

    device = torch.device(args.device)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    history = []

    xr_all = torch.from_numpy(x_ref).float().permute(0, 3, 1, 2) / 255.0
    xt_all = torch.from_numpy(x_tgt).float().permute(0, 3, 1, 2) / 255.0
    y_all = torch.from_numpy(y_um).float()

    def batches(idx, bs, shuffle):
        order = np.array(idx)
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order), bs):
            j = order[i:i + bs]
            yield (xr_all[j].to(device), xt_all[j].to(device), y_all[j].to(device))

    for ep in range(1, args.epochs + 1):
        model.train()
        tl, tn = 0.0, 0
        for xr, xt, y in batches(tr, args.batch_size, True):
            pred, _ = model(xr, xt)
            loss = F.smooth_l1_loss(pred / 50.0, y / 50.0, beta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += float(loss) * len(xr)
            tn += len(xr)
        sched.step()
        model.eval()
        vl, vn = 0.0, 0
        with torch.inference_mode():
            for xr, xt, y in batches(va, args.batch_size, False):
                pred, _ = model(xr, xt)
                vl += float(F.smooth_l1_loss(pred / 50.0, y / 50.0, beta=1.0)) * len(xr)
                vn += len(xr)
        rec = {"epoch": ep, "train": tl / max(tn, 1), "val": vl / max(vn, 1),
               "lr": float(sched.get_last_lr()[0])}
        history.append(rec)
        print(f"[train] epoch {ep:02d}  train {rec['train']:.4f}  "
              f"val {rec['val']:.4f}  lr {rec['lr']:.2e}", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "history": history,
                "ref_half_um": REF_HALF_UM, "tgt_half_um": TGT_HALF_UM,
                "patch": PATCH}, os.path.join(args.out_root, "refiner.pt"))
    with open(os.path.join(args.out_root, "training_history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    return {"history": history, "train": len(tr), "val": len(va)}


# --------------------------------------------------------------------------- #
# Evaluation with refinement
# --------------------------------------------------------------------------- #
def load_head(path: str, device):
    import torch

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = make_model().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def refine_predictions(model, device, ref_rgb, tgt_rgb, ref_xy, pred_xy,
                       scale_ref, scale_tgt, max_apply_um=300.0):
    """Apply the learned head to one reference's landmark predictions."""
    import torch

    xr, xt = [], []
    inside = []
    for (rx, ry), (px, py) in zip(ref_xy, pred_xy):
        xr.append(extract_patch(ref_rgb, rx, ry, REF_HALF_UM,
                                scale_ref[0], scale_ref[1]))
        xt.append(extract_patch(tgt_rgb, px, py, TGT_HALF_UM,
                                scale_tgt[0], scale_tgt[1]))
        inside.append(0 <= px < tgt_rgb.shape[1] and 0 <= py < tgt_rgb.shape[0])
    if not xr:
        return np.asarray(pred_xy), np.zeros((0, 2))
    xr = torch.from_numpy(np.asarray(xr, dtype=np.uint8)).float().permute(0, 3, 1, 2) / 255.0
    xt = torch.from_numpy(np.asarray(xt, dtype=np.uint8)).float().permute(0, 3, 1, 2) / 255.0
    with torch.inference_mode():
        delta, _ = model(xr.to(device), xt.to(device))
    delta = delta.detach().cpu().numpy()
    mag = np.linalg.norm(delta, axis=1)
    keep = (mag <= max_apply_um) & np.asarray(inside)
    out = np.asarray(pred_xy, dtype=np.float64).copy()
    out[keep, 0] += delta[keep, 0] * scale_tgt[0]
    out[keep, 1] += delta[keep, 1] * scale_tgt[1]
    return out, delta


def eval_refined(args) -> dict:
    import torch
    from PIL import Image
    from experiments.references import ReferenceSelector
    from experiments.evaluate import load_manifest as eval_manifest
    import experiments.roma_baseline as rb

    frames, gt, split = eval_manifest(args.data_dir)
    selector = ReferenceSelector(
        args.data_dir,
        cache_path=args.reference_cache or
        os.path.join(SCRATCH, "experiments", "roma_clean", "thumbnail_index_clean.npz"),
        verbose=False,
    )
    selector.gt = gt
    device = torch.device(args.device)
    head = load_head(args.checkpoint, device)
    model, _ = build_model(args.device, args.coarse_res, args.upsample_res)
    load = make_image_loader(frames)

    keys = sorted(k for k, r in split.items() if r["split"] == "holdout")
    if args.subset:
        keys = rb.stratified_subset(selector, keys, args.subset)
    if args.frame_keys:
        wanted = {ln.strip() for ln in open(args.frame_keys) if ln.strip()}
        keys = [k for k in keys if k in wanted]

    resolver = rb.ReferenceResolver(selector)
    mode = args.mode
    out_dir = os.path.join(args.out_root, mode if not args.subset else f"{mode}_subset{args.subset}")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    t0 = time.perf_counter()
    deltas = []
    for i, key in enumerate(keys, 1):
        tgt_rgb = load(key)
        tgt_pil = Image.fromarray(tgt_rgb)
        fr_t = frames[key]
        scale_t = (float(fr_t["scale_x"]), float(fr_t["scale_y"]))
        refs = resolver.refs_for(mode, key)
        per_landmark: dict[int, list[dict]] = defaultdict(list)
        for r in refs:
            ref_rgb = load(r["frame_key"])
            ref_pil = Image.fromarray(ref_rgb)
            fr_r = frames[r["frame_key"]]
            scale_r = (float(fr_r["scale_x"]), float(fr_r["scale_y"]))
            ref_xy = np.asarray(
                [[p["x"], p["y"]] for p in r["landmarks"]], dtype=np.float32
            )
            pred_xy, cert, spread, conf = rb.transfer_pair(
                model, device, ref_pil, tgt_pil, ref_xy, ring_px=args.ring_px,
                out_size=(args.upsample_res, args.upsample_res),
            )
            refined, delta = refine_predictions(
                head, device, ref_rgb, tgt_rgb, ref_xy, pred_xy, scale_r, scale_t
            )
            deltas.append(delta)
            for j, p in enumerate(r["landmarks"]):
                per_landmark[int(p["index"])].append(
                    {
                        "x": float(refined[j, 0]),
                        "y": float(refined[j, 1]),
                        "conf": float(conf[j]),
                        "cert": float(cert[j]),
                        "spread": float(spread[j]),
                    }
                )
        for idx in sorted(per_landmark):
            fused = rb.fuse_predictions(per_landmark[idx])
            rows.append({"key": key, "idx": idx, **fused})
        if i % 25 == 0 or i == len(keys):
            print(f"[eval] {i}/{len(keys)} frames, {time.perf_counter() - t0:.1f}s",
                  flush=True)

    pred_csv = os.path.join(out_dir, "predictions.csv")
    with open(pred_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["label", "landmark_index", "x", "y",
                                           "confidence"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["key"], r["idx"])):
            w.writerow({"label": r["key"], "landmark_index": r["idx"],
                        "x": f"{r['x']:.6f}", "y": f"{r['y']:.6f}",
                        "confidence": f"{r['confidence']:.8f}"})

    import subprocess

    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "experiments", "evaluate.py"),
         "--predictions", pred_csv, "--out-dir", out_dir],
        cwd=ROOT, capture_output=True, text=True,
    )
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)

    delta_all = np.concatenate(deltas, axis=0) if deltas else np.zeros((0, 2))
    summary = {
        "mode": mode,
        "frames": len(keys),
        "pairs_processed": int(sum(len(resolver.refs_for(mode, k)) for k in keys)),
        "seconds": round(time.perf_counter() - t0, 1),
        "mean_seconds_per_frame": round((time.perf_counter() - t0) / max(len(keys), 1), 3),
        "delta_um_abs_median": float(np.median(np.linalg.norm(delta_all, axis=1)))
        if len(delta_all) else None,
        "eval_stdout": proc.stdout.strip(),
        "predictions": pred_csv,
    }
    with open(os.path.join(out_dir, "refine_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--out-root", default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--coarse-res", type=int, default=560)
    parser.add_argument("--upsample-res", type=int, default=864)
    parser.add_argument("--seed", type=int, default=26)
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build cached training patches")
    b.add_argument("--pairs", type=int, default=400)
    b.add_argument("--augs", type=int, default=2)
    b.add_argument("--max-offset-um", type=float, default=60.0)

    t = sub.add_parser("train", help="train the refinement head")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--val-frac", type=float, default=0.10)

    e = sub.add_parser("eval", help="evaluate refined holdout predictions")
    e.add_argument("--mode", default="nearest1",
                   choices=["fixed", "nearest1", "nearest3"])
    e.add_argument("--subset", type=int, default=0)
    e.add_argument("--frame-keys")
    e.add_argument("--checkpoint", default=None)
    e.add_argument("--reference-cache", default=None)
    e.add_argument("--ring-px", type=float, default=2.0)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        build_dataset(args)
    elif args.cmd == "train":
        train_head(args)
    else:
        if not args.checkpoint:
            args.checkpoint = os.path.join(args.out_root, "refiner.pt")
        eval_refined(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
