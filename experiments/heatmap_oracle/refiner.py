"""Stage-2 local refinement for the oracle-crop heatmap model (ticket 28).

The coarse heatmap model localises a landmark to ~6 px in crop coordinates.
This module trains a small CNN that sees a 96x96 crop-centred patch around the
coarse prediction (plus a one-hot landmark channel) and regresses the residual
offset.  It is DeepLabCut-style location refinement: cheap, and it removes the
low-resolution heatmap decoding error.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.heatmap_oracle import data as D
from experiments.heatmap_oracle.model import build_model, load_checkpoint

PATCH = 96


class Refiner(nn.Module):
    def __init__(self, k: int, width: int = 48):
        super().__init__()
        self.k = k
        cin = 3 + k
        self.net = nn.Sequential(
            nn.Conv2d(cin, width, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 2), nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 4), nn.ReLU(inplace=True),
            nn.Conv2d(width * 4, width * 4, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 4), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width * 4, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        # x: (B, 3+K, PATCH, PATCH) -> offset in patch pixels
        return torch.tanh(self.net(x)) * (PATCH / 2.0)


def extract_patch(crop: np.ndarray, cx: float, cy: float):
    """Return (patch, centre_x, centre_y); the centre is what offsets are relative to."""
    half = PATCH // 2
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    cx_u, cy_u = float(x0 + half), float(y0 + half)
    pad = ((max(0, -y0), max(0, y0 + PATCH - crop.shape[0])),
           (max(0, -x0), max(0, x0 + PATCH - crop.shape[1])), (0, 0))
    img = crop
    if any(p[0] or p[1] for p in pad):
        img = np.pad(img, pad, mode="reflect")
    patch = img[max(0, y0): max(0, y0) + PATCH, max(0, x0): max(0, x0) + PATCH]
    return patch, cx_u, cy_u


@torch.no_grad()
def coarse_predictions(model, crops, items, k, stride, batch=16, sigma=2.0):
    """Return list of (K,2) coarse positions in crop pixels."""
    out = []
    for i in range(0, len(items), batch):
        ch = items[i : i + batch]
        x = torch.from_numpy(
            np.stack([
                D.CropDataset._normalize(crops[it["index"]].astype(np.float32)).transpose(2, 0, 1)
                for it in ch
            ])
        ).float().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        heat = torch.relu(pred.float()).cpu().numpy()
        for b in range(len(ch)):
            out.append(D.decode_dark(heat[b], stride, sigma=sigma))
    return out


class PatchDS:
    def __init__(self, crops, items, coarse, k, jitter, seed):
        self.crops = crops
        self.items = items
        self.coarse = coarse
        self.k = k
        self.jitter = jitter
        self.rng = np.random.default_rng(seed)
        # one patch per landmark per frame
        self.index = [(i, c) for i in range(len(items)) for c in range(k)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, j):
        fi, c = self.index[j]
        it = self.items[fi]
        crop = self.crops[it["index"]]
        gt = np.asarray(it["points_crop"], dtype=np.float32)
        cx, cy = self.coarse[fi][c]
        if self.jitter:
            cx += self.rng.uniform(-self.jitter, self.jitter)
            cy += self.rng.uniform(-self.jitter, self.jitter)
        patch, cx_u, cy_u = extract_patch(crop, cx, cy)
        patch = D.CropDataset._normalize(patch.astype(np.float32)).transpose(2, 0, 1)
        oh = np.zeros((self.k, PATCH, PATCH), np.float32)
        oh[c] = 1.0
        x = np.concatenate([patch, oh], axis=0)
        # offset from the patch centre (integer pixel) to the GT point
        dx = gt[c, 0] - cx_u
        dy = gt[c, 1] - cy_u
        return x, np.array([dx, dy], np.float32)


def train_view(view: str, epochs: int = 40, batch: int = 256, lr: float = 1e-3):
    k = D.LANDMARK_COUNT[view]
    out_dir = os.path.join(D.OUT, D.VIEW_NAME[view])
    ck = load_checkpoint(os.path.join(out_dir, "model.pt"))
    stride = ck["meta"]["stride"]
    crop_size = ck["meta"].get("crop_size") or D.CROP_SIZE
    coarse_model = build_model(ck["meta"]["arch"], k, stride).cuda()
    coarse_model.load_state_dict(ck["state_dict"])
    coarse_model.eval()

    crops, items = D.load_cache(view, crop_size=crop_size)
    tr = [it for it in items if it["split"] == "train" and not it["bad"]]
    va_items = [it for it in items if it["split"] == "train" and it["bad"]]
    tr_items = tr
    # a small validation slice: every 7th train frame
    val_items = tr_items[::7]
    tr_items = [it for i, it in enumerate(tr_items) if i % 7 != 0]
    print(f"{D.VIEW_NAME[view]}: refiner train {len(tr_items)} val {len(val_items)} frames")

    coarse_tr = coarse_predictions(coarse_model, crops, tr_items, k, stride)
    coarse_va = coarse_predictions(coarse_model, crops, val_items, k, stride)
    ds = PatchDS(crops, tr_items, coarse_tr, k, jitter=4.0, seed=0)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=6)

    model = Refiner(k).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = 1e9
    path = os.path.join(out_dir, "refiner.pt")
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        n = 0
        for x, y in dl:
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss = F.l1_loss(pred, y)
            loss.backward()
            opt.step()
            tot += loss.item()
            n += 1
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            med = eval_refiner(model, crops, val_items, coarse_va, k)
            if med < best:
                best = med
                torch.save({"state_dict": model.state_dict(),
                            "meta": {"k": k, "patch": PATCH, "arch": ck["meta"]["arch"],
                                     "stride": stride}}, path)
            print(f"  ep {ep + 1:3d} l1 {tot / n:.3f} val offset median {med:.2f} px "
                  f"{'*' if med == best else ''}", flush=True)
    print(f"refiner done in {(time.time() - t0) / 60:.1f} min, best val {best:.2f} px -> {path}")
    return path


@torch.no_grad()
def eval_refiner(model, crops, items, coarse, k, batch=256):
    model.eval()
    ds = PatchDS(crops, items, coarse, k, jitter=0.0, seed=0)
    errs = []
    for j0 in range(0, len(ds), batch):
        xs, ys = [], []
        for j in range(j0, min(j0 + batch, len(ds))):
            x, y = ds[j]
            xs.append(x)
            ys.append(y)
        x = torch.from_numpy(np.stack(xs)).cuda()
        y = torch.from_numpy(np.stack(ys)).cuda()
        pred = model(x)
        errs.append(torch.linalg.norm(pred - y, dim=1).cpu().numpy())
    return float(np.median(np.concatenate(errs)))


@torch.no_grad()
def apply_refiner(refiner, crops, items, coarse, k, batch=256):
    """Return refined (K,2) crop-pixel positions for each item."""
    refiner.eval()
    out = []
    for i, it in enumerate(items):
        crop = crops[it["index"]]
        xs = []
        for c in range(k):
            cx, cy = coarse[i][c]
            patch, _, _ = extract_patch(crop, cx, cy)
            patch = D.CropDataset._normalize(patch.astype(np.float32)).transpose(2, 0, 1)
            oh = np.zeros((k, PATCH, PATCH), np.float32)
            oh[c] = 1.0
            xs.append(np.concatenate([patch, oh], axis=0))
        x = torch.from_numpy(np.stack(xs)).float().cuda()
        off = refiner(x).cpu().numpy()
        pts = np.array(
            [[*extract_patch(crop, *coarse[i][c])[1:]] for c in range(k)],
            dtype=np.float32,
        ) + off
        out.append(pts)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--view", choices=["s", "f"], required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args(argv)
    train_view(args.view, args.epochs, args.batch, args.lr)


if __name__ == "__main__":
    main()
