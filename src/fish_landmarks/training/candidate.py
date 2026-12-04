"""Train the train-only fish/debris proposal classifier.

This reproduces ``weights/fish_candidate_clf.pt``.  Proposals come from the
same dense generator used at inference
(:func:`fish_landmarks.selector.generate_proposals`); positives are proposals
with IoU >= 0.5 against the ground-truth landmark box.  Validation is a
fish-grouped carve-out of the **train** split, so the holdout is never used.

    python -m fish_landmarks.training.candidate \\
        --manifest-dir data/manifests \\
        --out weights/fish_candidate_clf.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from ..fish_classifier import GEO_DIM, PATCH, CandidateNet
from ..loader import load_frame_rgb
from ..selector import VIEW_BOX, generate_proposals

__all__ = ["main", "train", "build_features"]

FIT_FISH = {
    "11-1", "13-2", "32-2", "33-1", "39-1", "4-2", "49-1", "60-1",
    "7-2", "84-2", "95-1", "129-1",
}
VAL_FISH = {"10-1", "29-1", "72-2"}
POSITIVE_IOU = 0.5


def _read(path: str) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _load_manifest(manifest_dir: str):
    frames = {
        r["frame_key"]: r
        for r in _read(os.path.join(manifest_dir, "frames.csv"))
    }
    split = {
        r["frame_key"]: r
        for r in _read(os.path.join(manifest_dir, "split.csv"))
    }
    gt: dict[str, list[tuple[int, float, float]]] = {}
    for row in _read(os.path.join(manifest_dir, "landmarks.csv")):
        if row["status"] != "usable":
            continue
        gt.setdefault(row["frame_key"], []).append(
            (int(row["landmark_index"]), float(row["x"]), float(row["y"]))
        )
    for key in gt:
        gt[key] = sorted(gt[key])
    return frames, split, gt


def _iou(a, b) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(ix1 - ix0, 0.0) * max(iy1 - iy0, 0.0)
    union = (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - inter
    )
    return inter / union if union > 0 else 0.0


def _scale_x(frame: dict) -> float | None:
    raw = (frame.get("scale_x") or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if np.isfinite(value) and value > 0 else None


def build_features(keys, frames, split, gt, data_root: str = "."):
    """Build CNN patches, geometry vectors, labels and frame ids.

    Returns ``(X, G, y, iou, frame_index)``.  ``X`` is ``(N, 1118)``:
    30 geometry values, a 24x24 grayscale patch and 16x16 dark/blue masks.
    """
    features, geometry, labels, ious, frame_index = [], [], [], [], []
    for frame_id, key in enumerate(keys):
        frame = frames[key]
        rgb = load_frame_rgb(
            os.path.join(data_root, frame["source_lif"]),
            frame["frame_name"],
            projection=frame["projection"] or None,
            flip_x=frame["flip_x"] == "True",
        )
        points = np.array([(x, y) for _, x, y in gt[key]])
        gt_box = (
            points[:, 0].min(), points[:, 1].min(),
            points[:, 0].max(), points[:, 1].max(),
        )
        for proposal in generate_proposals(
            rgb, split[key]["view"], scale_x=_scale_x(frame)
        ):
            values = proposal.features
            patch = values[
                GEO_DIM:GEO_DIM + PATCH * PATCH
            ].reshape(1, PATCH, PATCH)
            dark = values[
                GEO_DIM + PATCH * PATCH:
                GEO_DIM + PATCH * PATCH + 256
            ].reshape(16, 16)
            blue = values[
                GEO_DIM + PATCH * PATCH + 256:
            ].reshape(16, 16)
            dark = cv2.resize(
                dark, (PATCH, PATCH), interpolation=cv2.INTER_LINEAR
            )[None]
            blue = cv2.resize(
                blue, (PATCH, PATCH), interpolation=cv2.INTER_LINEAR
            )[None]
            features.append(np.concatenate([patch, dark, blue], axis=0))
            geometry.append(values[:GEO_DIM])
            overlap = _iou(proposal.box, gt_box)
            ious.append(overlap)
            labels.append(1.0 if overlap >= POSITIVE_IOU else 0.0)
            frame_index.append(frame_id)
        if (frame_id + 1) % 50 == 0:
            print(f"  proposals {frame_id + 1}/{len(keys)}", flush=True)
    if not features:
        raise RuntimeError("no proposals were generated for the selected frames")
    return (
        np.stack(features),
        np.stack(geometry),
        np.array(labels, np.float32),
        np.array(ious),
        np.array(frame_index),
    )


def _parse_fish(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def _select_keys(split, gt, fish, limit: int, seed: int) -> list[str]:
    keys = [
        key
        for key in split
        if split[key]["split"] == "train"
        and split[key]["fish_id"] in fish
        and key in gt
    ]
    if not keys:
        raise RuntimeError(
            f"no train frames for fish {sorted(fish)} in the manifest"
        )
    rng = np.random.default_rng(seed)
    keys = sorted(keys)
    size = min(limit, len(keys)) if limit else len(keys)
    return list(rng.choice(keys, size=size, replace=False))


def train(args):
    """Run the classifier recipe from parsed arguments and return metrics."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    frames, split, gt = _load_manifest(args.manifest_dir)
    fit_fish = _parse_fish(args.fit_fish)
    val_fish = _parse_fish(args.val_fish)
    fit_keys = _select_keys(split, gt, fit_fish, args.fit_limit, args.seed)
    val_keys = _select_keys(split, gt, val_fish, args.val_limit, args.seed)
    print(
        f"fit {len(fit_keys)} frames / val {len(val_keys)} frames "
        f"(train split only)",
        flush=True,
    )

    started = time.time()
    X_fit, G_fit, y_fit, _iou_fit, _idx_fit = build_features(
        fit_keys, frames, split, gt, data_root=args.data_root
    )
    X_val, G_val, y_val, iou_val, frame_val = build_features(
        val_keys, frames, split, gt, data_root=args.data_root
    )
    print(
        f"features {X_fit.shape} / {X_val.shape} "
        f"in {time.time() - started:.0f}s",
        flush=True,
    )

    geo_mean = G_fit.mean(0)
    geo_std = G_fit.std(0) + 1e-6
    G_fit = (G_fit - geo_mean) / geo_std
    G_val = (G_val - geo_mean) / geo_std

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CandidateNet(GEO_DIM).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd
    )
    positives = y_fit.sum()
    negatives = len(y_fit) - positives
    positive_weight = torch.tensor(
        [negatives / max(positives, 1.0)], device=device
    )

    X_fit_t = torch.tensor(X_fit, device=device)
    G_fit_t = torch.tensor(G_fit, device=device, dtype=torch.float32)
    y_fit_t = torch.tensor(y_fit, device=device)
    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(X_fit), device=device)
        total = 0.0
        for start in range(0, len(X_fit), args.batch):
            index = permutation[start:start + args.batch]
            optimizer.zero_grad()
            logits = model(X_fit_t[index], G_fit_t[index])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y_fit_t[index], pos_weight=positive_weight
            )
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        print(f"epoch {epoch} loss {total / len(X_fit):.4f}", flush=True)

    model.eval()
    scores = np.empty(len(X_val), np.float32)
    with torch.no_grad():
        for start in range(0, len(X_val), 1024):
            scores[start:start + 1024] = model(
                torch.tensor(X_val[start:start + 1024], device=device),
                torch.tensor(
                    G_val[start:start + 1024], device=device,
                    dtype=torch.float32,
                ),
            ).cpu().numpy()
    probabilities = 1.0 / (1.0 + np.exp(-scores))
    predicted = probabilities >= 0.5
    positive_val = y_val >= 0.5
    true_positive = int((predicted & positive_val).sum())
    false_positive = int((predicted & ~positive_val).sum())
    false_negative = int((~predicted & positive_val).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    metrics = {
        "val_precision_at_0.5": precision,
        "val_recall_at_0.5": recall,
        "val_positive_rate": float(y_val.mean()),
        "val_positive_score_p50": float(np.median(probabilities[positive_val])),
        "val_negative_score_p95": float(
            np.percentile(probabilities[~positive_val], 95)
        ),
        "fit_frames": len(fit_keys),
        "val_frames": len(val_keys),
        "fit_proposals": int(len(X_fit)),
        "val_proposals": int(len(X_val)),
        "fit_positive_rate": float(y_fit.mean()),
        "fit_seconds": time.time() - started,
        "seed": args.seed,
    }
    print(
        f"val precision {precision:.3f} recall {recall:.3f} "
        f"pos rate {y_val.mean():.4f} "
        f"score pos p50 {metrics['val_positive_score_p50']:.3f} "
        f"neg p95 {metrics['val_negative_score_p95']:.3f}",
        flush=True,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "geo_mean": geo_mean,
            "geo_std": geo_std,
            "meta": {
                "geo_dim": GEO_DIM,
                "patch": PATCH,
                "view_box": {key: list(value) for key, value in VIEW_BOX.items()},
                "train_split": (
                    f"train fish {sorted(fit_fish)} ({len(fit_keys)} frames)"
                ),
                "val_split": (
                    f"train fish {sorted(val_fish)} ({len(val_keys)} frames)"
                ),
                "score": "raw logit; sigmoid for --min-fish-score",
                "epochs": args.epochs,
                "batch": args.batch,
                "lr": args.lr,
                "weight_decay": args.wd,
                "seed": args.seed,
                "manifest_dir": os.path.abspath(args.manifest_dir),
                "metrics": metrics,
            },
        },
        args.out,
    )
    meta_path = os.path.splitext(args.out)[0] + "_train_meta.json"
    with open(meta_path, "w") as fh:
        json.dump(metrics, fh, indent=1)
    print(f"wrote {args.out} and {meta_path}", flush=True)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--manifest-dir",
        default=os.environ.get("FISH_LANDMARK_MANIFESTS", "data/manifests"),
        help="directory with frames.csv, split.csv and landmarks.csv",
    )
    parser.add_argument(
        "--data-root", default=".",
        help="root used to resolve relative source_lif paths",
    )
    parser.add_argument(
        "--out", default="runs/candidate/fish_candidate_clf.pt",
        help="output checkpoint path",
    )
    parser.add_argument(
        "--fit-limit", type=int, default=350,
        help="random train frames used for fitting (0 = all)",
    )
    parser.add_argument(
        "--val-limit", type=int, default=150,
        help="random train frames used for validation (0 = all)",
    )
    parser.add_argument(
        "--fit-fish", default=",".join(sorted(FIT_FISH)),
        help="comma-separated train fish for fitting",
    )
    parser.add_argument(
        "--val-fish", default=",".join(sorted(VAL_FISH)),
        help="comma-separated train fish for the fish-grouped validation",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="auto",
        help="'auto', 'cuda', 'cuda:0' or 'cpu'",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return train(args)


if __name__ == "__main__":
    main()
