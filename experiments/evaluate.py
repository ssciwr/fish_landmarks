#!/usr/bin/env python3
"""Evaluate landmark predictions in microns against the canonical manifest.

Implements the protocol fixed in
``.scratch/fish-landmark-detection/issues/06-evaluation-protocol.md``:

    dx_um = (x_pred - x_gt) / scale_x
    dy_um = (y_pred - y_gt) / scale_y
    err_um = hypot(dx_um, dy_um)

Predictions are a CSV with ``label,x,y,confidence`` (one row per landmark).
``label`` is either the manifest ``frame_key`` (``path/to/file.lif#0000``) or
a unique ``frame_name`` (``10-1_1dph_1_f``).  Landmarks are identified by row
order within a label unless an explicit ``landmark_index`` column is present.

Outputs (in ``--out-dir``):

* ``metrics.csv``  - aggregates by overall/view/batch/stage/view+stage/
  view+landmark;
* ``frame_metrics.csv`` - per-frame summary used for the failure gallery;
* ``report.md``    - human-readable Markdown report;
* ``failures.png`` - worst frames, GT vs predicted landmarks.

Run from the repo root::

    .venv/bin/python experiments/evaluate.py --predictions preds.csv

Self-test (oracle + perturbations, no model needed)::

    .venv/bin/python experiments/evaluate.py --selftest
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRATCH = os.path.join(ROOT, ".scratch", "fish-landmark-detection")
DEFAULT_DATA = os.path.join(SCRATCH, "data")
OUT_ROOT = os.path.join(SCRATCH, "experiments")

LANDMARK_COUNT = {"f": 14, "s": 9}


# --------------------------------------------------------------------------- #
# Manifest loading
# --------------------------------------------------------------------------- #
def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_manifest(data_dir: str):
    """Return ``(frames, ground_truth, split)`` indexed by ``frame_key``.

    ``ground_truth[frame_key]`` maps landmark index -> ``(x_px, y_px)``.
    Only rows whose frame is ``usable`` and present in ``split.csv`` are kept;
    the split contains exactly the usable frames in the current manifest.
    """
    frames = {r["frame_key"]: r for r in _read_csv(os.path.join(data_dir, "frames.csv"))}
    split = {r["frame_key"]: r for r in _read_csv(os.path.join(data_dir, "split.csv"))}

    ground_truth: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for r in _read_csv(os.path.join(data_dir, "landmarks.csv")):
        if r["status"] != "usable":
            continue
        ground_truth[r["frame_key"]][int(r["landmark_index"])] = (
            float(r["x"]),
            float(r["y"]),
        )

    missing = [k for k in split if k not in ground_truth]
    if missing:
        print(f"warning: {len(missing)} split frames have no landmarks", file=sys.stderr)
    return frames, dict(ground_truth), split


def _label_resolver(frames: dict[str, dict[str, str]]):
    by_name: dict[str, list[str]] = defaultdict(list)
    for key, fr in frames.items():
        by_name[fr["frame_name"]].append(key)

    def resolve(label: str) -> str | None:
        if label in frames:
            return label
        hits = by_name.get(label)
        if hits and len(hits) == 1:
            return hits[0]
        return None

    def ambiguous(label: str) -> bool:
        return label not in frames and len(by_name.get(label, [])) > 1

    return resolve, ambiguous


# --------------------------------------------------------------------------- #
# Prediction loading
# --------------------------------------------------------------------------- #
def load_predictions(
    path: str,
    frames: dict[str, dict[str, str]],
    eval_keys: set[str],
    allow_missing_confidence: bool = True,
):
    """Return ``(pred, stats)`` where ``pred[frame_key] = {index: (x, y, conf)}``.

    Labels outside the evaluation split are ignored (a prediction file may
    cover train and holdout).  Unknown labels are a hard error: silently
    dropping them would overstate coverage.
    """
    resolve, ambiguous = _label_resolver(frames)
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty CSV")
        fields = set(reader.fieldnames)
        for required in ("label", "x", "y"):
            if required not in fields:
                raise ValueError(f"{path}: missing required column {required!r}")
        explicit_index = "landmark_index" in fields
        rows = list(reader)

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    unknown: Counter[str] = Counter()
    ambiguous_labels: Counter[str] = Counter()
    for r in rows:
        label = r["label"]
        key = resolve(label)
        if key is None:
            if ambiguous(label):
                ambiguous_labels[label] += 1
            else:
                unknown[label] += 1
            continue
        if key in eval_keys:
            grouped[key].append(r)

    if unknown:
        sample = ", ".join(f"{k!r} ({v})" for k, v in list(unknown.items())[:10])
        raise ValueError(
            f"{path}: {sum(unknown.values())} rows for {len(unknown)} labels that do "
            f"match no manifest frame: {sample}"
        )
    if ambiguous_labels:
        sample = ", ".join(
            f"{k!r} ({v})" for k, v in list(ambiguous_labels.items())[:10]
        )
        raise ValueError(
            f"{path}: {len(ambiguous_labels)} ambiguous frame names ({sample}); "
            "use the manifest frame_key instead"
        )

    pred: dict[str, dict[int, tuple[float, float, float]]] = {}
    for key, group in grouped.items():
        if explicit_index:
            entries = []
            seen = set()
            for r in group:
                idx = int(r["landmark_index"])
                if idx in seen:
                    raise ValueError(f"{path}: duplicate landmark index {idx} for {key}")
                seen.add(idx)
                entries.append((idx, r))
        else:
            entries = list(enumerate(group))

        out = {}
        for idx, r in entries:
            try:
                x, y = float(r["x"]), float(r["y"])
            except (TypeError, ValueError):
                raise ValueError(f"{path}: non-numeric coordinate for {key} idx {idx}: {r}")
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"{path}: non-finite coordinate for {key} idx {idx}: {r}")
            conf_text = r.get("confidence", "")
            if conf_text in (None, ""):
                if not allow_missing_confidence:
                    raise ValueError(f"{path}: missing confidence for {key} idx {idx}")
                conf = float("nan")
            else:
                conf = float(conf_text)
            out[idx] = (x, y, conf)
        pred[key] = out

    stats = {
        "input_rows": len(rows),
        "labels_in_eval": len(grouped),
        "ignored_rows": len(rows) - sum(len(v) for v in grouped.values()),
        "explicit_index": explicit_index,
    }
    return pred, stats


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score(
    frames: dict[str, dict[str, str]],
    gt: dict[str, dict[int, tuple[float, float]]],
    split: dict[str, dict[str, str]],
    eval_keys: set[str],
    pred: dict[str, dict[int, tuple[float, float, float]]],
):
    """Return per-landmark records and coverage statistics."""
    records = []
    missing = 0
    expected = 0
    frames_with_pred = 0
    extra = 0

    for key in sorted(eval_keys):
        fr = frames[key]
        points = gt.get(key, {})
        expected += len(points)
        pp = pred.get(key, {})
        if pp:
            frames_with_pred += 1
        for idx, (x_gt, y_gt) in points.items():
            if idx not in pp:
                missing += 1
                continue
            x_pred, y_pred, conf = pp[idx]
            sx = float(fr["scale_x"])
            sy = float(fr["scale_y"])
            dx = (x_pred - x_gt) / sx
            dy = (y_pred - y_gt) / sy
            records.append(
                {
                    "frame_key": key,
                    "view": split[key]["view"],
                    "fish_id": split[key]["fish_id"],
                    "batch": fr["batch"],
                    "stage": fr["stage"],
                    "landmark_index": idx,
                    "dx_um": dx,
                    "dy_um": dy,
                    "err_um": math.hypot(dx, dy),
                    "x_pred": x_pred,
                    "y_pred": y_pred,
                    "x_gt": x_gt,
                    "y_gt": y_gt,
                    "confidence": conf,
                }
            )
        extra += len(set(pp) - set(points))

    coverage = {
        "eval_frames": len(eval_keys),
        "frames_with_predictions": frames_with_pred,
        "missing_frames": len(eval_keys) - frames_with_pred,
        "expected_landmarks": expected,
        "evaluated_landmarks": len(records),
        "missing_landmarks": missing,
        "extra_landmarks": extra,
    }
    return records, coverage


def _stats(records: list[dict], threshold: float) -> dict | None:
    if not records:
        return None
    err = np.asarray([r["err_um"] for r in records], dtype=float)
    # Inclusive comparison with an epsilon so an exact 10 µm error is not
    # rejected by floating-point noise (hypot(10, 0) can be 10.000000000000002).
    tol = threshold + 1e-9
    frame_all: dict[str, bool] = {}
    for r in records:
        frame_all[r["frame_key"]] = frame_all.get(r["frame_key"], True) and (
            r["err_um"] <= tol
        )
    n_all = sum(frame_all.values())
    n_frames = len(frame_all)
    return {
        "n_landmarks": int(err.size),
        "n_frames": n_frames,
        "mean_um": float(err.mean()),
        "median_um": float(np.percentile(err, 50)),
        "p90_um": float(np.percentile(err, 90)),
        "p95_um": float(np.percentile(err, 95)),
        "max_um": float(err.max()),
        "pck": float((err <= tol).mean()),
        "n_frames_all": n_all,
        "frac_frames_all": float(n_all / n_frames) if n_frames else float("nan"),
    }


def aggregate(records: list[dict], threshold: float) -> list[dict]:
    groups: list[tuple[str, str | None, str | None, str | None, int | None]] = [
        ("overall", None, None, None, None)
    ]
    for view in sorted({r["view"] for r in records}):
        groups.append(("view", view, None, None, None))
    for batch in sorted({r["batch"] for r in records}, key=lambda b: int(b)):
        groups.append(("batch", None, batch, None, None))
    for stage in sorted({r["stage"] for r in records}):
        groups.append(("stage", None, None, stage, None))
    for view in sorted({r["view"] for r in records}):
        for stage in sorted({r["stage"] for r in records if r["view"] == view}):
            groups.append(("view_stage", view, None, stage, None))
    for view in sorted({r["view"] for r in records}):
        for lm in sorted({r["landmark_index"] for r in records if r["view"] == view}):
            groups.append(("view_landmark", view, None, None, lm))

    rows = []
    for level, view, batch, stage, lm in groups:
        subset = [
            r
            for r in records
            if (view is None or r["view"] == view)
            and (batch is None or r["batch"] == batch)
            and (stage is None or r["stage"] == stage)
            and (lm is None or r["landmark_index"] == lm)
        ]
        s = _stats(subset, threshold)
        if s is None:
            continue
        rows.append(
            {
                "level": level,
                "view": view or "",
                "batch": batch or "",
                "stage": stage or "",
                "landmark_index": "" if lm is None else lm,
                **s,
            }
        )
    return rows


def frame_metrics(records: list[dict], threshold: float) -> list[dict]:
    by_frame: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_frame[r["frame_key"]].append(r)
    out = []
    for key, rs in by_frame.items():
        err = np.asarray([r["err_um"] for r in rs], dtype=float)
        out.append(
            {
                "frame_key": key,
                "view": rs[0]["view"],
                "fish_id": rs[0]["fish_id"],
                "batch": rs[0]["batch"],
                "stage": rs[0]["stage"],
                "n": int(err.size),
                "median_um": float(np.percentile(err, 50)),
                "p95_um": float(np.percentile(err, 95)),
                "max_um": float(err.max()),
                "mean_um": float(err.mean()),
                "all_le_threshold": bool((err <= threshold + 1e-9).all()),
                "mean_confidence": float(
                    np.nanmean([r["confidence"] for r in rs])
                    if any(math.isfinite(r["confidence"]) for r in rs)
                    else float("nan")
                ),
            }
        )
    out.sort(key=lambda r: r["max_um"], reverse=True)
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _fmt(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.2f}"


def _table(rows: list[dict], label_cols: list[str]) -> str:
    metric_cols = [
        "n",
        "frames",
        "median µm",
        "p90 µm",
        "p95 µm",
        "max µm",
        "PCK@10",
        "frames all ≤10",
    ]
    cols = label_cols + metric_cols
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [head, sep]
    for r in rows:
        cells = [str(r[c]) if r.get(c, "") != "" else "all" for c in label_cols]
        cells += [
            str(r["n_landmarks"]),
            str(r["n_frames"]),
            _fmt(r["median_um"]),
            _fmt(r["p90_um"]),
            _fmt(r["p95_um"]),
            _fmt(r["max_um"]),
            _fmt(r["pck"]),
            f"{_fmt(r['frac_frames_all'])} ({r['n_frames_all']}/{r['n_frames']})",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    path: str,
    metrics: list[dict],
    coverage: dict,
    frames_metrics: list[dict],
    threshold: float,
    predictions_path: str,
    split_filter: str,
    gallery_name: str | None,
    pred_stats: dict,
):
    overall = next(r for r in metrics if r["level"] == "overall")
    by_level = defaultdict(list)
    for r in metrics:
        by_level[r["level"]].append(r)

    out = [
        "# Landmark evaluation report",
        "",
        f"- Predictions: `{predictions_path}`",
        f"- Split filter: `{split_filter}`",
        f"- Threshold: PCK@{_fmt(threshold)} µm",
        f"- Generated: {_dt.datetime.now().isoformat(timespec='seconds')}",
        f"- Landmark indexing: {'explicit `landmark_index` column' if pred_stats['explicit_index'] else 'row order within each label'}",
        "",
        "## Coverage",
        "",
        f"- Frames scored: **{coverage['frames_with_predictions']} / {coverage['eval_frames']}** "
        f"({coverage['missing_frames']} without predictions)",
        f"- Landmarks scored: **{coverage['evaluated_landmarks']} / {coverage['expected_landmarks']}** "
        f"({coverage['missing_landmarks']} missing, {coverage['extra_landmarks']} extra ignored)",
        f"- Prediction rows ignored (outside the split filter): {pred_stats['ignored_rows']}",
        "",
        "## Verdict",
        "",
    ]

    passed = overall["pck"] >= 1.0 and overall["frac_frames_all"] >= 1.0
    complete = (
        coverage["missing_frames"] == 0 and coverage["missing_landmarks"] == 0
    )
    if passed and complete:
        out.append(
            f"**PASS** — {_fmt(overall['pck'])} of landmarks within "
            f"{_fmt(threshold)} µm; {_fmt(overall['frac_frames_all'])} of frames have "
            "all landmarks within threshold."
        )
    elif passed and not complete:
        out.append(
            f"**INCOMPLETE** — the scored subset passes ({_fmt(overall['pck'])} PCK@"
            f"{_fmt(threshold)} µm) but only {coverage['frames_with_predictions']}/"
            f"{coverage['eval_frames']} frames and {coverage['evaluated_landmarks']}/"
            f"{coverage['expected_landmarks']} landmarks were evaluated. Re-run with full "
            "holdout coverage before accepting the method."
        )
    else:
        out.append(
            f"**FAIL** — PCK@{_fmt(threshold)} µm = {_fmt(overall['pck'])}, "
            f"p95 = {_fmt(overall['p95_um'])} µm, max = {_fmt(overall['max_um'])} µm; "
            f"{overall['n_frames_all']}/{overall['n_frames']} frames have all landmarks "
            f"≤{_fmt(threshold)} µm."
        )
    out += [
        "",
        "Acceptance (ticket 06): 100% of landmarks within 10 µm; if PCK < 0.99 or "
        "p95 > 10 µm the approach is not good enough.",
        "",
        "## Overall",
        "",
        _table([overall], []),
        "",
        "## By view",
        "",
        _table(by_level["view"], ["view"]),
        "",
        "## By batch",
        "",
        _table(by_level["batch"], ["batch"]),
        "",
        "## By stage",
        "",
        _table(by_level["stage"], ["stage"]),
        "",
        "## By view + stage",
        "",
        _table(by_level["view_stage"], ["view", "stage"]),
        "",
        "## Per landmark",
        "",
    ]
    for view in sorted({r["view"] for r in by_level["view_landmark"]}):
        rows = [r for r in by_level["view_landmark"] if r["view"] == view]
        out += [f"### View `{view}` ({LANDMARK_COUNT.get(view, '?')} landmarks)", ""]
        out.append(_table(rows, ["landmark_index"]))
        out.append("")

    out += ["## Worst frames", ""]
    worst = frames_metrics[:10]
    if worst:
        out += [
            "| frame | view | batch | stage | n | median µm | p95 µm | max µm | all ≤10 |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
        for r in worst:
            out.append(
                f"| `{r['frame_key']}` | {r['view']} | {r['batch']} | {r['stage']} | "
                f"{r['n']} | {_fmt(r['median_um'])} | {_fmt(r['p95_um'])} | "
                f"{_fmt(r['max_um'])} | {'yes' if r['all_le_threshold'] else '**no**'} |"
            )
        out.append("")
    if gallery_name:
        out += [f"Failure gallery: [`{gallery_name}`]({gallery_name})", ""]
    else:
        out += ["Failure gallery: not generated (`--no-gallery`).", ""]

    with open(path, "w") as fh:
        fh.write("\n".join(out))


def write_failure_gallery(
    path: str,
    frames: dict[str, dict[str, str]],
    records: list[dict],
    frames_metrics: list[dict],
    threshold: float,
    limit: int = 12,
    cols: int = 4,
):
    """Render the worst frames with GT (green) and predicted (red) points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    sys.path.insert(0, ROOT)
    from experiments.loader import load_frame_rgb

    worst = frames_metrics[:limit]
    if not worst:
        print("warning: no records, failure gallery not written", file=sys.stderr)
        return
    by_frame: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_frame[r["frame_key"]].append(r)

    rows = math.ceil(len(worst) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    for ax, rec in zip(axes.flat, worst):
        key = rec["frame_key"]
        fr = frames[key]
        try:
            rgb = load_frame_rgb(fr["source_lif"], fr["frame_name"])
            # percentile-stretch each channel, then mean for display
            planes = [rgb[..., c].astype(np.float32) for c in range(3)]
            stretched = np.stack(
                [
                    np.clip(
                        (p - np.percentile(p, 0.5))
                        / max(np.percentile(p, 99.5) - np.percentile(p, 0.5), 1e-6),
                        0,
                        1,
                    )
                    for p in planes
                ],
                axis=-1,
            ).mean(axis=-1)
            ax.imshow(stretched, cmap="gray", interpolation="bilinear")
        except Exception as exc:  # noqa: BLE001 - gallery must not kill the eval
            print(f"warning: could not load {key} for gallery: {exc}", file=sys.stderr)

        rs = by_frame[key]
        gt = np.array([[r["x_gt"], r["y_gt"]] for r in rs])
        pr = np.array([[r["x_pred"], r["y_pred"]] for r in rs])
        ax.scatter(gt[:, 0], gt[:, 1], s=70, facecolors="none", edgecolors="#00e676", linewidths=1.4)
        ax.scatter(pr[:, 0], pr[:, 1], s=55, marker="x", c="#ff3d00", linewidths=1.2)
        ax.set_xlim(0, 1536)
        ax.set_ylim(1024, 0)
        ax.set_title(
            f"{fr['frame_name']}\nmax {rec['max_um']:.1f} µm, p95 {rec['p95_um']:.1f} µm, "
            f"n={rec['n']}",
            fontsize=8,
        )

    fig.suptitle(
        f"Worst {len(worst)} frames — GT (green ○) vs prediction (red ×), "
        f"PCK threshold {threshold:g} µm",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _write_csv(path: str, rows: list[dict], columns: list[str]):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def evaluate(args) -> dict:
    frames, gt, split = load_manifest(args.data_dir)
    if args.split_filter == "all":
        eval_keys = set(split)
    else:
        eval_keys = {k for k, r in split.items() if r["split"] == args.split_filter}
    if not eval_keys:
        raise SystemExit(f"no frames with split={args.split_filter!r}")

    pred, pred_stats = load_predictions(args.predictions, frames, eval_keys)
    records, coverage = score(frames, gt, split, eval_keys, pred)
    if not records:
        raise SystemExit("no matched landmarks: nothing to score")

    metrics = aggregate(records, args.threshold_um)
    fmetrics = frame_metrics(records, args.threshold_um)

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.csv")
    _write_csv(
        metrics_path,
        metrics,
        [
            "level",
            "view",
            "batch",
            "stage",
            "landmark_index",
            "n_landmarks",
            "n_frames",
            "mean_um",
            "median_um",
            "p90_um",
            "p95_um",
            "max_um",
            "pck",
            "n_frames_all",
            "frac_frames_all",
        ],
    )
    frame_path = os.path.join(out_dir, "frame_metrics.csv")
    _write_csv(
        frame_path,
        fmetrics,
        [
            "frame_key",
            "view",
            "fish_id",
            "batch",
            "stage",
            "n",
            "mean_um",
            "median_um",
            "p95_um",
            "max_um",
            "all_le_threshold",
            "mean_confidence",
        ],
    )

    gallery_name = None
    if not args.no_gallery:
        gallery_name = "failures.png"
        try:
            write_failure_gallery(
                os.path.join(out_dir, gallery_name),
                frames,
                records,
                fmetrics,
                args.threshold_um,
                limit=args.gallery_n,
            )
        except Exception as exc:  # noqa: BLE001 - never lose the metrics
            print(f"warning: failure gallery failed: {exc}", file=sys.stderr)
            gallery_name = None

    report_path = os.path.join(out_dir, "report.md")
    write_report(
        report_path,
        metrics,
        coverage,
        fmetrics,
        args.threshold_um,
        os.path.abspath(args.predictions),
        args.split_filter,
        gallery_name,
        pred_stats,
    )

    overall = next(r for r in metrics if r["level"] == "overall")
    print(f"scored {coverage['evaluated_landmarks']}/{coverage['expected_landmarks']} landmarks "
          f"on {coverage['frames_with_predictions']}/{coverage['eval_frames']} frames")
    print(f"median {overall['median_um']:.3f} µm, p95 {overall['p95_um']:.3f} µm, "
          f"max {overall['max_um']:.3f} µm, PCK@{args.threshold_um:g} {overall['pck']:.4f}, "
          f"frames all within: {overall['n_frames_all']}/{overall['n_frames']}")
    print(f"wrote {metrics_path}")
    print(f"wrote {frame_path}")
    print(f"wrote {report_path}")
    if gallery_name:
        print(f"wrote {os.path.join(out_dir, gallery_name)}")
    return {"overall": overall, "coverage": coverage, "metrics": metrics}


def _synthetic_predictions(
    gt, eval_keys, frames, dx_um=0.0, dy_um=0.0, dx_px=0.0, dy_px=0.0
) -> dict[str, dict[int, tuple[float, float, float]]]:
    pred = {}
    for key in eval_keys:
        sx = float(frames[key]["scale_x"])
        sy = float(frames[key]["scale_y"])
        pred[key] = {
            idx: (x + dx_um * sx + dx_px, y + dy_um * sy + dy_px, 1.0)
            for idx, (x, y) in gt[key].items()
        }
    return pred


def run_selftest(args) -> int:
    """Oracle must be 0 µm / 100% PCK; perturbations must cross the threshold."""
    frames, gt, split = load_manifest(args.data_dir)
    eval_keys = {k for k, r in split.items() if r["split"] == "holdout"}
    cases = [
        ("oracle", dict()),
        ("+5 µm x", dict(dx_um=5.0)),
        ("+10 µm x (boundary, inclusive)", dict(dx_um=10.0)),
        ("+10 px x (≈13–42 µm)", dict(dx_px=10.0)),
        ("+12 µm x", dict(dx_um=12.0)),
    ]
    expected = {
        "oracle": (0.0, 1.0, 1.0),
        "+5 µm x": (5.0, 1.0, 1.0),
        "+10 µm x (boundary, inclusive)": (10.0, 1.0, 1.0),
        "+10 px x (≈13–42 µm)": (None, 0.0, 0.0),
        "+12 µm x": (12.0, 0.0, 0.0),
    }
    failures = 0
    print(f"self-test on {len(eval_keys)} holdout frames")
    for name, kwargs in cases:
        pred = _synthetic_predictions(gt, eval_keys, frames, **kwargs)
        records, coverage = score(frames, gt, split, eval_keys, pred)
        # Compare against the *oracle* per-landmark errors: a pure translation
        # is exact in µm only if dx/sx is constant, but err should match the
        # analytic shift on every frame.
        s = _stats(records, args.threshold_um)
        exp_max, exp_pck, exp_all = expected[name]
        if exp_max is None:
            ok = s["max_um"] > args.threshold_um and s["pck"] == 0.0 and s["n_frames_all"] == 0
        else:
            ok = (
                abs(s["max_um"] - exp_max) < 1e-6
                and abs(s["pck"] - exp_pck) < 1e-12
                and abs(s["frac_frames_all"] - exp_all) < 1e-12
            )
        failures += 0 if ok else 1
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:36s} "
            f"median {s['median_um']:.4f} µm, p95 {s['p95_um']:.4f}, "
            f"max {s['max_um']:.4f}, PCK {s['pck']:.4f}, "
            f"frames all {s['n_frames_all']}/{s['n_frames']}"
        )
        assert coverage["expected_landmarks"] == coverage["evaluated_landmarks"]

    if failures:
        print(f"{failures} self-test case(s) FAILED")
        return 1
    print("all self-test cases passed")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", help="predictions CSV: label,x,y,confidence")
    parser.add_argument("--data-dir", default=DEFAULT_DATA, help="manifest directory")
    parser.add_argument("--out-dir", help="output directory (default: experiments/eval_<prediction stem>)")
    parser.add_argument(
        "--split-filter",
        choices=["holdout", "train", "all"],
        default="holdout",
        help="which split to score (default: holdout)",
    )
    parser.add_argument("--threshold-um", type=float, default=10.0, help="PCK threshold")
    parser.add_argument("--gallery-n", type=int, default=12, help="frames in the failure gallery")
    parser.add_argument("--no-gallery", action="store_true")
    parser.add_argument("--selftest", action="store_true", help="run oracle/perturbation checks")
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest(args)
    if not args.predictions:
        parser.error("--predictions is required (or use --selftest)")
    if not args.out_dir:
        stem = os.path.splitext(os.path.basename(args.predictions))[0]
        args.out_dir = os.path.join(OUT_ROOT, f"eval_{stem}")
    evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
