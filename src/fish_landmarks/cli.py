"""Command-line interface for ``fish-landmarks``.

    fish-landmarks predict INPUT --out DIR [options]

See ``README.md`` for the full command surface and the confidence/output
contract.  Every failure is explicit and non-zero; there is no silent
best-effort path.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

from . import io as FIO
from .ambiguity import FishPrediction
from .fish_classifier import CandidateClassifier, default_candidate_checkpoint
from .heatmaps import crop_from_box
from .loader import load_frame_planes
from .pipeline import Predictor, default_checkpoint, predict_frame_multifish
from .selector import TargetFishNotFound
from .training.cli import add_train_parser, cmd_train

__all__ = ["main", "build_parser"]

# LUT name -> RGB slot (the loader's convention).
_LUT_SLOT = {"red": 0, "green": 1, "blue": 2}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fish-landmarks",
        description="Predict the fixed 9 sagittal / 14 frontal fish landmarks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "predict",
        help="predict landmarks for a .lif file or a directory of .lif files",
        description=(
            "Write one CSV per input .lif with rows "
            "label,frame_key,landmark_index,x,y,confidence in input-image pixels."
        ),
    )
    p.add_argument("input", metavar="INPUT", help="a .lif file or a directory of .lif files")
    p.add_argument("--out", required=True, metavar="DIR",
                   help="output directory (one <lif-stem>.csv per input .lif)")
    p.add_argument("--view", choices=["f", "s"],
                   help="force the view (otherwise inferred per frame from its name)")
    p.add_argument("--channels", default="all",
                   help="comma-separated LUT names to keep, default 'all' "
                        "(Blue,Green,Red)")
    p.add_argument("--channel", default=None,
                   help="single-channel override (e.g. Green); resolved from "
                        "ChannelDescription/@LUTName")
    p.add_argument("--target-box", default=None, metavar="X0,Y0,X1,Y1",
                   help="single-fish bbox in input pixels; bypasses multi-fish selection")
    p.add_argument("--min-fish-score", type=float, default=0.0,
                   help="drop fish candidates below this fish/debris probability "
                        "(default: 0; a ranking score, not calibrated)")
    p.add_argument("--max-fish", type=int, default=10,
                   help="cap retained fish per frame (default: 10; <=0 means no cap)")
    p.add_argument("--candidate-model", default=default_candidate_checkpoint(),
                   help="train-only fish/debris classifier checkpoint "
                        "(default: weights/fish_candidate_clf.pt)")
    p.add_argument("--coord-frame", choices=["pixels", "training"], default="pixels",
                   help="output coordinate frame (default: input-image pixels)")
    p.add_argument("--min-confidence", type=float, default=0.0,
                   help="drop rows below this raw heatmap peak (default: 0)")
    p.add_argument("--overwrite", action="store_true",
                   help="overwrite existing <lif-stem>.csv files")
    p.add_argument("--model-dir", default=os.path.join("weights", "heatmap_fish_w32"),
                   help="directory with sagittal.pt / frontal.pt")
    p.add_argument("--projection", choices=["max", "mean"], default=None,
                   help="z projection for multi-plane frames (default: first plane)")
    p.add_argument("--flip-x", action="store_true", help="mirror the input width axis")

    r = sub.add_parser(
        "review",
        help="review auto-flagged ambiguous frames in a local web app",
        description=(
            "Serve a local stdlib web app over the stage-1 CSVs in DIR. Only "
            "ambiguous frames are queued by default; choices are saved "
            "incrementally to DIR/selections.csv."
        ),
    )
    r.add_argument("dir", metavar="DIR", help="directory written by `predict`")
    r.add_argument("--host", default="127.0.0.1", help="bind host (default 127.0.0.1)")
    r.add_argument("--port", type=int, default=8000,
                   help="bind port (default 8000; 0 picks a free port)")
    r.add_argument("--no-browser", action="store_true",
                   help="do not open a browser window")
    r.add_argument("--all", action="store_true",
                   help="queue every frame instead of only ambiguous frames")
    r.add_argument("--thresholds", default=None,
                   help="calibrated ambiguity thresholds JSON "
                        "(default: the package review_thresholds.json)")
    r.add_argument("--selections", default=None,
                   help="selection CSV (default DIR/selections.csv)")

    e = sub.add_parser(
        "export",
        help="write final one-fish-per-frame CSVs from stage 1 + selections",
        description=(
            "Write one CSV per stage-1 input .lif under DIR/export/ (or --out). "
            "Only the picked fish is kept; reviewed exclusions are skipped; "
            "auto-accepted frames are marked selection_status=auto."
        ),
    )
    e.add_argument("dir", metavar="DIR", help="directory written by `predict`")
    e.add_argument("--out", default=None,
                   help="output directory (default DIR/export)")
    e.add_argument("--thresholds", default=None,
                   help="calibrated ambiguity thresholds JSON")
    e.add_argument("--selections", default=None,
                   help="selection CSV (default DIR/selections.csv)")
    e.add_argument("--overwrite", action="store_true",
                   help="replace existing export CSVs")
    e.add_argument("--strict", action="store_true",
                   help="fail if an ambiguous frame has no review decision")

    d = sub.add_parser(
        "dataset",
        help="build and inspect the training dataset directory",
        description=(
            "Manage the incremental dataset directory. Adding stores LIF/CSV "
            "references and metadata only; no image copies are written."
        ),
    )
    dsub = d.add_subparsers(dest="dataset_command", required=True)
    da = dsub.add_parser(
        "add",
        help="add one landmark CSV + LIF pair to a dataset directory",
        description=(
            "Record every LIF frame, match CSV labels by exact then normalized "
            "frame name, run the structural checks immediately and update the "
            "whole-fish train/validation split."
        ),
    )
    da.add_argument("--data", required=True, metavar="DIR",
                    help="dataset directory (created if it does not exist)")
    da.add_argument("--lif", required=True, metavar="FILE.lif",
                    help="reference LIF file (never copied)")
    da.add_argument("--csv", required=True, metavar="FILE.csv",
                    help="long-format landmark CSV (Label,x,y; never copied)")
    da.add_argument("--val-fraction", required=True, type=float, metavar="F",
                    help="requested validation frame fraction (0.0 .. 1.0)")
    da.add_argument("--split-by", choices=["fish", "frame"], default="fish",
                    help="whole-fish groups (default) or per-frame override")
    da.add_argument("--seed", type=int, default=0,
                    help="deterministic split seed (default: 0)")
    da.add_argument("--view", choices=["f", "s"], default=None,
                    help="declare the CSV label view; labelled frames that "
                         "conflict are recorded as view_mismatch (unlabelled "
                         "frames of the other view stay unlabelled)")
    da.add_argument("--replace-labels", action="store_true",
                    help="allow a different CSV to replace labels already "
                         "recorded for a frame")
    da.add_argument("--review", action="store_true",
                    help="open the local review app after a successful add")
    da.add_argument("--show-excluded", action="store_true",
                    help="with --review, append auto-excluded frames at the "
                         "end of the review queue")
    ds = dsub.add_parser(
        "show",
        help="print dataset frame/landmark/split/rejection counts",
        description="Print a human-readable summary of a dataset directory.",
    )
    ds.add_argument("--data", required=True, metavar="DIR",
                    help="dataset directory")
    ds.add_argument("--flags", action="store_true",
                    help="append flag counts by code/source and reviewable "
                         "frame keys")
    dx = dsub.add_parser(
        "exclude",
        help="persistently exclude frames from training and selection",
        description=(
            "Record a persistent exclusion for one or more frames. Resolves "
            "canonical frame keys, stable frame ids and unique "
            "<lif-stem>#<index:04d> aliases. Frames, landmark rows and the "
            "recorded split are left untouched."
        ),
    )
    dx.add_argument("--data", required=True, metavar="DIR",
                    help="dataset directory")
    dx.add_argument("keys", nargs="+", metavar="KEY",
                    help="canonical frame key, stable frame id or unique "
                         "<lif-stem>#<index:04d> alias")
    dx.add_argument("--reason", required=True, metavar="TEXT",
                    help="why the frame(s) are excluded")
    dx.add_argument("--source", default="manual", metavar="NAME",
                    help="provenance source recorded for the exclusion "
                         "(default: manual)")
    dx.add_argument("--force", action="store_true",
                    help="allow a manual exclusion to override an existing "
                         "automatic structural exclusion; records an override "
                         "event")
    dn = dsub.add_parser(
        "include",
        help="restore frames excluded from training and selection",
        description=(
            "Deactivate persistent exclusions so the frames become trainable "
            "again. Automatically applied structural exclusions require "
            "--force; a forced include is logged as an explicit override."
        ),
    )
    dn.add_argument("--data", required=True, metavar="DIR",
                    help="dataset directory")
    dn.add_argument("keys", nargs="+", metavar="KEY",
                    help="canonical frame key, stable frame id or unique "
                         "<lif-stem>#<index:04d> alias")
    dn.add_argument("--force", action="store_true",
                    help="include frames that were excluded automatically "
                         "(structural failures); records a forced include")
    dn.add_argument("--source", default="manual", metavar="NAME",
                    help="provenance source recorded for the include "
                         "(default: manual)")
    dr = dsub.add_parser(
        "review",
        help="review flagged frames in a local web app",
        description=(
            "Serve a local stdlib web app over unchecked frames that need "
            "review. Frame-level actions (checked, exclude/include, mirror "
            "axis flags) are persisted immediately in review.csv."
        ),
    )
    dr.add_argument("--data", required=True, metavar="DIR",
                    help="dataset directory")
    dr.add_argument("--host", default="127.0.0.1",
                    help="bind host (default 127.0.0.1)")
    dr.add_argument("--port", type=int, default=8000,
                    help="bind port (default 8000; 0 picks a free port)")
    dr.add_argument("--no-browser", action="store_true",
                    help="do not open a browser window")
    dr.add_argument("--show-excluded", action="store_true",
                    help="append auto-excluded frames at the end of the queue")
    drp = dsub.add_parser(
        "repair",
        help="apply review-marked vertical and/or horizontal mirror repairs",
        description=(
            "Apply every pending mirror flag from review.csv: vertical flags "
            "flip x -> W - x, horizontal flags flip y -> H - y. The applied "
            "axes are marked on the landmark rows and review state so running "
            "repair again is a no-op. Splits and exclusions are untouched."
        ),
    )
    drp.add_argument("--data", required=True, metavar="DIR",
                     help="dataset directory")
    drp.add_argument("--frames", nargs="+", metavar="KEY", default=None,
                     help="repair only these frame keys/ids/unique aliases; "
                          "omit to repair every frame with pending mirror flags")
    add_train_parser(sub)
    return parser


def _error(message: str) -> None:
    print(f"fish-landmarks: error: {message}", file=sys.stderr)


def _warn(message: str) -> None:
    print(f"fish-landmarks: warning: {message}", file=sys.stderr)


def _parse_box(text: str, image_shape) -> tuple[float, float, float, float]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError(
            f"--target-box needs 4 comma-separated values X0,Y0,X1,Y1, got {text!r}"
        )
    try:
        x0, y0, x1, y1 = (float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"--target-box values are not numbers: {text!r}") from exc
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError("--target-box values must be finite")
    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"--target-box must satisfy X1>X0 and Y1>Y0, got {text!r}"
        )
    h, w = image_shape[:2]
    if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
        raise ValueError(
            f"--target-box {text!r} lies outside the {w}x{h} frame"
        )
    return (x0, y0, x1, y1)


def _requested_channels(args, available: list[str]) -> list[str] | None:
    """Return the requested LUT names, or None for 'all'."""
    available_low = [c.casefold() for c in available]
    if args.channel is not None:
        if args.channels and args.channels != "all":
            raise ValueError("use either --channel or --channels, not both")
        requested = [args.channel.strip().casefold()]
    elif args.channels is None or args.channels.strip().casefold() == "all":
        return None
    else:
        requested = [c.strip().casefold() for c in args.channels.split(",") if c.strip()]
        if not requested:
            raise ValueError("--channels is empty")
    missing = [c for c in requested if c not in available_low]
    if missing:
        raise ValueError(
            f"channel(s) {missing} not found; available channels: {available}"
        )
    return requested


def _load_rgb(path: str, frame, args, requested: list[str] | None):
    """Load an RGB frame and return ``(rgb, keep_mask)``.

    ``keep_mask`` is the three-bool RGB mask passed to the predictor.  A
    single requested channel is replicated across RGB (the single-channel
    override); a 2-channel subset zeroes the omitted slot after normalisation.
    """
    planes = load_frame_planes(
        path, frame.name, projection=args.projection, flip_x=args.flip_x
    )
    if not planes:
        raise ValueError(f"no channels found for {frame.name!r}")
    names = list(planes)

    if requested is None:
        if len(planes) == 3:
            resolved: dict[int, np.ndarray] = {}
            for name, plane in planes.items():
                slot = _LUT_SLOT.get(name)
                if slot is not None:
                    resolved[slot] = plane
            if len(resolved) != 3:
                # Non-standard LUT names: use XML order (Blue, Green, Red).
                fallback = list(planes.values())
                resolved = {2: fallback[0], 1: fallback[1], 0: fallback[2]}
            first = next(iter(resolved.values()))
            rgb = np.empty((*first.shape, 3), dtype=first.dtype)
            for slot, plane in resolved.items():
                rgb[..., slot] = plane
            return rgb, [True, True, True]
        if len(planes) == 1:
            plane = next(iter(planes.values()))
            rgb = np.repeat(np.asarray(plane)[..., None], 3, axis=2)
            _warn(
                f"{frame.name}: single-channel LIF; replicated the channel to RGB"
            )
            return rgb, [True, True, True]
        raise ValueError(
            f"expected 3 channels for {frame.name!r}, got {len(planes)} ({names}); "
            "pass --channels or --channel"
        )

    if len(requested) == 1:
        name = requested[0]
        plane = planes[name]
        rgb = np.repeat(np.asarray(plane)[..., None], 3, axis=2)
        return rgb, [True, True, True]

    keep = [False, False, False]
    rgb = np.zeros((*next(iter(planes.values())).shape, 3), dtype=np.uint8)
    for name in requested:
        slot = _LUT_SLOT.get(name)
        if slot is None:
            raise ValueError(
                f"channel {name!r} is not one of Blue/Green/Red and cannot be "
                "mapped to an RGB slot"
            )
        rgb[..., slot] = planes[name]
        keep[slot] = True
    return rgb, keep


def _frame_record(path: str, frame, view: str, status: str, n_fish: int,
                  args) -> dict:
    key = FIO.frame_key(path, frame.index)
    return {
        "frame_key": key,
        "source_lif": FIO.source_lif_path(path),
        "frame_name": frame.name,
        "view": view,
        "projection": args.projection or "",
        "flip_x": "True" if args.flip_x else "False",
        "coord_frame": args.coord_frame,
        "status": status,
        "n_fish": n_fish,
    }


def _predict_file(path: str, args, out_dir: str, predictors: dict,
                  classifier: CandidateClassifier | None
                  ) -> tuple[list[dict], list[str], list[dict]]:
    frames = FIO.list_lif_frames(path)
    if args.view is not None:
        selected = [f for f in frames if f.view in ("", args.view)]
        if not selected:
            return [], [
                f"{path}: no frames with view {args.view!r}; "
                f"available views: {sorted({f.view for f in frames if f.view})}"
            ], []
        frames = selected
    else:
        bad = [f for f in frames if not f.view]
        if bad:
            names = ", ".join(repr(f.name) for f in bad[:5])
            return [], [
                f"{path}: cannot infer view for {len(bad)} frame(s) ({names}); "
                "pass --view {f,s}"
            ], []

    rows: list[dict] = []
    failures: list[str] = []
    records: list[dict] = []
    fixed_box = None
    if args.target_box is not None:
        first = frames[0]
        try:
            fixed_box = _parse_box(
                args.target_box, (first.height, first.width)
            )
        except ValueError as exc:
            return [], [f"{path}: {exc}"], []

    pool = 50 if args.max_fish <= 0 else max(50, args.max_fish)
    t_file = time.perf_counter()
    for index, frame in enumerate(frames, 1):
        elapsed = time.perf_counter() - t_file
        completed = index - 1
        rate = elapsed / completed if completed else 0.0
        print(
            f"{os.path.basename(path)}: frame {index}/{len(frames)} "
            f"{frame.name} ({elapsed:.1f}s elapsed, {rate:.2f}s/frame)",
            file=sys.stderr,
        )
        view = frame.view or args.view
        if (
            frame.scale_x is None
            or frame.scale_y is None
            or not math.isfinite(frame.scale_x)
            or not math.isfinite(frame.scale_y)
            or frame.scale_x <= 0
            or frame.scale_y <= 0
        ):
            failures.append(
                f"{path}: frame {frame.name!r}: missing or invalid scale metadata"
            )
            records.append(_frame_record(path, frame, view, "failed", 0, args))
            continue
        try:
            requested = _requested_channels(args, frame.channels)
            rgb, keep = _load_rgb(path, frame, args, requested=requested)
        except ValueError as exc:
            failures.append(f"{path}: frame {frame.name!r}: {exc}")
            records.append(_frame_record(path, frame, view, "failed", 0, args))
            continue

        pkey = (view, tuple(keep))
        if pkey not in predictors:
            ckpt = default_checkpoint(args.model_dir, view)
            if not os.path.exists(ckpt):
                raise FileNotFoundError(
                    f"missing weights for view {view!r}: {ckpt}"
                )
            predictors[pkey] = Predictor(ckpt, channels=keep)

        try:
            if fixed_box is not None:
                points, confidence, _crop = predictors[pkey].predict(rgb, fixed_box)
                fish = [FishPrediction(
                    fish_id=1, box=fixed_box, points=points,
                    confidence=confidence, fish_score=1.0,
                )]
            else:
                fish = predict_frame_multifish(
                    rgb, view, predictors[pkey], classifier,
                    scale_x=frame.scale_x, min_score=args.min_fish_score,
                    pool=pool, max_fish=args.max_fish,
                )
        except TargetFishNotFound as exc:
            failures.append(f"{path}: frame {frame.name!r}: {exc}")
            records.append(_frame_record(path, frame, view, "no_fish", 0, args))
            continue
        except (ValueError, RuntimeError) as exc:
            failures.append(f"{path}: frame {frame.name!r}: {exc}")
            records.append(_frame_record(path, frame, view, "failed", 0, args))
            continue
        except Exception as exc:  # noqa: BLE001 - report a one-line failure
            failures.append(f"{path}: frame {frame.name!r}: prediction failed: {exc}")
            records.append(_frame_record(path, frame, view, "failed", 0, args))
            continue

        key = FIO.frame_key(path, frame.index)
        source = FIO.source_lif_path(path)
        records.append(_frame_record(path, frame, view, "ok", len(fish), args))
        for item in fish:
            box = item.box
            points = item.points
            confidence = item.confidence
            if args.coord_frame == "training":
                left, top, side = crop_from_box(
                    box, margin=predictors[pkey].margin)
                s = predictors[pkey].crop_size / side
                out_pts = np.c_[((points[:, 0] - left) * s),
                                ((points[:, 1] - top) * s)]
            else:
                out_pts = points
            for i in range(predictors[pkey].k):
                if float(confidence[i]) < args.min_confidence:
                    continue
                rows.append(
                    {
                        "label": key,
                        "frame_key": key,
                        "source_lif": source,
                        "frame_name": frame.name,
                        "view": view,
                        "fish_id": item.fish_id,
                        "fish_score": f"{float(item.fish_score):.6f}",
                        "fish_x0": f"{float(box[0]):.6f}",
                        "fish_y0": f"{float(box[1]):.6f}",
                        "fish_x1": f"{float(box[2]):.6f}",
                        "fish_y1": f"{float(box[3]):.6f}",
                        "landmark_index": i,
                        "x": f"{float(out_pts[i, 0]):.6f}",
                        "y": f"{float(out_pts[i, 1]):.6f}",
                        "confidence": f"{float(confidence[i]):.6f}",
                    }
                )
    return rows, failures, records


def cmd_predict(args) -> int:
    try:
        paths = FIO.input_paths(args.input)
    except (FileNotFoundError, ValueError) as exc:
        _error(str(exc))
        return 2

    out_dir = os.path.abspath(args.out)
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        _error(f"--out is not a directory: {out_dir}")
        return 2
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        _error(f"cannot create --out directory: {exc}")
        return 2

    # Preflight existing outputs before doing any work.
    existing = []
    for path in paths:
        target = FIO.output_path(out_dir, path)
        if os.path.exists(target) and not args.overwrite:
            existing.append(target)
    if existing:
        _error(
            f"{len(existing)} output CSV(s) already exist (e.g. {existing[0]}); "
            "pass --overwrite to replace them"
        )
        return 2

    classifier = None
    if args.target_box is None:
        if not os.path.exists(args.candidate_model):
            _error(f"candidate classifier checkpoint not found: {args.candidate_model}")
            return 2
        classifier = CandidateClassifier(args.candidate_model)

    predictors: dict = {}
    total_rows = 0
    total_frames = 0
    all_failures: list[str] = []
    t_start = time.perf_counter()
    for path in paths:
        target = FIO.output_path(out_dir, path)
        try:
            rows, failures, records = _predict_file(
                path, args, out_dir, predictors, classifier)
        except FileNotFoundError as exc:
            _error(str(exc))
            return 2
        except Exception as exc:  # noqa: BLE001 - explicit one-line failure
            _error(f"{path}: {exc}")
            all_failures.append(f"{path}: {exc}")
            continue
        FIO.write_predictions(target, rows)
        FIO.write_frame_manifest(out_dir, records)
        print(
            f"{os.path.basename(path)}: wrote {target} "
            f"({len(rows)} rows, {len(set(r['frame_key'] for r in rows))} frames)",
            file=sys.stderr,
        )
        total_rows += len(rows)
        total_frames += len(records)
        all_failures.extend(failures)

    elapsed = time.perf_counter() - t_start
    if all_failures:
        for message in all_failures:
            _error(message)
        _error(f"{len(all_failures)} frame(s) failed; run is non-zero")
        return 1
    rate = elapsed / total_frames if total_frames else 0.0
    print(
        f"wrote {total_rows} rows for {len(paths)} .lif file(s) -> {out_dir} "
        f"({total_frames} frames, {elapsed:.1f}s, {rate:.2f}s/frame)",
        file=sys.stderr,
    )
    return 0


def cmd_review(args) -> int:
    from . import review as review_mod

    try:
        result = review_mod.run_review_server(
            args.dir,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            review_all=args.all,
            thresholds_path=args.thresholds,
            selections_path=args.selections,
        )
    except review_mod.ReviewError as exc:
        if "no frames to review" in str(exc):
            _warn(str(exc))
            return 0
        _error(str(exc))
        return 2
    except (FileNotFoundError, ValueError, OSError) as exc:
        _error(str(exc))
        return 2
    return 0 if result == 0 else 1


def cmd_export(args) -> int:
    from . import review as review_mod

    try:
        summary = review_mod.export_review_dir(
            args.dir,
            out_dir=args.out,
            thresholds_path=args.thresholds,
            selections_path=args.selections,
            overwrite=args.overwrite,
            strict=args.strict,
        )
    except review_mod.ReviewError as exc:
        _error(str(exc))
        return 2
    except (FileNotFoundError, ValueError, OSError) as exc:
        _error(str(exc))
        return 2
    if summary.get("pending_ambiguous"):
        _warn(
            f"{summary['pending_ambiguous']} ambiguous frame(s) have no review "
            "decision and were skipped; run `fish-landmarks review` or pass "
            "--strict to fail instead"
        )
    print(
        f"exported {summary['frames_written']} frame(s) / "
        f"{summary['rows_written']} rows to {summary['out_dir']} "
        f"(auto {summary['auto_frames']}, reviewed {summary['reviewed_frames']}, "
        f"excluded {summary['excluded_frames']}, no-fish "
        f"{summary['no_fish_frames']})",
        file=sys.stderr,
    )
    return 1 if summary.get("strict_failed") else 0


def cmd_dataset_add(args) -> int:
    from .dataset import DatasetError, DatasetStore, add_source
    from .dataset.add import DatasetConflictError

    try:
        store = DatasetStore.open(args.data, create=True)
    except DatasetError as exc:
        _error(str(exc))
        return 2
    try:
        result = add_source(
            store,
            args.lif,
            args.csv,
            view=args.view,
            val_fraction=args.val_fraction,
            split_by=args.split_by,
            seed=args.seed,
            replace_labels=args.replace_labels,
        )
    except DatasetConflictError as exc:
        _error(str(exc))
        return 1
    except (DatasetError, OSError) as exc:
        _error(str(exc))
        return 1
    except ValueError as exc:
        _error(str(exc))
        return 2

    for warning in result.warnings:
        _warn(warning)
    total_split = sum(result.split_counts.values())
    split_text = ", ".join(
        f"{name} {count} "
        f"({100.0 * count / total_split:.1f}%)"
        if total_split else f"{name} {count}"
        for name, count in sorted(result.split_counts.items())
    )
    print(
        f"dataset add: {store.path} "
        f"(source_id={result.source_id}, view={result.view or 'unknown'})"
    )
    print(
        f"frames: {result.n_frames} ({result.n_new_frames} new, "
        f"{result.n_labelled_frames} labelled)"
    )
    print(
        f"landmarks: {result.n_landmarks} added; "
        f"{result.n_unmatched} unmatched label(s); "
        f"{result.n_duplicate} duplicate-label frame(s)"
    )
    print("status: " + (" ".join(
        f"{name}={count}" for name, count in sorted(result.status_counts.items())
    ) or "(none)"))
    print(
        f"split frames: {split_text or '(none)'} "
        f"(requested validation fraction={result.val_fraction:.3f}, "
        f"split by {result.split_by})"
    )
    print(f"auto exclusions: {result.n_automatic_exclusions}")
    flags_text = " ".join(
        f"{code}={count}"
        for code, count in sorted(result.flag_counts.items())
    )
    print(
        f"qc findings: {result.n_flags}"
        + (f" ({flags_text})" if flags_text else "")
    )
    mirror_text = " ".join(
        f"{code}={count}"
        for code, count in sorted(result.mirror_flag_counts.items())
    )
    print(
        f"mirror/registration findings: {result.n_mirror_flags}"
        + (f" ({mirror_text})" if mirror_text else "")
    )
    if getattr(args, "review", False):
        from .dataset import review as dataset_review

        return dataset_review.run_dataset_review(
            store.path,
            host="127.0.0.1",
            port=0,
            open_browser=True,
            show_excluded=bool(getattr(args, "show_excluded", False)),
        )
    return 0


def cmd_dataset_show(args) -> int:
    from .dataset import DatasetError, DatasetStore, format_summary
    from .dataset.show import format_flags

    try:
        store = DatasetStore.open(args.data)
    except DatasetError as exc:
        _error(str(exc))
        return 2
    print(format_summary(store))
    if getattr(args, "flags", False):
        print(format_flags(store))
    return 0


def cmd_dataset_exclude(args) -> int:
    from .dataset import DatasetError, DatasetStore, exclude_frames
    from .dataset.store import KeyResolutionError

    try:
        store = DatasetStore.open(args.data)
    except DatasetError as exc:
        _error(str(exc))
        return 2
    try:
        result = exclude_frames(
            store,
            args.keys,
            args.reason,
            source=args.source,
            force=args.force,
        )
    except KeyResolutionError as exc:
        _error(str(exc))
        return 2
    except ValueError as exc:
        _error(str(exc))
        return 2
    except (DatasetError, OSError) as exc:
        _error(str(exc))
        return 1

    updated = len(result.changed) - len(result.newly)
    print(
        f"dataset exclude: {store.path} "
        f"({len(result.changed)} frame(s) excluded: "
        f"{len(result.newly)} new, {updated} updated)"
    )
    print(f"reason: {args.reason} (source={args.source})")
    return 0


def cmd_dataset_include(args) -> int:
    from .dataset import (
        DatasetError,
        DatasetStore,
        IncludeRefusedError,
        include_frames,
    )
    from .dataset.store import KeyResolutionError

    try:
        store = DatasetStore.open(args.data)
    except DatasetError as exc:
        _error(str(exc))
        return 2
    try:
        result = include_frames(
            store, args.keys, force=args.force, source=args.source
        )
    except IncludeRefusedError as exc:
        _error(str(exc))
        _warn(
            "the dataset was not changed; re-run with --force to override "
            "the automatic exclusion"
        )
        return 1
    except KeyResolutionError as exc:
        _error(str(exc))
        return 2
    except ValueError as exc:
        _error(str(exc))
        return 2
    except (DatasetError, OSError) as exc:
        _error(str(exc))
        return 1

    for warning in result.warnings:
        _warn(warning)
    print(
        f"dataset include: {store.path} "
        f"({len(result.changed)} frame(s) included, "
        f"{len(result.unchanged)} already active)"
    )
    return 0


def cmd_dataset_review(args) -> int:
    from .dataset import DatasetError
    from .dataset import review as dataset_review

    try:
        return dataset_review.run_dataset_review(
            args.data,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            show_excluded=bool(getattr(args, "show_excluded", False)),
        )
    except DatasetError as exc:
        _error(str(exc))
        return 2
    except (OSError, ValueError) as exc:
        _error(str(exc))
        return 2


def cmd_dataset_repair(args) -> int:
    from .dataset import DatasetError, DatasetStore, repair_mirror
    from .dataset.repair import RepairError
    from .dataset.store import KeyResolutionError

    try:
        store = DatasetStore.open(args.data)
    except DatasetError as exc:
        _error(str(exc))
        return 2

    try:
        result = repair_mirror(store, args.frames)
    except KeyResolutionError as exc:
        _error(str(exc))
        return 2
    except RepairError as exc:
        _error(str(exc))
        return 1
    except DatasetError as exc:
        _error(str(exc))
        return 1
    except (OSError, ValueError) as exc:
        _error(str(exc))
        return 1

    for warning in result.warnings:
        _warn(warning)
    if not result.changed:
        print(
            f"dataset repair: {store.path} no pending mirror flags "
            f"({len(result.already_applied)} already applied, "
            f"{len(result.unchanged)} unchanged)"
        )
        return 0

    print(f"dataset repair: {store.path}")
    print(
        f"mirrored: {len(result.repaired)} frame(s), "
        f"{result.n_landmarks} landmark(s)"
    )
    for key in result.repaired:
        axes = ", ".join(result.axes_applied.get(key, []))
        print(f"  {key}: {axes}")
    if result.already_applied:
        print(
            "already applied: "
            + ", ".join(result.already_applied)
        )
    return 0


def cmd_dataset(args) -> int:
    if args.dataset_command == "add":
        return cmd_dataset_add(args)
    if args.dataset_command == "show":
        return cmd_dataset_show(args)
    if args.dataset_command == "exclude":
        return cmd_dataset_exclude(args)
    if args.dataset_command == "include":
        return cmd_dataset_include(args)
    if args.dataset_command == "review":
        return cmd_dataset_review(args)
    if args.dataset_command == "repair":
        return cmd_dataset_repair(args)
    _error(f"unknown dataset command {args.dataset_command!r}")
    return 2


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        return cmd_predict(args)
    if args.command == "review":
        return cmd_review(args)
    if args.command == "export":
        return cmd_export(args)
    if args.command == "dataset":
        return cmd_dataset(args)
    if args.command == "train":
        return cmd_train(args)
    parser.error(f"unknown command {args.command!r}")
    return 2
