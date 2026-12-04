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
    for frame in frames:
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


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        return cmd_predict(args)
    if args.command == "review":
        return cmd_review(args)
    if args.command == "export":
        return cmd_export(args)
    parser.error(f"unknown command {args.command!r}")
    return 2
