"""``fish-landmarks train`` command surface.

Heatmap and classifier training share one parser and one job runner.  Parsing
imports no torch or timm code, so every other CLI command stays fast.
"""

from __future__ import annotations

import argparse
import os
import sys

from .. import heatmaps as H

__all__ = ["add_train_parser", "cmd_train"]


def add_train_parser(subparsers) -> argparse.ArgumentParser:
    """Add the ``train`` subcommand to an argparse subparser group."""
    parser = subparsers.add_parser(
        "train",
        help="train a view-specific model from a dataset directory",
        description=(
            "Train a view-specific heatmap model or the fish/debris candidate "
            "classifier from a dataset directory. The dataset's recorded "
            "train/validation split and active exclusions are used directly; a "
            "legacy manifest keeps the old whole-fish validation carve-out. A "
            "completed run writes a checkpoint, run_config.json, "
            "train_meta.json, events.jsonl and train.log under --out."
        ),
    )
    parser.add_argument(
        "--data", default=None, metavar="DIR",
        help="dataset directory (or a legacy manifest directory); prompted "
             "for by the guided flow when missing on a TTY",
    )
    parser.add_argument(
        "--model", choices=["heatmap", "classifier"], default=None,
        help="model to train (heatmap or classifier); prompted for by the "
             "guided flow when missing on a TTY",
    )
    parser.add_argument(
        "--view", choices=["f", "s"], default=None,
        help="frontal (f) or sagittal (s); required for heatmap, optional for "
             "classifier (default: both views)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="training epochs (heatmap default: 120 sagittal / 150 frontal; "
             "classifier default: 4)",
    )
    parser.add_argument(
        "--loss", choices=["mse", "bce"], default=None,
        help="heatmap loss (default: mse; classifier always uses bce)",
    )
    parser.add_argument(
        "--out", default=None, metavar="RUN_DIR",
        help="run output directory; refused if non-empty without --overwrite; "
             "prompted for by the guided flow when missing on a TTY",
    )
    parser.add_argument(
        "--pretrained", default="none",
        help="'none', 'timm', 'auto', a timm tag, or a local backbone checkpoint",
    )
    parser.add_argument(
        "--finetune", "--fine-tune", "--finetune-from",
        dest="finetune", default=None, metavar="CHECKPOINT",
        help="existing model checkpoint to fine-tune; it must match the "
             "selected model (heatmap view/arch/stride or classifier geometry)",
    )
    parser.add_argument(
        "--data-root", default=".",
        help="root used to resolve relative legacy source_lif paths",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get(
            "FISH_LANDMARK_CACHE", "data/cache/heatmap_oracle"
        ),
        help="crop cache directory",
    )
    parser.add_argument(
        "--crop-size", type=int, default=H.DEFAULT_CROP_SIZE,
        help="square crop size (multiple of 32; default: 384)",
    )
    parser.add_argument(
        "--margin", type=float, default=H.DEFAULT_MARGIN,
        help="crop margin around the landmark box (default: 0.20)",
    )
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--arch", default="hrnet_w32")
    parser.add_argument(
        "--batch", type=int, default=None,
        help="batch size (heatmap default: 16; classifier default: 512)",
    )
    parser.add_argument(
        "--accum", type=int, default=1,
        help="gradient accumulation; effective batch = batch * accum",
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="learning rate (heatmap default: 1.5e-3; classifier default: "
             "2e-3)",
    )
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--coord-weight", type=float, default=0.0)
    parser.add_argument("--aug", choices=["full", "light"], default="full")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--device", default="auto",
        help="'auto', 'cuda', 'cuda:0' or 'cpu'",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="replace known artifacts in a non-empty run directory",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="checkpoint filename inside --out (heatmap default: "
             "sagittal.pt/frontal.pt; classifier default: "
             "fish_candidate_clf.pt)",
    )
    parser.add_argument(
        "--no-val", action="store_true",
        help="skip heatmap validation (a final checkpoint is still written)",
    )
    parser.add_argument(
        "--drop-bad", action="store_true",
        help="drop legacy train frames flagged in label_audit.csv",
    )
    parser.add_argument(
        "--label-audit", default=None, metavar="PATH",
        help="optional label_audit.csv applied to the crop cache; an explicit "
             "audit is honoured in dataset and legacy mode",
    )
    parser.add_argument(
        "--fit-fish", default=None,
        help="classifier: comma-separated train fish used for fitting "
             "(default: the dataset train split)",
    )
    parser.add_argument(
        "--val-fish", default=None,
        help="classifier: comma-separated train fish used for validation "
             "(default: the dataset validation split)",
    )
    parser.add_argument(
        "--fit-limit", type=int, default=None,
        help="classifier: max fitting frames (0 = all; default: all)",
    )
    parser.add_argument(
        "--val-limit", type=int, default=None,
        help="classifier: max validation frames (0 = all; default: all)",
    )
    return parser


def _error(message: str) -> None:
    print(f"fish-landmarks: error: {message}", file=sys.stderr)


def _is_interactive() -> bool:
    """True when stdin is a TTY, so the guided flow can prompt."""
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _missing_arguments(args) -> list[str]:
    """Core train arguments that must be present for a non-interactive run."""
    missing: list[str] = []
    model = getattr(args, "model", None)
    if not getattr(args, "data", None):
        missing.append("--data")
    if not model:
        missing.append("--model")
    if model == "heatmap" and not getattr(args, "view", None):
        missing.append("--view")
    if not getattr(args, "out", None):
        missing.append("--out")
    return missing


def cmd_train(args) -> int:
    """Execute a ``train`` invocation and return a process exit code."""
    epochs = getattr(args, "epochs", None)
    if epochs is not None:
        try:
            invalid_epochs = int(epochs) < 1
        except (TypeError, ValueError):
            invalid_epochs = True
        if invalid_epochs:
            _error(
                f"--epochs must be a positive integer, got {epochs!r}"
            )
            return 2
    missing = _missing_arguments(args)
    if missing:
        if _is_interactive():
            from .. import tui
            from ..dataset.store import DatasetError
            from .jobs import RunDirError
            from .source import TrainingDataError

            try:
                return tui.guided_train(args)
            except (
                tui.TrainingUiError, RunDirError, TrainingDataError,
                DatasetError, ValueError, OSError,
            ) as exc:
                _error(str(exc))
                return 2
        _error(
            "missing required argument(s): "
            + ", ".join(missing)
            + "; pass them explicitly or run on a TTY for the guided flow"
        )
        return 2
    return _run_direct(args)


def _run_direct(args) -> int:
    """Run a fully specified training invocation in-process."""
    from .jobs import RunDirError
    from .source import TrainingDataError

    model = getattr(args, "model", "heatmap") or "heatmap"
    if model == "heatmap":
        if not getattr(args, "view", None):
            _error("--view is required for --model heatmap")
            return 2
        if getattr(args, "loss", None) is None:
            args.loss = "mse"
        if getattr(args, "batch", None) is None:
            args.batch = 16
        if getattr(args, "lr", None) is None:
            args.lr = 1.5e-3
        train_fn = _heatmap_train
    else:
        if getattr(args, "loss", None) not in (None, "bce"):
            _error(
                "classifier training uses BCE; --loss "
                f"{getattr(args, 'loss', '')!r} is not supported"
            )
            return 2
        args.loss = "bce"
        if getattr(args, "epochs", None) is None:
            args.epochs = 4
        if getattr(args, "batch", None) is None:
            args.batch = 512
        if getattr(args, "lr", None) is None:
            args.lr = 2e-3
        if getattr(args, "checkpoint", None) is None:
            args.checkpoint = "fish_candidate_clf.pt"
        if getattr(args, "fit_limit", None) is None:
            args.fit_limit = 0
        if getattr(args, "val_limit", None) is None:
            args.val_limit = 0
        train_fn = _classifier_train

    try:
        train_fn(args)
    except RunDirError as exc:
        _error(str(exc))
        return 2
    except (TrainingDataError, FileNotFoundError, ValueError) as exc:
        _error(str(exc))
        return 2
    except RuntimeError as exc:
        _error(str(exc))
        return 1
    except OSError as exc:
        _error(str(exc))
        return 1
    return 0


def _heatmap_train(args) -> None:
    from . import heatmap

    heatmap.train(args)


def _classifier_train(args) -> None:
    from . import candidate

    candidate.train(args)
