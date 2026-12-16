"""Guided training flow and live terminal dashboard (ticket 10).

``fish-landmarks train`` prompts for the missing core arguments on a TTY, shows
a dataset summary (including pending-review warnings) and then watches the
training job through ``RUN_DIR/events.jsonl``.  The child job is a detached
subprocess, so quitting the dashboard never kills training; ``s`` requests a
graceful stop through the shared ``STOP`` protocol instead.

Terminal handling uses the standard library only and no training framework is
imported here, so the dashboard is testable with fake handles and fake input.
Parsing/state/render helpers are deliberately pure (``parse_event``,
``update_dashboard_state``, ``render_dashboard``) so they can be exercised
without a subprocess or a terminal.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Iterable, Iterator, Mapping

from .dataset.show import flag_summary, summarize
from .dataset.review_state import review_counts
from .dataset.store import DatasetError, DatasetStore
from .training.jobs import EVENTS_NAME, STOP_NAME
from .training.source import TrainingDataError, resolve_training_data

__all__ = [
    "TrainingUiError",
    "TrainingJobHandle",
    "SubprocessTrainingJob",
    "DashboardResult",
    "collect_training_args",
    "dataset_summary_lines",
    "build_train_command",
    "parse_event",
    "new_dashboard_state",
    "update_dashboard_state",
    "render_dashboard",
    "run_dashboard",
    "guided_train",
    "CONTENT_WIDTH",
    "RECENT_LINES",
]

CONTENT_WIDTH = 100
RECENT_LINES = 6
VIEWS = {"f", "s"}
MODELS = {"heatmap", "classifier"}
LOSSES = {"mse", "bce"}


class TrainingUiError(RuntimeError):
    """The guided flow cannot collect a usable training command."""


# ----------------------------------------------------------------------
# Argument collection
# ----------------------------------------------------------------------
def _get(initial, name, default=None):
    if isinstance(initial, Mapping):
        return initial.get(name, default)
    return getattr(initial, name, default)


def _copy_args(initial) -> SimpleNamespace:
    if isinstance(initial, Mapping):
        return SimpleNamespace(**dict(initial))
    return copy.copy(initial)


def _validate_data(path: str) -> str:
    text = os.path.expanduser(str(path).strip())
    if not text:
        raise ValueError("a dataset directory is required")
    if not os.path.isdir(text):
        raise ValueError(f"dataset directory not found: {text}")
    try:
        resolve_training_data(text)
    except (TrainingDataError, DatasetError, OSError, ValueError) as exc:
        raise ValueError(
            f"{text} is not a dataset directory or legacy manifest: {exc}"
        ) from exc
    return text


def _validate_model(value: str) -> str:
    model = str(value).strip().lower()
    if model not in MODELS:
        raise ValueError("model must be 'heatmap' or 'classifier'")
    return model


def _validate_view_for(model: str):
    def validate(value: str) -> str | None:
        view = str(value).strip().lower()
        if model == "classifier" and view in ("", "both", "all"):
            return None
        if view not in VIEWS:
            if model == "heatmap":
                raise ValueError("view must be 'f' (frontal) or 's' (sagittal)")
            raise ValueError(
                "view must be 'f', 's', or blank for both views"
            )
        return view

    return validate


def _validate_epochs(value: str) -> int:
    text = str(value).strip()
    try:
        epochs = int(text)
    except ValueError as exc:
        raise ValueError(f"epochs must be a positive integer, got {text!r}") from exc
    if epochs <= 0:
        raise ValueError(f"epochs must be a positive integer, got {text!r}")
    return epochs


def _validate_loss_for(model: str):
    def validate(value: str) -> str:
        loss = str(value).strip().lower()
        if model == "classifier" and loss != "bce":
            raise ValueError("classifier training uses BCE; choose 'bce'")
        if loss not in LOSSES:
            raise ValueError("loss must be 'mse' or 'bce'")
        return loss

    return validate


def _validate_out(value: str) -> str:
    text = os.path.expanduser(str(value).strip())
    if not text:
        raise ValueError("an output directory is required")
    return text


def _validate_finetune(value: str) -> str | None:
    text = os.path.expanduser(str(value).strip())
    if not text:
        return None
    if os.path.isdir(text):
        raise ValueError(
            f"fine-tune checkpoint is a directory, not a file: {text}"
        )
    if not os.path.isfile(text):
        raise ValueError(f"fine-tune checkpoint not found: {text}")
    return text


def _heatmap_epochs(view: str | None) -> int:
    return 120 if view == "s" else 150


def _default_out(model: str, view: str | None) -> str:
    suffix = view or "both"
    return os.path.join("runs", f"{model}_{suffix}")


def collect_training_args(initial, input_fn=input, output=sys.stdout):
    """Prompt for the core training arguments and return a completed namespace.

    Every answer is validated before it is accepted; an invalid answer prints a
    clear error and re-prompts.  Blank input accepts the shown default.  The
    defaults are model/view aware: heatmap uses sagittal, 120/150 epochs and
    MSE; the classifier uses both views, 4 epochs and BCE.
    """
    args = _copy_args(initial)

    def ask(label, validate, default, *, optional=False):
        while True:
            shown = "" if default is None else f" [{default}]"
            prompt = f"{label}{shown}: "
            if output is not sys.stdout:
                output.write(prompt)
                output.flush()
            try:
                answer = input_fn(prompt)
            except EOFError as exc:
                if default is not None or optional:
                    answer = ""
                else:
                    raise TrainingUiError(
                        f"guided input closed before {label!r} was answered"
                    ) from exc
            text = "" if answer is None else str(answer).strip()
            if not text and default is not None:
                text = str(default)
            try:
                return validate(text)
            except ValueError as exc:
                print(f"error: {exc}", file=output)

    data = ask("dataset directory", _validate_data, _get(initial, "data"))
    initial_model = _get(initial, "model")
    model_default = (
        initial_model if initial_model in MODELS else "heatmap"
    )
    model = ask("model (heatmap/classifier)", _validate_model, model_default)

    initial_finetune = _get(initial, "finetune")
    initial_finetune = (
        str(initial_finetune).strip() if initial_finetune else None
    )
    finetune = ask(
        "fine-tune from checkpoint (path, blank for none)",
        _validate_finetune,
        initial_finetune,
        optional=True,
    )

    initial_view = _get(initial, "view")
    if initial_view not in VIEWS:
        initial_view = None
    if model == "heatmap":
        view_default = initial_view or "s"
    else:
        view_default = initial_view
    validate_view = _validate_view_for(model)
    view = ask(
        "view (f/s, blank for both)" if model == "classifier" else "view (f/s)",
        validate_view,
        view_default,
    )

    initial_epochs = _get(initial, "epochs")
    try:
        initial_epochs = int(initial_epochs) if initial_epochs is not None else None
        if initial_epochs is not None and initial_epochs <= 0:
            initial_epochs = None
    except (TypeError, ValueError):
        initial_epochs = None
    if initial_epochs is not None:
        epochs_default = initial_epochs
    elif model == "heatmap":
        epochs_default = _heatmap_epochs(view)
    else:
        epochs_default = 4
    epochs = ask("epochs", _validate_epochs, epochs_default)

    initial_loss = _get(initial, "loss")
    initial_loss = (
        str(initial_loss).lower() if initial_loss is not None else None
    )
    if model == "classifier":
        loss_default = "bce"
    else:
        loss_default = initial_loss if initial_loss in LOSSES else "mse"
    loss = ask("loss (mse/bce)", _validate_loss_for(model), loss_default)

    out_default = _get(initial, "out") or _default_out(model, view)
    out = ask("output directory", _validate_out, out_default)

    args.data = data
    args.model = model
    args.finetune = finetune
    args.view = view
    args.epochs = epochs
    args.loss = loss
    args.out = out
    return args


# ----------------------------------------------------------------------
# Dataset summary
# ----------------------------------------------------------------------
def _counts_text(counts: Mapping[str, int]) -> str:
    if not counts:
        return "(none)"
    return " ".join(
        f"{name or '(empty)'}={count}" for name, count in sorted(counts.items())
    )


def _is_dataset_dir(path: str) -> bool:
    return os.path.exists(os.path.join(path, "metadata.json")) and all(
        os.path.exists(os.path.join(path, name))
        for name in ("frames.csv", "split.csv", "landmarks.csv")
    )


def dataset_summary_lines(data_dir: str) -> list[str]:
    """Return the pre-flight summary printed before a guided training start.

    A dataset directory reports recorded split frame/fish counts, real active
    exclusions, flag counts and flagged-frame counts, plus a warning when
    recommended exclusions are still waiting for review.  A legacy manifest
    only reports the resolved training counts and carries no review state.
    Pending recommendations never inflate the exclusion count.
    """
    path = os.path.expanduser(os.fspath(data_dir))
    if _is_dataset_dir(path):
        store = DatasetStore.open(path)
        summary = summarize(store)
        flags = flag_summary(store)
        review = review_counts(store)
        lines = [
            f"dataset: {store.path} (schema {summary.schema_version})",
            f"frames: train {summary.train_frames}, "
            f"validation {summary.validation_frames}",
            f"fish: train {summary.train_fish}, "
            f"validation {summary.validation_fish} "
            f"(overlap {summary.overlapping_fish})",
            f"exclusions: {summary.active_exclusions} active "
            f"({summary.automatic_exclusions} automatic)"
            + (
                f" ({_counts_text(summary.exclusion_reasons)})"
                if summary.active_exclusions
                else ""
            ),
            f"flags: {flags['total']} total "
            f"({flags['review_findings']} need review, "
            f"{flags['diagnostic']} diagnostic)",
            f"flagged frames: {review['flagged_frames']} "
            f"({review['pending_frames']} pending review)",
        ]
        if review["pending_frames"]:
            lines.append(
                f"warning: {review['pending_frames']} flagged frame(s) are "
                "pending review; flags and checked state do not change "
                "training inclusion, which uses all non-excluded frames "
                "(fish-landmarks dataset review --data "
                f"{store.path})"
            )
        return lines

    data = resolve_training_data(path)
    train_frames = 0
    validation_frames = 0
    train_fish: set[str] = set()
    validation_fish: set[str] = set()
    for item in data.frames.values():
        split = item["split"]
        if split == "train":
            train_frames += 1
            train_fish.add(item["fish_id"])
        elif split in {"validation", "holdout"}:
            validation_frames += 1
            validation_fish.add(item["fish_id"])
    return [
        f"dataset: {data.data_dir} (legacy manifest)",
        f"frames: train {train_frames}, validation {validation_frames}",
        f"fish: train {len(train_fish)}, validation {len(validation_fish)}",
        "review: no exclusion/flag state for a legacy manifest",
    ]


# ----------------------------------------------------------------------
# Command construction
# ----------------------------------------------------------------------
_CORE_FLAGS = (
    ("--data", "data"),
    ("--model", "model"),
    ("--view", "view"),
    ("--epochs", "epochs"),
    ("--loss", "loss"),
    ("--out", "out"),
)

_VALUE_FLAGS = (
    ("--pretrained", "pretrained"),
    ("--finetune", "finetune"),
    ("--data-root", "data_root"),
    ("--cache-dir", "cache_dir"),
    ("--crop-size", "crop_size"),
    ("--margin", "margin"),
    ("--sigma", "sigma"),
    ("--stride", "stride"),
    ("--arch", "arch"),
    ("--batch", "batch"),
    ("--accum", "accum"),
    ("--lr", "lr"),
    ("--wd", "wd"),
    ("--coord-weight", "coord_weight"),
    ("--aug", "aug"),
    ("--workers", "workers"),
    ("--device", "device"),
    ("--seed", "seed"),
    ("--checkpoint", "checkpoint"),
    ("--label-audit", "label_audit"),
    ("--fit-fish", "fit_fish"),
    ("--val-fish", "val_fish"),
    ("--fit-limit", "fit_limit"),
    ("--val-limit", "val_limit"),
)

_BOOL_FLAGS = (
    ("--overwrite", "overwrite"),
    ("--no-val", "no_val"),
    ("--drop-bad", "drop_bad"),
)


def _arg(args, name, default=None):
    if isinstance(args, Mapping):
        return args.get(name, default)
    return getattr(args, name, default)


def build_train_command(args) -> list[str]:
    """Return the argv for the subprocess that runs the collected training."""
    command = [sys.executable, "-m", "fish_landmarks", "train"]
    for option, name in _CORE_FLAGS:
        value = _arg(args, name)
        if value is None or value == "":
            continue
        command.extend([option, str(value)])
    for option, name in _VALUE_FLAGS:
        value = _arg(args, name)
        if value is None or value == "":
            continue
        command.extend([option, str(value)])
    for option, name in _BOOL_FLAGS:
        if _arg(args, name, False):
            command.append(option)
    return command


# ----------------------------------------------------------------------
# Event stream and dashboard state
# ----------------------------------------------------------------------
def parse_event(line) -> dict | None:
    """Parse one ``events.jsonl`` line, returning ``None`` for noise."""
    if isinstance(line, Mapping):
        event = dict(line)
        return event if "type" in event else None
    if isinstance(line, bytes):
        line = line.decode(errors="ignore")
    text = str(line).strip()
    if not text:
        return None
    try:
        event = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(event, dict):
        return None
    if "type" not in event:
        return None
    return event


def new_dashboard_state(
    *, run_dir: str | None = None, model: str | None = None,
    view: str | None = None,
) -> dict:
    """Return an empty dashboard state dictionary."""
    return {
        "run_dir": run_dir,
        "model": model,
        "finetune": None,
        "view": view,
        "view_name": None,
        "device": None,
        "data": None,
        "phase": None,
        "status": "starting",
        "done": False,
        "stop_requested": False,
        "started_at": None,
        "updated_at": None,
        "finished_at": None,
        "cache_current": None,
        "cache_total": None,
        "cache_started_at": None,
        "epoch_current": None,
        "epoch_total": None,
        "epoch_started_at": None,
        "phase_current": None,
        "phase_total": None,
        "train_loss": None,
        "lr": None,
        "val_metric": None,
        "val_metric_label": None,
        "val_metric_unit": None,
        "best_value": None,
        "best_label": None,
        "best_unit": None,
        "elapsed_seconds": None,
        "eta_seconds": None,
        "checkpoint": None,
        "recent": [],
    }


def _note(state: dict, message) -> None:
    text = str(message or "").strip()
    if not text:
        return
    recent = state.setdefault("recent", [])
    if recent and recent[-1] == text:
        return
    recent.append(text)
    del recent[:-RECENT_LINES]


def _number(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _set_progress(state: dict, current, total, kind: str | None) -> None:
    current_int = _int_or_none(current)
    total_int = _int_or_none(total)
    if current_int is not None:
        state["phase_current"] = current_int
    if total_int is not None:
        state["phase_total"] = total_int
    if kind == "cache":
        if current_int is not None:
            state["cache_current"] = current_int
        if total_int is not None:
            state["cache_total"] = total_int
    elif kind == "epoch":
        if current_int is not None:
            state["epoch_current"] = current_int
        if total_int is not None:
            state["epoch_total"] = total_int


def _recompute_clock(state: dict, now: float) -> None:
    started = state.get("started_at")
    if started is None:
        started = now
        state["started_at"] = now
    state["elapsed_seconds"] = max(0.0, now - started)
    if state.get("done"):
        state["eta_seconds"] = 0.0
        return
    label, current, total = _current_progress(state)
    if not total or current is None or current <= 0:
        state["eta_seconds"] = None
        return
    if current >= total:
        state["eta_seconds"] = 0.0
        return
    reference_key = (
        "epoch_started_at" if label.startswith("epoch") else "cache_started_at"
    )
    reference = state.get(reference_key)
    if reference is None:
        reference = started
    spent = max(0.0, now - reference)
    state["eta_seconds"] = spent * (total - current) / current


_TRAINING_PHASES = {"train", "validation", "save", "done"}


def _current_progress(state: dict):
    """Return ``(label, current, total)`` for the bar, or ``(label, None, None)``.

    Cache and feature progress belongs to a phase that has already completed
    once training starts.  Showing it as the current bar would make the
    dashboard look stuck on ``cache 120/120`` for the whole first epoch, so
    training phases only report epoch progress until an epoch event arrives.
    """
    if state.get("epoch_current") is not None and state.get("epoch_total"):
        return "epoch", state["epoch_current"], state["epoch_total"]
    phase = state.get("phase")
    if phase in _TRAINING_PHASES:
        return phase or "progress", None, None
    if state.get("cache_current") is not None and state.get("cache_total"):
        return "cache", state["cache_current"], state["cache_total"]
    if state.get("phase_current") is not None and state.get("phase_total"):
        return (
            phase or "progress",
            state["phase_current"],
            state["phase_total"],
        )
    return phase or "starting", None, None


def update_dashboard_state(state: dict, event, now=None) -> dict:
    """Fold one event into ``state`` and return it.

    Missing event fields are tolerated so a partial or future event vocabulary
    still renders.  ``now`` is injectable for deterministic tests.
    """
    if not isinstance(event, Mapping):
        return state
    timestamp = time.monotonic() if now is None else float(now)
    if state.get("started_at") is None:
        state["started_at"] = timestamp
    state["updated_at"] = timestamp
    event_type = str(event.get("type") or "")
    phase = event.get("phase")
    if phase is not None:
        state["phase"] = str(phase)
    else:
        derived_phase = {
            "start": "start",
            "epoch": "train",
            "validation": "validation",
            "cache": "cache",
            "features": "features",
            "save": "save",
            "done": "done",
        }.get(event_type)
        if derived_phase:
            state["phase"] = derived_phase

    if event.get("model") is not None:
        state["model"] = str(event["model"])
    if event.get("view") is not None:
        state["view"] = str(event["view"])
    if event.get("finetune") is not None:
        state["finetune"] = str(event["finetune"])
    if event.get("view_name") is not None:
        state["view_name"] = str(event["view_name"])
    if event.get("device") is not None:
        state["device"] = str(event["device"])
    if event.get("data") is not None:
        state["data"] = str(event["data"])

    message = event.get("message")

    if event_type == "start":
        epochs = _int_or_none(event.get("epochs"))
        if epochs is not None:
            state["epoch_total"] = epochs
        if not message:
            bits = ["training started"]
            if event.get("model"):
                bits.append(str(event["model"]))
            if event.get("view_name") or event.get("view"):
                bits.append(str(event.get("view_name") or event.get("view")))
            if event.get("device"):
                bits.append(f"device {event['device']}")
            message = ", ".join(bits)
    elif event_type == "progress":
        kind = "cache" if phase == "cache" else None
        _set_progress(
            state, event.get("current"), event.get("total"), kind
        )
        if phase == "cache" and state.get("cache_started_at") is None:
            state["cache_started_at"] = timestamp
        if not message:
            message = f"{phase or 'progress'} " \
                      f"{state.get('phase_current')}/{state.get('phase_total')}"
    elif event_type == "cache":
        _set_progress(state, event.get("current"), event.get("total"), "cache")
        if state.get("cache_started_at") is None:
            state["cache_started_at"] = timestamp
        if not message:
            message = f"cache {state.get('cache_current')}/" \
                      f"{state.get('cache_total')}"
    elif event_type == "features":
        _set_progress(state, event.get("current"), event.get("total"), None)
        if not message:
            message = f"features {state.get('phase_current')}/" \
                      f"{state.get('phase_total')}"
    elif event_type == "epoch":
        _set_progress(state, event.get("current"), event.get("total"), "epoch")
        if state.get("epoch_started_at") is None:
            state["epoch_started_at"] = timestamp
        loss = _number(event.get("loss"))
        if loss is not None:
            state["train_loss"] = loss
        lr = _number(event.get("lr"))
        if lr is not None:
            state["lr"] = lr
        if not message:
            message = (
                f"epoch {state.get('epoch_current')}/"
                f"{state.get('epoch_total')} loss "
                f"{'?' if loss is None else f'{loss:.4f}'}"
            )
    elif event_type == "metric":
        name = str(event.get("name") or "")
        value = _number(event.get("value"))
        if name == "loss" and value is not None:
            state["train_loss"] = value
    elif event_type == "validation":
        current = event.get("current")
        if current is not None:
            _set_progress(state, current, event.get("total"), "epoch")
        if event.get("median_px") is not None or event.get("median") is not None:
            value = _number(
                event.get("median_px", event.get("median"))
            )
            best = _number(event.get("best_px", event.get("best")))
            state["val_metric"] = value
            state["val_metric_label"] = "median px"
            state["val_metric_unit"] = "px"
            if best is not None:
                state["best_value"] = best
                state["best_label"] = "median px"
                state["best_unit"] = "px"
            elif value is not None and state.get("best_value") is None:
                # Some events omit ``best_px``.  The current median is only a
                # fallback for the very first validation; using it later can
                # overwrite a better best with a worse epoch.
                state["best_value"] = value
                state["best_label"] = "median px"
                state["best_unit"] = "px"
        elif event.get("val_precision_at_0.5") is not None:
            value = _number(event.get("val_precision_at_0.5"))
            state["val_metric"] = value
            state["val_metric_label"] = "precision"
            state["val_metric_unit"] = None
            if value is not None and (
                state.get("best_value") is None
                or state.get("best_label") == "precision"
            ):
                state["best_value"] = max(
                    value, state.get("best_value") or value
                )
                state["best_label"] = "precision"
                state["best_unit"] = None
        if not message:
            message = (
                f"validation {state.get('val_metric_label') or 'metric'} "
                f"{state.get('val_metric')}"
            )
    elif event_type == "save":
        checkpoint = event.get("checkpoint")
        if checkpoint:
            state["checkpoint"] = str(checkpoint)
        if not message:
            reason = event.get("reason") or "checkpoint"
            message = f"saved {reason} checkpoint"
    elif event_type == "done":
        state["done"] = True
        state["finished_at"] = timestamp
        status = str(event.get("status") or "completed")
        state["status"] = status
        if event.get("checkpoint"):
            state["checkpoint"] = str(event["checkpoint"])
        if event.get("best_val_median_px") is not None:
            best = _number(event["best_val_median_px"])
            state["best_value"] = best
            state["best_label"] = "median px"
            state["best_unit"] = "px"
        if not message:
            message = f"done ({status})"

    _note(state, message)
    _recompute_clock(state, timestamp)
    if not state.get("done"):
        state["status"] = (
            "stopping" if state.get("stop_requested") else "running"
        )
    return state


# ----------------------------------------------------------------------
# Dashboard rendering
# ----------------------------------------------------------------------
def _clip(text: str, width: int) -> str:
    if width <= 0 or len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def _duration(seconds) -> str:
    if seconds is None:
        return "--:--:--"
    total = max(0, int(round(float(seconds))))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _fmt_metric(value) -> str:
    if value is None:
        return "?"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.4g}"


def _bar_progress(label: str, current: int, total: int, width: int) -> str:
    total = max(1, int(total))
    current = max(0, min(int(current), total))
    fraction = current / total
    bar_width = max(10, min(36, width - 48))
    filled = int(round(bar_width * fraction))
    bar = "[" + "#" * filled + "-" * (bar_width - filled) + "]"
    return f"{bar} {label} {current}/{total} {100.0 * fraction:5.1f}%"


def render_dashboard(state: dict, width: int = 100) -> str:
    """Render one dashboard frame as plain text (no ANSI codes)."""
    width = max(40, int(width))
    title = "fish-landmarks train"
    if state.get("model"):
        title += f"  {state['model']}"
    view = state.get("view_name") or state.get("view")
    if view:
        title += f" ({view})"
    phase = state.get("phase") or "starting"
    lines = [_clip(f"{title}   phase: {phase}", width)]
    if state.get("run_dir"):
        lines.append(_clip(f"run: {state['run_dir']}", width))
    if state.get("finetune"):
        lines.append(_clip(f"fine-tune from: {state['finetune']}", width))

    label, current, total = _current_progress(state)
    elapsed = _duration(state.get("elapsed_seconds"))
    eta = _duration(state.get("eta_seconds"))
    if current is not None and total:
        bar_line = _bar_progress(label, current, total, width)
        timing = f"elapsed {elapsed}  eta {eta}"
        if len(bar_line) + 2 + len(timing) <= width:
            lines.append(f"{bar_line}  {timing}")
        else:
            lines.append(_clip(bar_line, width))
            lines.append(_clip(timing, width))
    else:
        lines.append(
            _clip(f"progress: waiting for events  elapsed {elapsed}  eta {eta}",
                  width)
        )

    if state.get("cache_total") and label != "cache":
        lines.append(
            _clip(
                f"cache: {state.get('cache_current')}/"
                f"{state.get('cache_total')} frames",
                width,
            )
        )

    metrics = []
    if state.get("train_loss") is not None:
        metrics.append(f"train loss {_fmt_metric(state['train_loss'])}")
    if state.get("val_metric") is not None:
        metrics.append(
            f"validation {state.get('val_metric_label') or 'metric'} "
            f"{_fmt_metric(state['val_metric'])}"
        )
    if state.get("best_value") is not None:
        metrics.append(
            f"best {state.get('best_label') or ''} "
            f"{_fmt_metric(state['best_value'])}".replace("  ", " ")
        )
    lines.append(_clip("   ".join(metrics) or "metrics: (none yet)", width))

    if state.get("checkpoint"):
        lines.append(_clip(f"checkpoint: {state['checkpoint']}", width))

    lines.append("recent:")
    recent = state.get("recent") or []
    if recent:
        lines.extend(_clip(f"  {item}", width) for item in recent[-RECENT_LINES:])
    else:
        lines.append("  (no events yet)")

    status = state.get("status") or "running"
    if state.get("done"):
        lines.append(_clip(f"status: {status}", width))
    elif state.get("stop_requested"):
        lines.append(_clip(f"status: {status} (waiting for the job to stop)", width))
    else:
        lines.append(
            _clip(
                "status: running   s stop   q quit (keeps running)   "
                "Enter refresh",
                width,
            )
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Job handles
# ----------------------------------------------------------------------
class TrainingJobHandle:
    """Minimal interface the dashboard needs from a running training job."""

    run_dir: str | None = None
    command: list[str]

    def start(self) -> None:
        raise NotImplementedError

    def events(self) -> Iterable[dict]:
        raise NotImplementedError

    def running(self) -> bool:
        raise NotImplementedError

    def poll(self) -> int | None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def detach(self) -> None:
        raise NotImplementedError


def _run_dir_from_command(command: Iterable[str]) -> str | None:
    items = [str(item) for item in command]
    for index, item in enumerate(items):
        if item == "--out" and index + 1 < len(items):
            return items[index + 1]
        if item.startswith("--out="):
            return item.split("=", 1)[1]
    return None


def _absolute_run_dir(path, cwd=None) -> str:
    """Resolve ``path`` against ``cwd`` so parent and child agree.

    The child subprocess runs with ``cwd``; a relative ``--out`` therefore
    resolves against *that* directory, not against the dashboard's process
    directory.  Resolving here keeps ``events()`` and ``STOP`` pointed at the
    directory the child actually owns.
    """
    text = os.path.expanduser(os.fspath(path))
    if not os.path.isabs(text) and cwd is not None:
        text = os.path.join(
            os.path.expanduser(os.fspath(cwd)), text
        )
    return os.path.abspath(text)


class SubprocessTrainingJob(TrainingJobHandle):
    """A detached training subprocess followed through its event file.

    The run directory belongs to the child's :class:`~fish_landmarks.training
    .jobs.JobRunner`, which refuses a non-empty ``--out``.  The child's
    stdout/stderr therefore go to a sibling log file outside the run directory
    (by default ``<RUN_DIR>.run_output.log``) rather than into ``RUN_DIR``.
    ``detach()`` returns immediately: the child keeps running in its own
    session and a small daemon thread reaps it once it exits, so an embedded
    dashboard does not leave a zombie behind.
    """

    def __init__(
        self,
        command,
        run_dir: str | os.PathLike[str] | None = None,
        *,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        log_name: str = "run_output.log",
        log_path: str | os.PathLike[str] | None = None,
    ):
        self.command = [str(item) for item in command]
        self.cwd = None if cwd is None else os.fspath(cwd)
        derived = run_dir if run_dir is not None else _run_dir_from_command(
            self.command
        )
        if derived is None:
            raise TrainingUiError("a run directory is required (--out)")
        self.run_dir = _absolute_run_dir(derived, self.cwd)
        if env is None:
            # ``None`` lets Popen inherit the environment as-is.
            self.env = None
        else:
            merged = dict(os.environ)
            merged.update(
                {str(key): str(value) for key, value in dict(env).items()}
            )
            self.env = merged
        self.log_name = log_name
        if log_path is None:
            self.log_path = self.run_dir + "." + str(log_name)
        else:
            self.log_path = os.path.abspath(
                os.path.expanduser(os.fspath(log_path))
            )
        self._proc: subprocess.Popen | None = None
        self._log_handle = None
        self._events_position = 0
        self._detached = False
        self._reaper: threading.Thread | None = None

    @property
    def detached(self) -> bool:
        return self._detached

    def start(self) -> None:
        if self._proc is not None:
            return
        os.makedirs(self.run_dir, exist_ok=True)
        log_parent = os.path.dirname(self.log_path)
        if log_parent:
            os.makedirs(log_parent, exist_ok=True)
        self._log_handle = open(self.log_path, "ab")
        try:
            self._proc = subprocess.Popen(
                self.command,
                cwd=self.cwd,
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            self._log_handle.close()
            self._log_handle = None
            raise

    def events(self) -> Iterator[dict]:
        path = os.path.join(self.run_dir, EVENTS_NAME)
        try:
            handle = open(path, "r", encoding="utf-8")
        except OSError:
            return
        try:
            handle.seek(self._events_position)
            while True:
                line = handle.readline()
                if not line:
                    break
                if not line.endswith("\n"):
                    # A partially written line is retried on the next poll.
                    break
                self._events_position = handle.tell()
                event = parse_event(line)
                if event is not None:
                    yield event
        finally:
            handle.close()

    def running(self) -> bool:
        if self._proc is None:
            return False
        return self._proc.poll() is None

    def poll(self) -> int | None:
        if self._proc is None:
            return None
        return self._proc.poll()

    @property
    def returncode(self) -> int | None:
        return self.poll()

    def stop(self) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        with open(
            os.path.join(self.run_dir, STOP_NAME), "w", encoding="utf-8"
        ) as handle:
            handle.write("stop requested\n")

    def wait(self, timeout: float | None = None) -> int | None:
        if self._proc is None:
            return None
        return self._proc.wait(timeout=timeout)

    def detach(self) -> None:
        """Stop following the job without blocking or killing the child."""
        self._detached = True
        if self._log_handle is not None and not self._log_handle.closed:
            self._log_handle.close()
            self._log_handle = None
        self._start_reaper()

    def _start_reaper(self) -> None:
        """Reap a still-running detached child without blocking the caller."""
        proc = self._proc
        if proc is None or self._reaper is not None:
            return
        if proc.poll() is not None:
            return
        thread = threading.Thread(
            target=self._reap_child,
            name="fish-landmarks-job-reaper",
            daemon=True,
        )
        self._reaper = thread
        thread.start()

    def _reap_child(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            proc.wait()
        except Exception:  # noqa: BLE001 - reaping must never raise
            pass


# ----------------------------------------------------------------------
# Dashboard loop
# ----------------------------------------------------------------------
@dataclass
class DashboardResult:
    """Outcome of one dashboard session."""

    status: str
    exit_code: int
    state: dict
    detached: bool = False


def _stream_isatty(stream) -> bool:
    try:
        return bool(stream is not None and stream.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def _stdin_isatty() -> bool:
    return _stream_isatty(sys.stdin)


def _enter_cbreak():
    import termios
    import tty

    descriptor = sys.stdin.fileno()
    previous = termios.tcgetattr(descriptor)
    tty.setcbreak(descriptor)
    return descriptor, previous


def _restore_terminal(saved) -> None:
    if saved is None:
        return
    import termios

    descriptor, previous = saved
    try:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, previous)
    except (OSError, termios.error):
        pass


def _read_key(timeout: float) -> str | None:
    import select

    try:
        readable, _writable, _errors = select.select(
            [sys.stdin], [], [], max(0.0, float(timeout))
        )
    except (OSError, ValueError):
        return None
    if not readable:
        return None
    try:
        data = os.read(sys.stdin.fileno(), 1)
    except OSError:
        return None
    if not data:
        return "q"
    return data.decode(errors="ignore")


def _key_action(key) -> str | None:
    if key is None:
        return None
    if isinstance(key, bytes):
        key = key.decode(errors="ignore")
    text = str(key).strip().lower()
    if text in ("q", "quit"):
        return "quit"
    if text in ("s", "stop"):
        return "stop"
    if text in ("", "\n", "\r", "enter", "refresh"):
        return "refresh"
    return None


def _draw(state: dict, output, ansi: bool, width: int) -> None:
    text = render_dashboard(state, width=width)
    if ansi:
        output.write("\x1b[2J\x1b[H" + text + "\n")
    else:
        output.write(text + "\n")
    output.flush()


def _terminal_width() -> int:
    try:
        import shutil

        return max(40, shutil.get_terminal_size((CONTENT_WIDTH, 24)).columns)
    except OSError:
        return CONTENT_WIDTH


def _finish(state: dict, detached: bool = False) -> DashboardResult:
    if detached:
        return DashboardResult("detached", 0, state, True)
    if not state.get("done"):
        state["status"] = "failed"
        return DashboardResult("failed", 1, state, False)
    status = str(state.get("status") or "completed")
    exit_code = 0 if status in {"completed", "stopped"} else 1
    return DashboardResult(status, exit_code, state, False)


def run_dashboard(
    handle: TrainingJobHandle,
    *,
    key_source: Iterable | None = None,
    output=sys.stdout,
    poll_interval: float = 0.2,
    clock=time.monotonic,
) -> DashboardResult:
    """Follow ``handle`` until it finishes, the user quits, or it fails.

    ``key_source`` is an iterable of single keys (``s`` stop, ``q`` quit/detach,
    Enter refresh).  Tests pass a fake iterator; a real TTY uses cbreak mode and
    non-blocking ``select``.  Without a TTY the loop only polls and redraws.
    """
    explicit_keys = key_source is not None
    key_iter = iter(key_source) if explicit_keys else None
    tty = (
        not explicit_keys and _stdin_isatty() and _stream_isatty(output)
    )
    state = new_dashboard_state(run_dir=getattr(handle, "run_dir", None))
    saved_terminal = None
    try:
        handle.start()
        if tty:
            saved_terminal = _enter_cbreak()
        while True:
            for event in handle.events() or ():
                update_dashboard_state(state, event, clock())
            _draw(state, output, ansi=tty, width=_terminal_width())
            if state.get("done"):
                return _finish(state)

            if not handle.running():
                # Drain a final batch in case the process exited between polls.
                for event in handle.events() or ():
                    update_dashboard_state(state, event, clock())
                if state.get("done"):
                    return _finish(state)
                return _finish(state)

            if explicit_keys:
                try:
                    key = next(key_iter)
                except StopIteration:
                    if state.get("stop_requested"):
                        time.sleep(poll_interval)
                        continue
                    handle.detach()
                    return _finish(state, detached=True)
            elif tty:
                key = _read_key(poll_interval)
            else:
                time.sleep(poll_interval)
                key = None

            action = _key_action(key)
            if action == "quit":
                handle.detach()
                _note(state, "dashboard detached; training keeps running")
                return _finish(state, detached=True)
            if action == "stop":
                handle.stop()
                state["stop_requested"] = True
                state["status"] = "stopping"
                _note(state, "stop requested; waiting for the job to finish")
            elif action == "refresh":
                _draw(state, output, ansi=tty, width=_terminal_width())
    except KeyboardInterrupt:
        handle.detach()
        return _finish(state, detached=True)
    finally:
        _restore_terminal(saved_terminal)


# ----------------------------------------------------------------------
# Guided flow
# ----------------------------------------------------------------------
def guided_train(
    initial,
    job_factory=SubprocessTrainingJob,
    input_fn=input,
    output=sys.stdout,
    *,
    key_source: Iterable | None = None,
    poll_interval: float = 0.2,
    clock=time.monotonic,
) -> int:
    """Collect arguments, show the summary, start and follow one training job."""
    args = collect_training_args(initial, input_fn=input_fn, output=output)
    lines = dataset_summary_lines(_arg(args, "data"))
    print("\n".join(lines), file=output)
    if _arg(args, "finetune"):
        print(f"fine-tune from: {_arg(args, 'finetune')}", file=output)
    if any(line.startswith("warning:") for line in lines):
        print(
            "training uses every non-excluded frame regardless of review state",
            file=output,
        )
    print(file=output)

    command = build_train_command(args)
    job = job_factory(command, run_dir=_arg(args, "out"))
    job.start()
    print(f"started training in {job.run_dir}", file=output)
    result = run_dashboard(
        job,
        key_source=key_source,
        output=output,
        poll_interval=poll_interval,
        clock=clock,
    )

    run_dir = getattr(job, "run_dir", None) or _arg(args, "out")
    if result.detached:
        print(
            f"dashboard closed; training is still running. "
            f"events: {os.path.join(str(run_dir), EVENTS_NAME)}",
            file=output,
        )
    elif result.status == "stopped":
        print(f"training stopped early; run directory: {run_dir}", file=output)
    elif result.status == "completed":
        print(f"training completed; run directory: {run_dir}", file=output)
    else:
        log_path = getattr(job, "log_path", None) or (
            os.path.abspath(os.fspath(run_dir)) + ".run_output.log"
        )
        print(
            f"training failed (status: {result.status}); see {log_path}",
            file=output,
        )
    return result.exit_code
