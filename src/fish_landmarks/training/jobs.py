"""Shared training-job runner: output safety, events, plain logs and stop.

Every training job (heatmap, classifier, ...) writes through one
:class:`JobRunner` so the files, the event vocabulary and the stop protocol are
identical across jobs.  The runner owns ``events.jsonl`` and ``train.log``:

* ``events.jsonl`` is one JSON object per line with ``ts``, ``type`` and
  ``phase`` plus event-specific fields.  Progress events carry ``current`` and
  ``total``.
* ``train.log`` is the human-readable plain log.
* :meth:`JobRunner.request_stop` sets an in-process flag and creates a ``STOP``
  file; the job polls :meth:`stop_requested` during cache construction and
  between epochs/batches.

A run directory that already contains files is refused unless ``overwrite`` is
explicit.  With ``overwrite`` only known run artifacts are removed; unrelated
user files are left untouched.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone

__all__ = [
    "JobRunner",
    "RunDirError",
    "RUN_ARTIFACTS",
    "STOP_NAME",
    "EVENTS_NAME",
    "LOG_NAME",
    "utc_timestamp",
    "validate_artifact_name",
]

RUN_ARTIFACTS = (
    "events.jsonl",
    "train.log",
    "run_config.json",
    "train_meta.json",
    "STOP",
)
STOP_NAME = "STOP"
EVENTS_NAME = "events.jsonl"
LOG_NAME = "train.log"


class RunDirError(RuntimeError):
    """The requested output directory cannot be used for this run."""


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp with millisecond precision."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def validate_artifact_name(name: str) -> str:
    """Return a plain artifact filename, rejecting paths outside the run dir.

    An artifact name must be a single basename: absolute paths and names with
    directory components (``../x.pt``, ``sub/x.pt``) would otherwise escape
    ``--out`` and break ``--overwrite`` cleanup.
    """
    text = os.fspath(name)
    if (
        not text
        or os.path.isabs(text)
        or os.path.basename(text) != text
        or text in {".", ".."}
    ):
        raise ValueError(
            "artifact name must be a plain filename inside the run directory, "
            f"got {text!r}"
        )
    return text


class JobRunner:
    """One training job's output directory, event stream, log and stop flag."""

    def __init__(
        self,
        out_dir: str | os.PathLike[str],
        overwrite: bool = False,
        event_callback=None,
    ):
        self.out_dir = os.path.abspath(os.fspath(out_dir))
        self.overwrite = bool(overwrite)
        self.event_callback = event_callback
        self._stop = False
        self._phase: str | None = None
        self._done_status: str | None = None
        self._registered_artifacts: set[str] = set()
        self._prepare()
        self._events_file = open(
            self.artifact(EVENTS_NAME), "a", encoding="utf-8"
        )
        self._log_file = open(self.artifact(LOG_NAME), "a", encoding="utf-8")

    # ------------------------------------------------------------------
    # Directory handling
    # ------------------------------------------------------------------
    def _prepare(self) -> None:
        if os.path.exists(self.out_dir):
            if not os.path.isdir(self.out_dir):
                raise RunDirError(
                    f"run output is not a directory: {self.out_dir}"
                )
            entries = sorted(os.listdir(self.out_dir))
            if entries and not self.overwrite:
                sample = ", ".join(entries[:5])
                more = "" if len(entries) <= 5 else ", ..."
                raise RunDirError(
                    f"run output directory is not empty: {self.out_dir} "
                    f"({sample}{more}); pass --overwrite to replace this run"
                )
            if self.overwrite:
                self._remove_artifacts()
        else:
            os.makedirs(self.out_dir, exist_ok=True)

    def _remove_artifacts(self) -> None:
        """Remove only files/directories this runner owns."""
        names = list(RUN_ARTIFACTS)
        names.extend(sorted(self._registered_artifacts))
        for name in names:
            self._remove_artifact(name)

    def _remove_artifact(self, name: str) -> None:
        path = self.artifact(name)
        if os.path.islink(path) or os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)

    # ------------------------------------------------------------------
    # Paths / artifacts
    # ------------------------------------------------------------------
    def artifact(self, name: str) -> str:
        """Return the absolute path of one run artifact."""
        return os.path.join(self.out_dir, name)

    def register_artifact(self, name: str) -> str:
        """Register a run artifact (e.g. the chosen checkpoint name).

        Registered names join the known artifacts for ``--overwrite`` cleanup.
        When ``overwrite`` is on, an existing registered file is removed now,
        because the runner's initial cleanup has already run.
        """
        safe = validate_artifact_name(name)
        self._registered_artifacts.add(safe)
        if self.overwrite:
            self._remove_artifact(safe)
        return self.artifact(safe)

    def write_json(self, name: str, payload) -> str:
        """Atomically write one JSON artifact and return its path."""
        path = self.artifact(name)
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=directory, prefix=f".{name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=1, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return path

    # ------------------------------------------------------------------
    # Events / log
    # ------------------------------------------------------------------
    @property
    def phase_name(self) -> str | None:
        return self._phase

    def phase(self, name: str) -> None:
        """Set the phase recorded on every subsequent event."""
        self._phase = str(name)

    def emit(self, type: str, **payload) -> dict:
        """Append one structured event and notify the optional callback.

        Callback failures are deliberately swallowed: a broken subscriber must
        never abort a training run or corrupt the event stream.
        """
        event = {"ts": utc_timestamp(), "type": str(type), "phase": self._phase}
        event.update(payload)
        line = json.dumps(event, sort_keys=True, default=str)
        self._events_file.write(line + "\n")
        self._events_file.flush()
        callback = self.event_callback
        if callback is not None:
            try:
                callback(event)
            except Exception:  # noqa: BLE001 - never let a subscriber crash a run
                pass
        return event

    def log(self, message: str) -> None:
        """Write one plain-text log line and mirror it to stdout."""
        text = str(message)
        self._log_file.write(text.rstrip("\n") + "\n")
        self._log_file.flush()
        print(text, flush=True)

    def progress(
        self,
        current: int,
        total: int,
        *,
        type: str = "progress",
        message: str = "",
        **payload,
    ) -> dict:
        """Emit a progress event carrying ``current``/``total``."""
        payload.update(
            current=int(current),
            total=int(total),
            message=str(message),
        )
        return self.emit(type, **payload)

    def metric(self, name: str, value, **payload) -> dict:
        """Emit a named metric event."""
        payload.update(name=str(name), value=value)
        return self.emit("metric", **payload)

    def done(self, status: str = "completed", **payload) -> dict:
        """Emit the terminal ``done`` event."""
        self._done_status = str(status)
        payload["status"] = str(status)
        return self.emit("done", **payload)

    @property
    def done_status(self) -> str | None:
        return self._done_status

    # ------------------------------------------------------------------
    # Stop protocol
    # ------------------------------------------------------------------
    def request_stop(self) -> None:
        """Set the in-process flag and create the ``STOP`` file."""
        self._stop = True
        path = self.artifact(STOP_NAME)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("stop requested\n")

    @property
    def stopped(self) -> bool:
        return self.stop_requested()

    def stop_requested(self) -> bool:
        """Return ``True`` when the flag is set or the ``STOP`` file exists."""
        if self._stop:
            return True
        return os.path.exists(self.artifact(STOP_NAME))

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def close(self) -> None:
        for handle_name in ("_events_file", "_log_file"):
            handle = getattr(self, handle_name, None)
            if handle is not None and not handle.closed:
                handle.close()

    def __enter__(self) -> "JobRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
