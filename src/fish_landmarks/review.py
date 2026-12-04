"""Two-stage review: stage-1 loading, selections, export and the local web GUI.

The workflow is::

    fish-landmarks predict INPUT --out DIR
    fish-landmarks review DIR          # local stdlib http.server app
    fish-landmarks export DIR

``review`` reads the stage-1 CSVs (plus ``stage1_frames.csv``) and queues only
the frames flagged by :mod:`fish_landmarks.ambiguity`.  Choices are written
incrementally to ``DIR/selections.csv`` with the contract schema::

    frame_key,picked_fish_id,excluded,status

``export`` writes one CSV per stage-1 input ``.lif`` under ``DIR/export/`` with
only the picked fish; reviewed exclusions and no-fish frames are skipped and
auto-accepted frames are marked ``selection_status=auto``.  An ambiguous frame
with no review decision is skipped (never silently auto-included).
"""

from __future__ import annotations

import csv
import io as _io
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import io as FIO
from .ambiguity import (
    FishPrediction,
    FramePrediction,
    frame_signals,
    load_prior,
    load_thresholds,
)

__all__ = [
    "ReviewError",
    "load_stage1",
    "read_selections",
    "write_selections",
    "build_queue",
    "prepare_auto_selections",
    "export_review_dir",
    "ReviewSession",
    "create_server",
    "run_review_server",
    "SELECTION_COLUMNS",
    "EXPORT_COLUMNS",
]

SELECTION_COLUMNS = ["frame_key", "picked_fish_id", "excluded", "status"]
EXPORT_COLUMNS = list(FIO.COLUMNS) + ["selection_status"]
RESERVED_CSV = {"selections.csv", FIO.MANIFEST_NAME, "review_summary.csv"}
PALETTE = [
    (0, 255, 0), (0, 190, 255), (255, 200, 0), (255, 90, 220),
    (160, 255, 90), (255, 140, 40), (80, 160, 255), (230, 230, 90),
    (200, 120, 255), (120, 255, 220),
]


class ReviewError(RuntimeError):
    """Invalid stage-1 directory, selection or export condition."""


# --------------------------------------------------------------------------- #
# Stage-1 loading
# --------------------------------------------------------------------------- #
def _read_csv(path: str) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _stage1_csvs(directory: str) -> list[str]:
    if not os.path.isdir(directory):
        raise ReviewError(f"stage-1 directory not found: {directory}")
    paths = []
    for name in sorted(os.listdir(directory)):
        lower = name.lower()
        if not lower.endswith(".csv") or name in RESERVED_CSV:
            continue
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            paths.append(path)
    return paths


def _parse_bool(text) -> bool:
    return str(text).strip().lower() in {"1", "true", "yes", "y"}


def _frame_from_rows(key: str, rows: list[dict], meta: dict | None) -> FramePrediction:
    first = rows[0]
    source = first.get("source_lif") or key.rsplit("#", 1)[0]
    frame_name = first.get("frame_name", "") or (meta or {}).get("frame_name", "")
    view = first.get("view", "") or (meta or {}).get("view", "")
    if not view and frame_name:
        view = FIO.infer_view(frame_name)
    meta = meta or {}
    status = meta.get("status", "ok") or "ok"

    grouped: dict[int, list[dict]] = {}
    for row in rows:
        try:
            fish_id = int(row["fish_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ReviewError(
                f"{key}: invalid fish_id in stage-1 row: {row!r}") from exc
        grouped.setdefault(fish_id, []).append(row)

    fish: list[FishPrediction] = []
    for fish_id, group in grouped.items():
        group.sort(key=lambda r: int(r["landmark_index"]))
        try:
            points = np.array(
                [(float(r["x"]), float(r["y"])) for r in group], dtype=np.float64)
            confidence = np.array(
                [float(r.get("confidence") or 0.0) for r in group], dtype=np.float64)
            box = (float(group[0]["fish_x0"]), float(group[0]["fish_y0"]),
                   float(group[0]["fish_x1"]), float(group[0]["fish_y1"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ReviewError(f"{key}: invalid stage-1 fish row: {exc}") from exc
        mean_conf = float(np.mean(confidence)) if len(confidence) else 0.0
        if "fish_score" in group[0] and group[0].get("fish_score", "") != "":
            fish_score = float(group[0]["fish_score"])
        else:
            # Backwards compatible with ticket-38 CSVs: rank by mean confidence.
            fish_score = mean_conf
        fish.append(FishPrediction(
            fish_id=fish_id, box=box, points=points,
            confidence=confidence, fish_score=fish_score,
        ))
    fish.sort(key=lambda item: item.combined_score, reverse=True)

    if not fish and status == "ok":
        status = "no_fish"
    return FramePrediction(
        frame_key=key,
        source_lif=source,
        frame_name=frame_name,
        view=view,
        fish=fish,
        status=status,
        projection=(meta.get("projection") or None),
        flip_x=_parse_bool(meta.get("flip_x", False)),
    )


def load_stage1(directory: str) -> dict[str, FramePrediction]:
    """Load all stage-1 CSVs (and the frame manifest) in ``directory``."""
    directory = os.path.abspath(directory)
    csvs = _stage1_csvs(directory)
    if not csvs:
        raise ReviewError(
            f"no stage-1 CSV found in {directory}; run `fish-landmarks predict` first")
    manifest = FIO.read_frame_manifest(directory)
    bad_coords = [key for key, meta in manifest.items()
                  if (meta.get("coord_frame") or "pixels") != "pixels"]
    if bad_coords:
        raise ReviewError(
            "review/export need input-image pixel coordinates, but "
            f"{len(bad_coords)} frame(s) were predicted with --coord-frame "
            "training (e.g. "
            f"{bad_coords[0]}); re-run predict without --coord-frame")
    grouped: dict[str, list[dict]] = {}
    for path in csvs:
        for row in _read_csv(path):
            key = row.get("frame_key") or row.get("label")
            if not key:
                raise ReviewError(f"{path}: row has no frame_key/label: {row!r}")
            grouped.setdefault(key, []).append(row)

    frames: dict[str, FramePrediction] = {}
    for key, rows in grouped.items():
        frames[key] = _frame_from_rows(key, rows, manifest.get(key))
    for key, meta in manifest.items():
        if key in frames:
            continue
        status = meta.get("status", "ok") or "ok"
        if status == "failed":
            continue
        frames[key] = FramePrediction(
            frame_key=key,
            source_lif=meta.get("source_lif", "") or key.rsplit("#", 1)[0],
            frame_name=meta.get("frame_name", ""),
            view=meta.get("view", ""),
            fish=[],
            status=status or "no_fish",
            projection=meta.get("projection") or None,
            flip_x=_parse_bool(meta.get("flip_x", False)),
        )
    if not frames:
        raise ReviewError(f"stage-1 directory has no usable frames: {directory}")
    return frames


# --------------------------------------------------------------------------- #
# Selections
# --------------------------------------------------------------------------- #
def read_selections(path: str) -> dict[str, dict]:
    """Read ``selections.csv`` into ``{frame_key: {picked_fish_id, excluded, status}}``."""
    if not os.path.exists(path):
        return {}
    out: dict[str, dict] = {}
    for row in _read_csv(path):
        key = row.get("frame_key", "")
        if not key:
            continue
        picked = row.get("picked_fish_id", "")
        try:
            picked_id = int(picked) if str(picked).strip() != "" else None
        except ValueError:
            picked_id = None
        status = (row.get("status") or "reviewed").strip()
        out[key] = {
            "picked_fish_id": picked_id,
            "excluded": _parse_bool(row.get("excluded", False)),
            "status": status,
        }
    return out


def write_selections(path: str, selections: dict[str, dict]) -> None:
    """Atomically write selections sorted by ``frame_key``."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SELECTION_COLUMNS)
        writer.writeheader()
        for key in sorted(selections):
            item = selections[key]
            picked = item.get("picked_fish_id")
            writer.writerow({
                "frame_key": key,
                "picked_fish_id": "" if picked is None else int(picked),
                "excluded": "1" if item.get("excluded") else "0",
                "status": item.get("status", "reviewed"),
            })
    os.replace(tmp, path)


def _set_selection(selections: dict[str, dict], frame_key: str,
                   picked_fish_id: int | None, excluded: bool,
                   status: str = "reviewed") -> None:
    selections[frame_key] = {
        "picked_fish_id": None if excluded else picked_fish_id,
        "excluded": bool(excluded),
        "status": status,
    }


def _selections_path(directory: str, path: str | None) -> str:
    return os.path.abspath(path) if path else os.path.join(
        os.path.abspath(directory), "selections.csv")


# --------------------------------------------------------------------------- #
# Queue and auto-accept bookkeeping
# --------------------------------------------------------------------------- #
def build_queue(frames: dict[str, FramePrediction], thresholds: dict,
                review_all: bool = False,
                selections: dict[str, dict] | None = None) -> list[dict]:
    """Return the review queue (ambiguous frames by default), risk-sorted."""
    selections = selections or {}
    prior = load_prior()
    queue = []
    for key in sorted(frames):
        frame = frames[key]
        if frame.status == "failed":
            continue
        signals = frame_signals(frame, thresholds, prior=prior)
        ambiguous = (not frame.fish) or (
            float(signals["risk"]) >= float(thresholds.get("threshold", 0.5)))
        if not review_all and not ambiguous:
            continue
        selected = selections.get(key)
        preselected = None
        if selected and not selected.get("excluded"):
            picked = selected.get("picked_fish_id")
            if picked is not None and any(f.fish_id == picked for f in frame.fish):
                preselected = picked
        if preselected is None and frame.fish:
            preselected = frame.fish[0].fish_id
        reviewed = bool(selected and selected.get("status") == "reviewed")
        queue.append({
            "frame_key": key,
            "frame_name": frame.frame_name,
            "view": frame.view,
            "source_lif": frame.source_lif,
            "status": frame.status,
            "n_fish": len(frame.fish),
            "risk": float(signals["risk"]),
            "reasons": list(signals.get("reasons", [])),
            "ambiguous": bool(ambiguous),
            "preselected_fish_id": preselected,
            "reviewed": reviewed,
        })
    queue.sort(key=lambda item: (-item["risk"], item["frame_key"]))
    return queue


def prepare_auto_selections(directory: str, frames: dict[str, FramePrediction],
                            thresholds: dict, path: str,
                            review_all: bool = False) -> dict[str, dict]:
    """Persist ``status=auto`` rows for frames the pipeline auto-accepts."""
    selections = read_selections(path)
    prior = load_prior()
    changed = False
    for key, frame in frames.items():
        if key in selections or frame.status == "failed":
            continue
        if not frame.fish:
            continue
        ambiguous = (float(frame_signals(frame, thresholds, prior=prior)["risk"])
                     >= float(thresholds.get("threshold", 0.5)))
        if review_all or ambiguous:
            continue
        _set_selection(selections, key, frame.fish[0].fish_id, False, "auto")
        changed = True
    if changed:
        write_selections(path, selections)
    return selections


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def _export_rows(frame: FramePrediction, fish: FishPrediction,
                 status: str) -> list[dict]:
    rows = []
    for index, ((x, y), conf) in enumerate(zip(fish.points, fish.confidence)):
        rows.append({
            "label": frame.frame_key,
            "frame_key": frame.frame_key,
            "source_lif": frame.source_lif,
            "frame_name": frame.frame_name,
            "view": frame.view,
            "fish_id": fish.fish_id,
            "fish_score": f"{float(fish.fish_score):.6f}",
            "fish_x0": f"{float(fish.box[0]):.6f}",
            "fish_y0": f"{float(fish.box[1]):.6f}",
            "fish_x1": f"{float(fish.box[2]):.6f}",
            "fish_y1": f"{float(fish.box[3]):.6f}",
            "landmark_index": index,
            "x": f"{float(x):.6f}",
            "y": f"{float(y):.6f}",
            "confidence": f"{float(conf):.6f}",
            "selection_status": status,
        })
    return rows


def export_review_dir(directory: str, out_dir: str | None = None,
                      thresholds_path: str | None = None,
                      selections_path: str | None = None,
                      overwrite: bool = False, strict: bool = False) -> dict:
    """Write final one-fish-per-frame CSVs from stage 1 + selections."""
    directory = os.path.abspath(directory)
    frames = load_stage1(directory)
    thresholds = load_thresholds(thresholds_path)
    selections = read_selections(_selections_path(directory, selections_path))
    prior = load_prior()
    out_dir = os.path.abspath(out_dir or os.path.join(directory, "export"))
    os.makedirs(out_dir, exist_ok=True)

    # Collision check on the per-LIF output names.
    targets: dict[str, list[FramePrediction]] = {}
    for key in sorted(frames):
        frame = frames[key]
        stem = os.path.splitext(os.path.basename(frame.source_lif))[0] or "frames"
        targets.setdefault(stem, []).append(frame)
    existing = [os.path.join(out_dir, f"{stem}.csv") for stem in targets
                if os.path.exists(os.path.join(out_dir, f"{stem}.csv"))]
    if existing and not overwrite:
        raise ReviewError(
            f"{len(existing)} export CSV(s) already exist (e.g. {existing[0]}); "
            "pass --overwrite to replace them")

    summary = {
        "out_dir": out_dir,
        "frames_written": 0,
        "rows_written": 0,
        "auto_frames": 0,
        "reviewed_frames": 0,
        "excluded_frames": 0,
        "no_fish_frames": 0,
        "failed_frames": 0,
        "pending_ambiguous": 0,
        "strict_failed": False,
        "sources": {},
    }
    for stem, source_frames in sorted(targets.items()):
        rows: list[dict] = []
        for frame in source_frames:
            if frame.status == "failed":
                summary["failed_frames"] += 1
                continue
            if not frame.fish or frame.status == "no_fish":
                summary["no_fish_frames"] += 1
                continue
            selected = selections.get(frame.frame_key)
            if selected and selected.get("excluded"):
                summary["excluded_frames"] += 1
                continue
            if selected and selected.get("picked_fish_id") is not None:
                fish = next(
                    (f for f in frame.fish
                     if f.fish_id == selected["picked_fish_id"]), None)
                if fish is None:
                    raise ReviewError(
                        f"{frame.frame_key}: selections.csv picked fish "
                        f"{selected['picked_fish_id']} but stage 1 has "
                        f"{[f.fish_id for f in frame.fish]}")
                status = selected.get("status") or "reviewed"
                if status == "auto":
                    summary["auto_frames"] += 1
                else:
                    summary["reviewed_frames"] += 1
            else:
                signals = frame_signals(frame, thresholds, prior=prior)
                ambiguous = (float(signals["risk"])
                             >= float(thresholds.get("threshold", 0.5)))
                if ambiguous:
                    # Never silently include an unselected ambiguous fish.
                    summary["pending_ambiguous"] += 1
                    if strict:
                        summary["strict_failed"] = True
                    continue
                fish = frame.fish[0]
                status = "auto"
                summary["auto_frames"] += 1
            frame_rows = _export_rows(frame, fish, status)
            rows.extend(frame_rows)
            summary["frames_written"] += 1
            summary["rows_written"] += len(frame_rows)
        path = os.path.join(out_dir, f"{stem}.csv")
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=EXPORT_COLUMNS,
                                    extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row[name] for name in EXPORT_COLUMNS})
        os.replace(tmp, path)
        summary["sources"][stem] = len(rows)
    with open(os.path.join(out_dir, "export_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _resolve_source(source_lif: str, directory: str) -> str:
    if os.path.isabs(source_lif) and os.path.exists(source_lif):
        return source_lif
    if os.path.exists(source_lif):
        return source_lif
    probe = os.path.abspath(directory)
    while True:
        candidate = os.path.join(probe, source_lif)
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return source_lif


def _placeholder_image(message: str) -> bytes:
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (900, 360), (28, 30, 36))
    draw = ImageDraw.Draw(image)
    draw.multiline_text((30, 40), message, fill=(240, 240, 240), spacing=8)
    buf = _io.BytesIO()
    image.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def render_frame(frame: FramePrediction, fish_id: int | None,
                 image_loader, directory: str, max_width: int = 1500) -> bytes:
    """Render the full frame with numbered fish boxes and selected landmarks."""
    try:
        rgb = image_loader(
            _resolve_source(frame.source_lif, directory), frame.frame_name,
            projection=frame.projection, flip_x=frame.flip_x)
    except Exception as exc:  # noqa: BLE001 - show the reviewer a usable page
        return _placeholder_image(
            f"{frame.frame_key}\n\nCould not load the source frame:\n{exc}")
    from PIL import Image, ImageDraw

    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    if image.width > max_width:
        height = int(round(image.height * max_width / image.width))
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    scale = image.width / max(float(np.asarray(rgb).shape[1]), 1.0)
    draw = ImageDraw.Draw(image)
    selected = None
    for index, fish in enumerate(frame.fish):
        if fish.fish_id == fish_id:
            selected = fish
        color = PALETTE[index % len(PALETTE)]
        x0, y0, x1, y1 = (float(v) * scale for v in fish.box)
        width = 5 if fish.fish_id == fish_id else 3
        draw.rectangle([x0, y0, x1, y1], outline=color, width=width)
        label = str(fish.fish_id)
        tx, ty = max(2, int(x0) + 4), max(2, int(y0) + 2)
        bbox = draw.textbbox((tx, ty), label)
        draw.rectangle([bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1],
                       fill=(0, 0, 0))
        draw.text((tx, ty), label, fill=color)
    if selected is not None:
        for x, y in selected.points:
            px, py = float(x) * scale, float(y) * scale
            draw.ellipse([px - 5, py - 5, px + 5, py + 5],
                         fill=(255, 40, 40), outline=(255, 255, 255), width=2)
    title = f"{frame.frame_name or frame.frame_key}  [{frame.view or '?'}]"
    if selected is not None:
        title += f"  fish {selected.fish_id}  score {selected.combined_score:.2f}"
    draw.rectangle([0, 0, image.width, 26], fill=(0, 0, 0))
    draw.text((8, 5), title, fill=(255, 255, 255))
    if not frame.fish:
        draw.text((16, 40), "No fish detected in this frame", fill=(255, 90, 90))
    buf = _io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Web session / server
# --------------------------------------------------------------------------- #
class ReviewSession:
    """Mutable review state shared by HTTP request handlers."""

    def __init__(self, directory: str, thresholds_path: str | None = None,
                 selections_path: str | None = None, review_all: bool = False,
                 image_loader=None):
        self.directory = os.path.abspath(directory)
        self.frames = load_stage1(self.directory)
        self.thresholds = load_thresholds(thresholds_path)
        self.prior = load_prior()
        self.selections_path = _selections_path(self.directory, selections_path)
        self.review_all = review_all
        self.image_loader = image_loader or _default_image_loader
        self.lock = threading.RLock()
        self.httpd: ThreadingHTTPServer | None = None
        self.stopped = False
        self._render_cache: dict[tuple[str, int | None], bytes] = {}
        self.selections = prepare_auto_selections(
            self.directory, self.frames, self.thresholds,
            self.selections_path, review_all=review_all)
        self.queue = build_queue(
            self.frames, self.thresholds, review_all=review_all,
            selections=self.selections)
        if not self.queue:
            raise ReviewError(
                "no frames to review (the ambiguity flag selected none); "
                "pass --all to review every frame")

    # -- payloads -------------------------------------------------------- #
    def progress(self) -> dict:
        reviewed = sum(1 for item in self.queue if item["reviewed"])
        return {"reviewed": reviewed, "total": len(self.queue),
                "remaining": len(self.queue) - reviewed}

    def queue_payload(self) -> dict:
        with self.lock:
            self.queue = build_queue(
                self.frames, self.thresholds, review_all=self.review_all,
                selections=self.selections)
            return {
                "items": self.queue,
                "progress": self.progress(),
                "thresholds": {
                    "threshold": self.thresholds.get("threshold"),
                    "calibration": self.thresholds.get("calibration", {}),
                },
            }

    def frame_payload(self, key: str) -> dict:
        frame = self.frames.get(key)
        if frame is None:
            raise KeyError(key)
        selected = self.selections.get(key)
        excluded = bool(selected and selected.get("excluded"))
        status = (selected or {}).get("status", "")
        selected_id = None
        if selected and not excluded:
            selected_id = selected.get("picked_fish_id")
        if selected_id is None and frame.fish and not excluded:
            selected_id = frame.fish[0].fish_id
        fish_payload = []
        for fish in frame.fish:
            fish_payload.append({
                "fish_id": fish.fish_id,
                "box": [float(v) for v in fish.box],
                "fish_score": float(fish.fish_score),
                "mean_confidence": float(fish.mean_confidence),
                "combined_score": float(fish.combined_score),
            })
        signals = frame_signals(frame, self.thresholds, prior=self.prior)
        return {
            "frame_key": frame.frame_key,
            "frame_name": frame.frame_name,
            "source_lif": frame.source_lif,
            "view": frame.view,
            "status": frame.status,
            "n_fish": len(frame.fish),
            "fish": fish_payload,
            "selected_fish_id": selected_id,
            "selection_status": status,
            "excluded": excluded,
            "risk": float(signals["risk"]),
            "reasons": list(signals.get("reasons", [])),
            "image_url": f"/image?key={_quote(key)}&fish={selected_id or ''}",
        }

    def select(self, key: str, picked_fish_id: int | None,
               excluded: bool) -> dict:
        frame = self.frames.get(key)
        if frame is None:
            raise KeyError(key)
        if not excluded:
            if picked_fish_id is None:
                raise ValueError("pick a fish or mark the frame excluded")
            if not any(f.fish_id == int(picked_fish_id) for f in frame.fish):
                raise ValueError(
                    f"fish_id {picked_fish_id} is not in frame {key}")
            picked_fish_id = int(picked_fish_id)
        with self.lock:
            _set_selection(self.selections, key, picked_fish_id,
                           excluded, "reviewed")
            write_selections(self.selections_path, self.selections)
            self.queue = build_queue(
                self.frames, self.thresholds, review_all=self.review_all,
                selections=self.selections)
            return {"ok": True, "progress": self.progress()}

    def render(self, key: str, fish_id: int | None) -> bytes:
        frame = self.frames.get(key)
        if frame is None:
            raise KeyError(key)
        if fish_id is not None and not any(f.fish_id == fish_id for f in frame.fish):
            fish_id = None
        cache_key = (key, fish_id)
        with self.lock:
            if cache_key in self._render_cache:
                return self._render_cache[cache_key]
        data = render_frame(frame, fish_id, self.image_loader,
                            self.directory)
        with self.lock:
            if len(self._render_cache) > 64:
                self._render_cache.clear()
            self._render_cache[cache_key] = data
        return data

    def request_quit(self) -> None:
        self.stopped = True

        def _stop():
            time.sleep(0.15)
            if self.httpd is not None:
                self.httpd.shutdown()
        threading.Thread(target=_stop, daemon=True).start()


def _default_image_loader(source_lif, frame_name, projection=None, flip_x=False):
    from .loader import load_frame_rgb
    return load_frame_rgb(source_lif, frame_name,
                          projection=projection or None, flip_x=flip_x)


def _quote(text: str) -> str:
    from urllib.parse import quote
    return quote(text, safe="")


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>fish-landmarks review</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #14161c; color: #e8eaf0;
         font: 14px/1.4 system-ui, sans-serif; }
  header { padding: 10px 16px; background: #1d2029; display: flex;
           gap: 18px; align-items: baseline; flex-wrap: wrap;
           border-bottom: 1px solid #343948; position: sticky; top: 0; z-index: 5; }
  h1 { font-size: 16px; margin: 0; font-weight: 650; }
  .muted { color: #9aa3b5; }
  .grow { flex: 1; }
  main { padding: 14px 16px 80px; }
  #stage { position: relative; display: inline-block; max-width: 100%; }
  #frame { max-width: 100%; border: 1px solid #343948; border-radius: 4px;
           display: block; cursor: crosshair; }
  #fishbar { display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0; }
  button.fish { background: #262b36; color: #e8eaf0; border: 1px solid #3a4152;
                border-radius: 6px; padding: 7px 10px; cursor: pointer;
                font: inherit; }
  button.fish.sel { background: #2d5e33; border-color: #7fe28a; }
  button.fish small { color: #9aa3b5; margin-left: 6px; }
  .controls { color: #9aa3b5; margin: 8px 0 14px; }
  kbd { background: #262b36; border: 1px solid #3a4152; border-radius: 4px;
        padding: 1px 5px; color: #e8eaf0; }
  #status { min-height: 20px; margin: 8px 0; color: #ffd479; }
  footer { position: fixed; bottom: 0; left: 0; right: 0; padding: 9px 16px;
           background: #1d2029; border-top: 1px solid #343948; color: #9aa3b5;
           display: flex; gap: 18px; }
</style>
</head>
<body>
<header>
  <h1>fish-landmarks review</h1>
  <span id="title" class="muted"></span>
  <span class="grow"></span>
  <span id="progress" class="muted"></span>
</header>
<main>
  <div id="stage"><img id="frame" alt="frame"></div>
  <div id="fishbar"></div>
  <div class="controls">
    <kbd>1</kbd>..<kbd>9</kbd>/<kbd>0</kbd> pick fish &nbsp;
    <kbd>&larr;</kbd><kbd>&rarr;</kbd> navigate &nbsp;
    <kbd>Enter</kbd> accept &nbsp; <kbd>X</kbd> exclude &nbsp;
    <kbd>S</kbd> save &amp; quit &nbsp; (or click a box)
  </div>
  <div id="status"></div>
</main>
<footer>
  <span id="fmeta"></span>
  <span class="grow"></span>
  <span id="reasons"></span>
</footer>
<script>
const state = { queue: [], idx: 0, frame: null, selected: null,
                local: {}, saved: {} };

function setStatus(text, isError) {
  const el = document.getElementById('status');
  el.textContent = text || '';
  el.style.color = isError ? '#ff8080' : '#ffd479';
}
async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(await r.text());
  return await r.json();
}
function currentItem() { return state.queue[state.idx]; }
function updateProgress(p) {
  if (p) document.getElementById('progress').textContent =
    `reviewed ${p.reviewed} / ${p.total} (${p.remaining} remaining)`;
}
async function loadQueue() {
  const data = await getJSON('/api/queue');
  state.queue = data.items;
  updateProgress(data.progress);
  let first = state.queue.findIndex(x => !x.reviewed);
  state.idx = first >= 0 ? first : 0;
  if (!state.queue.length) {
    setStatus('Nothing to review. You can close this tab.');
    return;
  }
  await loadFrame(state.queue[state.idx].frame_key);
}
async function loadFrame(key) {
  state.frame = await getJSON('/api/frame?key=' + encodeURIComponent(key));
  const local = state.local[key];
  state.selected = local !== undefined ? local : state.frame.selected_fish_id;
  const item = currentItem();
  document.getElementById('title').textContent =
    (state.frame.frame_name || key) + '  [' + (state.frame.view || '?') + ']';
  document.getElementById('fmeta').textContent =
    `${state.idx + 1} / ${state.queue.length}  ·  ${state.frame.n_fish} fish  ·  ambiguity risk ${state.frame.risk.toFixed(2)}`;
  document.getElementById('reasons').textContent =
    state.frame.reasons && state.frame.reasons.length
      ? 'flags: ' + state.frame.reasons.join(', ') : '';
  renderButtons();
  refreshImage();
  if (state.frame.excluded)
    setStatus('This frame is excluded. Pick a fish to re-include it.');
  else if (item && item.reviewed)
    setStatus('This frame was already reviewed.');
  else
    setStatus(state.frame.n_fish ? 'Pick a fish, then Enter to accept.' :
      'No fish detected. Press X to exclude this frame.');
}
function renderButtons() {
  const bar = document.getElementById('fishbar');
  bar.textContent = '';
  const key = state.frame.frame_key;
  for (const fish of state.frame.fish) {
    const b = document.createElement('button');
    b.className = 'fish' + (fish.fish_id === state.selected ? ' sel' : '');
    b.innerHTML = `fish ${fish.fish_id}<small>${fish.combined_score.toFixed(2)}</small>`;
    b.onclick = () => pick(fish.fish_id);
    bar.appendChild(b);
  }
  if (!state.frame.fish.length) {
    const span = document.createElement('span');
    span.className = 'muted';
    span.textContent = 'no detected fish';
    bar.appendChild(span);
  }
}
function refreshImage() {
  const key = state.frame.frame_key;
  const fish = state.selected === null ? '' : state.selected;
  document.getElementById('frame').src =
    '/image?key=' + encodeURIComponent(key) + '&fish=' + fish + '&t=' + Date.now();
}
function pick(fishId) {
  if (!state.frame || !state.frame.fish.some(f => f.fish_id === fishId)) return;
  state.selected = fishId;
  state.local[state.frame.frame_key] = fishId;
  renderButtons();
  refreshImage();
  setStatus('selected fish ' + fishId + ' — Enter to accept');
}
function advance() {
  if (state.idx < state.queue.length - 1) {
    state.idx += 1;
  } else {
    const next = state.queue.findIndex(x => !x.reviewed);
    if (next >= 0) state.idx = next;
  }
  loadFrame(currentItem().frame_key);
}
async function persist(excluded) {
  if (!state.frame) return true;
  const key = state.frame.frame_key;
  let picked = excluded ? null : state.selected;
  if (!excluded && picked === null) {
    if (!state.frame.fish.length) { excluded = true; }
    else { setStatus('Pick a fish first.', true); return false; }
  }
  const data = await getJSON('/api/select', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({frame_key: key, picked_fish_id: picked,
                          excluded: !!excluded})
  });
  state.saved[key] = true;
  state.local[key] = excluded ? null : picked;
  const item = state.queue.find(x => x.frame_key === key);
  if (item) item.reviewed = true;
  updateProgress(data.progress);
  return true;
}
async function save(excluded) {
  try {
    const ok = await persist(excluded);
    if (!ok) return;
    setStatus(excluded ? 'Excluded.' : 'Accepted.');
    setTimeout(advance, 150);
  } catch (err) {
    setStatus('Save failed: ' + err.message, true);
  }
}
async function saveQuit() {
  try {
    if (state.frame) await persist(!state.frame.fish.length && state.selected === null);
  } catch (err) {
    setStatus('Save failed: ' + err.message, true);
    return;
  }
  setStatus('Saved. Stopping the review server.');
  try { await fetch('/api/quit', {method: 'POST'}); } catch (e) {}
}
document.getElementById('frame').addEventListener('click', ev => {
  if (!state.frame) return;
  const img = ev.currentTarget;
  const rect = img.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * img.naturalWidth / rect.width;
  const y = (ev.clientY - rect.top) * img.naturalHeight / rect.height;
  let best = null, bestArea = Infinity;
  for (const fish of state.frame.fish) {
    const [x0, y0, x1, y1] = fish.box;
    if (x >= x0 && x <= x1 && y >= y0 && y <= y1) {
      const area = (x1 - x0) * (y1 - y0);
      if (area < bestArea) { best = fish.fish_id; bestArea = area; }
    }
  }
  if (best !== null) pick(best);
});
document.addEventListener('keydown', ev => {
  if (ev.target && /input|textarea|select/i.test(ev.target.tagName)) return;
  const k = ev.key;
  if (k === 'ArrowRight') { ev.preventDefault(); advance(); }
  else if (k === 'ArrowLeft') {
    ev.preventDefault();
    if (state.idx > 0) { state.idx -= 1; loadFrame(currentItem().frame_key); }
  }
  else if (k === 'Enter') { ev.preventDefault(); save(false); }
  else if (k === 'x' || k === 'X') { ev.preventDefault(); save(true); }
  else if (k === 's' || k === 'S') { ev.preventDefault(); saveQuit(); }
  else if (/^[0-9]$/.test(k)) {
    const id = k === '0' ? 10 : parseInt(k, 10);
    pick(id);
  }
});
loadQueue().catch(err => setStatus('Load failed: ' + err.message, true));
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "fish-landmarks-review/1.0"

    @property
    def session(self) -> ReviewSession:
        return self.server.session  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):  # noqa: A003 - stdlib signature
        # Keep the terminal readable during review.
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, code: int = 200) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):  # noqa: N802 - stdlib signature
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                self._send(200, _HTML.encode("utf-8"),
                           "text/html; charset=utf-8")
            elif parsed.path == "/api/health":
                self._json({"ok": True})
            elif parsed.path == "/api/queue":
                self._json(self.session.queue_payload())
            elif parsed.path == "/api/progress":
                self._json(self.session.progress())
            elif parsed.path == "/api/frame":
                key = (query.get("key") or [""])[0]
                self._json(self.session.frame_payload(key))
            elif parsed.path == "/image":
                key = (query.get("key") or [""])[0]
                raw = (query.get("fish") or [""])[0]
                fish_id = int(raw) if raw not in ("", "None") else None
                data = self.session.render(key, fish_id)
                self._send(200, data, "image/jpeg")
            else:
                self._json({"error": "not found"}, 404)
        except KeyError as exc:
            self._json({"error": f"unknown frame: {exc}"}, 404)
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001 - keep the page responsive
            self._json({"error": str(exc)}, 500)

    def do_POST(self):  # noqa: N802 - stdlib signature
        parsed = urlparse(self.path)
        if parsed.path == "/api/quit":
            self._json({"ok": True, "stopping": True})
            self.session.request_quit()
            return
        if parsed.path != "/api/select":
            self._json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("invalid request body length")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            key = payload["frame_key"]
            picked = payload.get("picked_fish_id")
            picked = int(picked) if picked not in (None, "") else None
            result = self.session.select(key, picked,
                                         bool(payload.get("excluded", False)))
            self._json(result)
        except KeyError as exc:
            self._json({"error": f"missing field: {exc}"}, 400)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc)}, 500)


def create_server(directory: str, host: str = "127.0.0.1", port: int = 0,
                  thresholds_path: str | None = None,
                  selections_path: str | None = None,
                  review_all: bool = False,
                  image_loader=None) -> tuple[ThreadingHTTPServer, ReviewSession]:
    """Create (but do not start) the review HTTP server."""
    session = ReviewSession(
        directory, thresholds_path=thresholds_path,
        selections_path=selections_path, review_all=review_all,
        image_loader=image_loader)
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.session = session  # type: ignore[attr-defined]
    session.httpd = httpd
    return httpd, session


def run_review_server(directory: str, host: str = "127.0.0.1",
                      port: int = 8000, open_browser: bool = True,
                      review_all: bool = False,
                      thresholds_path: str | None = None,
                      selections_path: str | None = None,
                      image_loader=None) -> int:
    """Run the review app until the browser sends S/save-quit or Ctrl-C."""
    httpd, session = create_server(
        directory, host=host, port=port,
        thresholds_path=thresholds_path,
        selections_path=selections_path, review_all=review_all,
        image_loader=image_loader)
    url = f"http://{host}:{httpd.server_port}/"
    print(f"fish-landmarks review: {url}", flush=True)
    print(f"  frames: {len(session.queue)} queued "
          f"({session.progress()['reviewed']} already reviewed)", flush=True)
    print(f"  selections: {session.selections_path}", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001 - headless SSH sessions
            pass
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    print("fish-landmarks review: stopped", flush=True)
    return 0
