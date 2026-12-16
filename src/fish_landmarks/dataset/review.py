"""Local dataset review web app (schema v2).

The app is a thin stdlib HTTP surface over the dataset directory.  It only
serves stored review state: findings are diagnostic context, the queue is the
frames with unchecked ``needs_review`` findings (auto-excluded frames appended
only when opened with ``--show-excluded``), and the frame-level actions keep
review state in ``review.csv``: mark checked, toggle exclusion, and mark
vertical/horizontal mirror axes for a later ``dataset repair``.
"""

from __future__ import annotations

import io
import json
import math
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

import numpy as np

from .exclusions import (
    ExcludeRefusedError,
    IncludeRefusedError,
    exclude_frames,
    include_frames,
)
from .mirror import MIRROR_SOURCE
from .primitives import HORIZONTAL_MIRROR_TOKENS, VERTICAL_MIRROR_TOKENS
from .review_state import (
    applied_mirror_axes,
    frame_auto_excluded,
    is_checked,
    MIRROR_AXIS_HORIZONTAL,
    MIRROR_AXIS_VERTICAL,
    normalize_mirror_axis,
    pending_review_frames,
    review_counts,
    review_state,
    set_checked,
    set_mirror_flag,
)
from .store import DatasetError, DatasetStore, truthy

__all__ = [
    "DatasetReviewSession",
    "create_dataset_review_server",
    "run_dataset_review",
    "render_dataset_frame",
    "ReviewError",
]

PALETTE = [
    (60, 230, 100),
    (255, 170, 50),
    (80, 180, 255),
    (255, 90, 220),
    (230, 230, 90),
]


class ReviewError(DatasetError):
    """The dataset review app cannot serve the requested state."""


def _as_float(value) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return math.nan


def _as_int(value, default: int = 0) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        try:
            return int(float(str(value)))
        except (TypeError, ValueError):
            return default


def _query_bool(value) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes", "y"}


def _default_image_loader(source_lif, frame_name, projection=None, flip_x=False):
    from ..loader import load_frame_rgb

    return load_frame_rgb(
        source_lif,
        frame_name,
        projection=projection or None,
        flip_x=flip_x,
    )


def _evidence(row: dict) -> dict:
    try:
        payload = json.loads(row.get("evidence") or "{}")
    except (TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _frame_points(store: DatasetStore, frame_key: str) -> list[dict]:
    points: list[dict] = []
    for row in store.landmarks:
        if row.get("frame_key") != frame_key:
            continue
        x = _as_float(row.get("x"))
        y = _as_float(row.get("y"))
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        points.append(
            {
                "landmark_index": _as_int(row.get("landmark_index")),
                "x": x,
                "y": y,
                "status": row.get("status", ""),
                "mirrored_vertical": truthy(row.get("mirrored_vertical")),
                "mirrored_horizontal": truthy(row.get("mirrored_horizontal")),
            }
        )
    points.sort(key=lambda item: item["landmark_index"])
    return points


def _bbox(points: list[dict], frame: dict) -> list[float]:
    if points:
        xs = [point["x"] for point in points]
        ys = [point["y"] for point in points]
        return [min(xs), min(ys), max(xs), max(ys)]
    width = _as_float(frame.get("width"))
    height = _as_float(frame.get("height"))
    if math.isfinite(width) and math.isfinite(height):
        return [0.0, 0.0, width, height]
    return []


def _placeholder(message: str, title: str = "") -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (960, 360), (28, 30, 36))
    draw = ImageDraw.Draw(image)
    if title:
        draw.text((24, 18), title, fill=(220, 225, 235))
    draw.multiline_text((24, 56), message, fill=(240, 240, 240), spacing=6)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


def render_dataset_frame(
    store: DatasetStore,
    frame_key: str,
    *,
    mirror: bool = False,
    horizontal_mirror: bool = False,
    image_loader=None,
    max_width: int = 1600,
) -> bytes:
    """Render one frame with numbered stored landmarks, bbox and a state band."""
    frame = store.frames.get(frame_key)
    if frame is None:
        raise KeyError(frame_key)
    title = frame.get("frame_name") or frame_key
    loader = image_loader or _default_image_loader
    try:
        rgb = loader(
            frame.get("source_lif", ""),
            frame.get("frame_name", ""),
            projection=frame.get("projection") or None,
            flip_x=truthy(frame.get("flip_x")),
        )
    except Exception as exc:  # noqa: BLE001 - show a usable page to the reviewer
        return _placeholder(
            f"{frame_key}\n\nCould not load the source frame:\n"
            f"{type(exc).__name__}: {exc}",
            title=title,
        )
    if rgb is None:
        return _placeholder(f"{frame_key}\n\nImage loader returned no image", title)
    array = np.asarray(rgb)
    if array.ndim < 2 or array.shape[0] <= 0 or array.shape[1] <= 0:
        return _placeholder(f"{frame_key}\n\nInvalid image shape", title)

    from PIL import Image, ImageDraw

    original_width = int(array.shape[1])
    original_height = int(array.shape[0])
    image = Image.fromarray(np.asarray(array, dtype=np.uint8)).convert("RGB")
    if image.width > max_width:
        height = max(1, int(round(image.height * max_width / image.width)))
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    scale = image.width / max(original_width, 1)
    draw = ImageDraw.Draw(image)

    points = _frame_points(store, frame_key)
    applied_axes = applied_mirror_axes(store, frame_key)
    preview_points: list[dict] = []
    for point in points:
        x = point["x"]
        y = point["y"]
        preview_points.append(
            {
                **point,
                "x": (original_width - x) if mirror else x,
                "y": (original_height - y) if horizontal_mirror else y,
            }
        )
    box = _bbox(preview_points, frame)
    if box:
        x0, y0, x1, y1 = (value * scale for value in box)
        draw.rectangle([x0, y0, x1, y1], outline=PALETTE[2], width=3)

    for point, target in zip(points, preview_points):
        px, py = target["x"] * scale, target["y"] * scale
        if mirror or horizontal_mirror:
            gx, gy = point["x"] * scale, point["y"] * scale
            draw.ellipse(
                [gx - 4, gy - 4, gx + 4, gy + 4],
                outline=(130, 130, 140),
                width=1,
            )
        color = PALETTE[1] if (mirror or horizontal_mirror) else PALETTE[0]
        draw.ellipse(
            [px - 5, py - 5, px + 5, py + 5],
            fill=color,
            outline=(255, 255, 255),
            width=1,
        )
        draw.text((px + 6, py - 6), str(point["landmark_index"]), fill=color)

    findings = [
        row
        for row in store.flags
        if row.get("frame_key") == frame_key and row.get("finding_id")
    ]
    findings.sort(key=lambda row: (row.get("code", ""), row.get("finding_id", "")))
    applied_vertical = MIRROR_AXIS_VERTICAL in applied_axes
    applied_horizontal = MIRROR_AXIS_HORIZONTAL in applied_axes
    state = review_state(store, frame_key)
    lines = [
        f"{title}  [{frame.get('view') or '?'}]  "
        f"vertical_preview={'1' if mirror else '0'} "
        f"horizontal_preview={'1' if horizontal_mirror else '0'} "
        f"mirror_vertical={'1' if truthy(state.get('mirror_vertical')) else '0'} "
        f"mirror_horizontal={'1' if truthy(state.get('mirror_horizontal')) else '0'} "
        f"applied_vertical={'1' if applied_vertical else '0'} "
        f"applied_horizontal={'1' if applied_horizontal else '0'}"
    ]
    if box:
        lines.append(
            "bbox: "
            + ", ".join(f"{value:.1f}" for value in box)
            + f"   GT landmarks: {len(points)}"
        )
    for row in findings[:6]:
        lines.append(
            f"{row.get('code', '')}={row.get('value', '')} "
            f"thr={row.get('threshold', '')} "
            f"src={row.get('source', '')} "
            f"review={'1' if truthy(row.get('needs_review')) else '0'}"
        )
    if len(findings) > 6:
        lines.append(f"... {len(findings) - 6} more finding(s)")
    band_height = 14 * len(lines) + 8
    draw.rectangle([0, 0, image.width, band_height], fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text((8, 4 + index * 14), line, fill=(240, 240, 240))

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


class DatasetReviewSession:
    """Mutable review state shared by HTTP request handlers."""

    def __init__(
        self,
        data_dir,
        image_loader=None,
        *,
        max_width: int = 1600,
        show_excluded: bool = False,
    ):
        self.store = DatasetStore.open(data_dir)
        self.data_dir = str(self.store.path)
        self.image_loader = image_loader or _default_image_loader
        self.max_width = max_width
        self.show_excluded = bool(show_excluded)
        self.lock = threading.RLock()
        self.httpd: ThreadingHTTPServer | None = None
        self.stopped = False
        self._render_cache: dict[tuple[str, bool, bool], bytes] = {}

    def progress(self) -> dict:
        with self.lock:
            counts = review_counts(self.store)
            counts["show_excluded"] = self.show_excluded
            return counts

    def _finding_payload(self, row: dict) -> dict:
        evidence = _evidence(row)
        frame_key = str(row.get("frame_key", ""))
        matched = str(evidence.get("matched_frame_key", "") or "")
        return {
            "finding_id": row.get("finding_id", ""),
            "frame_key": frame_key,
            "landmark_index": row.get("landmark_index", ""),
            "code": row.get("code", ""),
            "value": row.get("value", ""),
            "threshold": row.get("threshold", ""),
            "source": row.get("source", ""),
            "needs_review": truthy(row.get("needs_review")),
            "created_at": row.get("created_at", ""),
            "evidence": evidence,
            "matched_frame_key": matched,
            "matched_frame_url": (
                f"/api/frame?key={quote(matched, safe='')}"
                if matched and matched in self.store.frames else ""
            ),
        }

    def queue_payload(self, *, show_excluded: bool | None = None) -> dict:
        include_auto = self.show_excluded if show_excluded is None else bool(show_excluded)
        with self.lock:
            keys = pending_review_frames(
                self.store, include_auto_excluded=include_auto
            )
            items = []
            for key in keys:
                frame = self.store.frames[key]
                findings = [
                    self._finding_payload(row)
                    for row in sorted(
                        (
                            row for row in self.store.flags
                            if row.get("frame_key") == key
                            and row.get("finding_id")
                        ),
                        key=lambda item: (
                            item.get("code", ""),
                            item.get("finding_id", ""),
                        ),
                    )
                ]
                state = review_state(self.store, key)
                applied = applied_mirror_axes(self.store, key)
                matched = sorted(
                    {
                        item["matched_frame_key"]
                        for item in findings
                        if item["matched_frame_key"]
                        and item["matched_frame_key"] in self.store.frames
                    }
                )
                items.append(
                    {
                        "frame_key": key,
                        "frame_id": frame.get("frame_id", ""),
                        "frame_name": frame.get("frame_name", ""),
                        "view": frame.get("view", ""),
                        "status": frame.get("status", ""),
                        "excluded": self.store.is_excluded(key),
                        "auto_excluded": frame_auto_excluded(self.store, key),
                        "trainable": not self.store.is_excluded(key),
                        "checked": is_checked(self.store, key),
                        "mirror_vertical": truthy(state.get("mirror_vertical")),
                        "mirror_horizontal": truthy(state.get("mirror_horizontal")),
                        "mirror_vertical_applied": (
                            MIRROR_AXIS_VERTICAL in applied
                        ),
                        "mirror_horizontal_applied": (
                            MIRROR_AXIS_HORIZONTAL in applied
                        ),
                        "image_url": f"/image?key={quote(key, safe='')}&mirror=0",
                        "mirrored_image_url": (
                            f"/image?key={quote(key, safe='')}&mirror=1"
                        ),
                        "horizontal_mirrored_image_url": (
                            f"/image?key={quote(key, safe='')}"
                            "&mirror=0&horizontal_mirror=1"
                        ),
                        "findings": findings,
                        "matched_frame_keys": matched,
                    }
                )
            return {
                "show_excluded": include_auto,
                "items": items,
                "progress": self.progress(),
            }

    @property
    def queue(self) -> list[dict]:
        return self.queue_payload()["items"]

    def frame_payload(self, key: str) -> dict:
        with self.lock:
            frame = self.store.frames.get(key)
            if frame is None:
                raise KeyError(key)
            points = _frame_points(self.store, key)
            box = _bbox(points, frame)
            findings = [
                self._finding_payload(row)
                for row in self.store.flags
                if row.get("frame_key") == key and row.get("finding_id")
            ]
            findings.sort(key=lambda item: (item.get("code", ""), item.get("finding_id", "")))
            state = review_state(self.store, key)
            applied = applied_mirror_axes(self.store, key)
            matched = sorted(
                {
                    item["matched_frame_key"]
                    for item in findings
                    if item["matched_frame_key"]
                    and item["matched_frame_key"] in self.store.frames
                }
            )
            return {
                "frame_key": key,
                "frame_id": frame.get("frame_id", ""),
                "frame_name": frame.get("frame_name", ""),
                "source_lif": frame.get("source_lif", ""),
                "view": frame.get("view", ""),
                "status": frame.get("status", ""),
                "quality": frame.get("quality", ""),
                "label_quality": frame.get("label_quality", ""),
                "checked": is_checked(self.store, key),
                "mirror_vertical": truthy(state.get("mirror_vertical")),
                "mirror_horizontal": truthy(state.get("mirror_horizontal")),
                "mirror_repair_applied": MIRROR_AXIS_VERTICAL in applied,
                "horizontal_mirror_repair_applied": MIRROR_AXIS_HORIZONTAL in applied,
                "width": _as_int(frame.get("width")),
                "height": _as_int(frame.get("height")),
                "excluded": self.store.is_excluded(key),
                "auto_excluded": frame_auto_excluded(self.store, key),
                "trainable": not self.store.is_excluded(key),
                "bbox": box,
                "landmarks": points,
                "n_landmarks": len(points),
                "findings": findings,
                "matched_frame_keys": matched,
                "image_url": f"/image?key={quote(key, safe='')}&mirror=0",
                "mirrored_image_url": f"/image?key={quote(key, safe='')}&mirror=1",
                "horizontal_mirrored_image_url": (
                    f"/image?key={quote(key, safe='')}"
                    "&mirror=0&horizontal_mirror=1"
                ),
            }

    def render(
        self,
        key: str,
        mirror: bool = False,
        horizontal_mirror: bool = False,
    ) -> bytes:
        if key not in self.store.frames:
            raise KeyError(key)
        cache_key = (key, bool(mirror), bool(horizontal_mirror))
        with self.lock:
            if cache_key in self._render_cache:
                return self._render_cache[cache_key]
        data = render_dataset_frame(
            self.store,
            key,
            mirror=bool(mirror),
            horizontal_mirror=bool(horizontal_mirror),
            image_loader=self.image_loader,
            max_width=self.max_width,
        )
        with self.lock:
            if len(self._render_cache) > 64:
                self._render_cache.clear()
            self._render_cache[cache_key] = data
        return data

    def set_checked(self, frame_key: str, checked: bool = True) -> dict:
        with self.lock:
            set_checked(self.store, frame_key, checked)
            return {
                "ok": True,
                "frame_key": frame_key,
                "checked": is_checked(self.store, frame_key),
                "progress": self.progress(),
            }

    def set_mirror(self, frame_key: str, axis: str, value: bool = True) -> dict:
        with self.lock:
            set_mirror_flag(self.store, frame_key, axis, value)
            state = review_state(self.store, frame_key)
            applied = applied_mirror_axes(self.store, frame_key)
            axis_name = normalize_mirror_axis(axis)
            return {
                "ok": True,
                "frame_key": frame_key,
                "axis": axis_name,
                "mirror_vertical": truthy(state.get("mirror_vertical")),
                "mirror_horizontal": truthy(state.get("mirror_horizontal")),
                "mirror_vertical_applied": MIRROR_AXIS_VERTICAL in applied,
                "horizontal_mirror_repair_applied": (
                    MIRROR_AXIS_HORIZONTAL in applied
                ),
                "mirror_repair_applied": MIRROR_AXIS_VERTICAL in applied,
                "locked": axis_name in applied,
                "progress": self.progress(),
            }

    def set_frame_exclusion(
        self,
        frame_key: str,
        action: str,
        *,
        reason: str = "",
        force: bool = False,
    ) -> dict:
        key = str(frame_key or "").strip()
        wanted = str(action or "").strip().casefold()
        if not key:
            raise ValueError("missing frame_key")
        if wanted not in {"exclude", "include"}:
            raise ValueError("action must be 'exclude' or 'include'")
        with self.lock:
            if key not in self.store.frames:
                raise KeyError(key)
            if wanted == "exclude":
                result = exclude_frames(
                    self.store,
                    [key],
                    str(reason or "").strip() or "excluded in review",
                    source="review",
                    force=bool(force),
                )
            else:
                result = include_frames(
                    self.store,
                    [key],
                    source="review",
                    force=bool(force),
                )
            excluded = self.store.is_excluded(key)
            return {
                "ok": True,
                "frame_key": key,
                "action": wanted,
                "excluded": excluded,
                "trainable": not excluded,
                "changed": list(result.changed),
                "forced": list(result.forced),
                "warnings": list(result.warnings),
                "progress": self.progress(),
            }

    def request_quit(self) -> None:
        self.stopped = True

        def _stop():
            time.sleep(0.15)
            if self.httpd is not None:
                self.httpd.shutdown()

        threading.Thread(target=_stop, daemon=True).start()


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>fish-landmarks dataset review</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #14161c; color: #e8eaf0;
         font: 14px/1.45 system-ui, sans-serif; }
  header { padding: 10px 16px; background: #1d2029; display: flex;
           gap: 16px; align-items: baseline; flex-wrap: wrap;
           border-bottom: 1px solid #343948; position: sticky; top: 0; z-index: 5; }
  h1 { font-size: 16px; margin: 0; }
  .muted { color: #9aa3b5; }
  .grow { flex: 1; }
  main { display: grid; grid-template-columns: minmax(220px, 28%) 1fr;
         gap: 14px; padding: 14px 16px 80px; }
  aside { max-height: calc(100vh - 110px); overflow: auto; }
  .item { padding: 8px 10px; border: 1px solid #313746; border-radius: 6px;
          margin-bottom: 7px; background: #1b1f28; cursor: pointer; }
  .item.sel { border-color: #7fe28a; background: #223028; }
  .item small { color: #9aa3b5; }
  #stage { max-width: 100%; }
  #frame { max-width: 100%; border: 1px solid #343948; border-radius: 4px;
           display: block; }
  .finding { border: 1px solid #313746; border-radius: 6px; padding: 8px;
             margin: 8px 0; background: #1b1f28; }
  .finding b { color: #ffd479; }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
  button { background: #262b36; color: #e8eaf0; border: 1px solid #3a4152;
           border-radius: 6px; padding: 7px 11px; cursor: pointer; font: inherit; }
  button:disabled { opacity: .45; cursor: not-allowed; }
  button.exclude { border-color: #d27676; }
  button.include { border-color: #5fbf6c; }
  label { display: inline-flex; gap: 6px; align-items: center; }
  #status { min-height: 20px; margin: 8px 0; color: #ffd479; }
  footer { position: fixed; bottom: 0; left: 0; right: 0; padding: 9px 16px;
           background: #1d2029; border-top: 1px solid #343948; color: #9aa3b5;
           display: flex; gap: 18px; }
</style>
</head>
<body>
<header>
  <h1>dataset review</h1>
  <span id="progress" class="muted"></span>
  <span class="grow"></span>
  <button id="quit">Quit</button>
</header>
<main>
  <aside id="queue"></aside>
  <section id="stage">
    <div id="status"></div>
    <div id="frameWrap"></div>
    <div id="controls"></div>
    <div id="findings"></div>
  </section>
</main>
<footer><span id="footer"></span></footer>
<script>
let state = {items: [], selected: null, payload: null};
let preview = {vertical: false, horizontal: false};

async function api(path, options) {
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw Object.assign(new Error(data.error || res.statusText), {data, status: res.status});
  return data;
}

function status(text) { document.getElementById('status').textContent = text || ''; }

async function loadQueue(keepSelection) {
  const data = await api('/api/queue');
  state.items = data.items;
  const p = data.progress;
  document.getElementById('progress').textContent =
    `${p.flagged_frames} flagged, ${p.pending_frames} pending, ${p.checked_frames} checked`;
  if (!keepSelection && state.selected && !state.items.some(i => i.frame_key === state.selected)) {
    state.selected = null;
  }
  if (!state.selected && state.items.length) state.selected = state.items[0].frame_key;
  renderQueue();
  if (state.selected) await loadFrame(state.selected);
  else document.getElementById('frameWrap').innerHTML = '<p class="muted">Review queue is empty.</p>';
}

function renderQueue() {
  const q = document.getElementById('queue');
  q.innerHTML = '';
  for (const item of state.items) {
    const div = document.createElement('div');
    div.className = 'item' + (item.frame_key === state.selected ? ' sel' : '');
    const reasons = (item.findings || []).filter(f => f.needs_review).map(f => f.code).join(', ');
    div.innerHTML = `<div>${item.frame_name || item.frame_key}</div>` +
      `<small>${item.view || '?'} · ${item.status}${item.excluded ? ' · excluded' : ''}` +
      `${item.auto_excluded ? ' · auto' : ''}</small>` +
      `<div><small>${reasons}</small></div>`;
    div.onclick = () => { state.selected = item.frame_key; preview = {vertical: false, horizontal: false}; renderQueue(); loadFrame(item.frame_key); };
    q.appendChild(div);
  }
}

async function loadFrame(key) {
  state.selected = key;
  state.payload = await api('/api/frame?key=' + encodeURIComponent(key));
  renderStage();
}

function imageUrl(payload) {
  const params = new URLSearchParams({key: payload.frame_key, mirror: preview.vertical ? '1' : '0', horizontal_mirror: preview.horizontal ? '1' : '0'});
  return '/image?' + params.toString();
}

function renderStage() {
  const f = state.payload;
  if (!f) return;
  const wrap = document.getElementById('frameWrap');
  wrap.innerHTML = `<img id="frame" src="${imageUrl(f)}" alt="">`;
  const c = document.getElementById('controls');
  c.innerHTML = '';
  const appliedV = !!f.mirror_repair_applied;
  const appliedH = !!f.horizontal_mirror_repair_applied;
  const makeBtn = (label, cls, handler, disabled) => {
    const b = document.createElement('button');
    b.textContent = label; b.className = cls || ''; b.disabled = !!disabled;
    b.onclick = handler; return b;
  };
  const checkedBtn = makeBtn(f.checked ? 'Checked' : 'Mark checked', 'include', async () => {
    await api('/api/checked', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({frame_key: f.frame_key, checked: true})});
    status('Marked checked'); await loadQueue(false);
  });
  const exBtn = (!f.excluded)
    ? makeBtn('Exclude', 'exclude', async () => {
        const reason = prompt('Reason (optional)', 'excluded in review') || '';
        await api('/api/exclude', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({frame_key: f.frame_key, action: 'exclude', reason})});
        await loadQueue(true);
      })
    : makeBtn('Include', 'include', async () => {
        let body = {frame_key: f.frame_key, action: 'include'};
        try {
          await api('/api/exclude', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
        } catch (e) {
          if (e.status === 409 && confirm('This frame is auto-excluded because of a structural failure. Include it anyway?')) {
            body.force = true;
            await api('/api/exclude', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
          } else { throw e; }
        }
        await loadQueue(true);
      });
  const actions = [checkedBtn, exBtn];
  const vBox = document.createElement('label');
  const v = document.createElement('input'); v.type = 'checkbox'; v.checked = !!f.mirror_vertical; v.disabled = appliedV;
  v.onchange = async () => { await api('/api/mirror', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({frame_key: f.frame_key, axis:'vertical', value: v.checked})}); await loadQueue(true); };
  vBox.appendChild(v); vBox.append(appliedV ? ' Mirror vertical (applied, locked)' : ' Mirror vertical'); actions.push(vBox);
  const hBox = document.createElement('label');
  const h = document.createElement('input'); h.type = 'checkbox'; h.checked = !!f.mirror_horizontal; h.disabled = appliedH;
  h.onchange = async () => { await api('/api/mirror', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({frame_key: f.frame_key, axis:'horizontal', value: h.checked})}); await loadQueue(true); };
  hBox.appendChild(h); hBox.append(appliedH ? ' Mirror horizontal (applied, locked)' : ' Mirror horizontal'); actions.push(hBox);
  const pv = makeBtn(preview.vertical ? 'Hide vertical preview' : 'Show vertical preview', '', async () => { preview.vertical = !preview.vertical; renderStage(); });
  const ph = makeBtn(preview.horizontal ? 'Hide horizontal preview' : 'Show horizontal preview', '', async () => { preview.horizontal = !preview.horizontal; renderStage(); });
  actions.push(pv, ph);
  actions.forEach(el => c.appendChild(el));
  const fd = document.getElementById('findings');
  fd.innerHTML = '';
  for (const item of (f.findings || [])) {
    const div = document.createElement('div');
    div.className = 'finding';
    div.innerHTML = `<b>${item.code}</b> = ${item.value} <span class="muted">(thr ${item.threshold || '-'}, src ${item.source}, needs_review=${item.needs_review ? 1 : 0})</span>` +
      (item.matched_frame_url ? ` · <a href="${item.matched_frame_url}" target="_blank">matched frame</a>` : '');
    fd.appendChild(div);
  }
  document.getElementById('footer').textContent =
    `${f.frame_key} · status ${f.status || '-'} · excluded ${f.excluded ? 'yes' : 'no'} · ` +
    `vertical applied ${appliedV ? 'yes (locked)' : 'no'} · horizontal applied ${appliedH ? 'yes (locked)' : 'no'}`;
}

document.getElementById('quit').onclick = async () => { await api('/api/quit', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'}); status('Stopping...'); };
window.addEventListener('error', e => status(e.message || String(e)));
loadQueue(false).catch(e => status(e.message || String(e)));
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "fish-landmarks-dataset-review/2.0"

    @property
    def session(self) -> DatasetReviewSession:
        return self.server.session  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):  # noqa: A003 - stdlib signature
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, code: int = 200) -> None:
        self._send(
            code,
            json.dumps(payload).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def do_GET(self):  # noqa: N802 - stdlib signature
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                self._send(200, _HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/api/health":
                self._json(
                    {
                        "ok": True,
                        "data_dir": self.session.data_dir,
                        "progress": self.session.progress(),
                    }
                )
            elif parsed.path == "/api/queue":
                self._json(self.session.queue_payload())
            elif parsed.path == "/api/progress":
                self._json(self.session.progress())
            elif parsed.path == "/api/frame":
                key = (query.get("key") or [""])[0]
                if not key:
                    self._json({"error": "missing key"}, 400)
                else:
                    self._json(self.session.frame_payload(key))
            elif parsed.path == "/image":
                key = (query.get("key") or [""])[0]
                if not key:
                    self._json({"error": "missing key"}, 400)
                else:
                    mirror = _query_bool((query.get("mirror") or ["0"])[0])
                    horizontal_mirror = _query_bool(
                        (query.get("horizontal_mirror") or ["0"])[0]
                    )
                    self._send(
                        200,
                        self.session.render(
                            key,
                            mirror=mirror,
                            horizontal_mirror=horizontal_mirror,
                        ),
                        "image/jpeg",
                    )
            else:
                self._json({"error": "not found"}, 404)
        except KeyError as exc:
            self._json({"error": f"unknown key: {exc}"}, 404)
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001 - keep the page responsive
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self):  # noqa: N802 - stdlib signature
        parsed = urlparse(self.path)
        if parsed.path == "/api/quit":
            self._json({"ok": True, "stopping": True})
            self.session.request_quit()
            return
        if parsed.path not in {
            "/api/checked",
            "/api/mirror",
            "/api/exclude",
        }:
            self._json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("invalid request body length")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("request payload must be a JSON object")
            frame_key = str(payload.get("frame_key", ""))
            if not frame_key:
                raise ValueError("missing frame_key")
            if parsed.path == "/api/checked":
                self._json(self.session.set_checked(frame_key, bool(payload.get("checked", True))))
            elif parsed.path == "/api/mirror":
                axis = str(payload.get("axis", "vertical"))
                self._json(
                    self.session.set_mirror(
                        frame_key, axis, bool(payload.get("value", True))
                    )
                )
            elif parsed.path == "/api/exclude":
                self._json(
                    self.session.set_frame_exclusion(
                        frame_key,
                        str(payload.get("action", "")),
                        reason=str(payload.get("reason", "") or ""),
                        force=_query_bool(payload.get("force", False)),
                    )
                )
        except (ExcludeRefusedError, IncludeRefusedError) as exc:
            self._json({"error": str(exc), "requires_force": True}, 409)
        except KeyError as exc:
            self._json({"error": f"unknown key: {exc}"}, 404)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def create_dataset_review_server(
    data_dir,
    host: str = "127.0.0.1",
    port: int = 0,
    image_loader=None,
    *,
    max_width: int = 1600,
    show_excluded: bool = False,
) -> tuple[ThreadingHTTPServer, DatasetReviewSession]:
    """Create (but do not start) the dataset review HTTP server."""
    session = DatasetReviewSession(
        data_dir,
        image_loader=image_loader,
        max_width=max_width,
        show_excluded=show_excluded,
    )
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.session = session  # type: ignore[attr-defined]
    session.httpd = httpd
    return httpd, session


def run_dataset_review(
    data_dir,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
    image_loader=None,
    *,
    show_excluded: bool = False,
) -> int:
    """Serve the dataset review app until quit or Ctrl-C."""
    httpd, session = create_dataset_review_server(
        data_dir,
        host=host,
        port=port,
        image_loader=image_loader,
        show_excluded=show_excluded,
    )
    url = f"http://{host}:{httpd.server_port}/"
    progress = session.progress()
    print(f"fish-landmarks dataset review: {url}", flush=True)
    print(f"  data: {session.data_dir}", flush=True)
    print(
        f"  pending: {progress['pending_frames']} frame(s) "
        f"({progress['flagged_frames']} flagged, "
        f"{progress['checked_frames']} checked)",
        flush=True,
    )
    if show_excluded:
        print("  auto-excluded frames: shown at the end of the queue", flush=True)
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
    print("fish-landmarks dataset review: stopped", flush=True)
    return 0
