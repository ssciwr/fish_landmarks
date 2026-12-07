"""Correct frame loader for Leica LIF files (ticket 17).

`readlif` treats a LIF image plane as planar: for channel ``c`` it seeks to
``image_offset + c * W * H`` and reads ``W * H`` contiguous bytes.  Leica LAS X
writes the channels *interleaved* inside each pixel, e.g. for the batches in
this project a pixel is three bytes (Blue, Green, Red) and the XML says:

    <DimensionDescription DimID="1" NumberOfElements="1536" BytesInc="3"/>
    <DimensionDescription DimID="2" NumberOfElements="1024" BytesInc="4608"/>
    <ChannelDescription ... LUTName="Blue"  BytesInc="0"/>
    <ChannelDescription ... LUTName="Green" BytesInc="1"/>
    <ChannelDescription ... LUTName="Red"   BytesInc="2"/>

so the interleaved buffer must be read as one ``H * W * C`` block and then
de-interleaved.  Reading it planar slices every third byte and produces the
tiled / repeated-looking frames reported in ticket 17.

Usage::

    from experiments.loader import load_frame_rgb
    rgb = load_frame_rgb("data/Images/Batch1/58-2.lif", "58-2_5dph_32_f")

For ``58-2_5dph_32_f`` the result is bit-identical to the reference TIFF
``.scratch/fish-landmark-detection/overlays/58-2.tiff``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from readlif.reader import LifFile

__all__ = ["load_frame_rgb", "load_frame_planes", "LifLayout"]

# LUT names used by LAS X -> position in an RGB array.
_LUT_TO_RGB = {"red": 0, "green": 1, "blue": 2}


class LifLayout:
    """Geometry of one LIF image plane, read from the embedded XML."""

    def __init__(self, width, height, x_stride, y_stride, channels, bytes_per_sample):
        self.width = width
        self.height = height
        self.x_stride = x_stride        # bytes between adjacent x pixels
        self.y_stride = y_stride        # bytes between adjacent y rows
        self.channels = channels        # [(lut_name, byte_offset, sample_offset)]
        self.bytes_per_sample = bytes_per_sample

    @property
    def dense_channels(self) -> int:
        """Number of interleaved channels if the layout is densely packed."""
        return self.x_stride // self.bytes_per_sample

    @property
    def is_dense(self) -> bool:
        return (
            self.x_stride == self.dense_channels * self.bytes_per_sample
            and self.y_stride == self.width * self.x_stride
        )


def _find_image_description(root: ET.Element, image_name: str) -> ET.Element:
    """Return the ``ImageDescription`` element for ``image_name``.

    ``image_name`` may be a plain series name (``58-2_5dph_32_f``) or a
    slash-separated path for nested series (``60-1_3dph_1_zf/Series001``), as
    returned by ``readlif``.
    """
    parts = [p for p in image_name.split("/") if p]

    def walk(element: ET.Element, remaining: list[str]):
        if element.tag != "Element" or element.get("Name") != remaining[0]:
            return None
        if len(remaining) == 1:
            desc = element.find("./Data/Image/ImageDescription")
            if desc is not None:
                return desc
        for child in element.findall("./Children/Element"):
            found = walk(child, remaining[1:])
            if found is not None:
                return found
        return None

    # ``root`` children are LIF file containers whose names are not part of the
    # series path.
    for container in root.findall("./Element"):
        for child in container.findall("./Children/Element"):
            found = walk(child, parts)
            if found is not None:
                return found
        if len(parts) == 1:
            desc = container.find("./Data/Image/ImageDescription")
            if desc is not None and container.get("Name") == parts[0]:
                return desc
    raise ValueError(f"image {image_name!r} not found in LIF XML")


def _parse_layout(desc: ET.Element) -> LifLayout:
    dims = {
        int(d.get("DimID")): d
        for d in desc.findall("./Dimensions/DimensionDescription")
    }
    try:
        x_dim, y_dim = dims[1], dims[2]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError("LIF XML is missing DimID 1/2 (x/y)") from exc

    channels = []
    bytes_per_sample = None
    for ch in desc.findall("./Channels/ChannelDescription"):
        resolution = int(ch.get("Resolution", "8"))
        bps = resolution // 8
        if bytes_per_sample is None:
            bytes_per_sample = bps
        elif bps != bytes_per_sample:
            raise ValueError("mixed channel bit depths are not supported")
        channels.append(
            (ch.get("LUTName", ""), int(ch.get("BytesInc", "0")))
        )

    bps = bytes_per_sample or 1
    return LifLayout(
        width=int(x_dim.get("NumberOfElements")),
        height=int(y_dim.get("NumberOfElements")),
        x_stride=int(x_dim.get("BytesInc")),
        y_stride=int(y_dim.get("BytesInc")),
        channels=[(lut, off, off // bps) for lut, off in channels],
        bytes_per_sample=bps,
    )


def _read_buffer(lif_path: str, offset: int, nbytes: int) -> bytes:
    with open(lif_path, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError(
            f"short read from {lif_path}: wanted {nbytes} bytes at {offset}, "
            f"got {len(raw)}"
        )
    return raw


def _layout_for(lif_path: str, image_name: str):
    lif = LifFile(lif_path)
    image = lif.get_image_by_name(image_name)
    desc = _find_image_description(lif.xml_root, image_name)
    layout = _parse_layout(desc)

    # offsets[1] is the size of the image memory block. For a z-stack it spans
    # every plane; fall back to the geometry from the XML when it is missing.
    nbytes = int(image.offsets[1])
    nz = int(getattr(image.dims, "z", 1) or 1)
    if nbytes <= 0:
        nbytes = layout.y_stride * layout.height * nz
    return image.offsets[0], nbytes, layout, nz


def _project_stack(
    planes: np.ndarray, projection: str, layout: LifLayout
) -> np.ndarray:
    """Reduce a ``(nz, H, W, C)`` interleaved stack along z."""
    if projection == "max":
        return planes.max(axis=0)
    if projection == "mean":
        # Keep the integer sample type so downstream de-interleaving is
        # unchanged; round rather than truncate.
        return np.rint(planes.astype(np.float64).mean(axis=0)).astype(
            planes.dtype
        )
    raise ValueError(
        f"unknown projection {projection!r}; expected 'max', 'mean' or None"
    )


def _split_dense(arr: np.ndarray, layout: LifLayout) -> dict[str, np.ndarray]:
    """Split a densely packed ``(H, W, C)`` array into per-LUT planes."""
    return {
        lut.lower(): arr[..., sample_off]
        for lut, _byte_off, sample_off in layout.channels
    }


def _deinterleave(raw: bytes, layout: LifLayout) -> dict[str, np.ndarray]:
    """Split an interleaved pixel buffer into per-LUT planes."""
    dtype = np.uint8 if layout.bytes_per_sample == 1 else np.dtype("<u2")
    buf = np.frombuffer(raw, dtype=dtype)

    if layout.is_dense:
        arr = buf[: layout.height * layout.width * layout.dense_channels]
        arr = arr.reshape(layout.height, layout.width, layout.dense_channels)
        return _split_dense(arr, layout)

    # Generic fallback: strided view using the XML byte strides.
    planes = {}
    byte_view = np.frombuffer(raw, dtype=np.uint8)
    for lut, byte_off, _sample_off in layout.channels:
        view = np.lib.stride_tricks.as_strided(
            byte_view[byte_off:],
            shape=(layout.height, layout.width, layout.bytes_per_sample),
            strides=(layout.y_stride, layout.x_stride, 1),
            writeable=False,
        )
        planes[lut.lower()] = view.view(dtype)[..., 0]
    return planes


def _deinterleave_stack(
    raw: bytes, layout: LifLayout, nz: int, projection: str
) -> dict[str, np.ndarray]:
    """Project a multi-plane interleaved buffer across z, then de-interleave."""
    dtype = np.uint8 if layout.bytes_per_sample == 1 else np.dtype("<u2")
    if layout.is_dense:
        plane_samples = layout.height * layout.width * layout.dense_channels
        arr = np.frombuffer(raw, dtype=dtype)[: plane_samples * nz]
        arr = arr.reshape(nz, layout.height, layout.width, layout.dense_channels)
        return _split_dense(_project_stack(arr, projection, layout), layout)

    # Generic fallback: build the strided per-plane views, then project.
    byte_view = np.frombuffer(raw, dtype=np.uint8)
    plane_bytes = max(len(raw) // nz, 1)
    stacks = {}
    for lut, byte_off, _sample_off in layout.channels:
        views = []
        for k in range(nz):
            base = k * plane_bytes + byte_off
            views.append(
                np.lib.stride_tricks.as_strided(
                    byte_view[base:],
                    shape=(
                        layout.height,
                        layout.width,
                        layout.bytes_per_sample,
                    ),
                    strides=(layout.y_stride, layout.x_stride, 1),
                    writeable=False,
                ).view(dtype)[..., 0]
            )
        stacks[lut.lower()] = _project_stack(np.stack(views), projection, layout)
    return stacks


def load_frame_planes(
    lif_path: str,
    image_name: str,
    projection: str | None = None,
    flip_x: bool = False,
) -> dict[str, np.ndarray]:
    """Load one frame, returning a dict of planes keyed by lower-case LUT name.

    The LIF stores Blue/Green/Red interleaved; all channels are preserved.

    For multi-plane (z-stack) images the default ``projection=None`` keeps the
    first plane, matching the historical behaviour. ``projection="max"`` or
    ``"mean"`` reads the full interleaved stack and reduces it across z before
    de-interleaving. ``flip_x`` reverses the width axis of every plane.
    """
    offset, nbytes, layout, nz = _layout_for(lif_path, image_name)
    raw = _read_buffer(lif_path, offset, nbytes)
    if nz > 1 and projection is not None:
        planes = _deinterleave_stack(raw, layout, nz, projection)
    else:
        planes = _deinterleave(raw, layout)
    if flip_x:
        planes = {
            lut: np.ascontiguousarray(plane[:, ::-1])
            for lut, plane in planes.items()
        }
    return planes


def load_frame_rgb(
    lif_path: str,
    image_name: str,
    projection: str | None = None,
    flip_x: bool = False,
) -> np.ndarray:
    """Load one LIF frame as a ``(H, W, 3)`` uint8 RGB array.

    Channels are mapped to RGB using their LUT names (Blue/Green/Red), so the
    output matches the LAS X / Fiji export rather than the raw byte order.
    ``projection`` and ``flip_x`` are forwarded to :func:`load_frame_planes`.
    """
    planes = load_frame_planes(
        lif_path, image_name, projection=projection, flip_x=flip_x
    )
    if not planes:
        raise ValueError(f"no channels found for {image_name!r}")

    # Resolve each LUT to an RGB slot; fall back to sorted channel order when
    # a file uses non-standard LUT names.
    resolved: dict[int, np.ndarray] = {}
    for lut, plane in planes.items():
        slot = _LUT_TO_RGB.get(lut)
        if slot is not None:
            resolved[slot] = plane
    if len(resolved) != 3:
        resolved = {}
        # ChannelTag fallback is unavailable here; use XML order, which for
        # LAS X colour images is Blue, Green, Red.
        fallback = list(planes.values())
        if len(fallback) != 3:
            raise ValueError(
                f"expected 3 channels, got {len(fallback)} for {image_name!r}"
            )
        resolved = {2: fallback[0], 1: fallback[1], 0: fallback[2]}

    ch0 = next(iter(resolved.values()))
    rgb = np.empty((*ch0.shape, 3), dtype=ch0.dtype)
    for slot, plane in resolved.items():
        rgb[..., slot] = plane
    return rgb


if __name__ == "__main__":  # tiny manual check
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/Images/Batch1/58-2.lif"
    name = sys.argv[2] if len(sys.argv) > 2 else "58-2_5dph_32_f"
    frame = load_frame_rgb(path, name)
    print(f"{name}: {frame.shape} {frame.dtype} mean={frame.reshape(-1, 3).mean(0)}")
