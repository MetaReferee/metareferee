"""Small pictures for the card page, made without any drawing package."""

from __future__ import annotations

import base64
import struct
import zlib

import numpy as np
from scipy import ndimage

from metareferee.core.design import Design
from metareferee.geometry.raster import filling

INK = (38, 95, 150)


def png(rgba: np.ndarray) -> bytes:
    """Write an array of red, green, blue and opacity (0 to 255) as a PNG file."""
    height, width, _ = rgba.shape
    rows = np.zeros((height, 1 + 4 * width), np.uint8)
    rows[:, 1:] = rgba.reshape(height, -1)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    head = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def design_png(design: Design, pixels: int = 480) -> bytes:
    """A plane cell is drawn four times side by side, a cell in space once, seen from a corner."""
    if design.dim == 2:
        return png(_plane(design, pixels))
    return png(_space(filling(design, 72), np.linalg.norm(design.cell_mm, axis=1), pixels))


def _colour(brightness: np.ndarray, opacity: np.ndarray) -> np.ndarray:
    out = np.zeros((*opacity.shape, 4))
    out[..., :3] = np.clip(brightness[..., None], 0, 1.6) * INK
    out[..., 3] = 255 * opacity
    return np.clip(out, 0, 255).astype(np.uint8)


def _plane(design: Design, pixels: int) -> np.ndarray:
    share = filling(design, pixels // 2)
    if max(share.shape) < pixels // 2:  # the cell came as pixels: enlarge them without smoothing
        share = share.repeat(-(-pixels // (2 * max(share.shape))), 0).repeat(-(-pixels // (2 * max(share.shape))), 1)
    share = np.tile(share, (2, 2)).T[::-1]  # first axis to the right, second axis upwards
    return _colour(np.ones(share.shape), share)


def _space(share: np.ndarray, size: np.ndarray, pixels: int) -> np.ndarray:
    """Follow straight lines into the cell until they meet the solid, and shade the spot. Four lines make one pixel."""
    ahead = np.array([-0.62, 0.68, -0.40]) / np.linalg.norm([-0.62, 0.68, -0.40])
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    up, n, times, lines = np.cross(right, ahead), np.array(share.shape), 3, 2 * pixels
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * size - size / 2
    reach, depth = np.abs(corners @ np.stack([right, up], 1)).max() * 1.03, np.abs(corners @ ahead).max()
    t = np.linspace(-reach, reach, lines)
    start = (size / 2 + t[None, :, None] * right + t[::-1, None, None] * up).reshape(-1, 3)
    # a finer table with values in between gives smooth outlines, and the distance to the solid allows long steps
    fine = ndimage.zoom(share.astype(np.float32), times, order=1, mode="nearest", grid_mode=True) >= 0.5
    free = ndimage.distance_transform_edt(share < 0.25, sampling=size / n) - 2 * float((size / n).max())
    least = float((size / n).min()) / times / 2
    ends = np.stack([-start / ahead, (size - start) / ahead])
    s, last = ends.min(0).max(1) + 1e-9 * depth, ends.max(0).min(1)
    live, hit = np.flatnonzero(s < last), np.full(len(start), np.nan)
    while len(live):
        index = np.clip((start[live] + s[live, None] * ahead) / size * n * times, 0, n * times - 1).astype(np.intp)
        solid = fine[index[:, 0], index[:, 1], index[:, 2]]
        hit[live[solid]] = s[live[solid]]
        live, index = live[~solid], index[~solid] // times
        s[live] += np.maximum(free[index[:, 0], index[:, 1], index[:, 2]], least)
        live = live[s[live] < last[live]]
    seen = np.flatnonzero(~np.isnan(hit))
    at = np.clip((start[seen] + hit[seen, None] * ahead) / size * n - 0.5, 0, n - 1)
    slope = np.gradient(ndimage.gaussian_filter(np.pad(share, 1), 1.0))
    normal = -np.stack([ndimage.map_coordinates(g, at.T + 1, order=1) for g in slope], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    light = np.array([0.25, -0.75, 0.62]) / np.linalg.norm([0.25, -0.75, 0.62])
    bright, cover = np.zeros(len(start)), np.zeros(len(start))
    bright[seen] = (0.55 + 0.75 * np.clip(normal @ light, 0, 1)) * (1.08 - 0.22 * hit[seen] / depth)
    cover[seen] = 1
    bright, cover = (v.reshape(pixels, 2, pixels, 2).mean((1, 3)) for v in (bright, cover))
    return _colour(bright / np.maximum(cover, 0.25), cover)


def design_image(design: Design) -> str:
    """The picture as an HTML element that carries its own data."""
    data = base64.b64encode(design_png(design)).decode()
    what = "four neighbouring cells of the design" if design.dim == 2 else "one cell of the design, seen from a corner"
    return f'<img src="data:image/png;base64,{data}" alt="Picture of {what}" width="320" height="320">'
