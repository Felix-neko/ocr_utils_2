"""Проведение недостающих штрихов: образцом целой буквы или ломаными модели. Целая краска не меняется."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from chopped_glyphs.common import Array
from chopped_glyphs.glyphs import INK, SEEN, Placed
from chopped_glyphs.truth import GAP, axis_of, broken, longest

Line = Sequence[tuple[float, float]]

# Чернота краски и край, которым дорисованное сливается с соседней краской.
BLACK, SOFT = 0.97, 0.7
# Столько потерянных точек оси должно быть в куске добавки; меньше — сдвиг контура, а не выпавшая краска.
MIN_LOST = 2
# На сколько px ломаную модели можно притянуть к уцелевшей краске.
SNAP = 5


def lost_length(placed: Placed, depth: Array) -> int:
    """Самый длинный разрыв оси образца на кадре, px: так код узнаёт изрубленную букву без истины."""
    h, w = placed.glyph.depth.shape
    y, x = max(placed.top, 0), max(placed.left, 0)
    view = depth[y : y + h, x : x + w]
    if view.shape != (h, w):
        return 0
    return longest(broken(framed_axis(placed.glyph.depth), view))


def framed_axis(depth: Array) -> Array:
    """Ось с полями: у края массива её построение срывается."""
    return axis_of(cv2.copyMakeBorder(depth, 3, 3, 3, 3, cv2.BORDER_CONSTANT))[3:-3, 3:-3]


def keep_real(add: Array, depth: Array) -> Array:
    """Оставляет в добавке места, где краски нет на самой оси штриха; каёмка вдоль целого штриха отбрасывается."""
    fresh = (add > INK) & (depth < INK)
    count, labels = cv2.connectedComponents(fresh.astype(np.uint8), connectivity=8)
    lost = framed_axis(add) & fresh
    keep = np.bincount(labels[lost], minlength=count) >= MIN_LOST
    keep[0] = False
    # Край добавки мягкий: полутон образца рядом с оставленным куском тоже нужен.
    zone = cv2.dilate(keep[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.where(zone, add, 0)


def donor_layer(letters: Sequence[Placed], shape: tuple[int, int], depth: Array) -> Array:
    """Глубина краски, которую добавляют образцы букв."""
    layer = np.zeros(shape, np.float32)
    for placed in letters:
        h, w = placed.glyph.depth.shape
        y, x = placed.top, placed.left
        if y < 0 or x < 0 or y + h > shape[0] or x + w > shape[1]:
            continue
        glyph = np.clip(placed.glyph.depth / 0.9, 0, 1) * BLACK
        view = np.s_[y : y + h, x : x + w]
        layer[view] = np.maximum(layer[view], keep_real(glyph, depth[view]))
    return layer


def stroke_width(depth: Array) -> float:
    """Толщина штриха целых букв рядом, px."""
    ink = (depth > INK).astype(np.uint8)
    axis = axis_of(depth)
    values = cv2.distanceTransform(ink, cv2.DIST_L2, 5)[axis]
    return float(np.clip(2 * np.median(values), 3, 9)) if len(values) > 30 else 5.0


def snap(lines: Sequence[Line], seen: Array, width: float) -> list[Array]:
    """Притягивает ломаные буквы к уцелевшей краске: общий сдвиг, затем каждая точка поперёк штриха."""
    points = [np.array(line, np.float32) for line in lines if len(line) > 1]
    if not points:
        return []
    blurred = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), max(width / 3, 1))

    def score(shift: tuple[float, float]) -> float:
        canvas = np.zeros(seen.shape, np.uint8)
        for line in points:
            cv2.polylines(canvas, [np.round((line + shift) * 16).astype(np.int32)], False, 1, 2, cv2.LINE_8, 4)
        return float(blurred[canvas > 0].sum())

    shifts = [(float(dx), float(dy)) for dy in range(-SNAP, SNAP + 1) for dx in range(-SNAP, SNAP + 1)]
    best = max(shifts, key=lambda s: score(s) - 0.4 * float(np.hypot(*s)))
    return [_pull(line + np.array(best, np.float32), blurred) for line in points]


def _pull(line: Array, blurred: Array) -> Array:
    out = line.copy()
    h, w = blurred.shape
    for k, point in enumerate(line):
        ahead = line[min(k + 1, len(line) - 1)] - line[max(k - 1, 0)]
        length = float(np.hypot(*ahead))
        if length < 1e-3:
            continue
        across = np.array([-ahead[1], ahead[0]]) / length
        steps = np.arange(-3, 4)
        spots = np.round(point + steps[:, None] * across).astype(int)
        inside = (spots[:, 0] >= 0) & (spots[:, 0] < w) & (spots[:, 1] >= 0) & (spots[:, 1] < h)
        value = np.where(inside, blurred[spots[:, 1].clip(0, h - 1), spots[:, 0].clip(0, w - 1)], 0) - 0.03 * abs(steps)
        # Там, где краски нет вовсе, точка остаётся на месте.
        if value.max() > 0.35:
            out[k] = point + steps[int(value.argmax())] * across
    return out


def line_layer(lines: Sequence[Array], shape: tuple[int, int], width: float, depth: Array) -> Array:
    """Глубина краски, которую добавляют ломаные."""
    scale = 4
    canvas = np.zeros((shape[0] * scale, shape[1] * scale), np.uint8)
    for line in lines:
        spots = np.round((np.asarray(line) + 0.5) * scale * 16).astype(np.int32)
        cv2.polylines(canvas, [spots], False, 255, max(round(width * scale), 1), cv2.LINE_AA, 4)
    layer = cv2.resize(canvas, (shape[1], shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 * BLACK
    return keep_real(cv2.GaussianBlur(layer, (0, 0), SOFT), depth)


def paint(image: Array, layer: Array, paper: Array, colour: Array) -> Array:
    """Кадр с добавленной краской: темнеет только то, что светлее добавки."""
    level = paper[..., None] * np.ones(3, np.float32)
    target = level + (colour[None, None] - level) * layer[..., None]
    out = np.where(layer[..., None] > 0.02, np.minimum(image, target), image)
    return np.asarray(np.clip(out, 0, 255).round(), np.uint8)


def ink_colour(image: Array, depth: Array) -> Array:
    """Цвет целой краски рядом, BGR."""
    solid = cv2.erode((depth > 0.8).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.median(image[solid], axis=0).astype(np.float32) if solid.sum() > 30 else np.full(3, 15, np.float32)


def seen_ink(before: Array, after: Array) -> Array:
    """Уцелевшая краска по глубине до и после правки."""
    return (after > INK) | (before > SEEN)


__all__ = ["GAP", "Line", "donor_layer", "ink_colour", "line_layer", "lost_length", "paint", "seen_ink", "snap"]
