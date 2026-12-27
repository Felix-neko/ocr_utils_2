"""Признаки остаточной порчи. До и после — одна и та же фотография без пересжатия."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

from chopped_glyphs.find import Box, Word, find_words
import cv2
import numpy as np

from ink_glare.detect import Array, find_glare, ink_depth, picture_mask, sheet_mask


@dataclass(frozen=True)
class Region:
    """Рамка слова и признаки распада штрихов."""

    box: Box
    fragments: float
    pale: float
    changed: bool
    ends: int
    facing: int
    crumbs: int
    faint: float
    density: float
    slope: float = 0.0
    offset: int = 0
    height: int = 0


def strip(image: Array, box: Box, slope: float, offset: int, height: int) -> Array:
    """Взять полосу вдоль строки без интерполяции, с нулевой глубиной вне рамки."""
    x, y, w, h = box
    patch = image[y : y + h, x : x + w]
    if not height:
        return patch
    col = np.arange(w)
    row = np.arange(height)[:, None] + offset + np.rint(col * slope).astype(int)
    return np.where((row >= 0) & (row < h), patch[row.clip(0, h - 1), col], 0)


def endpoints(mask: Array, size: float) -> tuple[int, int]:
    """Концы скелета в теле строки и пары встречных концов с белым промежутком."""
    pad = np.pad(mask.astype(np.uint8), 1)
    skeleton = cv2.ximgproc.thinning(pad * 255) // 255
    neighbors = cv2.boxFilter(skeleton, -1, (3, 3), normalize=False)
    y, x = np.nonzero((skeleton != 0) & (neighbors == 2))
    if not len(x):
        return 0, 0
    inner = (y > mask.shape[0] * 0.22) & (y < mask.shape[0] * 0.78)
    # От каждого конца прослеживаем короткую ветвь до развилки, чтобы отличить засечку.
    wy, wx = y.copy(), x.copy()
    py, px = y.copy(), x.copy()
    live = np.ones_like(y, dtype=bool)
    oy, ox = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]).T
    for _ in range(max(2, round(size * 0.14))):
        cy, cx = wy[:, None] + oy, wx[:, None] + ox
        step = (skeleton[cy, cx] > 0) & ((cy != py[:, None]) | (cx != px[:, None]))
        live &= step.sum(1) == 1
        which = np.argmax(step, axis=1)
        py, px = wy, wx
        wy, wx = wy + oy[which] * live, wx + ox[which] * live
    dx, dy = x[:, None] - x, y[:, None] - y
    dist = np.hypot(dx, dy)
    length = np.maximum(np.hypot(x - wx, y - wy), 1)
    facing = ((x - wx) * dx + (y - wy) * dy) > 0.7 * length * dist
    # Вектор от конца к продолжению направлен против ветви.
    a, b = np.nonzero(np.triu(facing & facing.T & (dist > 2) & (dist < size * 0.52) & (inner[:, None] | inner), 1))
    gaps = pad[(y[a] + y[b]) // 2, (x[a] + x[b]) // 2] == 0
    return int(inner.sum()), int(gaps.sum())


def regions(before: Array, after: Array, *, tilted: bool = False) -> tuple[float, list[Region]]:
    """Слова всей страницы, включая неизменённые места с обрывками."""
    words, size = find_words(before, after, tilted=tilted)
    original = ink_depth(before)[0]
    depth = ink_depth(after)[0]
    result = [r for word in words if (r := word_region(word, size, original, depth)) is not None]
    return size, result


def word_region(word: Word, size: float, original: Array, depth: Array) -> Region | None:
    """Измерить слово в прямой рамке либо в полосе вдоль строки."""
    _, _, w, h = word.box
    band = word.band or (0.0, 0, 0)
    if w < 0.7 * size or (band[2] or h) > 2.6 * size:
        return None
    ink = (strip(depth, word.box, *band) > 0.48).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    areas = stats[:, 4]
    keep = areas >= 6
    keep[0] = False
    small = keep & (stats[:, 2] < size * 0.68) & (stats[:, 3] < size * 0.68)
    crumbs = int(small.sum())
    solid = keep[labels]
    if not solid.any():
        return None
    source = strip(original, word.box, *band)[solid]
    faint = float((source < 0.44).mean())
    if not (word.changed or word.pale > 0 or crumbs or faint > 0.08):
        return None
    ends, gaps = endpoints(solid, size)
    return Region(
        word.box,
        word.score,
        word.pale,
        word.changed,
        ends,
        gaps,
        crumbs,
        round(faint, 3),
        round(float(solid.mean()), 3),
        *band,
    )


def both_regions(before: Array, after: Array) -> tuple[float, list[Region], list[Region], Array]:
    """Два набора рамок за один проход. Перемеряем только слова с наклоном."""
    words, size = find_words(before, after, tilted=True)
    original = ink_depth(before)[0]
    depth = ink_depth(after)[0]
    base = []
    tilted = []
    for word in words:
        item = word_region(word, size, original, depth)
        if item is not None:
            tilted.append(item)
        # Высокие дополнительные рамки отсекаются прежним ограничением 2.6 строчной.
        plain = item if word.band is None else word_region(replace(word, band=None), size, original, depth)
        if plain is not None:
            base.append(plain)
    return size, base, tilted, depth


def forecast(image: Array) -> list[tuple[int, int, float]]:
    """B. На исходнике считаем распад одной слабой компоненты на островки тёмной краски."""
    depth, paper = ink_depth(image)
    valid = sheet_mask(image, paper) & ~picture_mask(image, depth)
    soft = ((depth > 0.17) & valid).astype(np.uint8)
    _, roots, stats, _ = cv2.connectedComponentsWithStats(soft)
    _, hard, parts, _ = cv2.connectedComponentsWithStats(((depth > 0.49) & valid).astype(np.uint8))
    # Вложенные компоненты: каждый остров лежит в единственной компоненте слабой краски.
    yy, xx = np.nonzero(hard)
    owners = np.zeros(len(parts), np.int32)
    owners[hard[yy, xx]] = roots[yy, xx]
    usable = parts[:, 4] >= 6
    usable[0] = False
    islands = np.bincount(owners[usable], minlength=len(stats))
    dark = np.bincount(owners[usable], parts[usable, 4], minlength=len(stats))
    x, y, w, h, area = stats.T
    valid = (h > 13) & (h < 85) & (w > 6) & (w < 125) & (area > 80)
    valid[0] = False
    loss = np.clip(1 - dark / area.clip(1), 0, 1)
    penalty = np.minimum(5, islands - 1).clip(0) * loss + np.maximum(0, loss - 0.65) * 2
    return [
        (int(x[i] + w[i] // 2), int(y[i] + h[i] // 2), round(float(penalty[i]), 3))
        for i in np.flatnonzero(valid & (penalty > 0))
    ]


def belongs(x: float, y: float, line: Array, side: str) -> bool:
    """Сторона по оси сгиба в центре объекта."""
    return side == "whole" or (x < line[0] * y + line[1]) == (side == "left")


def measure(
    before: Array, after: Array, line: Array, sides: list[str], *, tilted: bool = False
) -> tuple[dict[str, list[Region]], float]:
    """Общие вычисления для сторон одного разворота."""
    size, items = regions(before, after, tilted=tilted)
    return split_regions(items, line, sides), size


def split_regions(items: list[Region], line: Array, sides: list[str]) -> dict[str, list[Region]]:
    """Разделить уже измеренные слова по одной и той же прямой сгиба."""
    return {
        s: [item for item in items if belongs(item.box[0] + item.box[2] / 2, item.box[1] + item.box[3] / 2, line, s)]
        for s in sides
    }


def baselines(before: Array, after: Array, line: Array, side: str) -> dict[str, float]:
    """A и B. Прогноз вычисляется только на исходнике."""
    start = time.monotonic()
    points = forecast(before)
    scores = sorted([v for x, y, v in points if belongs(x, y, line, side)], reverse=True)
    mid = time.monotonic()
    prior = find_glare(before)
    post = find_glare(after)
    split = round(float(np.polyval(line, before.shape[0] / 2)) * prior.score.shape[1] / before.shape[1])
    cols = {"left": slice(None, split), "right": slice(split, None), "whole": slice(None)}[side]
    return dict(
        raw=sum(scores[:10]),
        peak=max(scores, default=0),
        raw_time=mid - start,
        base_time=time.monotonic() - mid,
        severity=prior.severity(cols),
        top=prior.top(cols),
        area=prior.area(cols),
        post=post.severity(cols),
    )
