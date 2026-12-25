"""Совмещение чистой копии страницы с кадром, где та же страница бликует.

Поднятая страница изогнута, поэтому после гомографии идёт плотное уточнение оптическим потоком на сглаженных картах
краски. Качество совмещения меряется корреляцией по плиткам: плохие плитки в попиксельный счёт не идут.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]

QUALITY_TILE = 128


@dataclass(frozen=True)
class Aligned:
    """Чистая копия в системе координат кадра с бликом."""

    image: Array
    """BGR, размер вырезанной страницы кадра с бликом."""  # noqa: RUF001
    quality: Array
    """float32[gy, gx]: корреляция сглаженной краски по плиткам ``QUALITY_TILE``; 0 — нет данных."""
    inliers: int


def _points(gray: Array) -> tuple[Array, Array]:
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    keys, desc = cv2.SIFT.create(5000).detectAndCompute(small, None)
    return np.asarray([k.pt for k in keys], np.float32) / 0.25, np.sqrt(
        desc / np.maximum(desc.sum(1, keepdims=True), 1)
    )


def _ink(gray: Array, sigma: float) -> Array:
    paper = cv2.GaussianBlur(cv2.dilate(gray, np.ones((41, 41), np.uint8)).astype(np.float32), (0, 0), 15)
    depth = np.clip(1 - gray / np.maximum(paper, 1), 0, 1)
    # Насыщение: блик снижает глубину краски, для совмещения важна форма, а не чернота.
    return np.asarray(cv2.GaussianBlur(np.minimum(depth, 0.35) / 0.35, (0, 0), sigma))


def match_page(clean: Array, glare: Array, columns: tuple[int, int]) -> tuple[Array, int] | None:
    """Гомография «страница кадра с бликом → чистый кадр» и число инлаеров (серые кадры)."""
    pc, dc = _points(clean)
    x0, x1 = columns
    pg, dg = _points(glare[:, x0:x1])
    if len(pc) < 40 or len(pg) < 40:
        return None
    index = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
    good = [m[0] for m in index.knnMatch(dg, dc, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 40:
        return None
    src = pg[[m.queryIdx for m in good]] + np.float32([x0, 0])
    dst = pc[[m.trainIdx for m in good]]
    matrix, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 12.0, maxIters=3000)
    if matrix is None or int(mask.sum()) < 30:
        return None
    return matrix, int(mask.sum())


def align(clean: Array, glare: Array, columns: tuple[int, int], found: tuple[Array, int]) -> Aligned:
    """Переводит ``clean`` в координаты страницы ``glare[:, x0:x1]`` по найденной ``match_page`` гомографии."""
    matrix, inliers = found
    x0, x1 = columns
    matrix = matrix @ np.array([[1, 0, x0], [0, 1, 0], [0, 0, 1]], np.float64)
    g_clean = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    g_glare = cv2.cvtColor(glare[:, x0:x1], cv2.COLOR_BGR2GRAY)
    height, width = g_glare.shape
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    base = cv2.perspectiveTransform(np.stack([xs, ys], -1).reshape(-1, 1, 2), matrix).reshape(height, width, 2)
    ink_glare = _ink(g_glare, 1.5)
    ink_clean = _ink(g_clean, 1.5)
    flow_total = np.zeros((height, width, 2), np.float32)
    for scale in (0.25, 0.5):
        maps = base + flow_total
        warped = cv2.remap(ink_clean, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR)
        size = (int(width * scale), int(height * scale))
        a, b = (
            np.asarray(cv2.resize(v, size, interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
            for v in (ink_glare, warped)
        )
        dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow = dis.calc(a, b, None)
        # Сглаживание не даёт потоку искажать отдельные буквы: бумага гнётся плавно.
        flow = cv2.GaussianBlur(np.dstack([cv2.medianBlur(flow[..., k], 5) for k in (0, 1)]), (0, 0), 40 * scale)
        flow_total += cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR) / scale
    maps = base + flow_total
    image = cv2.remap(clean, maps[..., 0], maps[..., 1], cv2.INTER_CUBIC, borderValue=(0, 0, 0))
    warped = _ink(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 1.5)
    gy, gx = height // QUALITY_TILE, width // QUALITY_TILE
    quality = np.zeros((gy, gx), np.float32)
    for r in range(gy):
        for c in range(gx):
            box = np.s_[r * QUALITY_TILE : (r + 1) * QUALITY_TILE, c * QUALITY_TILE : (c + 1) * QUALITY_TILE]
            u, v = ink_glare[box].ravel(), warped[box].ravel()
            if u.std() > 0.05 and v.std() > 0.05:
                quality[r, c] = float(np.corrcoef(u, v)[0, 1])
    return Aligned(image, quality, inliers)
