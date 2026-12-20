"""Меры по краске: накрыта ли вся краска надписи, верен ли угол и сколько честных строк снято зря.

Площадные меры Exp 4–6 (IoU с эталонным четырёхугольником) считают и пустую бумагу, и зазоры между строками. Для опор
важно другое: ни одна буква надписи не должна остаться вне запретной зоны.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from typing import Any
import zlib

import cv2
import numpy as np
from research.deepseek_layout.ink_lines import BoolArray, InkPage, slant_deg

GROW_MM = 1.0
# Доля краски в контуре эталона, с которой надпись считается вывороткой (белым по тёмному).
REVERSED_INK_SHARE = 0.55


def rasterize(regions: Sequence[Mapping[str, Any]], size: tuple[int, int], *, use_quad: bool = True) -> BoolArray:
    """Маска областей модели (``quad`` или ``bbox`` в 0..1000) на рабочей копии."""
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    for region in regions:
        quad = region.get("quad") if use_quad else None
        if not quad:
            x0, y0, x1, y1 = region["bbox"]
            quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        points = np.array([[x * width / 1000.0, y * height / 1000.0] for x, y in quad])
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return np.asarray(mask > 0, dtype=np.bool_)


def phrase_ink(page: InkPage, phrase: Mapping[str, Any], honest: Sequence[Mapping[str, Any]]) -> BoolArray:
    """Краска надписи: компоненты, лежащие в контуре эталона, без прямых строк честного текста."""
    width, height = page.size
    contour = rasterize([phrase], (width, height))
    if page.ink[contour].mean() >= REVERSED_INK_SHARE:
        # Выворотка: светлые буквы на тёмной плашке. Буквы — то, что внутри контура НЕ закрашено.
        # Светлое, которое выходит к краю контура, — бумага вокруг плашки, а не буква.
        light = (contour & ~page.ink).astype(np.uint8)
        _, parts = cv2.connectedComponents(light, connectivity=4)
        rim = contour & ~(cv2.erode(contour.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        outside = np.unique(parts[rim])
        return np.asarray((light > 0) & ~np.isin(parts, outside), dtype=np.bool_)
    region = contour.astype(np.uint8)
    margin = max(1, round(page.px(GROW_MM)))
    region = np.asarray(cv2.dilate(region, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)), dtype=np.uint8)
    count = int(page.labels.max()) + 1
    inside = np.bincount(page.labels[region > 0], minlength=count)
    total = np.bincount(page.labels.ravel(), minlength=count)
    chosen = inside >= 0.5 * np.maximum(total, 1)
    chosen[0] = False
    honest_mask = rasterize(honest, (width, height)) if honest else np.zeros((height, width), np.bool_)
    for line in page.lines:
        cx, cy = line.centre
        at = honest_mask[min(height - 1, max(0, round(cy))), min(width - 1, max(0, round(cx)))]
        if at and abs(slant_deg(page.lines, line)) < 3.0:
            chosen[list(line.glyphs)] = False
    return np.asarray(chosen[page.labels] & page.ink, dtype=np.bool_)


def pack_mask(mask: BoolArray) -> dict[str, Any]:
    """Упаковать маску в JSON: рамка и сжатые биты."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return {"box": [0, 0, 0, 0], "bits": ""}
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    bits = zlib.compress(np.packbits(mask[y0:y1, x0:x1]).tobytes(), 9)
    return {"box": [x0, y0, x1, y1], "bits": base64.b64encode(bits).decode("ascii")}


def unpack_mask(packed: Mapping[str, Any], shape: tuple[int, int]) -> BoolArray:
    """Распаковать маску, сохранённую :func:`pack_mask`."""
    mask = np.zeros(shape, np.bool_)
    x0, y0, x1, y1 = packed["box"]
    if x1 > x0:
        raw = np.frombuffer(zlib.decompress(base64.b64decode(packed["bits"])), np.uint8)
        mask[y0:y1, x0:x1] = np.unpackbits(raw, count=(y1 - y0) * (x1 - x0)).reshape(y1 - y0, x1 - x0).astype(bool)
    return mask


def ink_coverage(phrases: Sequence[BoolArray], zone: BoolArray) -> list[float]:
    """Доля краски каждой надписи внутри запретной зоны."""
    return [float(zone[phrase].mean()) if phrase.any() else 1.0 for phrase in phrases]


def lines_cut(page: InkPage, zone: BoolArray, hazard: BoolArray, share: float = 0.2) -> tuple[int, int]:
    """Сколько честных горизонтальных строк задето зоной: ``(задето, всего)``.

    Честная строка — не вертикальная, без краски эталонных надписей. Задета, если зона закрывает больше ``share`` её
    краски: из такой строки опору уже не построить.
    """
    cut = total = 0
    for line in page.lines:
        if abs(line.angle_deg) > 20.0 or len(line.glyphs) < 6:
            continue
        x0, y0, x1, y1 = (int(v) for v in line.box)
        window = (slice(max(0, y0), y1 + 2), slice(max(0, x0), x1 + 2))
        own = np.isin(page.labels[window], line.glyphs)
        if not own.any() or hazard[window][own].mean() > 0.1:
            continue
        total += 1
        cut += bool(zone[window][own].mean() > share)
    return cut, total
