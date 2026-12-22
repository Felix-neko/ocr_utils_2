"""Сличение двух разметок одного кадра: оверлей двумя цветами и доля совпадения.

Синим — только первая разметка, оранжевым — только вторая, зелёным — обе. Контуры рисуются своим цветом, поэтому видно
и небольшой сдвиг границ.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np

from ocr_utils_2._review import Array
from ocr_utils_2.baseline_exclusions.model import Region
from ocr_utils_2.baseline_exclusions.overlay import FILL_ALPHA, LINE_ALPHA, on_paper
from ocr_utils_2.baseline_exclusions.render import (
    BG,
    TEXT,
    View,
    draw_texts,
    save_jpeg,
    strip,
    text_width,
    window,
    with_grid,
)

FIRST_COLOUR: Final = (230, 90, 0)
SECOND_COLOUR: Final = (0, 120, 255)
BOTH_COLOUR: Final = (60, 160, 40)
# Зона считается найденной второй разметкой, если накрыта ею хотя бы на эту долю площади.
FOUND_SHARE: Final = 0.5
_ALPHA: Final = FILL_ALPHA + 0.1
_LINE: Final = 2


@dataclass(frozen=True)
class Agreement:
    """Насколько совпали две разметки кадра.

    Attributes:
        iou: Пересечение площадей к объединению (1.0, если обе пусты).
        first: Зон в первой разметке.
        first_found: Из них накрыто второй не меньше чем на ``FOUND_SHARE``.
        second: Зон во второй разметке.
        second_found: Из них накрыто первой не меньше чем на ``FOUND_SHARE``.
        missed: Комментарии зон первой, которых нет во второй.
        extra: Комментарии зон второй, которых нет в первой.
    """

    iou: float
    first: int
    first_found: int
    second: int
    second_found: int
    missed: tuple[str, ...]
    extra: tuple[str, ...]


def _polygon(region: Region, view: View) -> np.ndarray:
    points = [view.to_canvas(x, y) for x, y in region.points]
    return np.round(np.array(points)).astype(np.int32)


def _mask(polygons: Sequence[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [polygon], 1)
    return mask.astype(bool)


def _not_covered(regions: Sequence[Region], polygons: Sequence[np.ndarray], other: np.ndarray) -> list[str]:
    """Комментарии зон, накрытых маской ``other`` меньше чем на ``FOUND_SHARE``."""
    shape = (other.shape[0], other.shape[1])
    result = []
    for region, polygon in zip(regions, polygons, strict=True):
        own = _mask([polygon], shape)
        if float((own & other).sum()) < FOUND_SHARE * float(own.sum()):
            result.append(region.comment)
    return result


def _legend(names: tuple[str, str], width: int) -> Array:
    canvas = np.full((40, width, 3), BG, np.uint8)
    items = [(f"только {names[0]}", FIRST_COLOUR), (f"только {names[1]}", SECOND_COLOUR), ("совпало", BOTH_COLOUR)]
    texts = []
    x = 10
    for label, colour in items:
        cv2.rectangle(canvas, (x, 10), (x + 30, 30), on_paper(colour, _ALPHA), -1)
        if colour != BOTH_COLOUR:
            cv2.rectangle(canvas, (x, 10), (x + 30, 30), on_paper(colour, LINE_ALPHA), 2)
        texts.append(((x + 38, 10), label, TEXT, 17))
        x += 38 + text_width(label, 17) + 30
    return draw_texts(canvas, texts)


def compare_overlay(
    path: Path, first: Sequence[Region], second: Sequence[Region], names: tuple[str, str], out: Path
) -> Agreement:
    """Рисует обе разметки кадра на одной картинке и считает совпадение.

    Args:
        path: Путь кадра.
        first: Зоны первой разметки.
        second: Зоны второй разметки.
        names: Названия разметок для легенды.
        out: Куда записать JPEG.

    Returns:
        Совпадение разметок.
    """
    image, view = window(path)
    shape = (image.shape[0], image.shape[1])
    polygons_a = [_polygon(r, view) for r in first]
    polygons_b = [_polygon(r, view) for r in second]
    mask_a, mask_b = _mask(polygons_a, shape), _mask(polygons_b, shape)
    fill = image.copy()
    fill[mask_a & ~mask_b] = FIRST_COLOUR
    fill[mask_b & ~mask_a] = SECOND_COLOUR
    fill[mask_a & mask_b] = BOTH_COLOUR
    drawn = cv2.addWeighted(fill, _ALPHA, image, 1 - _ALPHA, 0)
    line = drawn.copy()
    for polygons, colour in ((polygons_a, FIRST_COLOUR), (polygons_b, SECOND_COLOUR)):
        for polygon in polygons:
            cv2.polylines(line, [polygon], True, colour, _LINE, cv2.LINE_AA)
    drawn = cv2.addWeighted(line, LINE_ALPHA, drawn, 1 - LINE_ALPHA, 0)

    union = int((mask_a | mask_b).sum())
    missed = _not_covered(first, polygons_a, mask_b)
    extra = _not_covered(second, polygons_b, mask_a)
    result = Agreement(
        iou=int((mask_a & mask_b).sum()) / union if union else 1.0,
        first=len(first),
        first_found=len(first) - len(missed),
        second=len(second),
        second_found=len(second) - len(extra),
        missed=tuple(missed),
        extra=tuple(extra),
    )
    body = with_grid(drawn, view)
    width = body.shape[1]
    title = f"{path.parent.name}/{path.name} — зон: {names[0]} {len(first)}, {names[1]} {len(second)}"
    parts = [strip([f"{title}; совпадение площадей (IoU) {result.iou:.2f}"], width), body, _legend(names, width)]
    notes = [f"только {names[0]}: {c}" for c in missed] + [f"только {names[1]}: {c}" for c in extra]
    if notes:
        parts.append(strip(notes, width, 17))
    save_jpeg(np.vstack(parts), out)
    return result
