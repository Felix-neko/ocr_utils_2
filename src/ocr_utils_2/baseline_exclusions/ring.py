"""Кольцо по контуру круга: зона закрывает саму окружность, а ровный текст внутри остаётся опорой.

Полигон сайдкара — простой контур без дыр, поэтому кольцо делится на две половины, которые стыкуются встык.
"""

from __future__ import annotations

import math
from typing import Final

from ocr_utils_2.baseline_exclusions.model import RegionsError

# Ширина кольца внутрь от внешнего контура, доля ширины кадра.
RING_WIDTH: Final = 0.02
_MIN_POINTS: Final = 8


def ring_halves(
    outer: list[tuple[float, float]], size: tuple[int, int], width: float = RING_WIDTH
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Делает из внешнего контура круга или овала две половины кольца.

    Args:
        outer: Внешний контур в долях кадра, по порядку обхода, не меньше 8 точек.
        size: Ширина и высота кадра в пикселях: доли по осям разные, ширина кольца считается в пикселях.
        width: Ширина кольца, доля ширины кадра.

    Returns:
        Два полигона в долях кадра; вместе они покрывают всё кольцо.

    Raises:
        RegionsError: Мало точек или круг не шире двух колец (его надо обводить целиком).
    """
    if len(outer) < _MIN_POINTS:
        raise RegionsError(f"для кольца нужно не меньше {_MIN_POINTS} точек контура, дано {len(outer)}")
    if width <= 0:
        raise RegionsError(f"ширина кольца должна быть больше нуля: {width}")
    frame_w, frame_h = size
    pixels = [(x * frame_w, y * frame_h) for x, y in outer]
    cx = sum(x for x, _ in pixels) / len(pixels)
    cy = sum(y for _, y in pixels) / len(pixels)
    step = width * frame_w
    inner: list[tuple[float, float]] = []
    for x, y in pixels:
        radius = math.hypot(x - cx, y - cy)
        if radius <= 2 * step:
            raise RegionsError("круг слишком мал для кольца: обводите целиком")
        keep = 1 - step / radius
        inner.append(((cx + (x - cx) * keep) / frame_w, (cy + (y - cy) * keep) / frame_h))
    middle = len(outer) // 2
    first = outer[: middle + 1] + inner[: middle + 1][::-1]
    second = [*outer[middle:], outer[0], inner[0], *inner[middle:][::-1]]
    return first, second
