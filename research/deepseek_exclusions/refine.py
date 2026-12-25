"""Небольшое расширение зон: модель ставит точки почти верно, но слишком близко к краске.

Притягивание к краске (связные куски под полигоном с припуском) на наборе настройки дало ту же полноту, что простое
расширение, и испортило даже разметку Sonnet, поэтому осталось только расширение.
"""

from __future__ import annotations

from typing import Final

import cv2
import numpy as np

from ocr_utils_2.baseline_exclusions.model import AGENT_DIGITS, Region

GROW: Final = 0.002
_SIDE: Final = 4000


def grow_region(region: Region, size: tuple[int, int], by: float = GROW) -> Region:
    """Расширяет полигон во все стороны.

    Args:
        region: Зона.
        size: Ширина и высота кадра: доли по осям разные.
        by: Насколько, доля длинной стороны кадра.

    Returns:
        Расширенная зона.
    """
    scale = _SIDE / max(size)
    width, height = round(size[0] * scale), round(size[1] * scale)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(region.points) * (width, height)).astype(np.int32)], 1)
    diameter = 2 * round(by * _SIDE) + 1
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 0.0005 * _SIDE, True)[:, 0, :]
    points = [(round(min(1.0, x / width), AGENT_DIGITS), round(min(1.0, y / height), AGENT_DIGITS)) for x, y in outline]
    return Region(kind=region.kind, points=points, comment=region.comment)
