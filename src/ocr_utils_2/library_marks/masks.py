"""Маска закраса кадра по разметке из таблицы."""

from __future__ import annotations

from ocr_utils_2._review import Array
from ocr_utils_2.library_marks.model import Mark
from ocr_utils_2.library_marks.refine import Outline, erase_mask
from ocr_utils_2.library_marks.tables import FrameMarks


def _outline(mark: Mark, width: int, height: int) -> Outline:
    return Outline([(x * width, y * height) for x, y in mark.points], mark.mode.value)


def frame_mask(image: Array, frame: FrameMarks) -> Array:
    """Маска закраса.

    Args:
        image: Кадр в отображаемой ориентации, полный размер.
        frame: Разметка кадра.

    Returns:
        Логическая маска размера кадра.
    """
    height, width = image.shape[:2]
    marks = [_outline(m, width, height) for m in frame.marks]
    return erase_mask(image, marks, [_outline(k, width, height) for k in frame.keeps])
