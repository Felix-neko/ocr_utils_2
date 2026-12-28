"""Геометрия разворота для поиска разорванных букв."""

from __future__ import annotations

from pathlib import Path
import time

from chopped_glyphs.common import read
import cv2
import numpy as np
from PIL import Image

from ink_glare.detect import Array
from ink_glare.restore_fast import restore_fast
from ocr_utils_2.spread_defects.gutter import find_fold


def read_pair(path: Path, *, color_ink: str | None = None) -> tuple[Array, Array, float]:
    """Запустить zones5 в координатах restore_folder, затем применить EXIF к обоим массивам."""
    before = read(path)
    start = time.monotonic()
    after = restore_fast(before, color_ink=color_ink, source=path)[0] if color_ink else restore_fast(before)[0]
    elapsed = time.monotonic() - start
    with Image.open(path) as source:
        orientation = source.getexif().get(274, 1)
    transform = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(orientation)
    if transform is not None:
        before = np.asarray(Image.fromarray(before).transpose(transform))
        after = np.asarray(Image.fromarray(after).transpose(transform))
    return before, after, elapsed


def fold_line(before: Array) -> Array:
    """Если сгиб ушёл к наружному краю, уточнить поиск в центральной полосе снимка."""
    gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    line, cut = find_fold(gray)
    if abs(np.polyval(line, h / 2) / w - 0.5) > 0.073 or cut > 0.18:
        margin = round(w * 0.32)
        central, _ = find_fold(gray[:, margin : w - margin])
        central[1] += margin
        return central
    return line
