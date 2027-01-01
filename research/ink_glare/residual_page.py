"""Геометрия разворота для поиска разорванных букв."""

from __future__ import annotations

from pathlib import Path
import time

from chopped_glyphs.common import read

from ink_glare import raster
from ink_glare.detect import Array
from ink_glare.detect import fold_line as fold_line
from ink_glare.restore_fast import restore_fast


def read_pair(path: Path, *, color_ink: str | None = None) -> tuple[Array, Array, float]:
    """Запустить zones5 в координатах restore_folder, затем применить EXIF к обоим массивам."""
    before, after, elapsed, _ = read_protected(path, color_ink=color_ink)
    return before, after, elapsed


def read_protected(
    path: Path, *, color_ink: str | None = None, raster_table: Path | None = None
) -> tuple[Array, Array, float, raster.Protection]:
    """Два полных кадра и общий запрет в координатах поиска разрывов."""
    before = read(path)
    start = time.monotonic()
    guard = raster.from_source(before, path, raster_table)
    after = restore_fast(before, color_ink=color_ink, source=path, guard=guard)[0]
    elapsed = time.monotonic() - start
    guard, (before, after) = raster.orient(path, guard, before, after)
    return before, after, elapsed, guard
