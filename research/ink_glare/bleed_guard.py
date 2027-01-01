"""Локальные запреты после отсмотра пар до и после zones5."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import csv
from pathlib import Path

from PIL import Image

from ink_glare.detect import Array
from ocr_utils_2._sidecar import file_sha256

Box = tuple[int, int, int, int]
TABLE = "просвечивание.csv"
UNSUPPORTED = "пока не умеем восстанавливать"
PENDING = "проверить"
ALLOW = "разрешить"
EMPTY = "нет кандидатов"


def raw_box(box: Box, size: tuple[int, int], orientation: int) -> Box:
    """Из координат листа после EXIF в пиксели JPEG для restore_folder и pen."""
    x, y, w, h = box
    if orientation in (5, 6, 7, 8):
        x, y, w, h = y, x, h, w
    if orientation in (2, 3, 7, 8):
        x = size[0] - x - w
    if orientation in (3, 4, 6, 7):
        y = size[1] - y - h
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > size[0] or y + h > size[1]:
        raise ValueError(f"Рамка {box} выходит за границы кадра")
    return x, y, w, h


def load(
    table: Path, paths: Sequence[Path], mode: str | None = None, *, raw: bool = True
) -> dict[Path, tuple[Box, ...]]:
    """Проверить отсмотр до запуска пула. Хеш связывает рамки с кадром даже после копирования."""
    records = defaultdict(list)
    with table.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            records[row["sha256"]].append(row)
    result = {}
    for path in paths:
        rows = records.get(file_sha256(path))
        if not rows:
            raise ValueError(f"Отсутствует кадр или изменён исходник {path}")
        with Image.open(path) as source:
            size, orientation = source.size, source.getexif().get(274, 1)
        boxes = []
        for record in rows:
            if mode and record["mode"] != mode:
                raise ValueError(f"Для {path} проверен другой режим zones5")
            status = record["status"]
            if status == EMPTY and not record["x"]:
                continue
            if status not in (UNSUPPORTED, ALLOW):
                raise ValueError(f"Нужен отсмотр {path}, {record['side']}, №{record['id']} ({status})")
            box = (int(record["x"]), int(record["y"]), int(record["w"]), int(record["h"]))
            original = raw_box(box, size, orientation)
            if status == UNSUPPORTED:
                boxes.append(original if raw else box)
        result[path] = tuple(boxes)
    return result


def intersects(box: Box, protected: Sequence[Box]) -> bool:
    """Запрещать всю заявку на букву или слово, даже если задет только край."""
    x, y, w, h = box
    return any(x < a + c and a < x + w and y < b + d and b < y + h for a, b, c, d in protected)


def preserve(before: Array, after: Array, boxes: Sequence[Box], layer: Array | None = None) -> None:
    """Вернуть исходные пиксели внутри рамок и занулить дорисовку от соседних слов."""
    for x, y, w, h in boxes:
        after[y : y + h, x : x + w] = before[y : y + h, x : x + w]
        if layer is not None:
            layer[y : y + h, x : x + w] = 0
