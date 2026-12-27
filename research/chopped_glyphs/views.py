"""Картинки для моделей: листы слов, строки с рамкой, увеличенное слово с сеткой; пересчёт координат вырез ↔ кадр."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from chopped_glyphs.common import Array

Box = tuple[int, int, int, int]
BLUE, RED, GREEN = (200, 120, 0), (0, 0, 220), (0, 150, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Window:
    """Окно кадра ``x, y, w, h`` и его увеличение; координаты модели — 0..1000 по обеим сторонам."""

    x: int
    y: int
    w: int
    h: int
    scale: float

    def to_frame(self, point: Sequence[float]) -> tuple[float, float]:
        """Точка модели → пиксели кадра (центр пикселя — целое число)."""
        return self.x + point[0] / 1000 * self.w - 0.5, self.y + point[1] / 1000 * self.h - 0.5

    def to_model(self, x: float, y: float) -> tuple[int, int]:
        """Пиксель кадра → шкала 0..1000."""
        return round((x + 0.5 - self.x) / self.w * 1000), round((y + 0.5 - self.y) / self.h * 1000)


def cut(image: Array, box: Box) -> Array:
    """Вырез; за краем кадра — белое."""
    x, y, w, h = box
    out = np.full((h, w, 3), 255, np.uint8)
    y0, y1, x0, x1 = max(y, 0), min(y + h, image.shape[0]), max(x, 0), min(x + w, image.shape[1])
    if y1 > y0 and x1 > x0:
        out[y0 - y : y1 - y, x0 - x : x1 - x] = image[y0:y1, x0:x1]
    return out


def zoom(image: Array, scale: float) -> Array:
    """Плавное увеличение."""
    return np.asarray(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))


def strong(image: Array) -> Array:
    """Вырез с поднятым контрастом: серый след краски становится виден."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper = cv2.GaussianBlur(cv2.dilate(gray, np.ones((25, 25), np.uint8)), (0, 0), 8)
    level = np.clip((gray / np.maximum(paper, 1) - 0.62) / 0.33, 0, 1) * 255
    return np.asarray(cv2.cvtColor(level.astype(np.uint8), cv2.COLOR_GRAY2BGR))


def grow(box: Box, dx: int, dy: int) -> Box:
    """Рамка с полями."""
    return box[0] - dx, box[1] - dy, box[2] + 2 * dx, box[3] + 2 * dy


def numbered(tiles: Sequence[Array], width: int = 1500) -> Array:
    """Лист: плитки по порядку строками не шире ``width``, номер слева от каждой."""
    gutter, rows, line = 64, [], []
    limit = max(width, max(t.shape[1] for t in tiles) + gutter)
    used = 0
    for number, tile in enumerate(tiles, 1):
        if line and used + gutter + tile.shape[1] > limit:
            rows.append(_row(line, limit, gutter))
            line, used = [], 0
        line.append((number, tile))
        used += gutter + tile.shape[1]
    rows.append(_row(line, limit, gutter))
    return np.vstack(rows)


def _row(line: Sequence[tuple[int, Array]], width: int, gutter: int) -> Array:
    row = np.full((max(t.shape[0] for _, t in line) + 16, width, 3), 255, np.uint8)
    left = 0
    for number, tile in line:
        left += gutter
        row[8 : 8 + tile.shape[0], left : left + tile.shape[1]] = tile
        cv2.putText(row, str(number), (left - 56, 8 + tile.shape[0] // 2 + 10), FONT, 1.0, RED, 2)
        left += tile.shape[1]
    row[-1] = 180
    return row


def detect_sheet(after: Sequence[tuple[Array, Box]], scale: float = 2.5) -> Array:
    """Лист слов после правки."""
    return numbered([zoom(cut(image, grow(box, 6, 6)), scale) for image, box in after])


def line_sheet(places: Sequence[tuple[Array, Array, Box]], scale: float = 2.2) -> Array:
    """Места тремя полосами (до, усиленное «до», после) с соседними словами; слово в рамке."""
    tiles = []
    for before, after, box in places:
        view = grow(box, 130, 12)
        source = cut(before, view)
        strips = []
        for strip in (source, strong(source), cut(after, view)):
            big = zoom(strip, scale)
            corner = (int((130 - 5) * scale), int(6 * scale))
            cv2.rectangle(big, corner, (int((135 + box[2]) * scale), big.shape[0] - int(6 * scale)), RED, 2)
            strips.append(big)
        tiles.append(np.vstack(strips))
    return numbered(tiles, 100)


def letter_sheet(places: Sequence[tuple[Array, Array, Box]], scale: float = 3.5, width: int = 1500) -> Array:
    """Слова без соседей: сверху исходник с контрастом, снизу после правки."""
    tiles = []
    for before, after, box in places:
        view = grow(box, 4, 8)
        tiles.append(zoom(np.vstack([strong(cut(before, view)), cut(after, view)]), scale))
    return numbered(tiles, width)


def joint_sheet(places: Sequence[tuple[Array, Array, Box]], *, native: bool = False) -> Array:
    """Сверху слово в строке, снизу отдельно в том же порядке с теми же номерами."""
    if native:
        a = line_sheet(places, 1)
        b = letter_sheet(places, 1, a.shape[1])
    else:
        a, b = line_sheet(places), letter_sheet(places)
    w = max(a.shape[1], b.shape[1])
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in (a, b)]
    return np.vstack([tiles[0], np.zeros((20, w, 3), np.uint8), tiles[1]])


def with_grid(image: Array, step: int = 100) -> Array:
    """Сетка 0..1000 с подписями в полях по всем четырём сторонам: само слово подписи не закрывают."""
    h, w = image.shape[:2]
    mixed = image.copy()
    for value in range(0, 1001, step):
        x, y = min(round(value / 1000 * w), w - 1), min(round(value / 1000 * h), h - 1)
        cv2.line(mixed, (x, 0), (x, h - 1), BLUE, 1)
        cv2.line(mixed, (0, y), (w - 1, y), BLUE, 1)
    return np.asarray(cv2.addWeighted(mixed, 0.6, image, 0.4, 0))


def margins(image: Array, step: int = 100) -> Array:
    """Поля с подписями координат."""
    pad = 46
    h, w = image.shape[:2]
    out = np.full((h + 2 * pad, w + 2 * pad, 3), 255, np.uint8)
    out[pad : pad + h, pad : pad + w] = image
    for value in range(0, 1001, step):
        x, y = pad + round(value / 1000 * w), pad + round(value / 1000 * h)
        for top in (pad - 10, pad + h + 24):
            cv2.putText(out, str(value), (x - 18, top), FONT, 0.55, BLUE, 1, cv2.LINE_AA)
        for left in (2, pad + w + 4):
            cv2.putText(out, str(value), (left, y + 6), FONT, 0.55, BLUE, 1, cv2.LINE_AA)
    return out


def word_view(
    image: Array,
    window: Window,
    frames: Sequence[tuple[int, Box]] = (),
    grid: int = 100,
    drawn: Sequence[Sequence[Sequence[float]]] = (),
) -> Array:
    """Увеличенное слово: сетка с шагом ``grid`` (0 — без неё), рамки глифов с номерами, прошлые линии."""
    big = zoom(cut(image, (window.x, window.y, window.w, window.h)), window.scale)
    if grid:
        big = with_grid(big, grid)
    for number, (x, y, w, h) in frames:
        left, top = round((x - window.x) * window.scale), round((y - window.y) * window.scale)
        cv2.rectangle(big, (left, top), (left + round(w * window.scale), top + round(h * window.scale)), RED, 1)
        cv2.putText(big, str(number), (left + 3, max(top - 5, 18)), FONT, 0.7, RED, 2, cv2.LINE_AA)
    size = np.array([big.shape[1], big.shape[0]]) / 1000
    for line in drawn:
        cv2.polylines(big, [np.round(np.array(line) * size).astype(np.int32)], False, GREEN, 3, cv2.LINE_AA)
    return margins(big, grid) if grid else big
