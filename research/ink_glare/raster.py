"""Печатный растр на исходном развороте. Координаты до EXIF, включая внутренние надписи."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ocr_utils_2._sidecar import file_sha256

Array = NDArray[Any]
Mask = NDArray[np.bool_]
Point = tuple[int, int]
Box = tuple[int, int, int, int]
CELL = 96
SKIP = "растр — пока не восстанавливаем"
TABLE = "растр.csv"


@dataclass(frozen=True)
class Area:
    """Контур целой репродукции. Ненадёжные границы тоже защищаем до отсмотра."""

    polygon: tuple[Point, ...]
    review: bool = False


@dataclass(frozen=True)
class Protection:
    """Одна маска на все операции с одним исходником. Пустая не занимает память кадра."""

    mask: Mask | None = None

    def intersects(self, box: Box) -> bool:
        """Проверить рамку x, y, ширина, высота."""
        x, y, w, h = box
        return self.mask is not None and bool(self.mask[max(0, y) : max(0, y + h), max(0, x) : max(0, x + w)].any())

    def hide(self, image: Array) -> Array:
        """Убрать внутренние строки из анализа цвета, поиска слов и банка букв."""
        if self.mask is None:
            return image
        visible = image.copy()
        visible[self.mask] = 255
        return visible

    def clear(self, layer: Array) -> None:
        """Исключить растр из рабочей области или обнулить вес правки."""
        if self.mask is not None:
            layer[self.mask] = 0

    def preserve(self, source: Array, result: Array, layer: Array) -> None:
        """Гарантия перед записью, включая растушёвку и выход за границы буквы."""
        if self.mask is not None:
            np.copyto(result, source, where=self.mask[..., None])
            self.clear(layer)


def protection(shape: tuple[int, ...], areas: Sequence[Area]) -> Protection:
    """Растеризовать полигоны по отдельности, чтобы перекрытия не давали дыр."""
    if not areas:
        return Protection()
    mask = np.zeros(shape[:2], np.uint8)
    for area in areas:
        cv2.fillPoly(mask, [np.asarray(area.polygon, np.int32)], 1)
    return Protection(mask.view(np.bool_))


def _peaks(gray: Array) -> tuple[Mask, Mask]:
    """Ищем пару ортогональных пиков в полуспектре окна. Память ограничена одной полосой."""
    s = CELL
    h, w = gray.shape[0] // s, gray.shape[1] // s
    windows = gray[: h * s, : w * s].reshape(h, s, w, s).transpose(0, 2, 1, 3)
    hann = np.outer(np.hanning(s), np.hanning(s)).astype(np.float32)
    frequency = np.hypot(np.fft.fftfreq(s)[:, None], np.fft.rfftfreq(s))
    band = (frequency >= 0.18) & (frequency <= 0.32)
    broad = frequency > 0.025
    # Для ЭКО шаг около 4,4 пикселя по диагонали. 3x3 собирает и нецелые частоты.
    a = np.arange(12, 21)
    # У крупного растра другая ориентация. В этой полосе часто встречаются буквы,
    # поэтому требуем двух сильных пиков относительно всего спектра.
    dy, dx = np.nonzero((frequency[2:18, 2:18] >= 0.12) & (frequency[2:18, 2:18] <= 0.18))
    dy, dx = dy + 2, dx + 2
    weak = np.zeros((h, w), bool)
    strong = np.zeros_like(weak)
    for i, row in enumerate(windows):
        data = row.astype(np.float32)
        data -= data.mean((1, 2), keepdims=True)
        power = (np.abs(np.fft.rfft2(data * hann)) / (s * s * 0.25)) ** 2
        peaks = cv2.boxFilter(power.reshape(w * s, -1), -1, (3, 3), normalize=False).reshape(power.shape)
        first = peaks[:, a[:, None], a[None, :]]
        second = peaks[:, -a[:, None], a[None, :]].transpose(0, 2, 1)
        pair = np.minimum(first, second).max((1, 2))
        weak[i] = (pair > 0.3) & (pair > 0.045 * power[:, band].sum(1))
        # У линованной таблицы пики в полосе есть, но их доля во всём спектре мала.
        total = power[:, broad].sum(1)
        strong[i] = weak[i] & (pair > 0.005 * total)
        coarse = np.minimum(peaks[:, dy, dx], peaks[:, -dx, dy]).max(1)
        strong[i] |= (coarse > 8) & (coarse > 0.08 * total)
        weak[i] |= (coarse > 4) & (coarse > 0.05 * total)
    return weak, strong


def _groups(hits: Mask) -> tuple[Array, Array]:
    kernel = np.ones((3, 3), np.uint8)
    count = cv2.boxFilter(hits.astype(np.uint8), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    filled = cv2.morphologyEx((count >= 4).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(filled)
    return labels, stats


def _seeds(weak: Mask, strong: Mask) -> Iterator[Box]:
    core, stats = _groups(strong)
    valid = (core > 0) & (stats[core, 4] >= 5)
    labels, stats = _groups(weak)
    for index in np.unique(labels[valid]):
        if index:
            x, y, w, h = (int(n) * CELL for n in stats[index, :4])
            yield x, y, x + w, y + h


@dataclass(frozen=True)
class _Edge:
    score: float
    slope: float
    intercept: float


def _border(gray: Array, start: int, end: int, guess: int, sign: int) -> _Edge:
    """Максимальный перепад между светлым полем и краем снимка вдоль наклонной прямой."""
    rim = (end - start) // 10
    y = np.arange(start + rim, end - rim, 6)[:, None]
    centre = (start + end) / 2
    x = np.arange(max(12, guess - 180), min(gray.shape[1] - 12, guess + 181))
    difference = gray[y, x + sign * 9].astype(np.float32) - gray[y, x - sign * 5]
    difference = difference.clip(-12, 35)
    best = _Edge(0, 0, guess)
    # Перебираем от малого наклона к большому. Одинаково хорошие края часто бывают у рамок.
    for step in sorted(range(-40, 41), key=abs):
        slope = step * 0.002
        offsets = np.rint((y - centre) * slope).astype(int)
        indices = np.arange(len(x))[None, :] + offsets
        samples = np.take_along_axis(difference, indices.clip(0, len(x) - 1), axis=1)
        score = np.where((indices >= 0) & (indices < len(x)), samples, 0).mean(0)
        peak = int(score.argmax())
        if score[peak] > best.score:
            best = _Edge(float(score[peak]), slope, float(x[peak] - centre * slope))
    return best


def _corner(vertical: _Edge, horizontal: _Edge) -> Point:
    x = (vertical.intercept + vertical.slope * horizontal.intercept) / (1 - vertical.slope * horizontal.slope)
    return round(x), round(horizontal.slope * x + horizontal.intercept)


def _outline(gray: Array, seed: Box) -> Area:
    x, y, u, v = seed
    edges = [
        _border(gray, y, v, x, -1),
        _border(gray, y, v, u, 1),
        _border(gray.T, x, u, y, -1),
        _border(gray.T, x, u, v, 1),
    ]
    review = False
    for i, (edge, limit) in enumerate(zip(edges, (x, u, y, v), strict=True)):
        centre = (y + v) / 2 if i < 2 else (x + u) / 2
        distance = edge.intercept + centre * edge.slope - limit
        if edge.score < 12 or abs(distance) > 165 or abs(edge.slope) >= 0.078:
            review = True
        if edge.score < 8 or distance * (1 if i % 2 else -1) < -CELL:
            # При слабом крае оставляем запас вокруг последней ячейки до ручной сверки.
            edges[i] = _Edge(0, 0, limit + (32 if i % 2 else -32))
            review = True
    left, right, top, bottom = edges
    corners = []
    for a, b, dx, dy in ((left, top, -1, -1), (right, top, 1, -1), (right, bottom, 1, 1), (left, bottom, -1, 1)):
        px, py = _corner(a, b)
        corners.append((min(max(px + dx * 18, 0), gray.shape[1] - 1), min(max(py + dy * 18, 0), gray.shape[0] - 1)))
    contour = np.int32(corners)
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < 0.55 * (u - x) * (v - y):
        return Area(((x, y), (u - 1, y), (u - 1, v - 1), (x, v - 1)), True)
    return Area(tuple(corners), review)


def detect(bgr: Array) -> list[Area]:
    """Выделить репродукции на двух половинах исходника, включая бледные части вокруг ядра."""
    if min(bgr.shape[:2]) < CELL * 3:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    portrait = gray.shape[0] > gray.shape[1]
    if portrait:
        gray = gray.T.copy()
    weak, strong = _peaks(gray)
    middle = gray.shape[1] // 2
    split = round(middle / CELL)
    areas: list[Area] = []
    blurred = None
    for lo, hi in ((0, split), (split, weak.shape[1])):
        for x, y, u, v in _seeds(weak[:, lo:hi], strong[:, lo:hi]):
            if blurred is None:
                blurred = cv2.GaussianBlur(gray, (0, 0), 2)
            area = _outline(blurred, (x + lo * CELL, y, u + lo * CELL, v))
            points = tuple((min(px, middle - 1) if lo == 0 else max(px, middle), py) for px, py in area.polygon)
            if portrait:
                points = tuple((py, px) for px, py in points)
            areas.append(Area(points, area.review))
    result: list[Area] = []
    for area in sorted(areas, key=lambda a: -cv2.contourArea(np.int32(a.polygon))):
        if not any(
            all(cv2.pointPolygonTest(np.int32(other.polygon), pt, True) >= -24 for pt in area.polygon)
            for other in result
        ):
            result.append(area)
    return result


def detect_protection(bgr: Array) -> Protection:
    """Маска в координатах входного массива."""
    return protection(bgr.shape, detect(bgr))


def from_source(bgr: Array, path: Path, table: Path | None) -> Protection:
    """Повторить проверенные контуры только для совпадающего исходника, даже при смене имени."""
    if table is None:
        return detect_protection(bgr)
    return protection(bgr.shape, load_areas(path, bgr.shape, table))


def load_areas(path: Path, shape: tuple[int, ...], table: Path) -> list[Area]:
    """Проверить привязку контуров к JPEG и границы в координатах до EXIF."""
    digest = file_sha256(path)
    with table.open(encoding="utf-8-sig", newline="") as stream:
        values = {
            (row["polygons"], row.get("review") == "1") for row in csv.DictReader(stream) if row["sha256"] == digest
        }
    if len(values) != 1:
        raise ValueError(f"Нет однозначной разметки растра для {path} в {table}")
    polygons, review = values.pop()
    shapes = json.loads(polygons)
    h, w = shape[:2]
    if not isinstance(shapes, list):
        raise ValueError(f"Нужен список полигонов для {path}")
    areas = []
    for points in shapes:
        if (
            not isinstance(points, list)
            or len(points) < 3
            or not all(
                isinstance(p, list)
                and len(p) == 2
                and all(type(v) is int for v in p)
                and 0 <= p[0] < w
                and 0 <= p[1] < h
                for p in points
            )
            or cv2.contourArea(np.int32(points)) == 0
        ):
            raise ValueError(f"Некорректный контур растра для {path}")
        areas.append(Area(tuple((x, y) for x, y in points), review))
    return areas


def orient(
    path: Path, guard: Protection, *images: Array, inverse: bool = False
) -> tuple[Protection, tuple[Array, ...]]:
    """Применить поворот EXIF к картинкам и маске или вернуть их в координаты JPEG."""
    with Image.open(path) as source:
        orientation = source.getexif().get(274, 1)
    if inverse and orientation in (6, 8):
        orientation = 14 - orientation
    transform = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(orientation)
    if transform is None:
        return guard, images
    if guard.mask is not None:
        guard = Protection(np.asarray(Image.fromarray(guard.mask).transpose(transform)))
    return guard, tuple(np.asarray(Image.fromarray(image).transpose(transform)) for image in images)
