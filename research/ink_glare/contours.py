"""Продолжение подтверждённого контура через цепочку уцелевших фрагментов краски."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Points = NDArray[np.float64]
Box = tuple[int, int, int, int]
SAMPLES = 4  # На пиксель длины хорды.


@dataclass(frozen=True)
class Stroke:
    """Разреженная маска добавки. Координаты относятся к исходному кадру."""

    x: NDArray[np.intp]
    y: NDArray[np.intp]
    limit: Image


def _spline(points: Points) -> Points:
    # Параметр — длина ломаной. Независимые x и y нужны, чтобы проходить
    # через вертикальную касательную и вершину пера без перестановки осей.
    chords = np.diff(points, axis=0)
    lengths = np.linalg.norm(chords, axis=1)
    if np.any(lengths < 3) or np.any(lengths > 96):
        raise ValueError("Расстояние между опорами контура должно быть от 3 до 96 пикселей")
    unit = chords / lengths[:, None]
    if np.any((unit[1:] * unit[:-1]).sum(axis=1) < 0.25):
        raise ValueError("Резкий угол. Разделите контур на плавные участки")
    tangents = np.gradient(points, np.r_[0, lengths.cumsum()], axis=0)
    paths = []
    for i, size in enumerate(lengths):
        t = np.linspace(0, 1, int(np.ceil(size * SAMPLES)), endpoint=False)[:, None]
        # Кубическая интерполяция Эрмита. Обе соседние дуги имеют общую касательную.
        path = points[i] + t**2 * (3 - 2 * t) * chords[i]
        path += size * t * (1 - t) * ((1 - t) * tangents[i] - t * tangents[i + 1])
        paths.append(path)
    return np.vstack([*paths, points[-1]])


def _profiles(gray: Image, axis: Points, offsets: Points) -> tuple[Points, Image]:
    delta = np.gradient(axis, axis=0)
    normal = np.column_stack((-delta[:, 1], delta[:, 0])) / np.linalg.norm(delta, axis=1)[:, None]
    grid = axis[None] + offsets[:, None, None] * normal
    profile = cv2.remap(gray, grid.astype(np.float32), None, cv2.INTER_LINEAR)
    return normal, profile


def _center(gray: Image, axis: Points, width: int) -> Points:
    # Субпиксельное уточнение по краске. Ограничиваем сдвиг, чтобы соседняя
    # дуга не стянула к себе весь просвет. В пустоте остаётся исходная кривая.
    offsets = np.arange(-width / 2 - 1, width / 2 + 1.25, 0.5)
    normal, profile = _profiles(gray, axis, offsets)
    ink = np.maximum(0, 180.0 - profile)
    shift = np.sum(ink * offsets[:, None], axis=0) / np.maximum(ink.sum(axis=0), 180)
    shift = cv2.GaussianBlur(shift[None], (0, 0), SAMPLES * width / 2)[0]
    return axis + np.clip(shift, -1, 1)[:, None] * normal


def _check_trace(gray: Image, axis: Points, width: int) -> NDArray[np.bool_]:
    # Поперечные профили различают настоящий просвет, сужение штриха и
    # неточное попадание подсказки в уже целую линию.
    radius = width / 2
    offsets = np.arange(-radius - 2.5, radius + 2.75, 0.5)
    _, profile = _profiles(gray, axis, offsets)
    dark = profile < 128
    visible = dark[np.abs(offsets) <= radius * 0.7].any(axis=0)
    edges = np.diff(np.r_[False, ~visible, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    gaps = (ends - starts) / SAMPLES
    if not visible[0] or not visible[-1] or visible.mean() < 0.5 or np.any(gaps > min(72, width * 24)):
        raise ValueError("Слишком мало опор или длинный разрыв контура")
    # Регулярные пробелы одинаковой длины характерны для пунктира.
    indices = np.flatnonzero(gaps >= 1)
    for i, j, k in zip(indices, indices[1:], indices[2:], strict=False):
        sizes = gaps[[i, j, k]]
        steps = np.diff(starts[[i, j, k]])
        if sizes.min() >= 1.5 and sizes.max() <= 1.5 * sizes.min() and steps.max() <= 1.25 * steps.min():
            raise ValueError("Повторяющиеся пробелы контура похожи на пунктир")
    thickness = dark[np.abs(offsets) <= radius].sum(axis=0) / 2
    weak = thickness < 0.72 * width
    # Запрещаем заход на другой штрих по бокам разрыва. Учитываем и
    # поперечную линию, которая маскирует сам разрыв на коротком участке.
    sides = dark[[0, -1]]
    if np.median(thickness[visible]) < 0.6 * width:
        raise ValueError("Толщина подсказки заметно больше толщины штриха")
    near = cv2.dilate(weak.astype(np.uint8)[None], np.ones((1, 2 * width * SAMPLES + 1), np.uint8))[0] > 0
    if np.any(near & sides.all(axis=0)):
        raise ValueError("Разрыв контура пересекает поперечный штрих")
    return weak


def _check_contacts(gray: Image, axis: Points, stroke: Stroke, width: int) -> None:
    # На крутом повороте сбоку может оказаться край самого штриха. Проверяем
    # контакт с чужой компонентой по фактической добавке, а не по всей полосе.
    margin = int(np.ceil(width / 2 + 2))
    left, top = np.floor(axis.min(axis=0)).astype(int) - margin
    right, bottom = np.ceil(axis.max(axis=0)).astype(int) + margin
    patch = (gray[top : bottom + 1, left : right + 1] < 128).astype(np.uint8)
    labels = cv2.connectedComponents(patch)[1]
    x, y = np.rint(axis).astype(int).T
    allowed = np.unique(labels[y - top, x - left])
    added = np.zeros_like(patch)
    added[stroke.y - top, stroke.x - left] = stroke.limit < 128
    around = cv2.dilate(added, np.ones((3, 3), np.uint8)) > 0
    if np.any(~np.isin(labels[around & (patch > 0)], allowed)):
        raise ValueError("Добавка коснётся постороннего штриха")
    final = cv2.connectedComponents(patch | added)[1]
    touched = final[y - top, x - left]
    if np.any((touched != 0) & (touched != touched[0])) or np.any(final[added > 0] != touched[0]):
        raise ValueError("Контур остался разорванным. Уточните опоры")


def _raster(gray: Image, axis: Points, width: int, weak: NDArray[np.bool_]) -> Stroke:
    # Расстояние до ближайшей точки оси вычисляется в узкой полосе даже для
    # длинных диагоналей. Каждый пиксель достаётся только одному сечению.
    r = (width + 1) / 2
    margin = int(np.ceil(r))
    dy, dx = np.mgrid[-margin : margin + 1, -margin : margin + 1].reshape(2, -1, 1)
    x, y = np.rint(axis).astype(int).T
    xx, yy = x + dx, y + dy
    distances = np.hypot(xx - axis[:, 0], yy - axis[:, 1])
    row, step = np.nonzero((distances < r) & (gray[yy, xx] >= 128))
    d = distances[row, step]
    pixels = yy[row, step] * gray.shape[1] + xx[row, step]
    order = np.lexsort((d, pixels))
    first = order[np.unique(pixels[order], return_index=True)[1]]
    keep = first[weak[step[first]] & (step[first] > 0) & (step[first] < len(axis) - 1)]
    y, x = np.divmod(pixels[keep], gray.shape[1])
    limit = np.rint(255 - 225 * np.minimum(1, r - d[keep])).astype(np.uint8)
    return Stroke(x, y, limit)


def prepare(result: Image, boxes: Sequence[Box], guides: Sequence[Sequence[int]]) -> list[Stroke]:
    """Проверить все подсказки на усиленном кадре до любых дорисовок."""
    patches: dict[Box, Image] = {}
    strokes: list[Stroke] = []
    for guide in guides:
        if len(guide) < 7 or len(guide) % 2 != 1 or not 2 <= guide[0] <= 10:
            raise ValueError("Для контура нужны толщина от 2 до 10 и минимум три пары координат")
        width = guide[0]
        points = np.array(guide[1:], dtype=np.float64).reshape(-1, 2)
        axis = _spline(points)
        margin = int(np.ceil(width / 2 + 3.5))
        left, top = axis.min(axis=0) - margin
        right, bottom = axis.max(axis=0) + margin
        for x, y, w, h in boxes:
            if x <= left and y <= top and right < x + w and bottom < y + h:
                break
        else:
            raise ValueError("Контур, включая поля, должен помещаться внутри одной области")
        # Локальные координаты дают ту же точность remap, что и при просмотре
        # одной вырезки. Не выделяем серую копию всего разворота.
        box = (x, y, w, h)
        if box not in patches:
            patches[box] = cv2.cvtColor(result[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        gray = patches[box]
        points -= (x, y)
        axis -= (x, y)
        px, py = points.astype(int).T
        if np.any(gray[py, px] >= 128):
            raise ValueError("Каждая опора контура должна попадать на уцелевшую краску")
        axis = _center(gray, axis, width)
        weak = _check_trace(gray, axis, width)
        stroke = _raster(gray, axis, width, weak)
        _check_contacts(gray, axis, stroke, width)
        strokes.append(Stroke(stroke.x + x, stroke.y + y, stroke.limit))
    return strokes


def apply(result: Image, mask: Image, strokes: Sequence[Stroke]) -> None:
    """Закрыть только просветы, сохраняя тёмные участки и метки других правок."""
    for stroke in strokes:
        x, y = stroke.x, stroke.y
        if any(np.any(mask[y + j, x + i] == 223) for i in (-1, 0, 1) for j in (-1, 0, 1)):
            raise ValueError("Выбранные контуры повторяются или пересекаются")
        before = result[y, x]
        after = np.minimum(before, stroke.limit[:, None])
        changed = np.any(before != after, axis=1) & (mask[y, x] <= 127)
        result[y[changed], x[changed]] = after[changed]
        mask[y[changed], x[changed]] = 223
