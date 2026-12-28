"""Тонкие соединения на цветной печати с большим контрастом толщины штрихов."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from ink_glare.detect import Array


@dataclass(frozen=True)
class _Stem:
    """Высокий штрих, середина и смещение его концов относительно середины."""

    x: float
    top: int
    bottom: int
    bends: tuple[float, float]


def _stems(letters: Array, size: float) -> list[_Stem]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(letters.astype(np.uint8))
    result = []
    for tag, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not (0.82 * size < h < 1.17 * size and 0.13 * size < w < 0.56 * size):
            continue
        dy, dx = np.nonzero(labels[y : y + h, x : x + w] == tag)
        middle = dx[abs(dy - h / 2) < 0.15 * h].mean()
        start = dx[dy < 0.16 * h].mean()
        end = dx[dy > 0.84 * h].mean()
        result.append(_Stem(x + middle, int(y), int(y + h - 1), (start - middle, end - middle)))
    return sorted(result, key=lambda stem: stem.x)


def _arc(gray: Array, left: _Stem, right: _Stem, index: int, size: float) -> Array | None:
    """Два конца дуги должны смотреть друг на друга, между ними нужен след."""
    y1, y2 = (left.top, right.top) if index == 0 else (left.bottom, right.bottom)
    x1, x2 = left.x + left.bends[index], right.x + right.bends[index]
    mid = round((x1 + x2) / 2)
    y = round((y1 + y2) / 2)
    if not (size * 0.12 < x2 - x1 < size * 0.55 and 4 <= y < gray.shape[0] - 4):
        return None
    profile = gray[y - 4 : y + 5, mid - 1 : mid + 2].mean(1)
    # От JPEG сигнал иногда остаётся всего в нескольких уровнях. Требуем
    # локальный минимум в ожидаемой вершине и светлую бумагу по обе стороны.
    peak = int(profile[2:7].argmin()) + 2
    if min(profile[:2].mean(), profile[-2:].mean()) - profile[peak] < 2:
        return None
    t = np.linspace(0, 1, 25)
    sign = 1 if index == 0 else -1
    bow = 4 * t * (1 - t)
    height = max(1.5, size * 0.055)
    x = x1 + t * (x2 - x1)
    # Учитываем смещение вершины в пределах одного пикселя из-за JPEG.
    offset = np.clip(y + peak - 4 - (y1 + y2) / 2, -1, 1)
    curve = y1 + t * (y2 - y1) + sign * height * (1 - bow) + offset * bow
    return np.column_stack((x, curve))


def _straight(gray: Array, left: _Stem, right: _Stem, size: float) -> Array | None:
    """Прямая перемычка допустима только при однозначном контрасте с двух сторон."""
    x = (left.x + right.x) / 2
    top = (left.top + right.top) / 2
    bottom = (left.bottom + right.bottom) / 2
    mid = (top + bottom) / 2
    side = max(2, round(size * 0.08))
    half = round(size * 0.18)
    dy = np.arange(-half, half + 1)
    # У диагонали ищем провал яркости между двумя параллельными
    # отрезками. Поля у стоек слишком зашумлены для оценки наклона.
    col = np.rint(x - dy * (right.x - left.x) / (bottom - top)).astype(int)
    row = round(mid) + dy
    trace = gray[row, col].astype(float)
    outside = np.stack((gray[row, col - side], gray[row, col + side])).astype(float)
    gap = outside - trace
    diagonal = gap.mean(1).min() >= 3 and np.mean(gap.min(0) > 0) >= 0.45
    # Верхняя перекладина должна быть видна посередине зазора,
    # где до вертикальных штрихов не дотягивается сглаживание.
    a, b = round(top), round(x)
    if a < side or a + side + 1 >= len(gray):
        return None
    central = gray[a - side : a + side + 2, b - side + 1 : b + side]
    bands = central.mean(1)
    horizontal = min(bands[0], bands[-1]) - min(bands[side : side + 2]) >= 5
    if horizontal == diagonal:
        return None
    if diagonal:
        return np.array([[left.x, left.bottom - 1], [right.x, right.top + 1]])
    return np.array([[left.x, left.top + 1], [right.x, right.top + 1]])


def hairlines(src: Array, letters: Array, protection: Array, size: float) -> Array:
    """Покрытие тонких перемычек в пределах защищённой строки, без оценки пигмента."""
    alpha = np.zeros(letters.shape, np.float32)
    if size < 24:
        return alpha
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    stems = _stems(letters, size)
    stems = [stem for stem in stems if stem.top >= 4 and stem.bottom < len(gray) - 4]
    for left, right in pairwise(stems):
        if not 0.48 * size < right.x - left.x < 0.88 * size:
            continue
        if max(abs(left.top - right.top), abs(left.bottom - right.bottom)) > 0.11 * size:
            continue
        # У «О» обе половины изогнуты внутрь. Отдельные скобки
        # без двух следов соединять нельзя.
        if min(left.bends) >= 0.065 * size and max(right.bends) <= -0.065 * size:
            top = _arc(gray, left, right, 0, size)
            bottom = _arc(gray, left, right, 1, size)
            if top is None or bottom is None:
                continue
            paths = [top, bottom]
        elif max(map(abs, left.bends + right.bends)) < 0.06 * size and right.x - left.x < 0.66 * size:
            bridge = _straight(gray, left, right, size)
            if bridge is None:
                continue
            paths = [bridge]
        else:
            continue
        x1, x2 = int(left.x) + 1, int(right.x)
        y1, y2 = min(left.top, right.top) - 3, max(left.bottom, right.bottom) + 4
        if y1 < 0 or y2 > gray.shape[0]:
            continue
        rect = np.s_[y1:y2, x1:x2]
        if (
            not protection[rect].all()
            or letters[y1 + int(0.25 * size) : y2 - int(0.25 * size), round((x1 + x2) / 2)].any()
        ):
            continue
        shape = (y2 - y1, x2 - x1)
        high = np.zeros((4 * shape[0], 4 * shape[1]), np.uint8)
        for arc in paths:
            points = np.rint((arc - [x1, y1]) * 4 + 1.5).astype(np.int32)
            cv2.polylines(high, [points], False, 255, max(2, round(0.125 * size)), cv2.LINE_AA)
        alpha[rect] = cv2.resize(high, shape[::-1], interpolation=cv2.INTER_AREA) / 255
    return alpha
