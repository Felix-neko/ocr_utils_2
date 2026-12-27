"""Предложения по разрывам штриховой графики. Все опоры ищутся до дорисовки."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
import csv
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from ocr_utils_2.spread_defects.overlay_frame import header_strip

Image = NDArray[np.uint8]
Points = NDArray[np.float64]
Box = tuple[int, int, int, int]
Join = tuple[int, int, int, int]
MAX_SPAN = 40
DASH_CONTEXT = 120


@dataclass(frozen=True)
class _Tip:
    """Конец и направление продолжения в координатах вырезки."""

    point: Points
    direction: Points
    width: float
    extent: int
    support: Points


@dataclass(frozen=True)
class Bridge:
    """Один проверяемый пропуск. Координаты конца и пикселей относятся ко всему кадру."""

    ends: Join
    width: float
    x: NDArray[np.intp]
    y: NDArray[np.intp]
    limit: Image


def _tips(ink: Image, extent_map: NDArray[np.int32]) -> Iterator[_Tip]:
    axis = cv2.ximgproc.thinning(ink, thinningType=cv2.ximgproc.THINNING_GUOHALL) // 255
    neighbours = cv2.filter2D(axis, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)
    radii = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    h, w = ink.shape
    for y, x in np.argwhere((axis > 0) & (neighbours == 2)).tolist():
        if min(x, y, w - x - 1, h - y - 1) < 3:
            continue
        extent = int(extent_map[y, x])
        path = [(x, y)]
        # До первого ответвления. За углом или развилкой уже другая касательная.
        while len(path) < 25 and 0 < x < w - 1 and 0 < y < h - 1:
            around = axis[y - 1 : y + 2, x - 1 : x + 2]
            steps = [(x + u - 1, y + v - 1) for v, u in np.argwhere(around).tolist()]
            forward = [p for p in steps if p not in path[-2:]]
            if len(forward) != 1:
                break
            x, y = forward[0]
            path.append((x, y))
        if len(path) < 8:
            continue
        points = np.asarray(path, dtype=np.float64)
        # У конца измеряем направление и ширину как раньше. Дальний участок
        # пригодится только для оценки кривизны крутой дуги.
        local = points[:17]
        span = np.linalg.norm(local[-1] - local[0])
        if span < 0.94 * (len(local) - 1):
            continue
        # Расстояние измерено до центра первого белого пикселя по обе стороны.
        thickness = float(np.median([radii[v, u] for u, v in path[2:17]])) * 2 - 1
        if thickness > min(10, span / 2):
            continue
        # Усреднение на двух коротких участках подавляет ступеньки пиксельной оси.
        direction = points[:3].mean(axis=0) - points[5:10].mean(axis=0)
        norm = np.linalg.norm(direction)
        if norm < 3:
            continue
        yield _Tip(points[0], direction / norm, max(1.0, thickness), extent, points[2:])


def _dashed(ink: Image, a: _Tip, b: _Tip, shift: Points) -> bool:
    # Ищем похожий пробел за соседним штрихом с каждой стороны. Продолжаем ось,
    # пока не найдена вторая часть пунктира или конец доступного контекста.
    chord = b.point - a.point
    size = hypot(*chord)
    tangent = chord / size
    normal = np.array([-tangent[1], tangent[0]])
    directions = tangent + np.linspace(-0.2, 0.2, 9)[:, None] * normal
    for tip, sign in ((a, -1), (b, 1)):
        lines = tip.point + shift + sign * np.arange(DASH_CONTEXT)[:, None] * directions[:, None, :]
        # Узкая полоса подавляет ложные пробелы на неровных границах штриха.
        strip = lines[:, None, :, :] + np.linspace(-0.45, 0.45, 5)[:, None, None] * tip.width * normal
        grid = strip.reshape(-1, DASH_CONTEXT, 2).astype(np.float32)
        samples = cv2.remap(ink, grid, None, cv2.INTER_NEAREST)
        center = samples.reshape(len(lines), -1, DASH_CONTEXT).max(1).astype(bool)
        # Оцениваем пробел по лучам, которые дольше всего остаются в штрихе.
        first_length = np.argmax(np.c_[~center, np.ones(len(center), bool)], axis=1)
        for dark in center[first_length >= first_length.max() - 2]:
            edges = np.diff(np.r_[False, dark, False].astype(np.int8))
            starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            if len(starts) < 2 or starts[0] != 0 or stops[0] < 6:
                continue
            gap = starts[1] - stops[0]
            if stops[1] - starts[1] >= 6 and max(1, 0.4 * size - tip.width) <= gap <= 1.4 * size:
                return True
    return False


def _curve(a: _Tip, b: _Tip, same_component: bool) -> Points | None:
    chord = b.point - a.point
    size = hypot(*chord)
    # Для разделения графики и коротких фрагментов подписей нужна длинная опора.
    extent = max(a.extent, b.extent)
    if extent < max(34, 1.8 * size, 7 * min(a.width, b.width)):
        return None
    if size < 2 or size > min(MAX_SPAN, 11 * min(a.width, b.width) + 4):
        return None
    if max(a.width, b.width) > 1.7 * min(a.width, b.width) + 0.35:
        return None
    tangent = chord / size
    # Обе касательные должны смотреть в просвет.
    alignment = min(a.direction @ tangent, -b.direction @ tangent)
    tight = alignment < 0.53 or extent < 2 * size
    # На крутом повороте касательные почти поперёк хорды. Для такого
    # продолжения нужны две длинные опоры одного сохранившегося контура.
    if alignment < 0.45 or (tight and (not same_component or min(len(a.support), len(b.support)) < 20)):
        return None
    normal = np.array([-tangent[1], tangent[0]])
    # У параллельных штрихов со сдвигом общая дуга потребовала бы перегиба.
    if abs((a.direction - b.direction) @ normal) * size > 1.5 * (a.width + b.width) + 1:
        return None
    # По серединам двух уцелевших штрихов подбираем окружность в системе
    # координат хорды. При нулевой кривизне получаем прямую без деления на ноль.
    center = (a.point + b.point) / 2
    count = 23 if tight else 15
    pts = np.vstack([a.support[:count], b.support[:count]]) - center
    u, v = pts @ tangent, pts @ normal
    matrix = np.column_stack((np.ones_like(u), u, u * u + v * v))
    fit, _, rank, _ = np.linalg.lstsq(matrix, v, rcond=None)
    if rank != 3 or np.max(np.abs(matrix @ fit - v)) > 1.65:
        return None
    offset, slope, bend = fit
    along = np.linspace(-size / 2, size / 2, int(4 * size) + 1)
    r = offset + slope * along + bend * along**2
    discriminant = 1 - 4 * bend * r
    if np.min(discriminant) < 0.2:
        return None
    across = 2 * r / (1 + np.sqrt(discriminant))
    # У крутого торца смещение по нормали к хорде завышает промах.
    # Проецируем его на нормаль к дуге у соответствующего конца.
    if tight:
        if abs(bend * size) < 0.25:
            return None
        ends = across[[0, -1]] / np.hypot(1, np.gradient(across, along)[[0, -1]])
    else:
        ends = across[[0, -1]]
    if abs(ends[0]) > a.width / 2 + 0.6 or abs(ends[1]) > b.width / 2 + 0.6:
        return None
    return center + along[:, None] * tangent + across[:, None] * normal


def _candidate(
    ink: Image, extent_map: NDArray[np.int32], a: _Tip, b: _Tip, x0: int, y0: int, same_component: bool
) -> Bridge | None:
    curve = _curve(a, b, same_component)
    if curve is None:
        return None
    width = min(a.width, b.width)
    radius = (width + 1) / 2
    left, top = np.floor(curve.min(axis=0) - radius - 1).astype(int)
    right, bottom = np.ceil(curve.max(axis=0) + radius + 1).astype(int)
    h, w = ink.shape
    if left < 0 or top < 0 or right >= w or bottom >= h:
        return None
    # Внутренность просвета и его поля должны быть свободны. Не пересекать
    # соседнюю линию, даже если у неё нет концов в выделенной области.
    cx, cy = np.rint(curve).astype(int).T
    empty = ink[cy, cx] == 0
    if not empty.any():
        return None
    start, stop = np.flatnonzero(empty)[[0, -1]]
    # Внутри потери допускаем уцелевшую точку, но не поперечную линию.
    if np.any(extent_map[cy[start : stop + 1], cx[start : stop + 1]] > 2.5 * width):
        return None
    y, x = np.mgrid[top : bottom + 1, left : right + 1].reshape(2, -1)
    distance = np.hypot(x[:, None] - curve[:, 0], y[:, None] - curve[:, 1])
    closest = np.argmin(distance, axis=1)
    # Четыре отсчёта на пиксель. Зайти на скосы торцов не более чем на один пиксель.
    gap = (closest >= max(1, start - 4)) & (closest <= min(len(curve) - 2, stop + 4))
    d = distance[np.arange(len(x)), closest]
    foreign = (d < radius + 1) & (extent_map[y, x] > 2.5 * width)
    if np.any(foreign & (closest > start + 3) & (closest < stop - 3)):
        return None
    new = gap & (d < radius) & (ink[y, x] == 0)
    if not new.any():
        return None
    limit = np.rint(255 - 225 * np.minimum(1, radius - d[new])).astype(np.uint8)
    # Проверяем связность по реально закрашенным пикселям. Дуга, слегка
    # промахнувшаяся мимо торца, не должна остаться отдельной точкой.
    patch = ink[top : bottom + 1, left : right + 1].copy()
    ends_x, ends_y = np.array([a.point, b.point], dtype=int).T
    if np.any((ends_x < left) | (ends_x > right) | (ends_y < top) | (ends_y > bottom)):
        return None

    ids = cv2.connectedComponents(patch)[1]
    first, last = ids[ends_y - top, ends_x - left]
    if first == last:
        return None
    # Не подцепить третью линию краем пера. Исключение — уцелевшие точки
    # прямо на оси разрыва, размер которых проверен выше.
    allowed = np.unique(ids[cy - top, cx - left])
    unrelated = ~np.isin(ids, np.r_[allowed, first, last, 0])
    added = np.zeros_like(patch)
    added[y[new] - top, x[new] - left] = (limit < 128) * 255
    if np.any(unrelated & (cv2.dilate(added, np.ones((3, 3), np.uint8)) > 0)):
        return None
    labels = cv2.connectedComponents(patch | added)[1]
    first, last = labels[ends_y - top, ends_x - left]
    if first != last or np.any(labels[added > 0] != first):
        return None
    ends = (x0 + int(a.point[0]), y0 + int(a.point[1]), x0 + int(b.point[0]), y0 + int(b.point[1]))
    return Bridge(ends, width, x[new] + x0, y[new] + y0, limit)


def suggest(result: Image, boxes: Sequence[Box]) -> list[Bridge]:
    """Найти уникальные продолжения после усиления краски, до правки по осям."""
    by_ends: dict[Join, Bridge] = {}
    for x, y, w, h in boxes:
        # Повторяющиеся пробелы пунктира часто оказываются за границей вырезки.
        # Внешний контекст используется только для отказа, никогда для дорисовки.
        dx, dy = min(x, DASH_CONTEXT), min(y, DASH_CONTEXT)
        shift = np.array([dx, dy], np.float64)
        patch = result[y - dy : y + h + DASH_CONTEXT, x - dx : x + w + DASH_CONTEXT]
        context = (cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8) * 255
        ink = context[dy : dy + h, dx : dx + w]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        extent = stats[:, 2:4].max(axis=1)
        extent[0] = 0
        extent_map = extent[labels]
        tips = list(_tips(ink, extent_map))
        if not tips:
            continue
        points = np.array([a.point for a in tips])
        for i, a in enumerate(tips):
            # np.argwhere выдаёт концы сверху вниз. Не сравниваем все пары на странице.
            last = np.searchsorted(points[:, 1], a.point[1] + MAX_SPAN, side="right")
            nearby = np.linalg.norm(points[i + 1 : last] - a.point, axis=1) <= MAX_SPAN
            for j in np.flatnonzero(nearby):
                b = tips[i + 1 + j]
                ax, ay = a.point.astype(int)
                bx, by = b.point.astype(int)
                bridge = _candidate(ink, extent_map, a, b, x, y, bool(labels[ay, ax] == labels[by, bx]))
                if bridge is not None and not _dashed(context, a, b, shift):
                    by_ends[bridge.ends] = bridge
    # При неоднозначном выборе не строим ни одного соединения.
    uses = Counter(point for key in by_ends for point in (key[:2], key[2:]))
    return [v for k, v in by_ends.items() if uses[k[:2]] == uses[k[2:]] == 1]


def apply_joins(result: Image, mask: Image, bridges: Sequence[Bridge], joins: Sequence[Join]) -> None:
    """Применить только выбранные продолжения. Неверный выбор отклоняется целиком."""
    options = {c.ends: c for c in bridges}
    selected: list[Bridge] = []
    occupied: set[tuple[int, int]] = set()
    for ends in joins:
        if ends not in options:
            raise ValueError(f"Нет такого предложения в текущем кадре и областях: {ends}")
        item = options[ends]
        # Новые линии также не должны касаться друг друга.
        pixels = set(zip(item.x.tolist(), item.y.tolist(), strict=True))
        if not pixels.isdisjoint(occupied):
            raise ValueError(f"Выбранные линии пересекаются или повторяются: {ends}")
        occupied.update((x + i, y + j) for x, y in pixels for i in (-1, 0, 1) for j in (-1, 0, 1))
        selected.append(item)
    for c in selected:
        before = result[c.y, c.x]
        after = np.minimum(before, c.limit[:, None])
        changed = np.any(before != after, axis=1)
        result[c.y, c.x] = after
        mask[c.y[changed], c.x[changed]] = 191


def review(folder: Path, source: Image, result: Image, bridges: Sequence[Bridge]) -> None:
    """Записать координаты и крупные вырезки. Красным показать только добавляемую краску."""
    with (folder / "линии.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["номер", "x1", "y1", "x2", "y2", "толщина", "аргумент"])
        for i, c in enumerate(bridges, 1):
            writer.writerow([i, *c.ends, round(c.width, 2), "--join " + " ".join(map(str, c.ends))])
    h, w = result.shape[:2]
    for start in range(0, len(bridges), 6):
        rows = [
            np.hstack(
                [header_strip([label], 348) for label in ("Фотография", "Усиление", "Добавка", "После соединения")]
            )
        ]
        for i, c in enumerate(bridges[start : start + 6], start + 1):
            x1, y1, x2, y2 = c.ends
            x = max(0, min(w - 114, (x1 + x2) // 2 - 57))
            y = max(0, min(h - 64, (y1 + y2) // 2 - 32))
            region = np.s_[y : y + 64, x : x + 114]
            base = result[region]
            mark, joined = base.copy(), base.copy()
            yy, xx = c.y - y, c.x - x
            joined[yy, xx] = np.minimum(base[yy, xx], c.limit[:, None])
            mark[np.any(base != joined, axis=2)] = (25, 25, 230)
            cells = []
            for view in (source[region], base, mark, joined):
                cell = np.full((192, 348, 3), 235, np.uint8)
                enlarged = cv2.resize(view, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                cell[: enlarged.shape[0], : enlarged.shape[1]] = enlarged
                cells.append(cell)
            label = f"{i}       --join {x1} {y1} {x2} {y2}       {c.width:.1f} px"
            rows.extend([header_strip([label], rows[0].shape[1]), np.hstack(cells)])
        path = folder / f"линии_{start // 6 + 1:02d}.png"
        if not cv2.imwrite(str(path), np.vstack(rows)):
            raise OSError(f"Ошибка записи {path}")
