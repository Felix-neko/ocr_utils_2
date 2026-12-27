"""Проверка связности штрихов на нескольких порогах и поиск разрывов внутри букв."""

from __future__ import annotations

from dataclasses import dataclass

from chopped_glyphs.find import Box
import cv2
import numpy as np

from ink_glare.detect import Array
from ink_glare.residual_features import Region, strip


@dataclass(frozen=True)
class Evidence:
    """Число обрывков и разрезанных букв на каждом пороге. Рамка худшей буквы в координатах кадра."""

    crumbs48: int = 0
    crumbs30: int = 0
    crumbs22: int = 0
    letters48: int = 0
    letters30: int = 0
    letters22: int = 0
    focus: Box | None = None


def parents(depth: Array, ids: Array, count: int, threshold: float) -> tuple[Array, Array]:
    """Проследить те же островки краски при добавлении более светлых пикселей."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((depth > threshold).astype(np.uint8))
    # Вложенные маски гарантируют, что у всех пикселей островка один родитель.
    owners = np.zeros(count, np.int32)
    y, x = np.nonzero(ids)
    owners[ids[y, x]] = labels[y, x]
    return owners, stats


def glyphs(stats: Array, size: float) -> list[list[int]]:
    """Сгруппировать наложенные по горизонтали части одной буквы без OCR."""
    groups: list[list[int]] = []
    end = -1
    for j in np.argsort(stats[:, 0]):
        x, _, w, h, area = stats[j]
        if not j or area < max(6, 0.024 * size**2) or min(w, h) < 0.13 * size:
            continue
        if x >= end:
            groups.append([])
        groups[-1].append(int(j))
        end = max(end, int(x + w))
    result = []
    for group in groups:
        if len(group) < 2:
            continue
        x, y, w, h, _ = stats[group].T
        width = (x + w).max() - x.min()
        height = (y + h).max() - y.min()
        if not (0.42 * size <= width <= 1.65 * size and 0.68 * size <= height <= 1.6 * size):
            continue
        # У кратки, точек над ё и отделившихся засечек щель вне середины тела буквы.
        order = np.argsort(y + h / 2)
        top, bottom = order[0], order[-1]
        cut = ((y[top] + h[top] + y[bottom]) * 0.5 - y.min()) / height
        overlap = min(x[top] + w[top], x[bottom] + w[bottom]) - max(x[top], x[bottom])
        if (
            0.34 <= cut <= 0.66
            and h[bottom] < 0.84 * size
            and y[top] + h[top] <= y[bottom] + 0.16 * size
            and overlap >= 0.40 * min(w[top], w[bottom])
            and min(h[top], h[bottom]) >= 0.18 * size
        ):
            result.append(group)
    return result


def frame(region: Region, parts: Array) -> Box:
    """Вернуть рамку из выровненной полосы обратно в исходную систему координат."""
    left, top, _, height = region.box
    x, y, w, h, _ = parts.T
    start, stop = int(x.min()), int((x + w).max())
    offsets = [region.offset + round(region.slope * i) for i in (start, stop - 1)]
    first = max(0, int(y.min()) + min(offsets))
    last = min(height, int((y + h).max()) + max(offsets))
    return left + start, top + first, stop - start, last - first


def inspect_word(depth: Array, region: Region, size: float) -> Evidence:
    """Измерить распад на 0.48 и проверить его сохранность на 0.30 и 0.22."""
    band = strip(depth, region.box, region.slope, region.offset, region.height)
    count, ids, stats, _ = cv2.connectedComponentsWithStats((band > 0.48).astype(np.uint8))
    if count <= 1:
        return Evidence()
    small = (stats[:, 4] >= 6) & (stats[:, 2:4].max(axis=1) < size * 0.68)
    small[0] = False
    groups = []
    for group in glyphs(stats, size):
        x, y, w, h = frame(region, stats[group])
        # При обрезке левого или правого края «е» превращается в пару несвязанных половинок.
        if x == region.box[0] and x > 0 and np.any(depth[y : y + h, x - 1] > 0.48):
            continue
        if x + w == region.box[0] + region.box[2] and x + w < depth.shape[1] and np.any(depth[y : y + h, x + w] > 0.48):
            continue
        groups.append(group)
    if not groups and not small.any():
        return Evidence()
    crumbs = [int(small.sum())]
    letters = [len(groups)]
    worst = groups
    for threshold in (0.30, 0.22):
        owners, soft = parents(band, ids, count, threshold)
        # Не учитывать новые пятна на бумаге и обрывки, влившиеся в целую букву.
        roots = np.unique(owners[small])
        crumbs.append(int((soft[roots, 2:4].max(axis=1) < size * 0.68).sum()))
        groups = [g for g in groups if len(set(owners[g])) > 1]
        letters.append(len(groups))
        if groups:
            worst = groups
    focus = None
    if worst:
        best = max(worst, key=lambda group: (len(group), stats[group, 4].sum()))
        focus = frame(region, stats[best])
    return Evidence(*crumbs, *letters, focus)


def eligible(region: Region) -> bool:
    """Использовать буквы для отбора только в зоне правки с текстовой плотностью."""
    return region.changed and 0.115 <= region.density <= 0.55


def adjust(score: float, region: Region, evidence: Evidence, *, multi: bool = True, letters: bool = True) -> float:
    """Пересчитать балл слова, не разбавляя сильный локальный дефект длиной слова."""
    e = evidence
    if multi:
        persistence = (e.crumbs30 + 2 * e.crumbs22) / (3 * max(1, e.crumbs48))
        # Концы скелета бывают и у целых букв. Без устойчивых обрывков снижаем вес геометрии.
        # У длинного слова без мелких кусочков разрывов внутри контура может быть много.
        if not e.crumbs48 and region.ends >= 20:
            persistence = 1.0
        score *= 0.58 + 0.42 * persistence
    if letters:
        broken = e.letters22 if multi else e.letters48
        if broken and eligible(region):
            local = (1.04, 1.48, 2.1)[min(3, broken) - 1]
            score = max(score, local + min(0.10, region.faint * 0.4))
    return score
