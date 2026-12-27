"""Поиск изрубленных слов после ``zones5`` кодом, без моделей.

Целая буква — один связный кусок краски высотой со строчную; изрубленная рассыпается на мелкие обрывки, а в исходнике
на их месте серый след. Слова собираются по следу, а не по целым буквам, поэтому рассыпавшееся слово не теряется.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
from ink_glare.detect import ink_depth, picture_mask, sheet_mask
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

Array = NDArray[Any]
Box = tuple[int, int, int, int]

# Краска после правки и серый след.
INK, TRACE = 0.5, 0.22
# Меньше, px, — шум бумаги; мельче этой доли строчной буквы — обрывок.
MIN_AREA, SMALL = 6, 0.62
# Просвет между буквами одного слова, доли строчной буквы.
WORD_GAP = 0.42
# То же для кусков, которые смыкание не соединило; у обрывков — дальше.
JOIN, JOIN_FAR = 0.36, 0.55
# Обрывков на букву, с которых слово почти наверняка изрублено.
SCORE = 0.3
# Проверять моделью: обрывков на букву не меньше или доля оси, бледной в исходнике, не меньше
# (на настройке — почти все буквы).
CHECK_SCORE, CHECK_PALE = 0.2, 0.06
PALE_DEPTH = 0.45


@dataclass(frozen=True)
class Word:
    """Слово: рамка ``x, y, w, h`` в кадре, число обрывков на букву, доля оси штрихов, бледной в исходнике."""

    box: tuple[int, int, int, int]
    score: float
    pale: float = 0.0
    changed: bool = True
    # Наклон, верхняя ордината при x=0 и высота полосы в локальных координатах рамки.
    band: tuple[float, int, int] | None = None

    @property
    def suspect(self) -> bool:
        """Показывать ли слово модели: только там, где работала правка."""
        return self.changed and (self.score >= CHECK_SCORE or self.pale >= CHECK_PALE)


def letter_height(ink: Array) -> float:
    """Высота строчной буквы: самая частая высота связного куска краски."""
    stats = cv2.connectedComponentsWithStats(ink.astype(np.uint8))[2][1:]
    height, width = stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_WIDTH]
    good = height[(height >= 14) & (height <= 80) & (width >= 8) & (width <= 90) & (stats[:, 4] > 60)]
    if len(good) < 20:
        return 30.0
    return float(np.argmax(np.convolve(np.bincount(good, minlength=100), np.ones(3), "same")))


def join_boxes(boxes: list[Box], small: list[bool], size: float) -> list[list[int]]:
    """Собирает куски одного слова: у изрубленной буквы обрывки стоят на разной высоте и строку не смыкают.

    Args:
        boxes: Рамки кусков ``x, y, w, h``.
        small: Кусок — обрывок, а не буква или слово: к нему сосед притягивается издалека.
        size: Высота строчной буквы, px.
    """
    order = sorted(range(len(boxes)), key=lambda k: boxes[k][0])
    parent = list(range(len(boxes)))

    def root(k: int) -> int:
        while parent[k] != k:
            k = parent[k]
        return k

    reach = JOIN_FAR * size
    for place, a in enumerate(order):
        x, y, w, h = boxes[a]
        for b in order[place + 1 :]:
            x2, y2, _, h2 = boxes[b]
            if x2 > x + w + reach:
                break
            level = min(y + h, y2 + h2) - max(y, y2)
            near = JOIN_FAR if small[a] or small[b] else JOIN
            if level >= 0.5 * min(h, h2) and x2 - x - w <= near * size:
                parent[root(b)] = root(a)
    groups: dict[int, list[int]] = {}
    for k in order:
        groups.setdefault(root(k), []).append(k)
    return list(groups.values())


def fit_band(mask: Array, size: float) -> tuple[float, int, int] | None:
    """Оценить наклон по пикселям только своего слова, исключая соседние строки."""
    y, x = np.nonzero(mask)
    if len(x) < 20 or np.ptp(x) < 2 * size:
        return None
    centered = x - x.mean()
    slope = float((centered @ y) / (centered @ centered))
    if not 0.035 <= abs(slope) <= 0.40:
        return None
    across = y - np.rint(x * slope).astype(int)
    height = int(np.ptp(across)) + 1
    if not 0.6 * size <= height <= 2.6 * size or height > mask.shape[0] * 0.89:
        return None
    return slope, int(across.min()), height


def find_words(before: Array, after: Array, *, tilted: bool = False) -> tuple[list[Word], float]:
    """Все слова листа с оценкой изрубленности и высота строчной буквы.

    Args:
        before: Исходный кадр, BGR.
        after: Он же после ``zones5``.
        tilted: Проверять наклон перед отсечением высоких прямоугольников.
    """
    depth, paper = ink_depth(after)
    source = ink_depth(before)[0]
    # Маска рисунка у цветного края блика ошибается, поэтому рисунок — то, что видно таким до и после правки.
    picture = picture_mask(after, depth) & picture_mask(before, source)
    sheet = sheet_mask(before, paper) & ~picture
    ink = (depth > INK) & sheet
    size = letter_height(ink)
    labels, count = ndimage.label(ink, np.ones((3, 3)))
    boxes = ndimage.find_objects(labels)
    area = np.bincount(labels.ravel(), minlength=count + 1)
    # Одинокие точки бумаги не должны склеивать строки: у следа буквы рядом есть чёрная краска.
    near = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    solid = area >= MIN_AREA
    solid[0] = False
    grown = solid[labels] | ((depth > TRACE) & sheet & near)
    side = max(int(size * WORD_GAP), 3) | 1  # нечётный: чётное ядро сдвигает край
    joined = cv2.morphologyEx(
        cv2.copyMakeBorder(grown.astype(np.uint8), 0, 0, side, side, cv2.BORDER_CONSTANT),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (side, max(int(size * 0.3), 3) | 1)),
    )[:, side:-side]
    whole, _ = ndimage.label(joined, np.ones((3, 3)))
    pieces: dict[int, list[Box]] = {}
    for index, box in enumerate(boxes, 1):
        if box is None or area[index] < MIN_AREA:
            continue
        y, x = box
        spot = labels[box] == index
        pieces.setdefault(int(whole[box][spot].max()), []).append((x.start, y.start, x.stop, y.stop))
    blocks = [(k, b) for k, b in enumerate(ndimage.find_objects(whole), 1) if b is not None and k in pieces]
    places = [(b[1].start, b[0].start, b[1].stop - b[1].start, b[0].stop - b[0].start) for _, b in blocks]
    # Отдельная точка или пятно — не слово: соседей к себе не притягивает.
    real = [k for k, (_, _, w, h) in enumerate(places) if max(w, h) >= 0.3 * size and h <= 3 * size]
    crumbs = [len(pieces[blocks[k][0]]) > 1 and places[k][2] < 3 * size for k in real]
    joined_words = join_boxes([places[k] for k in real], crumbs, size)
    solid_ink = (cv2.GaussianBlur(np.maximum(depth, source), (0, 0), 0.7) > 0.45).astype(np.uint8) * 255
    axis = cv2.ximgproc.thinning(solid_ink) > 0
    changed = (before != after).any(2)
    words = []
    groups = [[real[k] for k in group] for group in joined_words]
    if tilted:
        # Не склеивать вытянутую рамку с соседней строкой. Обычная группировка остаётся прежней.
        groups.extend(
            [k] for k, (_, _, w, h) in enumerate(places) if 3 * size < h <= 2.6 * size + 0.4 * w and w <= 25 * size
        )
    for members in groups:
        parts = np.array([p for k in members for p in pieces[blocks[k][0]]])
        x0, y0 = min(places[k][0] for k in members), min(places[k][1] for k in members)
        width = max(places[k][0] + places[k][2] for k in members) - x0
        height = max(places[k][1] + places[k][3] for k in members) - y0
        if height < 0.6 * size or width < 0.4 * size or width > 25 * size:
            continue
        box = np.s_[y0 : y0 + height, x0 : x0 + width]
        band = None
        if tilted and 1.65 * size < height <= 2.6 * size + 0.4 * width and width >= 2 * size:
            tags = [blocks[k][0] for k in members]
            own = (whole[box] == tags[0]) if len(tags) == 1 else np.isin(whole[box], tags)
            band = fit_band(own & ink[box], size)
        if height > 3 * size and band is None:
            continue
        w, h = parts[:, 2] - parts[:, 0], parts[:, 3] - parts[:, 1]
        small = (w < SMALL * size) & (h < SMALL * size)
        # Знак препинания — один мелкий кусок на слово, это не обрывок.
        score = max(int(small.sum()) - 1, 0) / max(width / (0.95 * size), 1)
        level = source[box][axis[box]]
        pale = float((level < PALE_DEPTH).mean()) if level.size else 0.0
        place = (x0, y0, width, height)
        words.append(Word(place, round(float(score), 3), round(pale, 3), bool(changed[box].mean() > 0.3), band))
    return words, size
