"""Наклонные и криволинейные куски рамок и линеек.

Модель отмечает кривую линию прямоугольником, и в него попадают прямые стороны той же рамки и текст внутри неё. Прямые
стороны — хорошие опоры, поэтому в запретную зону идут только куски штриха, чьё местное направление расходится и с
горизонталью, и с вертикалью страницы. Горизонталь берётся по строкам текста рядом: прямая линейка на загибе листа
наклонена вместе с ними и кривой не считается.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import cv2
import numpy as np
from numpy.typing import NDArray
from research.deepseek_layout.ink_lines import BoolArray, FloatArray, InkLine, InkPage

# Штрих рамки или линейки: диагональ компоненты не меньше, мм. Мельче — буквы и точки пунктира.
STROKE_MIN_MM = 15.0
# Штрих, который модель не назвала кривым, проверяется с этой диагонали, мм: это рамки, но ещё не буквы шапки.
UNSEEN_MIN_MM = 40.0
# Порог STRONG для таких штрихов, градусы: у корешка конец прямой линейки загнут круче соседнего текста.
UNSEEN_STRONG_DEG = 25.0
# Непропечатанные дырки в толстой кайме до этого размера, мм, закрываются: их края дают ложное направление.
HOLE_MM = 2.0
# Доля краски в рамке компоненты: у рамки и линии она мала, у сплошного рисунка велика.
STROKE_MAX_FILL = 0.35
# Окно, по которому усредняется направление, мм (sigma). Меньше — шумит зубчатый край, больше — мажет скошенный угол.
WINDOW_MM = 1.2
# Отклонение от осей: кусок считается наклонным, если где-то достигает STRONG, и тянется до WEAK, градусы.
STRONG_DEG = 12.0
WEAK_DEG = 6.0
# Выраженность направления (0 — угол или пересечение, 1 — ровный штрих).
MIN_COHERENCE = 0.35
# Наклонный кусок короче этого, мм, — неровность печати.
MIN_PIECE_MM = 2.5
# Столько ближайших строк задают местную горизонталь.
TILT_LINES = 5
TILT_CELL_MM = 10.0


def _tilt_field(page: InkPage, lines: Sequence[InkLine]) -> tuple[NDArray[np.float32], float]:
    """Местная горизонталь текста (градусы, плюс — подъём вправо) по странице и общий наклон листа.

    Ближе считаются строки над и под точкой: на загибе наклон зависит от x, а по y почти не меняется.
    """
    width, height = page.size
    points: list[tuple[float, float, float]] = []
    for line in lines:
        if len(line.glyphs) < 8 or abs(line.angle_deg) > 25.0:
            continue
        x, y = line.axis[:, 0], line.axis[:, 1]
        knots = np.linspace(float(x.min()), float(x.max()), 7)
        heights = np.interp(knots, x, y)
        for left, right, above, below in zip(knots[:-1], knots[1:], heights[:-1], heights[1:], strict=True):
            angle = math.degrees(math.atan2(float(above - below), float(right - left)))
            points.append((0.5 * float(left + right), 0.5 * float(above + below), angle))
    if len(points) < TILT_LINES:
        return np.zeros((height, width), np.float32), 0.0
    table = np.array(points)
    cell = page.px(TILT_CELL_MM)
    columns, rows = max(2, math.ceil(width / cell)), max(2, math.ceil(height / cell))
    coarse = np.zeros((rows, columns), np.float32)
    for row in range(rows):
        for column in range(columns):
            dx = table[:, 0] - (column + 0.5) * width / columns
            dy = table[:, 1] - (row + 0.5) * height / rows
            near = np.argsort(np.hypot(4.0 * dx, dy))[: 2 * TILT_LINES]
            coarse[row, column] = np.median(table[near, 2])
    field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.asarray(field, dtype=np.float32), float(np.median(table[:, 2]))


def _direction(strokes: BoolArray, sigma: float) -> tuple[FloatArray, FloatArray]:
    """Местное направление штриха (градусы в (-90, 90], плюс — подъём вправо) и его выраженность.

    Тензор структуры по краям маски. У прямого угла рамки вклады сторон складываются без диагональной составляющей,
    поэтому прямоугольный угол наклонным не становится.
    """
    smooth = cv2.GaussianBlur(strokes.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    xx, yy, xy = (cv2.GaussianBlur(part, (0, 0), sigma) for part in (gx * gx, gy * gy, gx * gy))
    spread = np.hypot(xx - yy, 2.0 * xy)
    coherence = spread / np.maximum(xx + yy, 1e-9)
    # Нормаль к штриху — главное направление градиента; сам штрих повёрнут к ней на 90°, ось y смотрит вниз.
    normal = 0.5 * np.degrees(np.arctan2(2.0 * xy, xx - yy))
    direction = 90.0 - normal
    direction = np.where(direction > 90.0, direction - 180.0, direction)
    return np.asarray(direction, dtype=np.float64), np.asarray(coherence, dtype=np.float64)


def stroke_mask(
    page: InkPage,
    boxes: Sequence[tuple[float, float, float, float]],
    pictures: Sequence[tuple[float, float, float, float]] = (),
) -> tuple[BoolArray, BoolArray]:
    """Длинные тонкие компоненты краски: рамки, линейки, кривые. Вторая маска — те из них, что назвала модель.

    Берутся все, что задевают рамки модели ``boxes``, и любые крупные (:data:`UNSEEN_MIN_MM`) вне рисунков и строк:
    скруглённую рамку модель иногда не называет.
    """
    spans = np.hypot(page.boxes[:, 2] - page.boxes[:, 0], page.boxes[:, 3] - page.boxes[:, 1])
    long = spans >= page.px(STROKE_MIN_MM)
    long[0] = False
    mask = np.zeros(page.ink.shape, np.bool_)
    seen = np.zeros(page.ink.shape, np.bool_)
    touched: set[int] = set()
    for x0, y0, x1, y1 in boxes:
        window = page.labels[max(0, round(y0)) : max(0, round(y1)), max(0, round(x0)) : max(0, round(x1))]
        touched.update(int(i) for i in np.unique(window) if long[i])
    named = frozenset(touched)
    glyphs = {glyph for line in page.lines for glyph in line.glyphs}
    for number in np.flatnonzero(long & (spans >= page.px(UNSEEN_MIN_MM))):
        bx0, by0, bx1, by1 = page.boxes[number]
        middle = (0.5 * (bx0 + bx1), 0.5 * (by0 + by1))
        drawn = any(x0 <= middle[0] <= x1 and y0 <= middle[1] <= y1 for x0, y0, x1, y1 in pictures)
        if int(number) not in glyphs and not drawn:
            touched.add(int(number))
    for component in touched:
        cx0, cy0, cx1, cy1 = (int(v) for v in page.boxes[component])
        own = page.labels[cy0:cy1, cx0:cx1] == component
        thin = min(cx1 - cx0, cy1 - cy0) <= page.px(4.0)
        if thin or own.mean() <= STROKE_MAX_FILL:
            mask[cy0:cy1, cx0:cx1] |= own
            if component in named:
                seen[cy0:cy1, cx0:cx1] |= own
    return mask, seen


def can_be_skewed(box: tuple[float, float, float, float]) -> bool:
    """Может ли в такой рамке лежать наклонная линия: диагональ узкой полосы сама почти прямая."""
    width, height = max(box[2] - box[0], 1.0), max(box[3] - box[1], 1.0)
    return math.degrees(math.atan2(min(width, height), max(width, height))) >= WEAK_DEG


def skewed_pieces(page: InkPage, lines: Sequence[InkLine], strokes: BoolArray, seen: BoolArray) -> BoolArray:
    """Куски штрихов, не совпадающие по направлению ни с горизонталью, ни с вертикалью страницы.

    ``seen`` — штрихи, которые кривыми назвала модель: для них порог мягче.
    """
    if not strokes.any():
        return np.zeros_like(strokes)
    tilt, rotation = _tilt_field(page, lines)
    size = max(3, round(page.px(HOLE_MM)) | 1)
    solid = cv2.morphologyEx(strokes.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    direction, coherence = _direction(np.asarray(solid > 0, dtype=np.bool_), page.px(WINDOW_MM))

    def apart(reference: NDArray[np.float32] | float) -> FloatArray:
        gap = np.abs(direction - reference) % 180.0
        return np.asarray(np.minimum(gap, 180.0 - gap), dtype=np.float64)

    # Вертикаль на загибе почти не наклоняется, ей хватает общего поворота листа.
    deviation = np.minimum(apart(tilt), apart(90.0 + rotation))
    weak = strokes & (deviation >= WEAK_DEG) & (coherence >= MIN_COHERENCE)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), connectivity=8)
    needed = np.where(seen, STRONG_DEG, UNSEEN_STRONG_DEG)
    strong = np.bincount(labels[weak & (deviation >= needed)], minlength=count) > 0
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = strong & (extent >= page.px(MIN_PIECE_MM))
    keep[0] = False
    return np.asarray(keep[np.asarray(labels, dtype=np.int32)], dtype=np.bool_)
