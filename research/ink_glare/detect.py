"""Поиск блика на краске: у полого штриха обе кромки темнее середины."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ink_glare import raster
from ocr_utils_2.library_marks import erase_pieces
from ocr_utils_2.library_marks.refine import pieces_mask
from ocr_utils_2.spread_defects.gutter import find_fold

Array = NDArray[Any]

TILE = 128
# Окно карты, плиток: блик — пятно, одиночная плитка ничего не значит.
POOL = 3
# Краска для осевых линий: ниже — бумага и мелкие просветы букв.
INK_DEPTH = 0.3
# Полутолщина штриха, px. Тоньше — штрих бледен и без блика; толще — кляксы, фото и залитые места.
HALF_WIDTH = (2.5, 4.5)
# Чистая краска в середине такого штриха глубже этого.
SOLID_DEPTH = 0.8
# Отступ от края листа, px: обрез, стопка страниц и пальцы дают ложные «бледные штрихи».
SHEET_MARGIN = 110
# Доля краски в окне, выше которой это фото или плашка, а не текст и линии.
MAX_COVER = 0.33
# Меньше осевых пикселей в окне — судить не по чему.
MIN_AXIS = 120

# --- Поиск бликующих мест (``find_glare``) ---
# Клетка карты и окно, клеток: окно около 1 см, блик виден уже на паре слов.
CELL, WINDOW = 48, 4
# Полутолщина штрихов, по которым судим, px.
STROKE_WIDTH = (1.5, 5.0)
# Меньше осевых пикселей или разных букв — в окне пара знаков, оценка случайна.
MIN_POINTS, MIN_LETTERS = 80, 6
# Глубина краски: от этой до этой середина штриха считается посветлевшей от 0 до 1.
FADE = (0.85, 0.4)
# Блик добавляет краске цвет лампы: штрих не только светлеет, но и синеет. Вес подобран на ХиП 1990/09 и ЭКО 1972/05.
BLUE_WEIGHT = 3.0
# Окно с такой оценкой — явный блик.
GLARE_SCORE = 0.45
# Тяжесть дефекта считается от этого уровня: ниже — обычная печать.
NORMAL_SCORE = 0.35
# Длиннее, px, и тоньше этой доли — линейка, сгиб или край листа, а не буква.
LONG_LINE, LINE_RATIO = 150, 0.12
LINE_GAP = 25
# Почти чёрная, но синяя краска — штамп или чернила: у блика синеет только посветлевшее.
STAMP_BLUE, STAMP_DEPTH = 0.2, 0.55
CM2 = (CELL / 171) ** 2


@dataclass(frozen=True)
class GlareTiles:
    """Сетка признаков по плиткам ``TILE``."""

    pale: Array
    """Доля осевых пикселей со светлой серединой, NaN — мало штрихов."""  # noqa: RUF001
    axis: Array
    """Число осевых пикселей в окне."""


@dataclass(frozen=True)
class GlareMap:
    """Карта блика по клеткам ``CELL``."""

    score: Array
    """Посветление плюс синева краски в окне, NaN — мало букв."""

    def area(self, columns: slice = slice(None), level: float = GLARE_SCORE) -> float:
        """Площадь мест с явным бликом, см²."""
        return float((self.score[:, columns] >= level).sum()) * CM2

    def severity(self, columns: slice = slice(None)) -> float:
        """Тяжесть дефекта: сила, сложенная по площади (превышение обычной печати × см²)."""
        return float(np.nansum(np.clip(self.score[:, columns] - NORMAL_SCORE, 0, None))) * CM2

    def top(self, columns: slice = slice(None)) -> float:
        """Самая высокая оценка."""
        part = self.score[:, columns]
        return float(np.nanmax(part)) if np.isfinite(part).any() else 0.0


def without_library_marks(path: Path, image: Array, *others: Array) -> tuple[Array, ...]:
    """Исключить краску библиотечных помет из поиска в координатах после EXIF.

    Все версии одного кадра получают один и тот же фон внутри Pieces. Иначе
    различия под штампом считаются работой zones5. Дырки и печать, защищённая
    при разметке, остаются в анализе. При отсутствии XMP копии не нужны.
    """
    images = (image, *others)
    pieces = erase_pieces(path)
    if not pieces:
        return images
    height, width = image.shape[:2]
    ignored = pieces_mask(pieces, (width, height))
    result = []
    for frame in images:
        if frame.shape[:2] != (height, width):
            raise ValueError(f"Разные размеры версий кадра {path}")
        # Белый даёт нулевую глубину краски при любом местном уровне бумаги.
        masked = frame.copy()
        masked[ignored] = 255
        result.append(masked)
    return tuple(result)


def ink_depth(bgr: Array) -> tuple[Array, Array]:
    """Глубина краски 0..1 и уровень бумаги."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.dilate(gray, np.ones((41, 41), np.uint8))
    half = cv2.resize(small, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    size = (gray.shape[1], gray.shape[0])
    paper = cv2.resize(cv2.GaussianBlur(half.astype(np.float32), (0, 0), 4), size, interpolation=cv2.INTER_LINEAR)
    return np.clip(1 - gray / np.maximum(paper, 1), 0, 1).astype(np.float32), paper


def sheet_mask(bgr: Array, paper: Array) -> Array:
    """Лист без края, пальцев и фото: яркая малонасыщенная бумага, сплошная область."""
    size = (bgr.shape[1] // 8, bgr.shape[0] // 8)
    light = cv2.resize(cv2.dilate(bgr, np.ones((41, 41), np.uint8)), size, interpolation=cv2.INTER_AREA)
    level = cv2.resize(paper, size, interpolation=cv2.INTER_AREA)
    spread = light.max(2).astype(np.float32) - light.min(2)
    page = ((level > 0.78 * np.percentile(level, 90)) & (spread < 70)).astype(np.uint8)
    page = cv2.morphologyEx(page, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    side = 2 * (SHEET_MARGIN // 8) + 1
    page = cv2.erode(page, np.ones((side, side), np.uint8), borderValue=0)
    return np.asarray(cv2.resize(page, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)) > 0


def picture_mask(bgr: Array, depth: Array) -> Array:
    """Фото, плашки и цветная краска: там светлая середина — свойство печати, а не блик."""
    size = (depth.shape[1] // 4, depth.shape[0] // 4)
    small, ink = (cv2.resize(m, size, interpolation=cv2.INTER_AREA) for m in (bgr, depth))
    found = picture_labels(small, ink)
    return np.asarray(cv2.resize(found, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)) > 0


def picture_labels(small_bgr: Array, small_depth: Array) -> Array:
    """``picture_mask`` на картах вчетверо мельче кадра."""
    dark = (small_depth > 0.15).astype(np.uint8)
    solid = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    small = small_bgr.astype(np.float32)
    warm = small[..., 2] - small[..., 0]
    # Блик голубит краску, поэтому тёплый цвет заметно сильнее бумаги — это вторая краска.
    colour = ((warm > np.median(warm[dark == 0]) + 45) & (dark > 0)).astype(np.uint8)
    colour = cv2.morphologyEx(colour, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    found = cv2.morphologyEx(solid | colour, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(found)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] > 1500
    return np.asarray(cv2.dilate(keep[labels].astype(np.uint8), np.ones((15, 15), np.uint8)))


def stroke_axis(depth: Array, sheet: Array) -> tuple[Array, Array]:
    """Осевые пиксели штрихов рабочей толщины и сглаженная глубина краски."""
    smooth = cv2.GaussianBlur(depth, (0, 0), 0.7)
    mask = ((smooth > INK_DEPTH) & sheet).astype(np.uint8)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    ridge = distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 0.01
    return ridge & (distance >= HALF_WIDTH[0]) & (distance < HALF_WIDTH[1]), smooth


def glare_tiles(depth: Array, sheet: Array) -> GlareTiles:
    """Доля светлых середин штрихов в окне ``POOL`` × ``POOL`` плиток."""
    axis, smooth = stroke_axis(depth, sheet)
    gy, gx = depth.shape[0] // TILE, depth.shape[1] // TILE

    def total(mask: Array) -> Array:
        cut = mask[: gy * TILE, : gx * TILE].astype(np.float32)
        tiles = np.asarray(cv2.resize(cut, (gx, gy), interpolation=cv2.INTER_AREA)) * TILE * TILE
        return np.asarray(cv2.blur(tiles, (POOL, POOL), borderType=cv2.BORDER_CONSTANT)) * POOL * POOL

    count = total(axis)
    cover = total(smooth > INK_DEPTH) / np.maximum(total(sheet), 1)
    share = np.where(
        (count >= MIN_AXIS) & (cover < MAX_COVER), total(axis & (smooth < SOLID_DEPTH)) / np.maximum(count, 1), np.nan
    )
    return GlareTiles(share.astype(np.float32), count)


def find_glare(bgr: Array, guard: raster.Protection | None = None) -> GlareMap:
    """Где краска бликует: середины штрихов посветлели и посинели, причём сразу у нескольких букв."""
    depth, paper = ink_depth(bgr)
    sheet = sheet_mask(bgr, paper) & ~picture_mask(bgr, depth)
    (guard or raster.detect_protection(bgr)).clear(sheet)
    smooth = cv2.GaussianBlur(depth, (0, 0), 0.7)
    mask = ((smooth > INK_DEPTH) & sheet).astype(np.uint8)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    ridge = distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 0.01
    y, x = np.nonzero(ridge & (distance >= STROKE_WIDTH[0]) & (distance < STROKE_WIDTH[1]))
    # Сгиб распадается на обрывки не длиннее буквы: склеить их, но не соседние строки.
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((LINE_GAP, 1), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined, ltype=cv2.CV_32S)
    letter = labels[y, x]
    sides = stats[letter][:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]]
    keep = ~((sides.max(1) > LONG_LINE) & (sides.min(1) < LINE_RATIO * sides.max(1)))
    y, x, letter = y[keep], x[keep], letter[keep]

    colour = cv2.GaussianBlur(bgr, (0, 0), 0.7)[y, x].astype(np.float32) / np.maximum(paper[y, x], 1)[:, None]
    blue = colour[:, 0] - colour[:, 2]
    keep = ~((blue > STAMP_BLUE) & (smooth[y, x] > STAMP_DEPTH))
    y, x, letter, blue = y[keep], x[keep], letter[keep], blue[keep]
    fade = np.clip((FADE[0] - smooth[y, x]) / (FADE[0] - FADE[1]), 0, 1)
    rows, cols = bgr.shape[0] // CELL + 1, bgr.shape[1] // CELL + 1
    cell = (y // CELL) * cols + x // CELL

    def total(index: Array, weight: Array | None = None) -> Array:
        tiles = np.bincount(index, weight, rows * cols).reshape(rows, cols).astype(np.float64)
        side = (WINDOW, WINDOW)
        return np.asarray(cv2.blur(tiles, side, borderType=cv2.BORDER_CONSTANT)) * WINDOW * WINDOW

    count = total(cell)
    # Буква на границе клеток считается в каждой: для порога «несколько букв» это неважно.
    letters = total(np.unique(np.stack([cell, letter]), axis=1)[0])
    score = total(cell, fade + BLUE_WEIGHT * np.clip(blue, -0.05, 0.2)) / np.maximum(count, 1)
    return GlareMap(np.where((count >= MIN_POINTS) & (letters >= MIN_LETTERS), score, np.nan).astype(np.float32))


def fold_line(before: Array) -> Array:
    """Если сгиб ушёл к наружному краю, уточнить поиск в центральной полосе снимка."""
    gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    line, cut = find_fold(gray)
    if abs(np.polyval(line, h / 2) / w - 0.5) > 0.073 or cut > 0.18:
        margin = round(w * 0.32)
        central, _ = find_fold(gray[:, margin : w - margin])
        central[1] += margin
        return central
    return line
