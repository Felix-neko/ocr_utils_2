"""Поиск блика на краске: у полого штриха обе кромки темнее середины."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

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


@dataclass(frozen=True)
class GlareTiles:
    """Сетка признаков по плиткам ``TILE``."""

    pale: Array
    """Доля осевых пикселей со светлой серединой, NaN — мало штрихов."""  # noqa: RUF001
    axis: Array
    """Число осевых пикселей в окне."""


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
