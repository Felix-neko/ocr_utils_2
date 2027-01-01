"""Поиск блика на CUDA: то же, что ``restore_fast.find_zone``, и сила блика.

Всё, что идёт по полному кадру, считает видеокарта. Процессору остаются карты вчетверо и ввосьмеро мельче: связные
пятна, морфология и процентили на них занимают миллисекунды.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
import torch
from torch.nn import functional

from ink_glare import raster
from ink_glare.detect import (
    HALF_WIDTH,
    INK_DEPTH,
    MAX_COVER,
    MIN_AXIS,
    POOL,
    SHEET_MARGIN,
    SOLID_DEPTH,
    TILE,
    picture_labels,
)
from ink_glare.restore import (
    WORST_RANGE,
    WORST_SHARE,
    ZONE_PX,
    _step,
    finger_small,
    fold_small,
    foreign_small,
    shade_small,
    solid_small,
    spot_tiles,
    text_pictures,
    zone_tiles,
)

Array = NDArray[Any]
Tensor = torch.Tensor

CUDA = torch.device("cuda")
FAR = 1e6
# Шаги cv2.distanceTransform(DIST_L2, 3) в его целых единицах 2^-16.
SIDE, DIAGONAL = round(0.955 * 65536), round(1.3693 * 65536)


@dataclass(frozen=True)
class Zone:
    """Найденная зона: всё на видеокарте, кроме мелкой карты силы."""

    depth: Tensor
    sheet: Tensor
    fill: Tensor
    finger: Tensor
    weight: Tensor
    page: float
    strength: Array
    """Сила блика на карте вчетверо мельче кадра."""
    small: Array
    """Кадр вчетверо мельче."""
    small_depth: Array


def blur(value: Tensor, sigma: float) -> Tensor:
    """``cv2.GaussianBlur`` для float32; ``value`` — [каналы, строки, столбцы]."""
    size = round(sigma * 8 + 1) | 1
    kernel = torch.from_numpy(cv2.getGaussianKernel(size, sigma, cv2.CV_32F).ravel()).to(CUDA)
    half = size // 2
    out = value[:, None]
    out = functional.conv2d(functional.pad(out, (half, half, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
    out = functional.conv2d(functional.pad(out, (0, 0, half, half), mode="reflect"), kernel.view(1, 1, -1, 1))
    return out[:, 0]


def dilate(value: Tensor, side: int) -> Tensor:
    """Расширение квадратом; ``value`` — [пачка, строки, столбцы]."""
    half = side // 2
    out = functional.max_pool2d(value[:, None], (1, side), 1, (0, half))
    return functional.max_pool2d(out, (side, 1), 1, (half, 0))[:, 0]


@lru_cache(maxsize=64)
def _area(full: int, count: int, scale: float) -> tuple[Tensor, Tensor]:
    """Номера и доли исходных пикселей для каждого узла ``cv2.INTER_AREA`` по одной оси."""
    start = np.arange(count) * float(scale)
    stop = np.minimum(start + scale, full)
    index = np.floor(start).astype(np.int64)[:, None] + np.arange(int(np.ceil(scale)) + 1)
    share = np.clip(np.minimum(stop[:, None], index + 1) - np.maximum(start[:, None], index), 0, None)
    share[share < 1e-3] = 0  # Так же поступает cv2.
    share /= share.sum(1, keepdims=True)
    return torch.from_numpy(index.clip(max=full - 1)).to(CUDA), torch.from_numpy(share.astype(np.float32)).to(CUDA)


def shrink(value: Tensor, size: tuple[int, int], scale: float | None = None) -> Tensor:
    """``cv2.resize(..., INTER_AREA)`` без округления; ``size`` — (строк, столбцов)."""
    out = value
    for axis in (1, 2):
        full = value.shape[axis]
        index, share = _area(full, size[axis - 1], scale or full / size[axis - 1])
        total: Tensor | None = None
        for k in range(index.shape[1]):
            part = out.index_select(axis, index[:, k]) * share[:, k].view((-1, 1) if axis == 1 else (1, -1))
            total = part if total is None else total.add_(part)
        assert total is not None
        out = total
    return out


def spread(small: Array, size: tuple[int, int]) -> Tensor:
    """``cv2.resize(..., INTER_NEAREST)`` маски до полного кадра."""
    rows, cols = (
        torch.from_numpy(np.minimum(np.floor(np.arange(full) * (count / full)).astype(np.int64), count - 1)).to(CUDA)
        for full, count in zip(size, small.shape, strict=True)
    )
    return (torch.from_numpy(small.astype(np.uint8)).to(CUDA) > 0)[rows][:, cols]


def widen(small: Tensor, size: tuple[int, int]) -> Tensor:
    """``cv2.resize(..., INTER_LINEAR)`` до полного кадра."""
    return functional.interpolate(small[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]


def _bytes(value: Tensor) -> Array:
    """Картинка [каналы, строки, столбцы] в целых уровнях на процессоре, каналы — последними."""
    return np.asarray(value.round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())


def near_distance(ink: Tensor, limit: float) -> Tensor:
    """``cv2.distanceTransform(DIST_L2, 3)`` до ``limit``; дальше — заведомо больше ``limit``.

    Каждый проход продвигает расстояние на пиксель, поэтому проходов нужно немного: штрихи тонкие.
    """
    steps = int(limit / 0.955) + 1
    value = torch.where(ink, 1 << 28, 0).to(torch.int32)[None]
    for _ in range(steps):
        padded = functional.pad(value, (1, 1, 1, 1), value=1 << 28)[0]
        side = torch.minimum(
            torch.minimum(padded[:-2, 1:-1], padded[2:, 1:-1]), torch.minimum(padded[1:-1, :-2], padded[1:-1, 2:])
        )
        corner = torch.minimum(
            torch.minimum(padded[:-2, :-2], padded[2:, 2:]), torch.minimum(padded[:-2, 2:], padded[2:, :-2])
        )
        value = torch.minimum(value, torch.minimum(side + SIDE, corner + DIAGONAL)[None])
    return value[0].float() / 65536


def ridge(ink: Tensor, low: float, high: float) -> Tensor:
    """Осевые пиксели штрихов с полутолщиной от ``low`` до ``high``."""
    distance = near_distance(ink, high + 1.4)
    return (distance >= dilate(distance[None], 3)[0] - 0.01) & (distance >= low) & (distance < high)


def glare_share(smooth: Tensor, sheet: Tensor) -> Array:
    """``glare_tiles(...).pale``."""
    axis = ridge((smooth > INK_DEPTH) & sheet, *HALF_WIDTH)
    rows, cols = smooth.shape[0] // TILE, smooth.shape[1] // TILE

    def total(mask: Tensor) -> Array:
        blocks = mask[: rows * TILE, : cols * TILE].to(torch.int32).view(rows, TILE, cols, TILE).sum((1, 3))
        tiles = blocks.float().cpu().numpy()
        return np.asarray(cv2.blur(tiles, (POOL, POOL), borderType=cv2.BORDER_CONSTANT)) * POOL * POOL

    count = total(axis)
    cover = total(smooth > INK_DEPTH) / np.maximum(total(sheet), 1)
    pale = total(axis & (smooth < SOLID_DEPTH)) / np.maximum(count, 1)
    return np.where((count >= MIN_AXIS) & (cover < MAX_COVER), pale, np.nan).astype(np.float32)


def strength_small(depth: Tensor, sheet: Tensor) -> Array:
    """``glare_strength(worst=True)`` до растягивания."""
    smooth = blur(depth[None], 0.7)[0]
    axis = ridge((smooth > 0.14) & sheet, 2, 9).float()
    faded = ((0.85 - smooth) / 0.45).clamp(0, 1) * axis
    size = (depth.shape[0] // 4, depth.shape[1] // 4)
    top, square, total = blur(shrink(torch.stack([faded, faded * faded, axis]), size), ZONE_PX / 12).cpu().numpy()
    mean = np.where(total > 1e-4, top / np.maximum(total, 1e-4), 0).astype(np.float32)
    weighted = np.where(top > 1e-5, square / np.maximum(top, 1e-5), 0)
    return np.asarray(_step(weighted, *WORST_RANGE) * _step(mean, *WORST_SHARE), np.float32)


def find_zone_cuda(bgr: Array, guard: raster.Protection | None = None) -> Zone | None:
    """Глубина краски, рабочий лист, заливки, вес и сила зоны; ``None`` — блика нет."""
    height, width = shape = bgr.shape[:2]
    source = torch.from_numpy(bgr).to(CUDA).permute(2, 0, 1)
    whole = source.float()
    # Серое — в тех же целых долях, что cvtColor.
    blue, green, red = source.int()
    gray = ((blue * 3735 + green * 19235 + red * 9798 + (1 << 14)) >> 15).float()
    del blue, green, red
    quarter, eighth = (height // 4, width // 4), (height // 8, width // 8)
    bright = shrink(dilate(gray[None], 41), (round(height * 0.25), round(width * 0.25)), 4).round()
    paper = widen(blur(bright, 4)[0], shape)
    depth = (1 - gray / paper.clamp(min=1)).clamp(0, 1)
    del gray

    small = _bytes(shrink(whole, quarter))
    small_depth = shrink(depth[None], quarter)[0].cpu().numpy()
    fill, page = solid_small(small)
    pictures = text_pictures(small, fill, picture_labels(small, small_depth), page, shape)
    light = _bytes(shrink(dilate(whole, 41), eighth))
    level = shrink(paper[None], eighth)[0].cpu().numpy()
    tint = light.max(2).astype(np.float32) - light.min(2)
    leaf = ((level > 0.78 * np.percentile(level, 90)) & (tint < 70)).astype(np.uint8)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    side = 2 * (SHEET_MARGIN // 8) + 1
    leaf = cv2.erode(leaf, np.ones((side, side), np.uint8), borderValue=0)

    covered = spread(fill, shape)
    sheet = spread(leaf, shape) & ~spread(pictures, shape) & ~covered
    guard = guard or raster.detect_protection(bgr)
    protected = torch.from_numpy(guard.mask).to(CUDA) if guard.mask is not None else None
    if protected is not None:
        sheet &= ~protected
    pale = glare_share(blur(torch.where(sheet, depth, 0.0)[None], 0.7)[0], sheet)
    tiles = np.maximum(zone_tiles(pale), spot_tiles(bgr, guard))
    if not tiles.any():
        return None
    rows, cols = tiles.shape
    weight = torch.zeros(shape, device=CUDA)
    weight[: rows * TILE, : cols * TILE] = widen(torch.from_numpy(tiles).to(CUDA), (rows * TILE, cols * TILE))
    finger = spread(finger_small(_bytes(shrink(whole, eighth))), shape)
    del whole
    sixteenth = (round(height / 16), round(width / 16))
    fold = spread(fold_small(shrink(paper[None], sixteenth, 16)[0].cpu().numpy()), shape)
    if protected is not None:
        weight[protected] = 0
    sheet &= ~finger
    weight[fold | finger | spread(foreign_small(shade_small(small)), shape)] = 0
    if not bool(weight.any()):
        return None
    return Zone(depth, sheet, covered, finger, weight, page, strength_small(depth, sheet), small, small_depth)
