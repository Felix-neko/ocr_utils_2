"""Быстрый ``zones5``: тот же метод, что ``restore(bgr, "zones5")``, без лишней работы.

Что сделано: выход сразу, если блика нет; всё после поиска блика считается только в прямоугольниках вокруг зон с запасом
на самое широкое окно; ``keep_heap`` не возвращает память системе между шагами. Приближение одно и выключено:
``coarse``.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ink_glare import color_ink as colors
from ink_glare import illustrations, pale_ink, raster
from ink_glare.detect import glare_tiles, ink_depth
from ink_glare.restore import (
    MAX_RADIUS,
    PAPER_ANY,
    PAPER_DOUBT,
    PAPER_SHARE,
    PAPER_SHEET,
    PEPPER_CORE,
    TARGET,
    USER_POWER,
    USER_WHITE,
    WORST_RANGE,
    WORST_SHARE,
    ZONE_PX,
    _step,
    finger_mask,
    fold_shadow,
    foreign_small,
    shade_small,
    solid_fill,
    spot_tiles,
    text_sheet,
    zone_weight,
)

Array = NDArray[Any]
Box = tuple[int, int, int, int]

# Запас вокруг зоны: окно шума бумаги (σ 25, радиус 100) и мелкие окна перед ним.
MARGIN = 112
# Клетка, по которой зоны собираются в прямоугольники.
COARSE = 16


def keep_heap() -> None:
    """Не отдавать память системе между шагами: иначе половина времени уходит на обнуление страниц ядром (glibc)."""
    libc = ctypes.CDLL("libc.so.6")
    libc.mallopt(-4, 0)  # M_MMAP_MAX
    libc.mallopt(-1, 2**31 - 1)  # M_TRIM_THRESHOLD


def darkest_share(fine: Array, paper: Array) -> Array:
    """``1 − fine / paper`` по самому тёмному каналу."""
    blue, green, red = cv2.split(fine / paper)
    return np.asarray(1 - cv2.min(cv2.min(blue, green), red))


def darkest_share_u8(fine: Array, paper: Array) -> Array:
    """То же для картинки в целых уровнях и одного цвета бумаги: частные берутся из таблицы."""
    table = (np.arange(256, dtype=np.float32)[:, None] / paper).reshape(1, 256, 3)
    blue, green, red = cv2.split(cv2.LUT(fine, table))
    return np.asarray(1 - cv2.min(cv2.min(blue, green), red))


def wide_blur(value: Array, sigma: float, coarse: bool) -> Array:
    """Широкое размытие; ``coarse`` — приближённо, на картинке вчетверо мельче."""
    if not coarse:
        return np.asarray(cv2.GaussianBlur(value, (0, 0), sigma))
    size = (max(value.shape[1] // 4, 1), max(value.shape[0] // 4, 1))
    small = cv2.GaussianBlur(cv2.resize(value, size, interpolation=cv2.INTER_AREA), (0, 0), sigma / 4)
    return np.asarray(cv2.resize(small, (value.shape[1], value.shape[0]), interpolation=cv2.INTER_LINEAR))


class Upscaled:
    """Мелкая карта, растянутая до кадра как ``cv2.resize``, но считается только нужный прямоугольник."""

    def __init__(self, small: Array, size: tuple[int, int]) -> None:
        self.small, self.size = small, size

    def __getitem__(self, box: Box) -> Array:
        y0, y1, x0, x1 = box
        rows, cols = self.small.shape[:2]

        def nodes(start: int, stop: int, count: int, full: int) -> tuple[Array, Array, Array]:
            place = np.clip((np.arange(start, stop) + 0.5) * (count / full) - 0.5, 0, count - 1)
            low = np.minimum(place.astype(np.intp), max(count - 2, 0))
            return low, np.minimum(low + 1, count - 1), (place - low).astype(np.float32)

        low, high, part = nodes(x0, x1, cols, self.size[1])
        top, bottom, share = nodes(y0, y1, rows, self.size[0])
        first = int(top[0])
        band = self.small[first : int(bottom[-1]) + 1]
        part = part.reshape(1, -1, *(1,) * (band.ndim - 2))
        wide = band[:, low] * (1 - part) + band[:, high] * part
        # Строки смешивает cv2: у него это сложение двух строк с весом без промежуточных массивов.
        out = np.empty((y1 - y0, *wide.shape[1:]), np.float32)
        for k in range(y1 - y0):
            weight = float(share[k])
            cv2.addWeighted(wide[top[k] - first], 1 - weight, wide[bottom[k] - first], weight, 0, dst=out[k])
        return out


def zone_boxes(active: Array) -> list[Box]:
    """Прямоугольники вокруг отдельных зон; пересекающиеся слиты, чтобы ни одно пятно краски не разрезать."""
    height, width = active.shape
    padded = cv2.copyMakeBorder(active.astype(np.uint8), 0, -height % COARSE, 0, -width % COARSE, cv2.BORDER_CONSTANT)
    size = (padded.shape[1] // COARSE, padded.shape[0] // COARSE)
    coarse = (cv2.resize(padded.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(coarse, np.ones((3, 3), np.uint8)))
    boxes = [(int(y), int(y + h), int(x), int(x + w)) for x, y, w, h, _ in stats[1:]]
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(boxes):
            for j in range(i + 1, len(boxes)):
                b = boxes[j]
                if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                    boxes[i] = (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [(y0 * COARSE, min(y1 * COARSE, height), x0 * COARSE, min(x1 * COARSE, width)) for y0, y1, x0, x1 in boxes]


def _grow(box: Box, margin: int, shape: tuple[int, ...]) -> Box:
    y0, y1, x0, x1 = box
    return max(y0 - margin, 0), min(y1 + margin, shape[0]), max(x0 - margin, 0), min(x1 + margin, shape[1])


def _cut(box: Box) -> tuple[slice, slice]:
    return slice(box[0], box[1]), slice(box[2], box[3])


def _axis(distance: Array) -> Array:
    return np.asarray(distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 0.01) & (distance >= 2)


def strength_map(depth: Array, sheet: Array, boxes: list[Box]) -> Upscaled:
    """``glare_strength(worst=True)``, краска берётся только вблизи зон."""
    shape = depth.shape
    faded, axis = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    # Дальше окна σ = 14 на карте вчетверо мельче штрихи на ответ не влияют; ещё 24 px — на расстояния.
    for box in boxes:
        wide = _grow(box, 264, shape)
        outer = _grow(wide, 24, shape)
        smooth = cv2.GaussianBlur(depth[_cut(outer)], (0, 0), 0.7)
        ink = ((smooth > 0.14) & sheet[_cut(outer)]).astype(np.uint8)
        distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
        line = _axis(distance) & (distance < 9)
        inner = _cut((wide[0] - outer[0], wide[1] - outer[0], wide[2] - outer[2], wide[3] - outer[2]))
        axis[_cut(wide)] = line[inner]
        faded[_cut(wide)] = (np.clip((0.85 - smooth) / 0.45, 0, 1) * line)[inner]
    size = (shape[1] // 4, shape[0] // 4)
    top, square, total = (
        cv2.GaussianBlur(cv2.resize(m, size, interpolation=cv2.INTER_AREA), (0, 0), ZONE_PX / 12)
        for m in (faded, faded * faded, axis)
    )
    mean = np.where(total > 1e-4, top / np.maximum(total, 1e-4), 0).astype(np.float32)
    weighted = np.where(top > 1e-5, square / np.maximum(top, 1e-5), 0)
    return Upscaled((_step(weighted, *WORST_RANGE) * _step(mean, *WORST_SHARE)).astype(np.float32), shape)


class PaperColour:
    """``paper_colour``: мелкие карты считаются один раз, растягиваются по прямоугольникам."""

    def __init__(self, small_bgr: Array, ink: Array, shape: tuple[int, ...]) -> None:
        self.shape, self.size = shape, (ink.shape[1], ink.shape[0])
        self.small = small_bgr.astype(np.float32)
        self.blank = (cv2.dilate((ink > 0.06).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0).astype(np.float32)

    def maps(self, skip: Array | None = None) -> tuple[Upscaled, Upscaled]:
        """Цвет бумаги и мера того, сколько её рядом."""
        blank = self.blank
        if skip is not None:
            blank = blank * (cv2.resize(skip.astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST) == 0)
        total = cv2.GaussianBlur(blank, (0, 0), 14)
        colour = cv2.GaussianBlur(self.small * blank[..., None], (0, 0), 14) / np.maximum(total, 1e-4)[..., None]
        return Upscaled(colour, self.shape), Upscaled(total, self.shape)


def cell_levels(
    bgr: Array, sheet: Array, fill: Array, active: Array, boxes: list[Box], page: float
) -> tuple[Array, Array, Array]:
    """``grown_levels``: то же, но кадр готовится только там, куда дотянется окно клетки."""
    shape = active.shape
    rows, cols = -(-shape[0] // ZONE_PX), -(-shape[1] // ZONE_PX)
    paper = np.full((rows, cols, 3), page, np.float32)
    white = np.full((rows, cols), USER_WHITE, np.float32)
    pale = np.full((rows, cols), TARGET, np.float32)
    radius = np.zeros((rows, cols), np.uint8)
    reach = (MAX_RADIUS + 2) * ZONE_PX
    grown = [_grow(box, reach, shape) for box in boxes]
    area = (min(b[0] for b in grown), max(b[1] for b in grown), min(b[2] for b in grown), max(b[3] for b in grown))
    top, left = area[0], area[2]
    near_fill = cv2.dilate(fill[_cut(area)].astype(np.uint8), np.ones((17, 17), np.uint8))
    usable = (sheet[_cut(area)] & (near_fill == 0)).astype(np.uint8)
    fine = cv2.GaussianBlur(bgr[_cut(area)], (0, 0), 0.6)
    blue, green, red = cv2.split(fine)
    light = ((255 - cv2.min(cv2.min(blue, green), red)) < 255 - 0.72 * page).astype(np.uint8) & usable
    summed = cv2.integral(light)
    for r in range(rows):
        for c in range(cols):
            near = np.s_[max(r - 1, 0) * ZONE_PX : (r + 2) * ZONE_PX, max(c - 1, 0) * ZONE_PX : (c + 2) * ZONE_PX]
            middle = min(r * ZONE_PX + ZONE_PX // 2, shape[0] - 1), min(c * ZONE_PX + ZONE_PX // 2, shape[1] - 1)
            if not active[near].any() or fill[middle]:
                continue
            for size in range(1, MAX_RADIUS + 1):
                y0, x0 = max(r - size, 0) * ZONE_PX - top, max(c - size, 0) * ZONE_PX - left
                y1 = min((r + size + 1) * ZONE_PX, shape[0]) - top
                x1 = min((c + size + 1) * ZONE_PX, shape[1]) - left
                lit_count = summed[y1, x1] - summed[y0, x1] - summed[y1, x0] + summed[y0, x0]
                if lit_count >= PAPER_SHARE * (3 * ZONE_PX) ** 2:
                    radius[r, c] = size
                    break
            if radius[r, c] == 0:
                continue
            box = np.s_[y0:y1, x0:x1]
            patch, lit, inside = fine[box], light[box], usable[box]
            for k in range(3):
                counts = cv2.calcHist([patch], [k], lit, [256], [0, 256]).reshape(1, -1)
                paper[r, c, k] = float(cv2.GaussianBlur(counts, (0, 0), 2).argmax())
            darker = darkest_share_u8(patch, paper[r, c])
            ink = (darker > 0.12).astype(np.uint8) & inside
            blank = (cv2.dilate(ink, np.ones((9, 9), np.uint8)) == 0) & (inside > 0)
            if np.count_nonzero(blank) > 2000:
                white[r, c] = np.clip(np.percentile(darker[blank], 98), 0.03, 0.09)
            axis = _axis(cv2.distanceTransform(ink, cv2.DIST_L2, 3))
            if np.count_nonzero(axis) > 150:
                pale[r, c] = np.percentile(darker[axis], 15)
    if radius.any():
        empty = (radius == 0).astype(np.uint8)
        _, nearest = cv2.distanceTransformWithLabels(empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        order = np.zeros(int(nearest.max()) + 1, np.int64)
        order[nearest[radius > 0]] = np.flatnonzero(radius > 0)
        source = order[nearest]
        paper, white, pale = paper.reshape(-1, 3)[source], white.ravel()[source], pale.ravel()[source]
    return paper, white, pale


def gentle_depth(darker: Array, known: Array, active: Array, coarse: bool = False) -> Array:
    """``local_paper_depth(guard=True)`` в одном прямоугольнике."""
    blank = ((cv2.dilate((darker > 0.09).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0) & known).astype(np.float32)
    share = wide_blur(blank, 25, coarse)
    noise = np.sqrt(wide_blur(darker * darker * blank, 25, coarse) / np.maximum(share, 1e-3))
    low = np.where(share > 0.02, np.clip(3 * noise, 0.035, 0.09), 0.06).astype(np.float32)
    trace = (darker > low + 0.03) & active
    strong = ((darker > PEPPER_CORE) & active).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strong, connectivity=8)
    solid = stats[:, cv2.CC_STAT_AREA] >= 12
    solid[0] = False
    reach = cv2.dilate(solid[labels].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(trace.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[labels[reach > 0]] = True
    keep &= stats[:, cv2.CC_STAT_AREA] >= 6
    keep[0] = False
    kept = keep[labels].astype(np.float32)
    traced = kept * darker
    mass = cv2.GaussianBlur(traced, (0, 0), 3)
    level = cv2.GaussianBlur(traced * darker, (0, 0), 3) / np.maximum(mass, 1e-4)
    closed = cv2.morphologyEx(darker, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ceiling = 0.9 - 0.4 * _step((closed - darker) / np.maximum(closed, 0.05), 0.08, 0.3)
    high = np.clip(0.9 * level, low + 0.07, ceiling)
    near = cv2.dilate(kept, np.ones((3, 3))) > 0
    return np.asarray(TARGET * _step(darker, low + (high - low) * 0.25, high) * near, np.float32)


def darkened(bgr: Array, depth: Array, weight: Array, restored: Array) -> Array:
    """``_apply`` без пересчёта нетронутых пикселей: возвращает только список изменённых."""
    delta = np.maximum(restored - depth, 0) * weight
    changed = delta > 0.004
    out = bgr.copy()
    if not changed.any():
        return out
    delta, solid = delta[changed], depth[changed]
    ratio = (1 - solid - delta) / np.maximum(1 - solid, 1e-3)
    pixels = bgr[changed].astype(np.float32) * np.clip(ratio, 0, 1)[:, None]
    grey = pixels.mean(1, keepdims=True)
    pixels += (grey - pixels) * np.clip(delta * 1.5, 0, 1)[:, None]
    out[changed] = np.clip(np.round(pixels), 0, 255).astype(np.uint8)
    return out


def clean_tone(darker: Array, low: Array, high: Array) -> Array:
    """Кривая клетки; мелкие бледные пятна остаются: среди них обрывки штрихов."""
    return np.asarray((1 - np.clip((darker - low) / (high - low), 0, 1)) ** USER_POWER, np.float32)


def find_zone(bgr: Array, guard: raster.Protection | None = None) -> tuple[Array, Array, Array]:
    """Глубина краски, рабочий лист без пальцев и вес зоны блика."""
    depth, paper = ink_depth(bgr)
    sheet = text_sheet(bgr, depth, paper)
    guard = guard or raster.detect_protection(bgr)
    guard.clear(sheet)
    weight = zone_weight(glare_tiles(np.where(sheet, depth, 0), sheet).pale, depth.shape, spot_tiles(bgr, guard))
    guard.clear(weight)
    if weight.any():
        finger = finger_mask(bgr)
        sheet &= ~finger
        size = (depth.shape[1] // 4, depth.shape[0] // 4)
        foreign = foreign_small(shade_small(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)))
        wide = cv2.resize(foreign, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        weight = np.where(fold_shadow(paper) | finger | wide, 0, weight).astype(np.float32)
    return depth, sheet, weight


def restore_fast(
    bgr: Array,
    coarse: bool = False,
    *,
    color_ink: str | None = None,
    source: Path | None = None,
    guard: raster.Protection | None = None,
    blocked: tuple[raster.Box, ...] = (),
    decisions: list[pale_ink.Decision] | None = None,
) -> tuple[Array, Array]:
    """CPU zones5. В цветном режиме проверяет также бледные строки без плотных ядер."""
    if color_ink is not None and color_ink not in colors.METHODS:
        raise ValueError(f"Неизвестный метод {color_ink}")
    guard = guard or raster.detect_protection(bgr)
    fixed, weight = _mono(bgr, coarse, guard)
    if color_ink is not None:
        groups = colors.paragraphs(guard.hide(bgr), source)
        if groups:
            fixed, support = colors.apply(bgr, fixed, groups, color_ink)
        else:
            support = np.zeros(bgr.shape[:2], bool)
        fixed, extra, lines = colors.pale_pass(bgr, fixed, support, source, guard, blocked)
        if decisions is not None:
            decisions.extend(lines)
        affected = support | extra
        weight[affected] = np.any(fixed[affected] != bgr[affected], axis=1)
    illustrations.finish(bgr, fixed, weight)
    guard.preserve(bgr, fixed, weight)
    return fixed, weight


def _mono(bgr: Array, coarse: bool, guard: raster.Protection) -> tuple[Array, Array]:
    """То же, что ``restore(bgr, "zones5")``: исправленный кадр и вес зоны.

    ``coarse`` — широкие размытия (шум бумаги, край зоны) считать вчетверо мельче; это уже приближение.
    """
    depth, sheet, weight = find_zone(bgr, guard)
    result = bgr.copy()
    active = weight > 0
    if not active.any():
        return result, weight
    boxes = zone_boxes(active)
    strength = strength_map(depth, sheet, boxes)
    fill, page = solid_fill(bgr)
    size = (depth.shape[1] // 4, depth.shape[0] // 4)
    small, ink = (cv2.resize(m, size, interpolation=cv2.INTER_AREA) for m in (bgr, depth))
    colours = PaperColour(small, ink, depth.shape)
    local_colour, local_sure = colours.maps()
    bare_colour, bare_sure = colours.maps(finger_mask(bgr))
    ground_colour, ground_sure = colours.maps(~sheet | fill)
    shade_map = Upscaled(shade_small(small), depth.shape)
    glaring = np.zeros_like(active)
    for box in boxes:
        glaring[_cut(box)] = weight[_cut(box)] * strength[box] > 0
    paper, white, pale = cell_levels(bgr, sheet, fill, glaring, boxes, page)
    cells = (paper.shape[0] * ZONE_PX, paper.shape[1] * ZONE_PX)
    paper_map, white_map = Upscaled(paper, cells), Upscaled(white, cells)
    pale_map = Upscaled(np.clip(pale * 1.1, 0.3, 0.75), cells)
    for box in boxes:
        outer = _grow(box, MARGIN, active.shape)
        cut = _cut(outer)
        source, load, covered = bgr[cut], weight[cut], fill[cut]
        fine = cv2.GaussianBlur(source.astype(np.float32), (0, 0), 0.6)
        known = local_sure[outer] > 0.02
        local = np.where(known, darkest_share(fine, np.maximum(local_colour[outer], 1)), 0)
        shade = np.maximum(shade_map[outer], 1)
        local = np.minimum(local, darkest_share(fine, shade))
        gentle = darkened(source, depth[cut], load, gentle_depth(local, known, active[cut], coarse))

        gentle[covered] = source[covered]  # Заливку не правим вовсе.
        level = paper_map[outer]
        # Для клеток размытие в целых уровнях, как при снятии самих уровней.
        darker = darkest_share(cv2.GaussianBlur(source, (0, 0), 0.6).astype(np.float32), level)
        # Местному цвету верим и там, где чистой бумаги рядом мало: взвешенное среднее всё равно берётся с неё.
        close = np.maximum(bare_colour[outer], 1)
        some = bare_sure[outer] > PAPER_ANY
        gap = np.where(some, _step(1 - (close / level).max(2), *PAPER_DOUBT), 1)
        near_dark = darkest_share(cv2.GaussianBlur(source, (0, 0), 0.6).astype(np.float32), close)
        nearest = np.minimum(darker, near_dark)
        darker = np.where(some, nearest + (darker - nearest) * gap, darker).astype(np.float32)
        # Темнее клетки, но не темнее фона вокруг — это тень или край листа, а не краска.
        darker = np.minimum(darker, darkest_share(cv2.GaussianBlur(source, (0, 0), 0.6).astype(np.float32), shade))
        low = white_map[outer]
        tone = clean_tone(darker, low, np.maximum(pale_map[outer], low + 0.1))
        inner = cv2.erode((load > 0).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(np.float32)
        share = wide_blur(inner, 10, coarse) * load * strength[outer] * ~covered
        # Дальше — только пиксели, которых кривая касается.
        mask = share > 0
        part = share[mask][:, None]
        nearby, cell = ground_colour[outer][mask], level[mask]
        # Цвет листа без пальцев и заливок, где его мало — любой местный, где и он непохож — клетка.
        plain = np.clip((ground_sure[outer][mask] - PAPER_SHEET[0]) / (PAPER_SHEET[1] - PAPER_SHEET[0]), 0, 1)
        nearby = close[mask] + (nearby - close[mask]) * plain[:, None]
        seen = np.where(some[mask] | (plain >= 1), _step((1 - nearby / cell).min(1), *PAPER_DOUBT), 1)
        ground = np.minimum(nearby + (cell - nearby) * seen[:, None], shade[mask])
        mixed = gentle[mask] * (1 - part) + ground * tone[mask][:, None] * part
        gentle[mask] = np.round(mixed).clip(0, 255).astype(np.uint8)
        place = _cut((box[0] - outer[0], box[1] - outer[0], box[2] - outer[2], box[3] - outer[2]))
        result[_cut(box)] = gentle[place]
    return result, weight
