"""Прототип ``zones5`` на CUDA: связные пятна и расстояния — на процессоре, остальное — на видеокарте.

torch зависимостью проекта не является: его папку ``site-packages`` добавляет вызывающий.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
import torch
from torch.nn import functional

from ink_glare import illustrations, raster
from ink_glare.detect_cuda import CUDA, FAR, blur, dilate, find_zone_cuda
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
    ZONE_PX,
    shade_small,
)
from ink_glare.restore_fast import MARGIN, Box, PaperColour, _cut, _grow, zone_boxes

Array = NDArray[Any]
Tensor = torch.Tensor

# Окон клеток за раз: больше — быстрее, но больше памяти.
BATCH = 24


def dilate_disk(value: Tensor, side: int) -> Tensor:
    """Расширение кругом ``cv2.MORPH_ELLIPSE``: по строке круга — свой отрезок."""
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
    half, rows = side // 2, value.shape[-2]
    padded = functional.pad(value[:, None], (0, 0, half, half), value=-FAR)
    out: Tensor | None = None
    for k, width in enumerate(disk.sum(1)):
        row = functional.max_pool2d(padded[:, :, k : k + rows], (1, int(width)), 1, (0, int(width) // 2))
        out = row if out is None else torch.maximum(out, row)
    assert out is not None
    return out[:, 0]


def step(value: Tensor, low: Tensor | float, high: Tensor | float) -> Tensor:
    """Плавная ступень 0..1."""
    t = ((value - low) / (high - low)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def upscale(small: Array, size: tuple[int, int], box: Box) -> Tensor:
    """Прямоугольник растянутой карты, [каналы, строки, столбцы]; узлы — как у ``Upscaled``."""
    y0, y1, x0, x1 = box
    grid = torch.from_numpy(np.atleast_3d(small).astype(np.float32)).to(CUDA).permute(2, 0, 1)

    def nodes(start: int, stop: int, count: int, full: int) -> tuple[Tensor, Tensor]:
        place = np.clip((np.arange(start, stop) + 0.5) * (count / full) - 0.5, 0, count - 1)
        low = np.minimum(place.astype(np.int64), max(count - 2, 0))
        return torch.from_numpy(low).to(CUDA), torch.from_numpy((place - low).astype(np.float32)).to(CUDA)

    left, part = nodes(x0, x1, grid.shape[2], size[1])
    top, share = nodes(y0, y1, grid.shape[1], size[0])
    wide = torch.lerp(grid[:, :, left], grid[:, :, (left + 1).clamp(max=grid.shape[2] - 1)], part)
    return torch.lerp(wide[:, top], wide[:, (top + 1).clamp(max=grid.shape[1] - 1)], share[:, None])


def darkest_share(fine: Tensor, paper: Tensor) -> Tensor:
    """``1 − fine / paper`` по самому тёмному каналу; каналы — предпоследняя тройка осей."""
    return 1 - (fine / paper).amin(-3)


def chamfer(ink: Tensor, valid: Tensor) -> Tensor:
    """Расстояние до не-краски в каждом окне. Считает процессор: на видеокарте это сотни проходов по окну."""
    # Поля за краем кадра помечены краской: ``cv2`` тоже считает, что за краем нуля нет.
    masks = (ink | ~valid).byte().cpu().numpy()
    return torch.from_numpy(np.stack([cv2.distanceTransform(m, cv2.DIST_L2, 3) for m in masks])).to(CUDA)


def percentile(value: Tensor, mask: Tensor, share: float) -> tuple[Tensor, Tensor]:
    """``np.percentile`` по маске в каждом окне и число отобранных пикселей."""
    count = mask.flatten(1).sum(1)
    order = torch.where(mask, value, torch.inf).flatten(1).sort(1).values
    place = share * (count - 1).clamp(min=0).double()
    low = place.floor().long()
    high = torch.minimum(low + 1, (count - 1).clamp(min=0))
    first, second = order.gather(1, low[:, None])[:, 0], order.gather(1, high[:, None])[:, 0]
    return first + (second - first) * (place - low).float(), count


def _batches(radius: Array) -> Iterator[tuple[int, list[tuple[int, int]]]]:
    for size in range(1, MAX_RADIUS + 1):
        cells = [(int(r), int(c)) for r, c in np.argwhere(radius == size)]
        limit = max(BATCH * 9 // (2 * size + 1) ** 2, 1)
        for k in range(0, len(cells), limit):
            yield size, cells[k : k + limit]


def cell_levels(
    fine: Tensor, sheet: Tensor, fill_map: Array, active: Tensor, page: float
) -> tuple[Array, Array, Array]:
    """``grown_levels`` пачками окон."""
    height, width = active.shape
    rows, cols = -(-height // ZONE_PX), -(-width // ZONE_PX)
    paper = np.full((rows, cols, 3), page, np.float32)
    white = np.full((rows, cols), USER_WHITE, np.float32)
    pale = np.full((rows, cols), TARGET, np.float32)
    radius = np.zeros((rows, cols), np.uint8)
    tail = (0, cols * ZONE_PX - width, 0, rows * ZONE_PX - height)
    near_fill = dilate(torch.from_numpy(fill_map).to(CUDA).float()[None], 17)[0] > 0
    usable = sheet & ~near_fill
    light = ((255 - fine.amin(0)) < 255 - 0.72 * page) & usable

    def per_cell(mask: Tensor) -> Array:
        blocks = functional.pad(mask.to(torch.int32), tail).view(rows, ZONE_PX, cols, ZONE_PX)
        return np.asarray(blocks.sum((1, 3)).cpu().numpy())

    lit_cells, active_cells = per_cell(light), per_cell(active) > 0
    for r in range(rows):
        for c in range(cols):
            middle = min(r * ZONE_PX + ZONE_PX // 2, height - 1), min(c * ZONE_PX + ZONE_PX // 2, width - 1)
            if not active_cells[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2].any() or fill_map[middle]:
                continue
            for size in range(1, MAX_RADIUS + 1):
                window = lit_cells[max(r - size, 0) : r + size + 1, max(c - size, 0) : c + size + 1]
                if window.sum() >= PAPER_SHARE * (3 * ZONE_PX) ** 2:
                    radius[r, c] = size
                    break
    for size, cells in _batches(radius):
        side = (2 * size + 1) * ZONE_PX
        patch = torch.zeros((len(cells), 3, side, side), dtype=torch.uint8, device=CUDA)
        inside, lit, valid = (torch.zeros((len(cells), side, side), dtype=torch.bool, device=CUDA) for _ in range(3))
        for k, (r, c) in enumerate(cells):
            y, x = (r - size) * ZONE_PX, (c - size) * ZONE_PX
            source = np.s_[max(y, 0) : min(y + side, height), max(x, 0) : min(x + side, width)]
            place = np.s_[source[0].start - y : source[0].stop - y, source[1].start - x : source[1].stop - x]
            patch[k][:, place[0], place[1]] = fine[:, source[0], source[1]]
            inside[k][place], lit[k][place], valid[k][place] = usable[source], light[source], True
        shift = torch.arange(len(cells) * 3, device=CUDA).view(-1, 3, 1, 1) * 256
        codes = (patch.int() + shift).flatten()
        weights = lit[:, None].expand_as(patch).float().flatten()
        counts = torch.bincount(codes, weights, len(cells) * 768).float().view(-1, 256).cpu().numpy()
        colour = np.stack([cv2.GaussianBlur(line.reshape(1, -1), (0, 0), 2).ravel().argmax() for line in counts])
        colour = colour.reshape(-1, 3).astype(np.float32)
        darker = darkest_share(patch.float(), torch.from_numpy(colour).to(CUDA)[:, :, None, None])
        ink = (darker > 0.12) & inside
        blank = (dilate(ink.float(), 9) == 0) & inside
        whites, blanks = percentile(darker, blank, 0.98)
        distance = chamfer(ink, valid)
        top = dilate(torch.where(valid, distance, -FAR), 3)
        pales, inks = percentile(darker, (distance >= top - 0.01) & (distance >= 2) & valid, 0.15)
        results = (t.cpu().numpy() for t in (whites, blanks, pales, inks))
        for (r, c), tone, *numbers in zip(cells, colour, *results, strict=True):
            paper[r, c] = tone
            if numbers[1] > 2000:
                white[r, c] = np.clip(numbers[0], 0.03, 0.09)
            if numbers[3] > 150:
                pale[r, c] = numbers[2]
    if radius.any():
        empty = (radius == 0).astype(np.uint8)
        _, nearest = cv2.distanceTransformWithLabels(empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        order = np.zeros(int(nearest.max()) + 1, np.int64)
        order[nearest[radius > 0]] = np.flatnonzero(radius > 0)
        taken = order[nearest]
        paper, white, pale = paper.reshape(-1, 3)[taken], white.ravel()[taken], pale.ravel()[taken]
    return paper, white, pale


def _labels(mask: Tensor) -> tuple[Array, Array]:
    """Связные пятна считает процессор: на видеокарте для них нет готовой операции."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.byte().cpu().numpy(), connectivity=8)
    return np.asarray(labels), np.asarray(stats[:, cv2.CC_STAT_AREA])


def gentle_depth(darker: Tensor, known: Tensor, active: Tensor) -> Tensor:
    """``local_paper_depth(guard=True)``."""
    blank = ((dilate((darker > 0.09).float()[None], 7)[0] == 0) & known).float()
    share = blur(blank[None], 25)[0]
    noise = (blur((darker * darker * blank)[None], 25)[0] / share.clamp(min=1e-3)).sqrt()
    low = torch.where(share > 0.02, (3 * noise).clamp(0.035, 0.09), 0.06)
    labels, areas = _labels((darker > PEPPER_CORE) & active)
    solid = areas >= 12
    solid[0] = False
    reach = dilate_disk(torch.from_numpy(solid[labels]).to(CUDA).float()[None], 5)[0] > 0
    labels, areas = _labels((darker > low + 0.03) & active)
    keep = np.zeros(len(areas), bool)
    keep[labels[reach.cpu().numpy()]] = True
    keep &= areas >= 6
    keep[0] = False
    kept = torch.from_numpy(keep[labels]).to(CUDA).float()
    traced = kept * darker
    level = blur((traced * darker)[None], 3)[0] / blur(traced[None], 3)[0].clamp(min=1e-4)
    closed = -dilate_disk(-dilate_disk(darker[None], 7), 7)[0]
    ceiling = 0.9 - 0.4 * step((closed - darker) / closed.clamp(min=0.05), 0.08, 0.3)
    high = torch.minimum(torch.maximum(0.9 * level, low + 0.07), ceiling)
    near = dilate(kept[None], 3)[0] > 0
    return TARGET * step(darker, low + (high - low) * 0.25, high) * near


def darkened(source: Tensor, depth: Tensor, weight: Tensor, restored: Tensor) -> Tensor:
    """``_apply``."""
    delta = (restored - depth).clamp(min=0) * weight
    ratio = (1 - depth - delta) / (1 - depth).clamp(min=1e-3)
    out = source * ratio.clamp(0, 1)
    out = out + (out.mean(0, keepdim=True) - out) * (delta * 1.5).clamp(0, 1)
    return torch.where(delta > 0.004, out.round().clamp(0, 255), source)


def clean_tone(darker: Tensor, low: Tensor, high: Tensor) -> Tensor:
    """Кривая клетки; мелкие бледные пятна остаются: среди них обрывки штрихов."""
    return (1 - ((darker - low) / (high - low)).clamp(0, 1)) ** USER_POWER


@torch.inference_mode()
def restore_cuda(bgr: Array, guard: raster.Protection | None = None) -> tuple[Array, Array]:
    """То же, что ``restore(bgr, "zones5")``: исправленный кадр и вес зоны."""
    result = bgr.copy()
    guard = guard or raster.detect_protection(bgr)
    zone = find_zone_cuda(bgr, guard)
    if zone is None:
        return result, np.zeros(bgr.shape[:2], np.float32)
    weight = zone.weight.cpu().numpy()
    shape = weight.shape
    boxes = zone_boxes(weight > 0)
    fill_map, page, strength = zone.fill.cpu().numpy(), zone.page, zone.strength
    colours = PaperColour(zone.small, zone.small_depth, shape)
    skip = (~zone.sheet | zone.fill).cpu().numpy()
    (local_colour, local_sure), (ground_colour, ground_sure) = colours.maps(), colours.maps(skip)
    bare_colour, bare_sure = colours.maps(zone.finger.cpu().numpy())
    shade_map = shade_small(zone.small)
    load_all = zone.weight
    glaring = load_all * upscale(strength, shape, (0, shape[0], 0, shape[1]))[0] > 0
    soft = torch.from_numpy(cv2.GaussianBlur(bgr, (0, 0), 0.6)).to(CUDA).permute(2, 0, 1)
    levels = cell_levels(soft, zone.sheet, fill_map, glaring, page)
    paper, white, pale = levels
    del glaring
    cells = (paper.shape[0] * ZONE_PX, paper.shape[1] * ZONE_PX)
    for box in boxes:
        outer = _grow(box, MARGIN, shape)
        cut = _cut(outer)
        source = torch.from_numpy(bgr[cut]).to(CUDA).permute(2, 0, 1).float()
        depth, load = zone.depth[cut], load_all[cut]
        covered = zone.fill[cut]
        known = upscale(local_sure.small, shape, outer)[0] > 0.02
        colour = upscale(local_colour.small, shape, outer).clamp(min=1)
        local = torch.where(known, darkest_share(blur(source, 0.6), colour), 0.0)
        del colour
        shade = upscale(shade_map, shape, outer).clamp(min=1)
        local = torch.minimum(local, darkest_share(blur(source, 0.6), shade))
        gentle = darkened(source, depth, load, gentle_depth(local, known, load > 0))
        gentle = torch.where(covered, source, gentle)
        level = upscale(paper, cells, outer)
        darker = darkest_share(soft[:, cut[0], cut[1]].float(), level)
        close = upscale(bare_colour.small, shape, outer).clamp(min=1)
        some = upscale(bare_sure.small, shape, outer)[0] > PAPER_ANY
        nearest = torch.minimum(darker, darkest_share(soft[:, cut[0], cut[1]].float(), close))
        doubt = torch.where(some, step(1 - (close / level).amax(0), *PAPER_DOUBT), 1.0)
        darker = nearest + (darker - nearest) * doubt
        # Темнее клетки, но не темнее фона вокруг — это тень или край листа, а не краска.
        darker = torch.minimum(darker, darkest_share(soft[:, cut[0], cut[1]].float(), shade))
        low = upscale(white, cells, outer)[0]
        high = torch.maximum(upscale(np.clip(pale * 1.1, 0.3, 0.75), cells, outer)[0], low + 0.1)
        tone = clean_tone(darker, low, high)
        inner = 1 - dilate((load <= 0).float()[None], 31)
        share = blur(inner, 10)[0] * load * upscale(strength, shape, outer)[0] * ~covered
        nearby = upscale(ground_colour.small, shape, outer)
        plain = upscale(ground_sure.small, shape, outer)[0]
        part = ((plain - PAPER_SHEET[0]) / (PAPER_SHEET[1] - PAPER_SHEET[0])).clamp(0, 1)
        nearby = close + (nearby - close) * part
        doubt = torch.where(some | (part >= 1), step(1 - (nearby / level).amax(0), *PAPER_DOUBT), 1.0)
        ground = torch.minimum(nearby + (level - nearby) * doubt, shade)
        mixed = (gentle * (1 - share) + ground * tone * share).round()
        final = torch.where(share > 0, mixed, gentle).clamp(0, 255).byte()
        final = final[:, box[0] - outer[0] : box[1] - outer[0], box[2] - outer[2] : box[3] - outer[2]]
        result[_cut(box)] = final.permute(1, 2, 0).contiguous().cpu().numpy()
    illustrations.finish(bgr, result, weight)
    guard.preserve(bgr, result, weight)
    return result, weight
