"""Отладочные оверлеи запретных зон: кадр с полигонами и увеличенные вырезы каждой зоны.

Палитра и правила — навык ``draw-overlay``: заливка полупрозрачно, контур плотнее, легенда и шапка в полях, номер
зоны на белой подложке. Цвет — по группе вида: текст красный, линии розовые, граница заливки фиолетовая, логотип
золотистый.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from ocr_utils_2._review import Array
from ocr_utils_2.baseline_exclusions.model import Region, RegionKind
from ocr_utils_2.baseline_exclusions.render import (
    BG,
    TEXT,
    View,
    draw_texts,
    save_jpeg,
    strip,
    text_width,
    window,
    with_grid,
)

FILL_ALPHA = 0.25
LINE_ALPHA = 0.85
LINE_THICKNESS = 3
CROP_SIDE = 760
CROP_MARGIN = 0.25

_GROUPS: dict[RegionKind, tuple[str, tuple[int, int, int]]] = {
    RegionKind.SLANTED_TEXT: ("наклонный или кривой текст", (0, 0, 220)),
    RegionKind.CURVED_TEXT: ("наклонный или кривой текст", (0, 0, 220)),
    RegionKind.SLANTED_LINE: ("наклонная или кривая линия, угол рамки, круг", (180, 105, 255)),
    RegionKind.CURVED_LINE: ("наклонная или кривая линия, угол рамки, круг", (180, 105, 255)),
    RegionKind.FILL_EDGE: ("граница заливки", (200, 60, 200)),
    RegionKind.LOGO: ("мелкий логотип", (0, 190, 230)),
    RegionKind.OTHER: ("другое", (200, 140, 60)),
}
KIND_LABELS = {
    RegionKind.SLANTED_TEXT: "накл. текст",
    RegionKind.CURVED_TEXT: "кривой текст",
    RegionKind.SLANTED_LINE: "накл. линия",
    RegionKind.CURVED_LINE: "кривая линия",
    RegionKind.FILL_EDGE: "край заливки",
    RegionKind.LOGO: "логотип",
    RegionKind.OTHER: "другое",
}


def on_paper(colour: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    """Цвет полупрозрачной разметки на белой бумаге (для образца в легенде)."""
    b, g, r = (round(alpha * c + (1 - alpha) * 255) for c in colour)
    return b, g, r


def _canvas_polygon(region: Region, view: View) -> np.ndarray:
    points = [view.to_canvas(x, y) for x, y in region.points]
    return np.round(np.array(points)).astype(np.int32)


def draw_regions(image: Array, view: View, regions: Sequence[Region], numbers: Sequence[int]) -> Array:
    """Рисует полигоны поверх окна кадра: заливка и контур полупрозрачно, номер на белой подложке.

    Args:
        image: Картинка окна.
        view: Отображение окна.
        regions: Полигоны.
        numbers: Номера зон для подписей.

    Returns:
        Новая картинка.
    """
    fill = image.copy()
    line = image.copy()
    polygons = [_canvas_polygon(r, view) for r in regions]
    for region, poly in zip(regions, polygons, strict=True):
        colour = _GROUPS[region.kind][1]
        cv2.fillPoly(fill, [poly], colour)
        cv2.polylines(line, [poly], True, colour, LINE_THICKNESS, cv2.LINE_AA)
    out = cv2.addWeighted(fill, FILL_ALPHA, image, 1 - FILL_ALPHA, 0)
    mask = np.any(line != image, axis=2)
    out[mask] = cv2.addWeighted(line, LINE_ALPHA, out, 1 - LINE_ALPHA, 0)[mask]
    texts = []
    height, width = out.shape[:2]
    for region, poly, number in zip(regions, polygons, numbers, strict=True):
        label = f"{number} {KIND_LABELS[region.kind]}"
        x = int(np.clip(poly[:, 0].min(), 0, max(0, width - text_width(label, 18) - 8)))
        y = int(np.clip(poly[:, 1].min() - 26, 0, max(0, height - 26)))
        cv2.rectangle(out, (x, y), (x + text_width(label, 18) + 8, y + 24), BG, -1)
        texts.append(((x + 4, y + 2), label, _GROUPS[region.kind][1], 18))
    return draw_texts(out, texts)


def legend(kinds: Sequence[RegionKind], width: int) -> Array:
    """Легенда по группам видов: образец заливки с прозрачностью разметки и подпись."""
    groups: list[tuple[str, tuple[int, int, int]]] = []
    for kind in kinds:
        if _GROUPS[kind] not in groups:
            groups.append(_GROUPS[kind])
    canvas = np.full((40, width, 3), BG, np.uint8)
    x = 10
    texts = []
    for label, colour in groups:
        cv2.rectangle(canvas, (x, 10), (x + 30, 30), on_paper(colour, FILL_ALPHA), -1)
        cv2.rectangle(canvas, (x, 10), (x + 30, 30), on_paper(colour, LINE_ALPHA), 2)
        texts.append(((x + 38, 10), label, TEXT, 17))
        x += 38 + text_width(label, 17) + 30
    return draw_texts(canvas, texts)


def _crop_box(region: Region) -> tuple[float, float, float, float]:
    xs = [p[0] for p in region.points]
    ys = [p[1] for p in region.points]
    pad = max(max(xs) - min(xs), max(ys) - min(ys), 0.02) * CROP_MARGIN
    return max(0.0, min(xs) - pad), max(0.0, min(ys) - pad), min(1.0, max(xs) + pad), min(1.0, max(ys) + pad)


def frame_overlay(
    path: Path,
    regions: Sequence[Region],
    out: Path,
    title: str = "",
    grid: bool = True,
    crops: bool = True,
) -> list[Path]:
    """Оверлей кадра: целиком с полигонами (и сеткой в долях кадра) и, по желанию, вырезы каждой зоны.

    Args:
        path: Путь кадра.
        regions: Полигоны.
        out: Путь главного JPEG; вырезы — рядом, ``<имя>__zones.jpg``.
        title: Пояснение в шапку (источник разметки).
        grid: Рисовать ли сетку в долях кадра (нужна агенту для правки точек).
        crops: Рисовать ли вырезы зон.

    Returns:
        Пути записанных картинок.
    """
    image, view = window(path)
    drawn = draw_regions(image, view, regions, range(1, len(regions) + 1))
    body = with_grid(drawn, view) if grid else drawn
    width = body.shape[1]
    header = strip([f"{path.parent.name}/{path.name} — зон: {len(regions)}" + (f"; {title}" if title else "")], width)
    parts = [header, body, legend([r.kind for r in regions], width)]
    comments = [f"{i}. {KIND_LABELS[r.kind]}: {r.comment}" for i, r in enumerate(regions, 1)]
    if comments:
        parts.append(strip(comments, width, 17))
    written = [save_jpeg(np.vstack(parts), out)]
    if crops and regions:
        written.append(save_jpeg(_zone_sheet(path, regions, width), out.with_name(f"{out.stem}__zones.jpg")))
    return written


def _zone_sheet(path: Path, regions: Sequence[Region], width: int) -> Array:
    """Вырезы зон с увеличением, по два в ряд, каждый со своей сеткой и подписью."""
    tiles = []
    side = min(CROP_SIDE, (width - 30) // 2)
    for number, region in enumerate(regions, 1):
        image, view = window(path, _crop_box(region), side)
        drawn = with_grid(draw_regions(image, view, [region], [number]), view)
        caption = strip([f"{number}. {KIND_LABELS[region.kind]}: {region.comment}"[:90]], drawn.shape[1], 16)
        tiles.append(np.vstack([caption, drawn]))
    rows = []
    for i in range(0, len(tiles), 2):
        pair = tiles[i : i + 2]
        height = max(t.shape[0] for t in pair)
        padded = [np.vstack([t, np.full((height - t.shape[0], t.shape[1], 3), BG, np.uint8)]) for t in pair]
        row = np.hstack([padded[0], *[np.hstack([np.full((height, 10, 3), BG, np.uint8), t]) for t in padded[1:]]])
        rows.append(row)
    full = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], full - r.shape[1], 3), BG, np.uint8)]) for r in rows]
    gap = np.full((10, full, 3), BG, np.uint8)
    stacked: list[Array] = []
    for row in rows:
        stacked.extend([row, gap])
    return np.vstack(stacked[:-1])
