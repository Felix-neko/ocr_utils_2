"""Точная маска закраса: из грубых контуров агента — куски по краске штампа, без печатных букв.

LaMa чище всего закрашивает тонкие куски вокруг краски: рядом с каждой точкой дыры есть живая бумага. Сплошная зона
даёт серое облако, а рядом со строками — псевдотекст (замер в ``research/library_marks``). Поэтому агент обводит
помету с запасом, а печать, попавшую внутрь, — контуром ``keep``. Остальное считается здесь:

- вне ``keep`` закрашивается всё, что темнее местного фона, с припуском;
- внутри ``keep`` чёрные ядра букв с каймой и тёплые цветные буквы неприкосновенны, закрашивается только краска другого
  цвета или тона;
- тёплая печать на бумаге (красная, оранжевая, коричневая) краской штампа не бывает и остаётся; на тёплой плашке
  закрашивается то, что темнее самой плашки.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ocr_utils_2._review import Array

Points = Sequence[tuple[float, float]]

# Все размеры в пикселях даны для кадра такой ширины и пересчитываются под фактическую.
REFERENCE_WIDTH = 5200
# Окно медианы местного фона, px: шире самой жирной кляксы, уже цветной плашки.
BACKGROUND_WINDOW = 180
# Насколько краска темнее фона (L в шкале 0…255): обычная и бледная (отпечаток, карандаш).
INK_DROP = 14.0
FAINT_DROP = 6.0
# Припуск вокруг краски, px: ореол резкости камеры и растушёвка вклейки.
INK_MARGIN = 9
# Кайма вокруг печатной буквы, которую не трогаем, px.
PRINT_GUARD = 2
# Как далеко от чёрного ядра буквы её же серый штрих, px.
PRINT_REACH = 5
# Ядро печатной буквы: яркость не выше этой доли фона. Порог меряется по самой строке ``keep`` за краем пометы: на
# ЭКО ядра букв 0.01–0.07 у чёрной печати, но до 0.3 у серой и нерезкой, а штрихи штампов — 0.16–0.65.
CORE_LEVEL_MIN = 0.15
CORE_LEVEL_MAX = 0.45
# Запас над 90-м перцентилем ядер и сколько ядер нужно для замера; меньше — берётся осторожный максимум.
CORE_SLACK = 1.3
CORE_SAMPLES = 15
STROKE_LEVEL = 0.72
NEUTRAL_CHROMA = 20.0
# На цветной обложке чёрные буквы сняты с синевой (на ЭКО 1983/04 цветность до 33), поэтому порог меряется по строке.
PRINT_CHROMA_MAX = 45.0
# Припуск вокруг краски штампа внутри ``keep``, px: здесь он меньше, рядом буквы.
OVERLAP_MARGIN = 5
# Комки краски мельче этого, px², — шум бумаги.
MIN_SPECK = 5
# Куски маски мельче этого, px², выбрасываются, дырки мельче этого закрываются.
MIN_PIECE = 40


@dataclass(frozen=True)
class Outline:
    """Контур агента в пикселях картинки.

    Attributes:
        points: Вершины.
        mode: ``ink`` — по краске, ``faint`` — по краске с чутким порогом, ``solid`` — контур целиком.
    """

    points: Points
    mode: str = "ink"


def _disk(radius: int) -> Array:
    size = 2 * max(radius, 0) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)).astype(np.uint8)


def _dilate(mask: Array, radius: int) -> Array:
    return cv2.dilate(mask.astype(np.uint8), _disk(radius)) > 0


def _fill(shape: tuple[int, int], outlines: Sequence[Outline], origin: tuple[int, int]) -> Array:
    canvas = np.zeros(shape, np.uint8)
    for outline in outlines:
        points = np.round(np.asarray(outline.points, dtype=np.float64) - np.asarray(origin)).astype(np.int32)
        cv2.fillPoly(canvas, [points], 1)
    return canvas > 0


def _drop_small(mask: Array, area: int) -> Array:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count < 2:
        return mask
    good = stats[:, cv2.CC_STAT_AREA] >= area
    good[0] = False
    kept: Array = good[np.asarray(labels, dtype=np.intp)]
    return kept


@dataclass(frozen=True)
class _Layers:
    drop: Array  # насколько пиксель темнее местного фона
    level: Array  # яркость в долях местного фона
    chroma: Array  # цветность
    warm: Array  # красная, оранжевая, коричневая печать на бумаге
    tinted: Array  # то же, но вместе с тёмными цветными буквами: внутри ``keep`` это печать


def _is_warm(a: Array, b: Array) -> Array:
    warm: Array = (b > 18) | ((a > 20) & (b > 2))
    return warm


def _layers(image: Array, unit: float) -> _Layers:
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    light, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    height, width = light.shape
    small = cv2.resize(lab, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA)
    window = max(3, round(BACKGROUND_WINDOW * unit / 4)) | 1
    median = cv2.medianBlur(np.round(small).astype(np.uint8), window)
    local = cv2.resize(median, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    background, bg_a, bg_b = local[..., 0], local[..., 1] - 128, local[..., 2] - 128
    level = light / np.maximum(background, 1)
    tinted = _is_warm(a, b) & ~_is_warm(bg_a, bg_b)
    letters = _drop_small(tinted & (background - light > INK_DROP), MIN_PIECE)
    return _Layers(background - light, level, np.hypot(a, b), tinted & (level > 0.38), letters)


def _print_limits(layers: _Layers, sample: Array) -> tuple[float, float]:
    """Пороги яркости и цветности ядра буквы по строке, где краски штампа нет."""
    lowest = cv2.erode(layers.level, np.ones((7, 7), np.uint8))
    # Тёплые буквы защищены отдельно, а их цветность завысила бы порог и спасла бы краску штампа.
    cores = sample & ~layers.tinted & (layers.level <= lowest) & (layers.level < STROKE_LEVEL)
    if int(cores.sum()) < CORE_SAMPLES:
        return CORE_LEVEL_MAX, NEUTRAL_CHROMA
    level = float(np.percentile(layers.level[cores], 90)) * CORE_SLACK
    chroma = float(np.percentile(layers.chroma[cores], 90)) * CORE_SLACK
    return (
        float(np.clip(level, CORE_LEVEL_MIN, CORE_LEVEL_MAX)),
        float(np.clip(chroma, NEUTRAL_CHROMA, PRINT_CHROMA_MAX)),
    )


def _printed(layers: _Layers, keep: Array, clean: Array, unit: float) -> Array:
    """Печатные буквы внутри одного контура ``keep``: чёрные ядра с серыми краями и цветные буквы.

    Args:
        layers: Слои выреза.
        keep: Область контура.
        clean: Где заведомо нет помет.
        unit: Масштаб пикселей.
    """
    level_limit, chroma_limit = _print_limits(layers, keep & clean)
    neutral = layers.chroma < chroma_limit
    core = _drop_small((layers.level < level_limit) & neutral, MIN_SPECK)
    stroke = (layers.level < STROKE_LEVEL) & neutral
    printed: Array = keep & (core | (stroke & _dilate(core, round(PRINT_REACH * unit))) | layers.tinted)
    return printed


def _tidy(mask: Array) -> Array:
    """Без крошек и булавочных дырок: они раздувают сайдкар, а закрасу не помогают."""
    holes = ~_drop_small(~mask, MIN_PIECE)
    return _drop_small(holes, MIN_PIECE)


def erase_mask(image: Array, marks: Sequence[Outline], keeps: Sequence[Outline]) -> Array:
    """Маска закраса для всего кадра.

    Args:
        image: Кадр BGR в отображаемой ориентации.
        marks: Контуры помет.
        keeps: Контуры печати, которую надо сберечь; режим ``solid`` — внутри не трогать ничего, иначе внутри
            закрашивается краска штампа, отличимая от чёрных букв.

    Returns:
        Логическая маска размера кадра.
    """
    height, width = image.shape[:2]
    unit = width / REFERENCE_WIDTH
    out = np.zeros((height, width), bool)
    pad = round(2 * BACKGROUND_WINDOW * unit)
    for mark in marks:
        xs = [p[0] for p in mark.points]
        ys = [p[1] for p in mark.points]
        x0, x1 = max(0, int(min(xs)) - pad), min(width, int(max(xs)) + pad + 1)
        y0, y1 = max(0, int(min(ys)) - pad), min(height, int(max(ys)) + pad + 1)
        part = image[y0:y1, x0:x1]
        shape = (y1 - y0, x1 - x0)
        zone = _fill(shape, [mark], (x0, y0))
        keep = _fill(shape, keeps, (x0, y0))
        hard = _fill(shape, [k for k in keeps if k.mode == "solid"], (x0, y0))
        layers = _layers(part, unit)
        drop = FAINT_DROP if mark.mode == "faint" else INK_DROP
        ink = _drop_small((layers.drop > drop) & ~layers.warm & zone, MIN_SPECK)
        open_zone = zone & ~keep
        inked = open_zone & _dilate(ink & ~keep, round(INK_MARGIN * unit))
        piece = open_zone if mark.mode == "solid" else inked
        clean = ~_dilate(_fill(shape, marks, (x0, y0)), round(INK_MARGIN * unit))
        printed = np.zeros(shape, bool)
        for outline in keeps:
            printed |= _printed(layers, _fill(shape, [outline], (x0, y0)), clean, unit)
        guard = _dilate(printed, max(1, round(PRINT_GUARD * unit)))
        overlap = _drop_small(ink & keep & ~guard, MIN_SPECK)
        piece |= zone & keep & ~hard & ~guard & _dilate(overlap, round(OVERLAP_MARGIN * unit))
        out[y0:y1, x0:x1] |= _tidy(piece) & zone & ~hard & ~(guard & keep)
    return out


def mask_pieces(mask: Array) -> list[list[list[tuple[float, float]]]]:
    """Куски маски многоугольниками в долях кадра.

    Args:
        mask: Логическая маска размера кадра.

    Returns:
        На каждый кусок — список контуров: первый внешний, остальные — дырки (правило чётности).
    """
    height, width = mask.shape
    contours, tree = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    pieces: dict[int, list[list[tuple[float, float]]]] = {}
    links = tree[0] if tree is not None else []
    # Внешние контуры первыми, чтобы у каждого куска внешний шёл перед дырками.
    order = sorted(range(len(contours)), key=lambda i: (links[i][3] >= 0, i))
    for i in order:
        ring = cv2.approxPolyDP(contours[i], 1.0, True)[:, 0, :]
        if len(ring) < 3:
            continue
        parent = int(links[i][3])
        # Центр пикселя — половина: так доли не сдвигаются при другом размере картинки.
        points = [((float(x) + 0.5) / width, (float(y) + 0.5) / height) for x, y in ring]
        if parent < 0:
            pieces[i] = [points]
        elif parent in pieces:
            pieces[parent].append(points)
    return list(pieces.values())


def pieces_mask(pieces: Sequence[Sequence[Points]], size: tuple[int, int]) -> Array:
    """Маска по кускам (обратная к ``mask_pieces``).

    Args:
        pieces: Куски в долях кадра.
        size: ``(ширина, высота)`` маски; может отличаться от размера кадра.

    Returns:
        Логическая маска.
    """
    width, height = size
    canvas = np.zeros((height, width), np.uint8)
    for rings in pieces:
        layer = [np.round(np.asarray(r) * (width, height) - 0.5).astype(np.int32) for r in rings]
        cv2.fillPoly(canvas, layer, 1)
    return canvas > 0
