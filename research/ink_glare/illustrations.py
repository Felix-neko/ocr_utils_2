"""Целые штриховые иллюстрации для zones5. Все координаты до поворота EXIF."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Mask = NDArray[np.bool_]
Stats = NDArray[np.int32]

# На этом масштабе обычная буква занимает 5–12 пикселей. Длинные штрихи ищем
# на строгом пороге, но переносим на исходник вместе с бледными фрагментами.
SHORT_SIDE = 1000
DARK = 150


def _lines(labels: Stats, stats: Stats) -> Mask:
    """Соседние строки и подписи могут попадать внутрь габаритов рисунка."""
    x, y, w, h, area = stats.T
    letters = (area >= 6) & (w <= 55) & (h <= 25) & (h >= 4)
    joined = cv2.dilate(letters[labels].astype(np.uint8), np.ones((1, 15), np.uint8))
    count, groups, boxes, _ = cv2.connectedComponentsWithStats(joined)
    centers = groups[y[letters] + h[letters] // 2, x[letters] + w[letters] // 2]
    sizes = np.bincount(centers, minlength=count)
    rows = (boxes[:, 2] > 45) & (boxes[:, 3] < 0.26 * boxes[:, 2]) & (sizes >= 5)
    rows[0] = False
    return cv2.dilate(rows[groups].astype(np.uint8), np.ones((13, 21), np.uint8)) > 0


def _drawing(gray: Image, strokes: Image, spread: Image, region: Mask) -> bool:
    # Не распространять усиление на растр, цветные заливки, таблицы и текст в рамках.
    ink = region & (gray < DARK)
    amount = np.count_nonzero(ink)
    if not 0.085 < amount / np.count_nonzero(region) < 0.46:
        return False
    if strokes[ink].mean() < 0.86 or np.mean(spread[ink] > 50) > 0.03:
        return False
    tones = gray[region]
    if np.mean(tones > 210) < 0.42 or np.mean((tones >= DARK) & (tones <= 210)) > 0.19:
        return False
    # У линеек, колонок и рамок преобладают горизонтали и вертикали.
    dx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))[region]
    dy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))[region]
    return bool(np.minimum(dx, dy).sum() > 0.265 * np.maximum(dx, dy).sum())


def regions(bgr: Image) -> Iterator[Mask]:
    """Дать маску каждой крупной штриховой иллюстрации в масштабе исходника."""
    height, width = bgr.shape[:2]
    scale = SHORT_SIDE / min(height, width)
    if scale > 2:
        return
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    dark = (gray < DARK).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    x, y, w, h, area = stats.T
    inside = (x > 16) & (y > 16) & (x + w < gray.shape[1] - 16) & (y + h < gray.shape[0] - 16)
    inside &= (w < 0.9 * gray.shape[1]) & (h < 0.9 * gray.shape[0])
    anchors = inside & (np.maximum(w, h) > 45) & (area > 50)
    if not anchors.any():
        return
    strokes = anchors[labels].astype(np.uint8)
    nearby = cv2.dilate(strokes, np.ones((25, 25), np.uint8))
    # Отдельная штриховка и пунктир внутри контура принадлежат тому же рисунку.
    contours, _ = cv2.findContours(nearby, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(nearby, contours, -1, 1, cv2.FILLED)
    _, groups, boxes, _ = cv2.connectedComponentsWithStats(nearby)
    blue, green, red = cv2.split(small)
    spread = cv2.max(blue, cv2.max(green, red)) - cv2.min(blue, cv2.min(green, red))
    protected = None
    for index, (left, top, a, b, size) in enumerate(boxes[1:], 1):
        if min(a, b) < 165 or max(a, b) < 260 or size < 0.32 * a * b:
            continue
        cut = np.s_[top : top + b, left : left + a]
        region = groups[cut] == index
        if not _drawing(gray[cut], strokes[cut], spread[cut], region):
            continue
        if protected is None:
            colour = cv2.blur((spread > 50).astype(np.float32), (17, 17)) > 0.2
            skin = (cv2.subtract(red, cv2.max(blue, green)) > 14) & (red > 90)
            colour |= cv2.blur(skin.astype(np.float32), (65, 65)) > 0.10
            # Работаем до EXIF. Выбираем ось по тексту всего кадра, иначе
            # вертикальная штриховка сама иногда становится «строками».
            horizontal = _lines(labels, stats)
            vertical = _lines(labels.T, stats[:, [1, 0, 3, 2, 4]]).T
            text = horizontal if horizontal.sum() >= vertical.sum() else vertical
            protected = text | colour
        # В изолированной иллюстрации берём и разрозненные детали в просветах.
        # Если она огибает статью, держимся в окрестности группы длинных линий.
        tones = gray[cut]
        paper = cv2.dilate(tones, np.ones((31, 31), np.uint8))
        ink = (tones < 203) & ((cv2.subtract(paper, tones) > 33) | (tones < DARK))
        if region[tones < DARK].mean() < 0.83:
            close = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((95, 95), np.uint8))
            ink &= cv2.dilate(close, np.ones((57, 57), np.uint8)) > 0
        mask = np.zeros_like(gray)
        mask[cut] = ink & ~protected[cut]
        # Оставляем запас на края штриха. Расширяется только область расчёта.
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        mask[protected] = 0
        if mask.any():
            yield cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0


def finish(bgr: Image, result: Image, weight: NDArray[np.float32]) -> None:
    """Заменить частичную правку рисунка единым усилением исходной краски, обновить вес на месте."""
    if not weight.any():
        return
    for mask in regions(bgr):
        original = bgr[mask]
        previous = result[mask]
        if np.array_equal(original, previous):
            continue
        gray = cv2.cvtColor(original[:, None], cv2.COLOR_BGR2GRAY).ravel()
        trial = cv2.cvtColor(previous[:, None], cv2.COLOR_BGR2GRAY).ravel()
        ink = gray < 215
        # Одно случайное пересечение с краем зоны не повод чернить весь рисунок.
        touched = ink & (cv2.subtract(gray, trial).ravel() > 20)
        if touched.sum() < max(32, ink.sum() * 0.001):
            result[mask] = original
            weight[mask] = 0
            continue
        # Светлая тень у обреза может быть темнее 215. На слабом следе требуем
        # перепад с бумагой, на плотной штриховке белого вокруг может и не быть.
        level = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        contrast = cv2.morphologyEx(level, cv2.MORPH_BLACKHAT, np.ones((17, 17), np.uint8))[mask]
        tone = gray.astype(np.float32)
        gain = np.clip(np.maximum((165 - tone) / 20, (contrast.astype(np.float32) - 16) / 28), 0, 1)
        # Общая кривая на исходном следе. Сохраняем оттенок и просветы.
        factor = 1 - 0.6 * gain * (1 - (np.minimum(tone, 215) / 215) ** 4)
        corrected = np.rint(original * factor[:, None]).astype(np.uint8)
        result[mask] = corrected
        weight[mask] = np.any(original != corrected, axis=1)
