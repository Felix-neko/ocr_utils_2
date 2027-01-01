"""Подбор образцов на странице после чтения слова с контекстом."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ink_glare import bleed_guard, raster
from ink_glare.letter_samples import Image, Mask, Transfer, _parts, transfer

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Sample:
    """Образец и его рамка x, y, ширина, высота в координатах разворота."""

    char: str
    word: str
    box: Box
    mask: Mask
    chroma: tuple[int, int]


@dataclass(frozen=True)
class Choice:
    """Оттиски, вывод о переносе и причина отказа при наличии."""

    samples: list[Sample]
    output: Transfer
    reason: str


def _overlap(first: Box, second: Box) -> bool:
    x, y, w, h = first
    u, v, a, b = second
    return x < u + a and u < x + w and y < v + b and v < y + h


def _visible(target: Image) -> Mask:
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    dark, paper = np.percentile(gray, [10, 90])
    return gray <= paper - 0.62 * (paper - dark)


def ink_chroma(pixels: Image) -> tuple[int, int]:
    """Медиана цветовых разностей B-G и R-G для уже выделенной краски."""
    blue, green, red = np.median(pixels, axis=0)
    return round(blue - green), round(red - green)


def pick(target: Image, box: Box, char: str, bank: Sequence[Sample], *, thin: bool = False) -> list[Sample]:
    """Отсечь соседний шрифт, саму цель и оттиски, противоречащие уцелевшей краске."""
    x, y, w, h = box
    visible = _visible(target)
    if not visible.any() or visible.all():
        return []
    blue, red = ink_chroma(target[visible])
    near = np.ones((3, 3), np.uint8)
    candidates = []
    for sample in bank:
        if sample.char != char or _overlap(box, sample.box):
            continue
        # Красный курсив и чёрный прямой шрифт нередко соседствуют в одной колонке.
        # Для переноса оси контрастного заголовка разрешены чёрные буквы таблицы.
        if not thin and max(abs(blue - sample.chroma[0]), abs(red - sample.chroma[1])) > 18:
            continue
        sx, sy, sw, sh = sample.box
        if not (0.72 <= sw / w <= 1.30 and 0.73 <= sh / h <= 1.30 and 0.76 <= sw * h / (sh * w) <= 1.32):
            continue
        reduced = cv2.resize(sample.mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        shape = reduced >= 0.45
        covered = cv2.dilate(shape.astype(np.uint8), near) > 0
        miss = float((~covered)[visible].mean())
        if miss > 0.17:
            continue
        iou = float((visible & shape).sum()) / (visible | shape).sum()
        size = abs(sw / w - 1) + abs(sh / h - 1)
        distance = min(1.0, (abs(sx - x) + 3 * abs(sy - y)) / 2500)
        cost = 1 - iou + miss + 0.25 * size + 0.07 * distance
        candidates.append((cost, sample, shape))
    candidates.sort(key=lambda c: c[0])
    if not candidates:
        return []
    cost, best, shape = candidates[0]
    if cost > 0.84:
        return []
    close = [best]
    for next_cost, other, variant in candidates[1:]:
        if next_cost > cost + 0.14:
            break
        if any(_overlap(other.box, s.box) for s in close):
            continue
        if (variant & shape).sum() >= 0.60 * (variant | shape).sum():
            close.append(other)
        if len(close) == 3:
            return close
    # Случайные одиночные экземпляры OCR опаснее. Разрешаем только
    # соседний оттиск в той же строке или заголовке при хорошем совпадении.
    if len(close) == 2:
        return close
    bx, by, _, _ = best.box
    return [best] if abs(by - y) < (4 if thin else 2) * h and abs(bx - x) < 40 * w and cost < 0.44 else []


def propose(
    target: Image,
    box: Box,
    char: str,
    bank: Sequence[Sample],
    *,
    confident: bool = True,
    thin: bool = False,
    protected: Sequence[Box] = (),
    guard: raster.Protection | None = None,
) -> Choice:
    """Подобрать оттиски и сделать предложение. Цвет берётся только из цели."""
    if target.shape[:2] != (box[3], box[2]) or min(target.shape[:2]) < 5:
        raise ValueError("Размер вырезки не соответствует рамке буквы")
    blank = Transfer(target.copy(), np.zeros(target.shape[:2], bool), 0.0)
    if guard is not None and guard.intersects(box):
        return Choice([], blank, raster.SKIP)
    if bleed_guard.intersects(box, protected):
        return Choice([], blank, bleed_guard.UNSUPPORTED)
    if not confident or len(char) != 1 or not char.isalpha():
        return Choice([], blank, "чтение")
    if guard is not None and guard.mask is not None:
        bank = [s for s in bank if not guard.intersects(s.box)]
    samples = pick(target, box, char, bank, thin=thin)
    if not samples:
        return Choice([], blank, "образец")
    result = transfer(target, [s.mask for s in samples], thin=thin)
    if not result.changed.any():
        return Choice(samples, result, "покрытие" if result.coverage < 0.87 else "нет связи")
    before = _visible(target)
    # Считаем топологию по тому же порогу, что и до вмешательства.
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    dark, paper = np.percentile(gray, [10, 90])
    after = cv2.cvtColor(result.result, cv2.COLOR_BGR2GRAY) <= paper - 0.62 * (paper - dark)
    parts, holes = _parts(before)
    pieces, counters = _parts(after)
    if pieces > parts or counters < holes or counters > max(holes, _parts(samples[0].mask)[1]):
        return Choice(samples, blank, "топология")
    return Choice(samples, result, "предложение")
