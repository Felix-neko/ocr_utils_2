"""Проверка переноса формы между уже отождествлёнными оттисками одной буквы."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Mask = NDArray[np.bool_]
Gray = NDArray[np.float32]
Image = NDArray[np.uint8]


@dataclass(frozen=True)
class Transfer:
    """Результат для рамки одной буквы и маска фактических изменений."""

    result: Image
    changed: Mask
    coverage: float


def _distance(mask: Mask) -> Gray:
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _align(sample: Mask, visible: Mask) -> Gray:
    """Небольшой сдвиг и наклон по сохранившейся краске в заданной рамке."""
    h, w = visible.shape
    resized = cv2.resize(sample.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    best = resized
    best_score = -np.inf
    # Просветы в повреждённой букве не должны штрафовать образец так же,
    # как выход сохранившихся штрихов за его границу.
    edges = cv2.GaussianBlur(visible.astype(np.float32), (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT)
    weights = edges - 0.18
    for slope in (0, -2, 2):
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                matrix = np.float32([[1, slope / h, dx - slope / 2], [0, 1, dy]])
                aligned = cv2.warpAffine(resized, matrix, (w, h))
                score = float((aligned * weights).sum()) - 0.01 * visible.sum() * (abs(dx) + abs(dy) + abs(slope) / 2)
                if score > best_score:
                    best, best_score = aligned, score
    return best


def _parts(mask: Mask) -> tuple[int, int]:
    """Число фрагментов краски и просветов, не считая микроточек."""
    pieces = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:, cv2.CC_STAT_AREA]
    background = np.pad(~mask, 1, constant_values=True).astype(np.uint8)
    holes = cv2.connectedComponentsWithStats(background, connectivity=4)[2][2:, cv2.CC_STAT_AREA]
    return int(np.count_nonzero(pieces >= 3)), int(np.count_nonzero(holes >= 8))


def _bridges(visible: Mask, template: Mask, counters: int) -> Mask:
    """Убираем боковые бахромки и проверяем, что добавка действительно замыкает разрыв."""
    current = visible.copy()
    missing = template & (_distance(visible) > 1.4)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(missing.astype(np.uint8))
    kernel = np.ones((3, 3), np.uint8)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < 2:
            continue
        proposal = template & (cv2.dilate((labels == index).astype(np.uint8), kernel) > 0)
        before, holes = _parts(current)
        joined, new_holes = _parts(current | proposal)
        # Две близкие засечки иногда создают ложную поперечину.
        if new_holes < holes or new_holes > max(counters, holes):
            continue
        if joined < before or (joined == before and new_holes > holes):
            current |= proposal
    return current & ~visible


def _hairlines(template: Mask) -> Gray:
    """По жирному оттиску находим ось тонкой перемычки."""
    enlarged = cv2.resize(template.astype(np.float32), None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
    smooth = cv2.GaussianBlur(np.pad(enlarged, 3), (9, 9), 1.65)
    padded = (smooth > 0.31).astype(np.uint8)
    axis = cv2.ximgproc.thinning(padded * 255, thinningType=cv2.ximgproc.THINNING_GUOHALL)
    distance = _distance(axis > 0)[3:-3, 3:-3] / 3
    strength = np.clip(template.shape[0] * 0.025 + 0.45 - distance, 0, 1)
    return cv2.resize(strength, template.shape[::-1], interpolation=cv2.INTER_AREA)


def transfer(target: Image, samples: Sequence[Mask], *, thin: bool = False, ink: Image | None = None) -> Transfer:
    """Дополнить разорванные штрихи в одной тесной рамке по целым образцам.

    Args:
        target: Вырезка BGR после zones5, без чужих букв. Рамка охватывает
            и утраченные части. Содержит бумагу и уцелевшие плотные штрихи.
        samples: Плотно обрезанные маски других оттисков того же знака и шрифта.
            Отождествление, выбор шрифта и границы задаёт исследователь.
        thin: Переносить только тонкие связи контрастного шрифта с засечками.
        ink: Цвет местной краски BGR из той же строки, если буква слишком бледная.

    Returns:
        Копия вырезки, маска изменений и доля видимой краски рядом с шаблоном.
    """
    if target.dtype != np.uint8 or target.ndim != 3 or target.shape[2] != 3 or min(target.shape[:2]) < 5:
        raise ValueError("Нужна вырезка BGR uint8 не меньше 5x5")
    if not samples or any(s.ndim != 2 or s.dtype != bool or not s.any() for s in samples):
        raise ValueError("Нужны непустые двоичные маски образцов")
    if ink is not None and (ink.shape != (3,) or ink.dtype != np.uint8):
        raise ValueError("Для цвета нужны три канала BGR uint8")
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark, paper = np.percentile(gray, [10, 90])
    blank = Transfer(target.copy(), np.zeros(gray.shape, bool), 0.0)
    if paper - dark < 35:
        return blank
    pigment = np.median(target[gray <= dark + 5], axis=0) if ink is None else ink
    visible = gray <= paper - 0.62 * (paper - dark)
    votes = np.stack([_align(s, visible) for s in samples])
    strength = np.median(votes, axis=0)
    template = strength >= 0.45
    coverage = float(np.mean(_distance(template)[visible] <= 1.5))
    counters = _parts(template)[1]
    if coverage < 0.87 or (not thin and _parts(visible) == (1, counters)):
        return Transfer(blank.result, blank.changed, coverage)
    supports = visible
    if thin:
        # Кончик засечки иногда уцелел только в виде слабого пятна.
        supports = gray <= paper - 0.22 * (paper - dark)
        strength = _hairlines(template)
        # Ось заканчивается у центра широкой засечки. Кончик той же засечки
        # на повреждённой букве может быть единственной оставшейся опорой.
        close = (_distance(supports) <= 2.25) & (_distance(strength > 0.37) <= 2.25)
        # Добавляем запас у изолированных опор только там, где сама ось
        # не доходит до них. Иначе поперечины становятся слишком жирными.
        initial = _bridges(supports, strength > 0.37, counters)
        tips = close & template & (_distance(visible) > 2.25) & (_distance(initial) > 3)
        strength[tips] = np.maximum(0.65, strength[tips])
    bridges = _bridges(supports, strength > 0.37, counters)
    if thin:
        contact = cv2.dilate(bridges.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        bridges |= contact & (strength > 0.37) & ~visible
    alpha = cv2.GaussianBlur(bridges.astype(np.float32), (3, 3), 0.52, borderType=cv2.BORDER_CONSTANT)
    alpha = np.maximum(strength * bridges, alpha)
    alpha[visible] = 0
    result = np.rint(target + alpha[:, :, None] * (pigment.astype(np.float32) - target)).astype(np.uint8)
    return Transfer(result, (result != target).any(axis=2), coverage)
