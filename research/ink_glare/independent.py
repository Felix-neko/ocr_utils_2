"""Разметка слова, опорные точки из краски и независимая проверка переносов."""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass
import itertools
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from ink_glare.auto_samples import Box
from ink_glare.letter_samples import Image, Mask
from ink_glare.sample_registration import Field, Imprint, connected_open_letter, registered_shape


@dataclass(frozen=True)
class Reading:
    """Независимая запись слова и позиций разорванных букв с единицы."""

    word: str
    gaps: frozenset[int]
    certain: bool


def readings(path: Path) -> dict[int, Reading]:
    """Прочитать лист, выявить неоднозначные ключи и позиции вне слова."""
    result = {}
    with path.open(encoding="utf-8") as stream:
        for index, word, gaps, confidence in csv.reader(stream, delimiter="\t"):
            key = int(index)
            positions = frozenset(map(int, gaps.split(","))) if gaps != "0" else frozenset()
            if (
                key in result
                or not word
                or confidence not in {"0", "1"}
                or any(p < 1 or p > len(word) for p in positions)
            ):
                raise ValueError(f"Некорректный ответ для слова {index}")
            result[key] = Reading(word, positions, confidence == "1" and word != "?")
    return result


@dataclass(frozen=True)
class Verdict:
    """Что видит проверяющий в изменённой букве."""

    glyph: str
    decision: str
    reason: str


def verdicts(path: Path, count: int) -> dict[int, Verdict]:
    """Принять только полный лист проверок без дублей и номеров вне партии."""
    result = {}
    with path.open(encoding="utf-8") as stream:
        for index, glyph, decision, reason in csv.reader(stream, delimiter="\t"):
            key = int(index)
            if key in result or len(glyph) != 1 or not reason.strip() or decision not in {"ok", "hold", "reject"}:
                raise ValueError(f"Некорректная проверка {index}")
            result[key] = Verdict(glyph, decision, reason)
    if set(result) != set(range(1, count + 1)):
        raise ValueError("Неверный набор номеров проверок")
    return result


def confirmed(first: Reading, second: Reading, position: int, verdict: Verdict, *, control: bool = False) -> bool:
    """Нужны два одинаковых чтения и явное подтверждение конкретной правки."""
    return (
        not control
        and first.certain
        and second.certain
        and first.word == second.word
        and 1 <= position <= len(first.word)
        and position in first.gaps | second.gaps
        and verdict.decision == "ok"
        and verdict.glyph.casefold() == first.word[position - 1].casefold()
    )


def _weights(word: str) -> Field:
    ratios = {
        "ж": 1.38,
        "ш": 1.4,
        "щ": 1.49,
        "ю": 1.37,
        "ы": 1.31,
        "м": 1.18,
        "ф": 1.28,
        "\N{CYRILLIC SMALL LETTER GHE}": 0.8,
        "т": 0.91,
        "з": 0.9,
        "\N{CYRILLIC SMALL LETTER ES}": 0.92,
        "ь": 0.94,
    }
    return np.array([ratios.get(c.lower(), 1.0) for c in word], dtype=float)


def _cuts(mask: Mask, word: str, pitch_priority: bool) -> list[int]:
    # Оптимизация по всему слову не даёт широкой белой дыре внутри первой
    # буквы сдвинуть все последующие границы на один знак.
    width = mask.shape[1]
    cols = mask.sum(0).astype(float)
    expected = _weights(word)
    pitch = width / expected.sum()
    edges = np.r_[0, np.cumsum(expected * pitch)]
    prefix = np.r_[0, cols.cumsum()]
    states = np.arange(width + 1)
    cuts = (np.r_[cols, 0] + np.r_[0, cols]) * 0.55
    # Середина чистого межбуквенного пробела предпочтительнее края засечки.
    cuts += np.convolve(cuts, np.ones(5) / 5, mode="same") * 0.18
    if pitch_priority:
        # У сильно выпавшего штриха настоящий промежуток иногда темнее
        # просвета между двумя частями той же буквы.
        cuts *= 0.1
    cuts[-1] = 0
    best = np.full(width + 1, np.inf)
    best[0] = 0
    parents = []
    for j, length in enumerate(expected * pitch):
        start = max(1, int(0.52 * length))
        steps = np.arange(start, round(1.6 * length) + 1)
        prev = states[:, None] - steps
        cost = best[prev.clip(0)] + ((steps - length) / (0.24 * length)) ** 2
        cost += np.where(prefix[:, None] - prefix[prev.clip(0)] < 4, 25.0, 0.0)
        cost[prev < 0] = np.inf
        parents.append(steps[cost.argmin(1)])
        best = cost.min(1) + cuts + ((states - edges[j + 1]) / (pitch * 0.44)) ** 2
    if not np.isfinite(best[-1]):
        return []
    path = [width]
    for step in reversed(parents):
        path.append(path[-1] - int(step[path[-1]]))
    return path[::-1]


def segment(
    image: Image, word: str, origin: tuple[int, int] = (0, 0), *, pitch_priority: bool = False
) -> list[Box | None]:
    """По вырезке слова и чтению получить тесные рамки букв, включая разрывы.

    Args:
        image: BGR-вырезка после zones5, одно слово с небольшими полями.
        word: Слово в регистре оригинала, без знаков препинания.
        origin: Начало вырезки на странице, x и y.
        pitch_priority: Сильнее учитывать ширину при повторной попытке после отказа.

    Returns:
        На позициях без достаточной краски остаётся None.
    """
    if not word or image.size == 0:
        raise ValueError("Нужны слово и непустая вырезка")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark, paper = np.percentile(gray, [3, 85])
    threshold = max(155, paper * 0.70 + dark * 0.30) if dark > 65 else 155
    limit = min(paper - 20, threshold)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < limit))
    keep = stats[:, 4] >= 4
    # У границы вырезки иногда лежат нижние выносы предыдущей строки.
    h = len(gray)
    centers = stats[:, 1] + stats[:, 3] / 2
    keep &= (centers > h * 0.09) & (centers < h * 0.94)
    keep[0] = False
    visible = keep[labels]
    x, _, w, _ = cv2.boundingRect(visible.astype(np.uint8))
    if w < 5 * len(word):
        return [None for _ in word]
    tight = visible[:, x : x + w]
    edges = _cuts(tight, word, pitch_priority)
    if not edges:
        return [None for _ in word]
    boxes: list[Box | None] = []
    for left, right in itertools.pairwise(edges):
        a, b, c, d = cv2.boundingRect(tight[:, left:right].astype(np.uint8))
        if min(c, d) < 5:
            boxes.append(None)
        else:
            boxes.append((origin[0] + x + left + a, origin[1] + b, c, d))
    return boxes


def body_box(crop: Image, box: Box, char: str) -> Box | None:
    """При переносе И на Й защитить кратку и просвет под ней. Без зазора отказать."""
    if char.casefold() != "й":
        return box
    x, y, w, h = box
    if crop.shape[:2] != (h, w):
        raise ValueError("Размер рамки отличается от размера буквы")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ink = gray < 155
    gaps = np.flatnonzero(~ink.any(axis=1))
    for r in gaps[(gaps > h * 0.09) & (gaps < h * 0.35)]:
        if ink[:r].sum() < 3:
            continue
        u, v, a, b = cv2.boundingRect(ink[r:].astype(np.uint8))
        if a >= 0.6 * w and b >= 0.60 * h and min(a, b) >= 5:
            return x + u, int(y + r + v), a, b
    return None


def strength(image: Image) -> Field:
    """Оценить долю краски на исходной фотографии относительно местной бумаги."""
    gray = image[:, :, 1] * 0.7 + image[:, :, 2] * 0.3
    dark, paper = np.percentile(gray, [6, 87])
    return np.clip((paper - gray) / max(paper - dark, 12.0), 0, 1)


def landmarks(ink: Field, *, count: int = 9) -> Field:
    """Выбрать разнесённые точки краски без знания класса буквы и окон для засечек."""
    if ink.ndim != 2 or not np.isfinite(ink).all() or count < 3:
        raise ValueError("Нужны двумерная карта краски и хотя бы три ориентира")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink > 0.38))
    good = stats[:, 4] >= 3
    good[0] = False
    y, x = np.nonzero(good[labels])
    if not len(x):
        return np.empty((0, 2))
    coords = np.stack([x, y], axis=-1).astype(float)
    # Даём небольшому фрагменту ножки такой же шанс, как центру стойки.
    depth = cv2.distanceTransform(np.uint8(good[labels]), cv2.DIST_L2, 5)[y, x]
    quality = np.minimum(ink[y, x], 0.8) * 0.5 + 0.45 + 0.15 * np.minimum(depth, 2)
    distance = np.ones(len(x))
    chosen = []
    for _ in range(count):
        i = int(np.argmax(distance * quality))
        if chosen and distance[i] < min(ink.shape) * 0.18:
            break
        chosen.append(i)
        d = np.linalg.norm(coords - coords[i], axis=1)
        distance = np.minimum(distance, d) if len(chosen) > 1 else d
    return coords[chosen]


def correspondence(ink: Field, points: Field, sample: Field) -> Imprint | None:
    """Сопоставить точки с ближайшей краской в нормированных координатах образца."""
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        return None

    def extent(a: Field) -> tuple[Field, Field]:
        x, y, w, h = cv2.boundingRect(np.uint8(a > 0.38))
        return np.array([x, y], float), np.maximum([w - 1.0, h - 1.0], 1)

    offset, size = extent(ink)
    start, scale = extent(sample)
    predicted = start + (points - offset) * scale / size
    y, x = np.nonzero(sample > 0.48)
    if not len(x):
        return None
    coords = np.stack([x, y], axis=-1).astype(float)
    dist = np.linalg.norm(predicted[:, None] - coords[None, :], axis=2)
    if dist.min(1).max() > 0.18 * max(scale):
        return None
    # Ближайший штрих с мягким усреднением внутри его толщины.
    weights = np.exp(-0.5 * (dist / max(1.0, 0.026 * min(scale))) ** 2)
    mapped = weights @ coords / weights.sum(1, keepdims=True)
    if np.linalg.matrix_rank(mapped - mapped[0]) < 2:
        return None
    return Imprint(sample, mapped)


def registered_open(
    source: Image,
    target: Image,
    samples: Sequence[Field],
    color: NDArray[np.uint8],
    *,
    thinning: float = 0.5,
) -> tuple[Image, Field, float | None]:
    """Перенести односвязную букву из архива, сохраняя цвет и все найденные опоры."""
    if source.shape != target.shape or not np.isfinite(thinning) or thinning < 0 or color.shape != (3,):
        raise ValueError("Проверьте размер вырезок, цвет и толщину")
    ink = strength(source)
    points = landmarks(ink)
    candidates = [correspondence(ink, points, sample) for sample in samples]
    donors = [s for s in candidates if s is not None]
    if len(donors) < 2:
        return target.copy(), points, None
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(float)
    paper = float(np.percentile(gray, 93))
    opacity = np.clip((paper - gray) / max(1.0, paper - color.mean()), 0, 1)
    for step in range(round(thinning * 4), -1, -1):
        radius = step / 4
        alpha = registered_shape(ink.shape, points, donors, thinning=radius) ** 0.7
        mix = np.clip((alpha - opacity) / (1.00001 - opacity), 0, 1)
        proposal = np.rint(target + (color.astype(float) - target) * mix[:, :, None]).astype(np.uint8)
        after = cv2.cvtColor(proposal, cv2.COLOR_BGR2GRAY).astype(float)
        solid = (paper - after) > 0.70 * (paper - color.mean())
        if connected_open_letter(solid, points):
            return proposal, points, radius
    return target.copy(), points, None
