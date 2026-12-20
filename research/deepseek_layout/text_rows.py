"""Ряды текста: сборка строк вдоль общего направления страницы.

На газетных кадрах буквы слипаются в куски слов. Для поиска строк под любым углом такой кусок — одна «буква»: до
соседней строки от его центра ближе, чем до следующего слова, и цепочка уходит наискось. Здесь соседи ищутся только
вдоль ряда, а расстояние меряется между краями кусков, поэтому их длина не мешает.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

# Просвет между соседними буквами и между словами, в высотах ряда. Буквы повёрнутого на 90° текста стоят дальше.
LETTER_GAP = 0.6
WORD_GAP = 1.8
# Наложение соседних кусков по вертикали, доля меньшей высоты, и отношение их высот.
MIN_OVERLAP = 0.5
HEIGHT_RATIO = 2.0
# Слова одного ряда набраны одним кеглем: «а» против «ТАР» — 1.4.
WORD_HEIGHT_RATIO = 1.7
# Боковой сдвиг слова от продолжения ряда, в высотах ряда, и сколько крайних кусков задают это продолжение.
WORD_OFFSET = 0.4
TAIL = 6
# Буквица: первая буква ряда во столько раз выше медианы следующих и заметно выше самой крупной из них.
INITIAL_RATIO = 1.7
INITIAL_OVER_TALLEST = 1.25
# Буквы слипаются в куски слов: «ВЫШЕЛ» с буквицей — это всего три куска.
INITIAL_MIN_PIECES = 3
MAX_SLOPE = 0.4


def blocked(barrier: BoolArray, start: FloatArray, end: FloatArray) -> bool:
    """Лежит ли между двумя точками крупная фигура: корешок, рамка, линейка."""
    steps = np.linspace(0.0, 1.0, max(8, int(np.abs(end - start).max())))
    points = np.round(start + np.outer(steps, end - start)).astype(np.int64)
    # Центр буквы у самого края кадра при округлении выходит за границу на пиксель.
    xs = np.clip(points[:, 0], 0, barrier.shape[1] - 1)
    ys = np.clip(points[:, 1], 0, barrier.shape[0] - 1)
    return bool(barrier[ys, xs].any())


def _mutual(pairs: list[tuple[float, int, int]]) -> list[tuple[int, int]]:
    """Оставить пары, где оба — лучший выбор друг друга: левый для правого и правый для левого."""
    best_right: dict[int, tuple[float, int]] = {}
    best_left: dict[int, tuple[float, int]] = {}
    for cost, left, right in pairs:
        if left not in best_right or (cost, right) < best_right[left]:
            best_right[left] = (cost, right)
        if right not in best_left or (cost, left) < best_left[right]:
            best_left[right] = (cost, left)
    return [(left, right) for left, (_, right) in best_right.items() if best_left[right][1] == left]


def _chained(count: int, links: list[tuple[int, int]]) -> list[list[int]]:
    """Собрать цепочки слева направо из связей «левый — правый»."""
    following = dict(links)
    inner = set(following.values())
    chains: list[list[int]] = []
    for start in range(count):
        if start in inner:
            continue
        chain = [start]
        while chain[-1] in following:
            chain.append(following[chain[-1]])
        chains.append(chain)
    return chains


def _letter_links(boxes: FloatArray) -> list[tuple[int, int]]:
    """Связать соседние буквы слова."""
    heights = boxes[:, 3] - boxes[:, 1]
    middles = 0.5 * (boxes[:, 1] + boxes[:, 3])
    tree = cKDTree(np.column_stack([boxes[:, 0], middles]))
    # Половина высоты запаса: буквы курсива и «ГА» заходят друг под друга.
    found = tree.query_ball_point(np.column_stack([boxes[:, 2], middles]), 1.2 * heights)
    pairs: list[tuple[float, int, int]] = []
    for left, candidates in enumerate(found):
        for right in candidates:
            if right == left or boxes[right, 2] <= boxes[left, 2] or boxes[right, 0] <= boxes[left, 0]:
                continue
            low, high = sorted((float(heights[left]), float(heights[right])))
            gap = float(boxes[right, 0] - boxes[left, 2])
            overlap = float(min(boxes[left, 3], boxes[right, 3]) - max(boxes[left, 1], boxes[right, 1]))
            if high > HEIGHT_RATIO * low or overlap < MIN_OVERLAP * low or not -0.5 * high <= gap <= LETTER_GAP * high:
                continue
            pairs.append((max(gap, 0.0) / high + abs(float(middles[left] - middles[right])) / high, left, right))
    return _mutual(pairs)


def _trend(chain: list[int], boxes: FloatArray) -> tuple[float, float, float]:
    """Прямая по кускам конца ряда: средний x, средний y и уклон."""
    xs = 0.5 * (boxes[chain, 0] + boxes[chain, 2])
    ys = 0.5 * (boxes[chain, 1] + boxes[chain, 3])
    slope = 0.0
    if len(chain) >= 4:
        slope = float(np.clip(np.polyfit(xs - xs.mean(), ys, 1)[0], -MAX_SLOPE, MAX_SLOPE))
    return float(xs.mean()), float(np.median(ys)), slope


def _join_words(words: list[list[int]], boxes: FloatArray, barrier: BoolArray) -> list[list[int]]:
    """Склеить слова одного ряда через пробел, не перешагивая линейки и корешок."""
    heights = np.array([float(np.median(boxes[word, 3] - boxes[word, 1])) for word in words])
    heads = [_trend(word[:TAIL], boxes) for word in words]
    tails = [_trend(word[-TAIL:], boxes) for word in words]
    starts = np.array(
        [
            [boxes[word[0], 0], head[1] + head[2] * (boxes[word[0], 0] - head[0])]
            for word, head in zip(words, heads, strict=True)
        ]
    )
    ends = np.array(
        [
            [boxes[word[-1], 2], tail[1] + tail[2] * (boxes[word[-1], 2] - tail[0])]
            for word, tail in zip(words, tails, strict=True)
        ]
    )
    found = cKDTree(starts).query_ball_point(ends, 1.2 * WORD_GAP * heights)
    pairs: list[tuple[float, int, int]] = []
    for left, candidates in enumerate(found):
        for right in candidates:
            if right == left:
                continue
            low, high = sorted((float(heights[left]), float(heights[right])))
            gap = float(starts[right, 0] - ends[left, 0])
            if high > WORD_HEIGHT_RATIO * low or not -0.2 * high <= gap <= WORD_GAP * high:
                continue
            # Уклон берём у более длинного соседа: у слова из двух-трёх букв его не измерить.
            slope = tails[left][2] if len(words[left]) >= len(words[right]) else heads[right][2]
            offset = abs(float(starts[right, 1] - ends[left, 1]) - slope * gap)
            # Через широкий просвет (край колонки) склеиваем только точное продолжение ряда.
            limit = WORD_OFFSET * high * (1.0 - 0.6 * min(1.0, max(gap, 0.0) / (WORD_GAP * high)))
            if offset > limit or blocked(barrier, ends[left], starts[right]):
                continue
            pairs.append((max(gap, 0.0) / high + 2.0 * offset / high, left, right))
    return [[glyph for word in chain for glyph in words[word]] for chain in _chained(len(words), _mutual(pairs))]


def _split_initials(chains: list[list[int]], boxes: FloatArray) -> list[list[int]]:
    """Отделить буквицы: буква в две строки растягивает контур своей строки на следующую."""
    heights = boxes[:, 3] - boxes[:, 1]
    result: list[list[int]] = []
    for chain in chains:
        following = heights[chain[1 : TAIL + 1]]
        initial = len(chain) >= INITIAL_MIN_PIECES and heights[chain[0]] > max(
            INITIAL_RATIO * float(np.median(following)), INITIAL_OVER_TALLEST * float(following.max())
        )
        result.extend([chain[:1], chain[1:]] if initial else [chain])
    return result


def row_chains(boxes: FloatArray, barrier: BoolArray) -> tuple[list[list[int]], list[list[int]]]:
    """Собрать ряды из рамок букв ``(x0, y0, x1, y1)``; ``barrier`` — маска крупных фигур.

    Returns:
        Слова и ряды — номера рамок слева направо; одиночные буквы тоже входят.
    """
    if len(boxes) < 2:
        alone = [[number] for number in range(len(boxes))]
        return alone, alone
    words = _chained(len(boxes), _letter_links(boxes))
    rows = words
    for _ in range(3):
        joined = _join_words(rows, boxes, barrier)
        if len(joined) == len(rows):
            break
        rows = joined
    return _split_initials(words, boxes), _split_initials(rows, boxes)
