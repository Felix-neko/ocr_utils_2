"""Истина для счёта: какие буквы изрублены и где проходит их ось на чистом кадре."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
from ink_glare.detect import ink_depth
import numpy as np

from chopped_glyphs.common import Array
from chopped_glyphs.glyphs import cut_words

# Разрыв оси этой длины, px, делает букву изрубленной; короче — неровность края.
GAP = 4
# Увереннее, чем для образцов: по этим буквам считаются ошибки чтения.
TRUTH_CONF = 90


@dataclass(frozen=True)
class Case:
    """Слово с истиной: текст, рамка ``x, y, w, h``, рамки букв ``x0, y0, x1, y1`` и длина худшего разрыва в каждой."""

    text: str
    box: tuple[int, int, int, int]
    frames: list[tuple[int, int, int, int]]
    gaps: list[int]

    @property
    def chopped(self) -> list[int]:
        """Номера изрубленных букв."""
        return [k for k, gap in enumerate(self.gaps) if gap >= GAP]


@dataclass(frozen=True)
class Item:
    """Слово выборки: рамка — от искателя, истина — отдельно, в запросы она не попадает."""

    key: int
    part: str
    frame: str
    box: tuple[int, int, int, int]
    case: Case


def axis_of(depth: Array) -> Array:
    """Ось штрихов."""
    solid = (cv2.GaussianBlur(depth, (0, 0), 0.7) > 0.45).astype(np.uint8) * 255
    return np.asarray(cv2.ximgproc.thinning(solid)) > 0


def broken(axis: Array, depth: Array) -> Array:
    """Точки оси, где на проверяемом кадре краски нет и рядом."""
    return axis & (cv2.dilate(depth, np.ones((3, 3), np.uint8)) < 0.5)


def longest(mask: Array) -> int:
    """Самый длинный кусок маски, px."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def cases_of(before: Array, after: Array, truth: Array, cache: Path | None = None) -> list[Case]:
    """Слова чистого кадра в местах, где работала правка; оценка букв — по кадру после неё."""
    changed = cv2.blur((before != after).any(2).astype(np.float32), (41, 41)) > 0.3
    clean, done = ink_depth(truth)[0], ink_depth(after)[0]
    axis = axis_of(clean)
    lost = broken(axis, done)
    cases = []
    for text, frames in cut_words(truth, cache, TRUTH_CONF)[0]:
        x0, y0 = min(f[0] for f in frames), min(f[1] for f in frames)
        x1, y1 = max(f[2] for f in frames), max(f[3] for f in frames)
        if changed[y0:y1, x0:x1].mean() < 0.9:
            continue
        gaps = [longest(lost[f[1] : f[3], f[0] : f[2]]) for f in frames]
        cases.append(Case(text, (x0, y0, x1 - x0, y1 - y0), frames, gaps))
    return cases
