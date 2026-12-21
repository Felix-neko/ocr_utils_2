"""Аффинный LLAH по центрам слов, без OCR и оценки гомографии."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]
Indices = NDArray[np.int64]
Keys = NDArray[np.void]
KEY_TYPE = np.dtype("V16")
BINS = np.array([0.2, 0.45, 0.78, 1 / 0.78, 1 / 0.45, 5.0])


@dataclass(frozen=True)
class Index:
    """Отсортированные дескрипторы кадра и номера их опорных точек."""

    codes: Keys
    owners: Indices


def word_centers(gray: NDArray[np.uint8]) -> Points:
    """Выделить центры похожих на слова компонент на светлых участках кадра."""
    height, width = gray.shape
    image = cv2.resize(gray, (2200, round(height * 2200 / width)), interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 22)
    ink[cv2.blur(image, (33, 33)) < 108] = 0
    # Горизонтальное сглаживание соединяет буквы без склеивания соседних строк.
    density = cv2.GaussianBlur(ink, (0, 0), sigmaX=2.0, sigmaY=1.4)
    _, _, stats, centers = cv2.connectedComponentsWithStats((density > 22).astype(np.uint8))
    w, h, area = stats[:, 2:].T
    keep = (w > 8) & (w < 220) & (h >= 8) & (h < 36) & (area >= 80)
    keep[0] = False
    return np.asarray(centers[keep], dtype=np.float64)


@lru_cache
def _lookup(n: int, subset_size: int) -> tuple[Indices, Indices]:
    # Каждая четвёрка встречается в нескольких подмножествах. Её инвариант достаточно вычислить один раз.
    positions = list(combinations(range(subset_size), 4))
    quads: dict[tuple[int, ...], int] = {}
    mapping = []
    for subset in combinations(range(n), subset_size):
        for start in range(subset_size):
            cycle = subset[start:] + subset[:start]
            keys = [tuple(cycle[i] for i in pos) for pos in positions]
            mapping.append([quads.setdefault(key, len(quads)) for key in keys])
    return np.array(list(quads), dtype=np.int64).T, np.array(mapping, dtype=np.int64).T


def _ratios(points: Points, neighbors: int, subset_size: int) -> NDArray[np.float64]:
    coords = np.ascontiguousarray(points, dtype=np.float32)
    _, nearest = cv2.batchDistance(coords, coords, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=neighbors + 1)
    offsets = points[nearest[:, 1:].astype(np.int64)] - points[:, None]
    order = np.argsort(np.arctan2(offsets[..., 1], offsets[..., 0]), axis=1)
    rings = np.take_along_axis(offsets, order[..., None], axis=1)
    quads, _ = _lookup(neighbors, subset_size)
    a, b, c, d = (rings[:, i] for i in quads)
    ab, ac, ad = b - a, c - a, d - a
    numerator = np.abs(ac[..., 0] * ad[..., 1] - ac[..., 1] * ad[..., 0])
    denominator = np.abs(ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0])
    ratio = np.full_like(numerator, np.inf)
    np.divide(numerator, denominator, where=denominator > 0, out=ratio)
    ratio[(denominator == 0) & (numerator == 0)] = np.nan
    return ratio


def quantile_bins(sample: list[Points], neighbors: int, subset_size: int, levels: int) -> NDArray[np.float64]:
    """Оценить границы равновероятных интервалов на неразмеченных кадрах."""
    arrays = [_ratios(points, neighbors, subset_size) for points in sample if len(points) > neighbors]
    if not arrays:
        raise ValueError("Недостаточно центров слов для квантования")
    ratios = np.concatenate(arrays)
    finite = ratios[np.isfinite(ratios)]
    if not finite.size:
        raise ValueError("Вырожденные окрестности точек для квантования")
    return np.asarray(np.quantile(finite, np.arange(1, levels) / levels), dtype=np.float64)


def build_index(points: Points, neighbors: int, subset_size: int = 6, bins: NDArray[np.float64] = BINS) -> Index:
    """Вычислить LLAH для всех подмножеств и оставить однозначные ключи."""
    if not 4 <= subset_size <= neighbors:
        raise ValueError(f"Недопустимый размер подмножества {subset_size} из {neighbors}")
    if len(points) <= neighbors:
        return Index(np.empty(0, dtype=KEY_TYPE), np.empty(0, dtype=np.int64))
    _, mapping = _lookup(neighbors, subset_size)
    levels = len(bins) + 1
    # Две части ключа хранят все 35 цифр по основанию 7 или 15 по основанию 25 без коллизий.
    if levels ** ((len(mapping) + 1) // 2) > 2**64:
        raise ValueError("Дескриптор длиннее двух 64-битных чисел")
    ratios = _ratios(points, neighbors, subset_size)
    digits = np.searchsorted(bins, ratios).astype(np.uint64)
    valid = np.ones((len(points), mapping.shape[1]), dtype=np.bool_)
    codes = np.zeros((*valid.shape, 2), dtype=np.uint64)
    for i, indices in enumerate(mapping):
        valid &= ~np.isnan(ratios[:, indices])
        part = codes[..., i % 2]
        part *= levels
        part += digits[:, indices]
    keys = codes.view(KEY_TYPE).reshape(valid.shape)
    unique, first, counts = np.unique(keys[valid], return_index=True, return_counts=True)
    keep = counts == 1
    owners = np.flatnonzero(valid)[first[keep]] // valid.shape[1]
    return Index(unique[keep], owners)


def _unique_best(ids: Indices, support: Indices) -> NDArray[np.bool_]:
    best = np.zeros(ids.max() + 1, dtype=np.int64)
    np.maximum.at(best, ids, support)
    winners = support == best[ids]
    ties = np.bincount(ids[winners], minlength=len(best))
    return np.asarray(winners & (ties[ids] == 1), dtype=np.bool_)


def support(left: Index, right: Index) -> Indices:
    """Число общих дескрипторов для каждого взаимно однозначного лучшего соответствия."""
    if not len(left.codes) or not len(right.codes):
        return np.empty(0, dtype=np.int64)
    positions = np.searchsorted(right.codes, left.codes).clip(max=len(right.codes) - 1)
    found = right.codes[positions] == left.codes
    if not found.any():
        return np.empty(0, dtype=np.int64)
    a, b = left.owners[found], right.owners[positions[found]]
    stride = b.max() + 1
    matches, counts = np.unique(a * stride + b, return_counts=True)
    owner_a, owner_b = np.divmod(matches, stride)
    valid = _unique_best(owner_a, counts) & _unique_best(owner_b, counts)
    return np.asarray(counts[valid], dtype=np.int64)
