"""Перенос формы буквы по парным ориентирам на разных оттисках."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RBFInterpolator

Field = NDArray[np.float64]


@dataclass(frozen=True)
class Imprint:
    """Плотность краски от 0 до 1 и координаты ориентиров (x, y) в этой вырезке."""

    density: Field
    points: Field


def _check_points(points: Field, shape: tuple[int, int]) -> None:
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Нужны хотя бы три пары координат (x, y)")
    if not np.isfinite(points).all() or (points < 0).any() or (points >= shape[::-1]).any():
        raise ValueError("Ориентиры должны лежать в пределах буквы")
    if np.linalg.matrix_rank(points - points[0]) < 2:
        raise ValueError("Ориентиры лежат на одной прямой")


def _project(sample: Imprint, points: Field, grid: Field, thinning: float) -> Field:
    if sample.points.shape != points.shape:
        raise ValueError("Число ориентиров должно совпадать")
    density = sample.density
    if density.ndim != 2 or not np.isfinite(density).all() or (density < 0).any() or (density > 1).any():
        raise ValueError("Нужна двумерная плотность краски в диапазоне от 0 до 1")
    _check_points(sample.points, density.shape)
    # Обратное отображение от пикселей цели к образцу. У сглаженного сплайна
    # ошибка локализации одной засечки не создаёт острого излома по соседству.
    spline = RBFInterpolator(points, sample.points, kernel="thin_plate_spline", smoothing=12)
    source = spline(grid.reshape(-1, 2)).reshape(grid.shape)
    enlarged = cv2.resize(density, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    radius = round(thinning * 4)
    if radius:
        diameter = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        enlarged = cv2.erode(enlarged, kernel)
    coords = np.asarray((source + 0.5) * 4 - 0.5, dtype=np.float32)
    result = cv2.remap(enlarged, coords, None, cv2.INTER_LINEAR)
    return np.clip(result, 0, 1)


def registered_shape(
    shape: tuple[int, int], points: Field, samples: Sequence[Imprint], *, thinning: float = 0.0
) -> Field:
    """Совместить оттиски по одинаковым деталям и получить медианную плотность.

    Args:
        shape: Высота и ширина рамки повреждённой буквы.
        points: Центры уцелевших деталей в рамке, в порядке ориентиров образцов.
        samples: Другие оттиски той же буквы. Класс и начертание проверяются до вызова.
        thinning: Радиус эрозии в пикселях образца с шагом в четверть пикселя.

    Returns:
        Плотность в исходном разрешении цели. Включает и те части, для которых
        нет следов краски на оригинале, поэтому требуется проверка перед нанесением.
    """
    if not samples or not np.isfinite(thinning) or thinning < 0:
        raise ValueError("Нужны образцы и неотрицательный радиус")
    _check_points(points, shape)
    h, w = shape
    y, x = np.indices((h * 4, w * 4))
    grid = (np.stack([x, y], axis=-1) + 0.5) / 4 - 0.5
    fields = []
    for sample in samples:
        projected = _project(sample, points, grid, thinning)
        fields.append(cv2.resize(projected, (w, h), interpolation=cv2.INTER_AREA))
    return np.median(np.stack(fields), axis=0)


def connected_open_letter(mask: NDArray[np.bool_], points: Field) -> bool:
    """Проверить форму букв типа М и Э без замкнутых просветов после переноса.

    Все ориентиры должны попасть на один штриховой рисунок. Отдельные точки
    меньше четырёх пикселей вне ориентиров не считаем частью буквы.
    """
    if mask.ndim != 2:
        raise ValueError("Нужна двумерная маска")
    _check_points(points, mask.shape)
    centers = np.rint(points).astype(int)
    if (centers >= mask.shape[::-1]).any():
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    values = labels[centers[:, 1], centers[:, 0]]
    if values[0] == 0 or np.any(values != values[0]):
        return False
    other_sizes = np.delete(stats[:, cv2.CC_STAT_AREA], [0, values[0]])
    if np.any(other_sizes >= 4):
        return False
    # Рамка соединяет всю внешнюю бумагу, даже если штрих касается края.
    paper = np.pad(labels != values[0], 1, constant_values=True)
    count, _ = cv2.connectedComponents(paper.astype(np.uint8), connectivity=4)
    return count == 2
