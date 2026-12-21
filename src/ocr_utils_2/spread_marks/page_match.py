"""Мера пары кадров одного разворота: гомография по каждой странице и покрытие её сетки инлаерами.

Второй снимок того же разворота (поднята или выгнута одна страница, палец, сдвиг камеры) отличается от соседнего
разворота с похожей вёрсткой так: ровная страница пары ложится на свою гомографию по всей площади, а совпадения
соседнего разворота (повторяющиеся глифы, колонтитул) немногочисленны и скучены. Поэтому для каждой страницы
кадра A ищется своя гомография MAGSAC++, и мерой служит доля ячеек сетки страницы, где есть инлаер:

- ``cov`` — по всем совпадениям;
- ``covp`` — только по точкам на бумаге: неподвижная ткань переплёта и фон дают инлаеры на любой паре соседних
  кадров (ПХ 1974), маска бумаги их отбрасывает.

Пара — один разворот, если ``covp`` лучшей страницы не меньше ``COVP_MIN`` или ``cov`` — не меньше ``COV_MIN``.
Второй путь нужен для кадров с библиотечной карточкой на цветной обложке: маска бумаги отбрасывает обложку.
Калибровка и неудачные варианты — ``research/pair_matching/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ocr_utils_2._review import Array
from ocr_utils_2.frame_flags.neighbors import RATIO, Features

# Порог MAGSAC++ на копии шириной frame_flags.neighbors.WORK_WIDTH (1400 px), пиксели.
MAGSAC_PX = 5.0
# Сетка покрытия: столбцов × строк на странице.
GRID = 8
# Меньше стольких совпадений на странице — гомографию не ищем.
MIN_PAGE_MATCHES = 8
# Пороги пары. ЭКО-5 (264 пары эталона): истинные covp ≥ 0.281, ложные ≤ 0.156; ЭКО 1981 (59 пар): истинные
# ≥ 0.266, ложные ≤ 0.219 (указатель статей). Пары с карточкой на цветной обложке: cov 0.50–0.58, ложные на ПХ ≤ 0.39.
COVP_MIN = 0.2
COV_MIN = 0.45
# Маска бумаги по размытому цвету: бумага светлая и мало насыщенная, ткань переплёта и кожа насыщеннее, фон тёмный
# (ПХ 1974: ткань S 70–140, V 160–190; бумага S < 40, V > 200). Уровни HSV OpenCV 0..255.
PAPER_S_MAX, PAPER_V_MIN = 55, 140
# Размытие перед порогом и сжатие маски от краёв, доли ширины кадра.
PAPER_BLUR, PAPER_ERODE = 0.006, 0.008
# Ширина хранимой маски, px: точки переводятся в неё по долям кадра.
MASK_WIDTH = 350


@dataclass(frozen=True)
class PageMatch:
    """Покрытие сетки страниц кадра A инлаерами гомографии своей страницы, доли ячеек 0..1.

    Attributes:
        cov_l, cov_r: По всем совпадениям, левая и правая страница.
        covp_l, covp_r: Только по точкам на бумаге.
    """

    cov_l: float = 0.0
    cov_r: float = 0.0
    covp_l: float = 0.0
    covp_r: float = 0.0

    @property
    def cov(self) -> float:
        """``cov`` лучшей страницы."""
        return max(self.cov_l, self.cov_r)

    @property
    def covp(self) -> float:
        """``covp`` лучшей страницы."""
        return max(self.covp_l, self.covp_r)


def same_spread(match: PageMatch, covp_min: float = COVP_MIN, cov_min: float = COV_MIN) -> bool:
    """Один ли разворот на двух кадрах: ``covp ≥ covp_min`` или ``cov ≥ cov_min``."""
    return match.covp >= covp_min or match.cov >= cov_min


def match_strength(match: PageMatch, covp_min: float = COVP_MIN, cov_min: float = COV_MIN) -> float:
    """Сила пары в долях порога: не меньше 1 — пара. Позволяет выбрать лучшую из нескольких пар кадра."""
    return max(match.covp / covp_min, match.cov / cov_min)


def paper_mask(path: Path) -> Array:
    """Маска бумаги кадра (bool) шириной ``MASK_WIDTH``.

    Args:
        path: Кадр.

    Returns:
        Маска; нечитаемый кадр — маска 1 × 1 ``True`` (все точки считаются бумагой).
    """
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        return np.ones((1, 1), bool)
    h, w = image.shape[:2]
    blur = cv2.GaussianBlur(image, (0, 0), max(PAPER_BLUR * w, 1.0))
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    raw = ((hsv[:, :, 1] < PAPER_S_MAX) & (hsv[:, :, 2] > PAPER_V_MIN)).astype(np.uint8)
    radius = max(int(PAPER_ERODE * w), 1)
    eroded = cv2.erode(raw, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    size = (MASK_WIDTH, max(1, int(h * MASK_WIDTH / w)))
    return cv2.resize(eroded, size, interpolation=cv2.INTER_NEAREST).astype(bool)


def on_paper(mask: Array, pts: Array, width: int, height: int) -> Array:
    """Какие точки (px копии ``width × height``) лежат на бумаге по маске ``paper_mask``."""
    mh, mw = mask.shape
    cols = np.clip((pts[:, 0] / max(width, 1) * mw).astype(int), 0, mw - 1)
    rows = np.clip((pts[:, 1] / max(height, 1) * mh).astype(int), 0, mh - 1)
    return np.asarray(mask[rows, cols], dtype=bool)


def page_coverage(src: Array, dst: Array, x0: float, x1: float, height: int) -> float:
    """Гомография MAGSAC++ совпадений одной страницы и доля ячеек её сетки ``GRID × GRID`` с инлаером.

    Args:
        src: Точки кадра A (n, 2), px копии.
        dst: Соответствующие точки кадра B.
        x0, x1: Границы страницы в кадре A по ширине, px.
        height: Высота копии кадра A, px.

    Returns:
        Доля ячеек 0..1; меньше ``MIN_PAGE_MATCHES`` совпадений или без гомографии — 0.
    """
    inside = (src[:, 0] >= x0) & (src[:, 0] < x1)
    if int(inside.sum()) < MIN_PAGE_MATCHES:
        return 0.0
    homography, mask = cv2.findHomography(src[inside], dst[inside], cv2.USAC_MAGSAC, MAGSAC_PX)
    # При неудаче OpenCV возвращает пустую матрицу или None (заглушки типов второго не знают).
    if homography is None or mask is None or not homography.size:
        return 0.0
    pts = src[inside][mask.ravel().astype(bool)]
    cols = np.clip(((pts[:, 0] - x0) / max(x1 - x0, 1.0) * GRID).astype(int), 0, GRID - 1)
    rows = np.clip((pts[:, 1] / max(height, 1) * GRID).astype(int), 0, GRID - 1)
    cells = len(set(zip(cols.tolist(), rows.tolist(), strict=True)))
    return cells / GRID**2


def page_match(feat_a: Features, fold_a: float, paper_a: Array, feat_b: Features) -> PageMatch:
    """Покрытие страниц кадра A инлаерами при сопоставлении с кадром B.

    Args:
        feat_a: AKAZE-точки кадра A (``frame_flags.neighbors.frame_features``).
        fold_a: Сгиб кадра A, доля ширины.
        paper_a: Маска бумаги кадра A (``paper_mask``).
        feat_b: AKAZE-точки кадра B.

    Returns:
        ``PageMatch``; при недостатке совпадений — нули.
    """
    pts_a, desc_a, (width, height) = feat_a
    pts_b, desc_b, _ = feat_b
    if len(desc_a) < 2 or len(desc_b) < 2:
        return PageMatch()
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < MIN_PAGE_MATCHES:
        return PageMatch()
    src = pts_a[[m.queryIdx for m in good]]
    dst = pts_b[[m.trainIdx for m in good]]
    fold = fold_a * width
    paper = on_paper(paper_a, src, width, height)
    return PageMatch(
        cov_l=page_coverage(src, dst, 0.0, fold, height),
        cov_r=page_coverage(src, dst, fold, float(width), height),
        covp_l=page_coverage(src[paper], dst[paper], 0.0, fold, height),
        covp_r=page_coverage(src[paper], dst[paper], fold, float(width), height),
    )
