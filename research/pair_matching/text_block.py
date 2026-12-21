"""Блок текста каждой страницы разворота по маске краски: сетка покрытия считается только по нему."""

from pathlib import Path

import cv2
import numpy as np

from ocr_utils_2._review import Array
from ocr_utils_2.spread_defects.gutter import WORK_WIDTH as INK_WIDTH
from ocr_utils_2.spread_defects.gutter import build_masks

# Столбец или строка — часть блока текста, если краски в нём не меньше этой доли от p90 профиля страницы.
PROFILE_LEVEL = 0.25
# Допустимый разрыв внутри блока (межколонник, пробел между абзацами), доли ширины и высоты кадра.
GAP_X, GAP_Y = 0.03, 0.05
# Сглаживание профиля, доли размера кадра.
SMOOTH = 0.005

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 в долях ширины и высоты кадра


def _run_from_middle(profile: Array, gap: int) -> tuple[int, int]:
    """Связный (с разрывами до ``gap``) отрезок ``profile`` выше уровня, ближайший к середине."""
    size = len(profile)
    if size == 0 or float(profile.max()) <= 0:
        return 0, size
    level = PROFILE_LEVEL * float(np.percentile(profile, 90))
    on = np.flatnonzero(profile >= level)
    if on.size == 0:
        return 0, size
    middle = size // 2
    seed = int(on[np.argmin(np.abs(on - middle))])
    lo = hi = seed
    for idx in on[on > seed]:
        if idx - hi > gap:
            break
        hi = int(idx)
    for idx in on[on < seed][::-1]:
        if lo - idx > gap:
            break
        lo = int(idx)
    return lo, hi + 1


def _smooth(profile: Array, width: int) -> Array:
    kernel = np.ones(max(width, 1)) / max(width, 1)
    return np.convolve(profile, kernel, mode="same")


def text_blocks(path: Path, fold: float) -> tuple[Box, Box]:
    """Блоки текста левой и правой страницы в долях кадра.

    Args:
        path: Кадр.
        fold: Сгиб, доля ширины кадра.

    Returns:
        ``(левая, правая)``; без краски — вся половина кадра.
    """
    gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if gray is None:
        return (0.0, 0.0, fold, 1.0), (fold, 0.0, 1.0, 1.0)
    h, w = gray.shape
    size = (INK_WIDTH, max(1, int(h * INK_WIDTH / w)))
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    ink, _, _ = build_masks(small)
    height, width = ink.shape
    split = int(fold * width)
    boxes = []
    for x0, x1 in ((0, split), (split, width)):
        page = ink[:, x0:x1].astype(np.float32)
        cols = _smooth(page.mean(axis=0), int(SMOOTH * width))
        c0, c1 = _run_from_middle(cols, int(GAP_X * width))
        rows = _smooth(page[:, c0:c1].mean(axis=1), int(SMOOTH * height))
        r0, r1 = _run_from_middle(rows, int(GAP_Y * height))
        boxes.append(((x0 + c0) / width, r0 / height, (x0 + c1) / width, r1 / height))
    return boxes[0], boxes[1]


# Маска бумаги по размытому цвету: бумага с текстом светлая и мало насыщенная, ткань переплёта и кожа
# насыщеннее, фон тёмный (ПХ 1974: ткань S 70–140, V 160–190; бумага S < 40, V > 200).
PAPER_S_MAX, PAPER_V_MIN = 55, 140
# Размытие перед порогом и сжатие маски от краёв, доли ширины кадра.
PAPER_BLUR, PAPER_ERODE = 0.006, 0.008
# Ширина хранимой маски, px (точки ищутся по долям кадра).
MASK_WIDTH = 350


def paper_mask(path: Path) -> Array:
    """Маска бумаги кадра (bool) шириной ``MASK_WIDTH``; нечитаемый кадр — вся маска True."""
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        return np.ones((1, 1), bool)
    h, w = image.shape[:2]
    blur = cv2.GaussianBlur(image, (0, 0), max(PAPER_BLUR * w, 1.0))
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    paper = ((hsv[:, :, 1] < PAPER_S_MAX) & (hsv[:, :, 2] > PAPER_V_MIN)).astype(np.uint8)
    radius = max(int(PAPER_ERODE * w), 1)
    paper = cv2.erode(paper, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    size = (MASK_WIDTH, max(1, int(h * MASK_WIDTH / w)))
    return cv2.resize(paper, size, interpolation=cv2.INTER_NEAREST).astype(bool)


def on_paper(mask: Array, pts: Array, width: int, height: int) -> Array:
    """Какие точки (px копии ``width × height``) лежат на бумаге."""
    mh, mw = mask.shape
    cols = np.clip((pts[:, 0] / max(width, 1) * mw).astype(int), 0, mw - 1)
    rows = np.clip((pts[:, 1] / max(height, 1) * mh).astype(int), 0, mh - 1)
    return np.asarray(mask[rows, cols], dtype=bool)
