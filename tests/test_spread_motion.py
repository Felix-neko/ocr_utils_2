"""Тесты признака смаза: двоение в зоне синтетической страницы даёт пик кепстра на векторе сдвига, резкая — нет."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr_utils_2._review import Array
from ocr_utils_2.spread_defects.motion import TILE, motion_score, motion_tiles


def _page(rows: int = 9, cols: int = 9, seed: int = 0) -> Array:
    """Синтетическая полоса текста: кремовая бумага, строки случайных латинских слов чёрным, ~450 dpi."""
    rng = np.random.default_rng(seed)
    height, width = rows * TILE, cols * TILE
    # В OpenCV 5 поменялся растеризатор Hershey. Тестируем смаз независимо от cv2.putText.
    page = Image.new("RGB", (width, height), (238, 232, 215))
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=48)
    letters = "abcdefghijklmnopqrstuvwxyz"
    for y in range(60, height - 20, 62):
        x = 10
        while x < width - 80:
            word = "".join(rng.choice(list(letters), rng.integers(3, 9)))
            draw.text((x, y), word, font=font, fill=(20, 20, 20), anchor="ls")
            x += 30 * len(word) + 30
    return np.array(page)


def _double(image: Array, shift: tuple[int, int], weight: float = 0.45) -> Array:
    """Двойная экспозиция: изображение и его копия со сдвигом ``shift`` (dx, dy) с весом ``weight``."""
    moved = np.roll(image, shift=(shift[1], shift[0]), axis=(0, 1))
    return ((1 - weight) * image.astype(np.float32) + weight * moved.astype(np.float32)).astype(np.uint8)


def test_sharp_page_has_low_score() -> None:
    """Резкая страница: зональная оценка низкая."""
    score = motion_score(motion_tiles(_page()))
    assert score.interior > 10
    assert score.agree_peak < 7


def test_zonal_double_image_found_with_shift() -> None:
    """Двоение (5, 0) в правой половине: высокая оценка, пик в правой половине, сдвиг (5, 0)."""
    page = _page()
    half = page.shape[1] // 2
    page[:, half:] = _double(page[:, half:], (5, 0))
    score = motion_score(motion_tiles(page))
    assert score.agree_peak > 9
    assert score.col * TILE >= half - TILE
    assert (abs(score.shift_dx), abs(score.shift_dy)) == (5, 0)
