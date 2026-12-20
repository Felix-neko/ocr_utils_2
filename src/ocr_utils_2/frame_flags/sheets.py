"""Пара кадров для ручной проверки с кириллическими подписями через Pillow."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr_utils_2._review import Array

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
# Высота полосы подписи под миниатюрой, px.
LABEL_H = 30
# Промежуток между ячейками и поле листа, px.
GAP = 8
# Цвет фона листа и подписи (BGR).
SHEET_BG = (40, 40, 40)
TEXT_COLOR = (235, 235, 235)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Шрифт подписей заданного кегля; без DejaVu — встроенный шрифт PIL."""
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _put_text(canvas: Array, xy: tuple[int, int], text: str, color: tuple[int, int, int], size: int) -> None:
    """Пишет строку на BGR-холст через PIL (кириллица) на месте.

    Args:
        canvas: BGR-холст; меняется на месте.
        xy: Левый верхний угол строки, px.
        text: Текст подписи.
        color: Цвет BGR.
        size: Кегль, px.
    """
    x, y = xy
    h, w = canvas.shape[:2]
    # Рисуем только полосу строки, чтобы не гонять весь лист через PIL.
    y1 = min(h, y + size + 6)
    if y >= y1 or x >= w:
        return
    strip = Image.fromarray(cv2.cvtColor(canvas[y:y1, x:], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(strip).text((0, 0), text, font=_font(size), fill=(color[2], color[1], color[0]))
    canvas[y:y1, x:] = cv2.cvtColor(np.asarray(strip), cv2.COLOR_RGB2BGR)


def pair_sheet(path_a: Path, path_b: Path, out: Path, width: int = 1600) -> Path:
    """Два кадра рядом, каждый шириной ``width`` px, с подписью над каждым.

    Нужен, чтобы по краю листа и строкам решить, какая страница в каком кадре поднята или
    закрыта карточкой.

    Args:
        path_a: Первый кадр (слева).
        path_b: Второй кадр (справа).
        out: Путь JPEG листа; папка создаётся.
        width: Ширина каждого кадра на листе, px.

    Returns:
        Путь записанного листа.
    """
    images = []
    for path in (path_a, path_b):
        img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
        if img is None:
            raise ValueError(f"Ошибка чтения {path}")
        h, w = img.shape[:2]
        images.append(cv2.resize(img, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA))
    height = max(i.shape[0] for i in images)
    sheet = np.full((LABEL_H + 10 + height, 2 * width + GAP, 3), SHEET_BG, np.uint8)
    for k, (path, img) in enumerate(zip((path_a, path_b), images, strict=False)):
        x = k * (width + GAP)
        sheet[LABEL_H + 10 : LABEL_H + 10 + img.shape[0], x : x + width] = img
        _put_text(sheet, (x + 6, 4), path.name, TEXT_COLOR, 22)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Ошибка записи {out}")
    return out
