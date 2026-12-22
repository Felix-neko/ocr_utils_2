"""Картинки для агентов: кадр в отображаемой ориентации, поля с подписями, сетка в долях кадра (0.000…1.000).

Подписи и легенды — только в полях картинки, не поверх кадра (навык ``draw-overlay``). Текст — DejaVuSans через PIL:
шрифт OpenCV не знает кириллицы.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr_utils_2._review import Array
from ocr_utils_2.baseline_exclusions.raf import embedded_jpeg, is_raf
from ocr_utils_2.frame_flags.sheets import FONT_PATH

# Длинная сторона картинки для агента, px: больше модели всё равно уменьшают.
MAX_SIDE = 1560
# Поля под подписи сетки, px.
MARGIN_LEFT = 58
MARGIN_TOP = 34
BG = (255, 255, 255)
TEXT = (20, 20, 20)
# Линии сетки: «подсказка» палитры проекта, полупрозрачно, чтобы буквы под ними читались.
GRID_COLOUR = (200, 140, 60)
GRID_ALPHA = 0.45
# Шаги сетки в тысячных долях кадра, из которых выбирается подходящий (целые — чтобы шаги не плыли).
_STEPS = (1, 2, 5, 10, 20, 25, 50, 100, 200)
# Сколько линий сетки хочется на длинной стороне.
_TARGET_LINES = 20
# Предел увеличения выреза: дальше видны только пиксели JPEG.
MAX_ZOOM = 6.0
WHOLE: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """DejaVuSans нужного кегля; без него — встроенный шрифт PIL."""
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def text_width(text: str, size: int) -> int:
    """Ширина строки в пикселях."""
    left, _, right, _ = font(size).getbbox(text)
    return int(right - left)


def draw_texts(canvas: Array, items: list[tuple[tuple[int, int], str, tuple[int, int, int], int]]) -> Array:
    """Пишет строки на BGR-холст за один проход PIL.

    Args:
        canvas: BGR-холст.
        items: ``((x, y), текст, цвет BGR, кегль)``.

    Returns:
        Новый холст с подписями.
    """
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for (x, y), text, colour, size in items:
        draw.text((x, y), text, font=font(size), fill=(colour[2], colour[1], colour[0]))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def load_display(path: Path, reduce: int = 1) -> Array:
    """Кадр в отображаемой ориентации (EXIF Orientation применяет декодер OpenCV); у RAF — встроенный JPEG.

    Args:
        path: Путь кадра.
        reduce: Уменьшение при декодировании: 1, 2, 4 или 8.

    Returns:
        BGR-изображение.

    Raises:
        OSError: Кадр не читается.
    """
    flags = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}
    flag = flags.get(reduce, cv2.IMREAD_REDUCED_COLOR_8)
    if is_raf(path):
        image = cv2.imdecode(np.frombuffer(embedded_jpeg(path), np.uint8), flag)
    else:
        image = cv2.imread(str(path), flag)
    if image is None:
        raise OSError(f"кадр не читается: {path}")
    return image


def strip(lines: list[str], width: int, size: int = 22) -> Array:
    """Белая полоса с несколькими строками текста (шапка или подвал)."""
    line_h = size + 10
    canvas = np.full((line_h * len(lines) + 10, width, 3), BG, np.uint8)
    return draw_texts(canvas, [((10, 6 + i * line_h), line, TEXT, size) for i, line in enumerate(lines)])


def save_jpeg(image: Array, out: Path, quality: int = 88) -> Path:
    """Пишет JPEG, создавая папку."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f"не записался {out}")
    return out


@dataclass(frozen=True)
class View:
    """Окно кадра и его отображение на холст.

    Attributes:
        box: ``(x0, y0, x1, y1)`` в долях кадра.
        scale: Пикселей холста на пиксель кадра.
        frame_size: ``(ширина, высота)`` кадра, px.
    """

    box: tuple[float, float, float, float]
    scale: float
    frame_size: tuple[int, int]

    def to_canvas(self, x: float, y: float) -> tuple[float, float]:
        """Точка в долях кадра → пиксель картинки окна (без полей)."""
        width, height = self.frame_size
        x0, y0 = self.box[0] * width, self.box[1] * height
        return (x * width - x0) * self.scale, (y * height - y0) * self.scale


def grid_step(span: float) -> int:
    """Шаг сетки в тысячных кадра: чтобы на отрезке ``span`` (доля кадра) было около 20 линий."""
    return min(_STEPS, key=lambda s: abs(span * 1000 / s - _TARGET_LINES))


def coord(value: float) -> str:
    """Координата так, как её пишут агенты: три знака после точки (``0.150``)."""
    return f"{value:.3f}"


def parse_box(text: str) -> tuple[float, float, float, float]:
    """``x0,y0,x1,y1`` в долях кадра (0.000…1.000) → упорядоченная рамка в пределах кадра.

    Raises:
        ValueError: Не четыре числа или пустая рамка.
    """
    values = [float(v) for v in text.replace(" ", "").split(",")]
    if len(values) != 4:
        raise ValueError(f"рамка «{text}»: нужно x0,y0,x1,y1 в долях кадра 0.000…1.000")
    x0, x1 = sorted((max(0.0, values[0]), min(1.0, values[2])))
    y0, y1 = sorted((max(0.0, values[1]), min(1.0, values[3])))
    if x1 - x0 < 0.001 or y1 - y0 < 0.001:
        raise ValueError(f"рамка «{text}» пустая")
    return x0, y0, x1, y1


def window(
    path: Path,
    box: tuple[float, float, float, float] = WHOLE,
    max_side: int = MAX_SIDE,
) -> tuple[Array, View]:
    """Окно кадра, приведённое к длинной стороне ``max_side`` (вырез увеличивается не больше ``MAX_ZOOM``).

    Args:
        path: Путь кадра.
        box: Окно в долях кадра.
        max_side: Длинная сторона результата, px.

    Returns:
        Картинка окна и её отображение.
    """
    # Для целого кадра хватает уменьшенного декодирования: 5600 px → 2800 px.
    reduce = 2 if box == WHOLE else 1
    image = load_display(path, reduce)
    height, width = image.shape[:2]
    x0, y0 = round(box[0] * width), round(box[1] * height)
    x1, y1 = round(box[2] * width), round(box[3] * height)
    part = image[y0:y1, x0:x1]
    scale = min(max_side / max(part.shape[:2]), MAX_ZOOM * reduce)
    size = (max(1, round(part.shape[1] * scale)), max(1, round(part.shape[0] * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(part, size, interpolation=interpolation)
    return resized, View(box, scale / reduce, (width * reduce, height * reduce))


def _ticks(lo: float, hi: float, step: int) -> list[int]:
    """Линии сетки в тысячных между ``lo`` и ``hi`` (доли кадра)."""
    first = int(np.ceil(round(lo * 1000, 6) / step)) * step
    last = int(np.floor(round(hi * 1000, 6)))
    return list(range(first, last + 1, step))


def _label_stride(positions: list[int], room: int) -> int:
    """Через сколько линий подписывать, чтобы между подписями было не меньше ``room`` px."""
    if len(positions) < 2:
        return 1
    spacing = min(b - a for a, b in pairwise(positions))
    return max(1, -(-room // max(1, spacing)))


def with_grid(image: Array, view: View, labels: bool = True) -> Array:
    """Добавляет сетку в долях кадра: линии полупрозрачно поверх, подписи — в полях слева и сверху.

    Args:
        image: Картинка окна.
        view: Отображение окна.
        labels: Подписывать ли линии (без подписей поля не добавляются).

    Returns:
        Картинка с сеткой (и полями, если ``labels``).
    """
    x0, y0, x1, y1 = view.box
    step = grid_step(max(x1 - x0, y1 - y0))
    layer = image.copy()
    height, width = image.shape[:2]
    xs: list[tuple[int, float]] = []
    ys: list[tuple[int, float]] = []
    for milli in _ticks(x0, x1, step):
        px = round(view.to_canvas(milli / 1000, y0)[0])
        if 0 <= px < width:
            cv2.line(layer, (px, 0), (px, height - 1), GRID_COLOUR, 1)
            xs.append((px, milli / 1000))
    for milli in _ticks(y0, y1, step):
        py = round(view.to_canvas(x0, milli / 1000)[1])
        if 0 <= py < height:
            cv2.line(layer, (0, py), (width - 1, py), GRID_COLOUR, 1)
            ys.append((py, milli / 1000))
    blended = cv2.addWeighted(layer, GRID_ALPHA, image, 1 - GRID_ALPHA, 0)
    if not labels:
        return blended
    canvas = np.full((height + MARGIN_TOP, width + MARGIN_LEFT, 3), BG, np.uint8)
    canvas[MARGIN_TOP:, MARGIN_LEFT:] = blended
    texts: list[tuple[tuple[int, int], str, tuple[int, int, int], int]] = []
    # Подписи не должны налезать друг на друга: при тесной сетке подписывается каждая k-я линия.
    xs = xs[:: _label_stride([px for px, _ in xs], text_width("0.000", 15) + 10)]
    ys = ys[:: _label_stride([py for py, _ in ys], 22)]
    for px, value in xs:
        label = coord(value)
        texts.append(((MARGIN_LEFT + px - text_width(label, 15) // 2, 8), label, TEXT, 15))
    for py, value in ys:
        label = coord(value)
        texts.append(((MARGIN_LEFT - 6 - text_width(label, 15), MARGIN_TOP + py - 9), label, TEXT, 15))
    return draw_texts(canvas, texts)


def grid_picture(
    path: Path, box: tuple[float, float, float, float] | None, out: Path, max_side: int = MAX_SIDE
) -> Path:
    """Кадр или вырез с подписанной сеткой в долях кадра — по ней агент ставит точки полигонов.

    Args:
        path: Путь кадра.
        box: Окно в долях кадра или ``None`` для целого кадра.
        out: Куда записать JPEG.
        max_side: Длинная сторона окна, px.

    Returns:
        Путь записанной картинки.
    """
    view_box = box or WHOLE
    image, view = window(path, view_box, max_side)
    gridded = with_grid(image, view)
    x0, y0, x1, y1 = view_box
    step = grid_step(max(x1 - x0, y1 - y0)) / 1000
    header = strip(
        [
            f"{path.parent.name}/{path.name} — окно x {coord(x0)}…{coord(x1)}, y {coord(y0)}…{coord(y1)}, "
            f"шаг сетки {coord(step)}",
            "Координаты точек — доли всего кадра 0.000…1.000: x вправо, y вниз (как подписи сетки).",
        ],
        gridded.shape[1],
        18,
    )
    return save_jpeg(np.vstack([header, gridded]), out)
