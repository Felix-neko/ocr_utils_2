"""Вопрос модели по номерам: строки обведены и пронумерованы на вырезке, модель называет класс и не пишет координат."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from PIL import Image, ImageDraw
from research.deepseek_layout.ink_lines import InkLine, InkPage
from research.deepseek_layout.overlay_frame import load_font
from research.deepseek_layout.schema import ParseError, _extract_json_object
from research.deepseek_layout.support_veto import LineClass
from research.deepseek_layout.tiling import PreparedTile, TileBox, encode_tile_isotropic

# Вырезка: поле вокруг строк (мм бумаги), предел строк и площади. Потолок энкодера — около 1300×1300 px
# (https://api-docs.deepseek.com/guides/vision/), всё крупнее он ужимает сам.
CROP_PAD_MM = 9.0
MAX_MARKS = 22
MAX_PIXELS = 1_600_000
MAX_CROP_DPI = 300.0
MIN_CROP_DPI = 110.0
# Цвета обводок чередуются, чтобы соседние контуры не сливались.
MARK_COLOURS = ((214, 39, 40), (31, 119, 180), (44, 140, 44), (148, 80, 189), (200, 110, 0))


@dataclass(frozen=True)
class MarkedCrop:
    """Вырезка с номерами: картинка для отправки и соответствие «номер → индекс строки»."""

    tile: PreparedTile
    image: Image.Image
    numbers: dict[int, int]


def _union(boxes: Sequence[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def group_lines(lines: Sequence[InkLine], page: InkPage) -> list[list[InkLine]]:
    """Разложить строки по вырезкам: соседние вместе, пока вырезка помещается в потолок с нужной плотностью."""
    pad = page.px(CROP_PAD_MM)
    limit = MAX_PIXELS * (page.dpi / MIN_CROP_DPI) ** 2
    # Выгоднее один запрос на близкие строки, но разносить далёкие: иначе вырезка — снова вся страница.
    groups: list[list[InkLine]] = [[line] for line in sorted(lines, key=lambda item: (item.box[1], item.box[0]))]
    while True:
        best: tuple[float, int, int] | None = None
        for i in range(len(groups)):
            box_i = _union([line.box for line in groups[i]])
            for j in range(i + 1, len(groups)):
                if len(groups[i]) + len(groups[j]) > MAX_MARKS:
                    continue
                box_j = _union([line.box for line in groups[j]])
                both = _union([box_i, box_j])
                width, height = both[2] - both[0] + 2 * pad, both[3] - both[1] + 2 * pad
                if width * height > limit:
                    continue
                separate = sum((b[2] - b[0] + 2 * pad) * (b[3] - b[1] + 2 * pad) for b in (box_i, box_j))
                growth = width * height / separate
                if growth <= 1.6 and (best is None or growth < best[0]):
                    best = (growth, i, j)
        if best is None:
            return groups
        _, i, j = best
        groups[i] = groups[i] + groups[j]
        del groups[j]


def render_crop(image: Image.Image, page: InkPage, lines: Sequence[InkLine], index: int) -> MarkedCrop:
    """Вырезать строки из исходника, обвести и пронумеровать."""
    pad = page.px(CROP_PAD_MM)
    x0, y0, x1, y1 = _union([line.box for line in lines])
    left = max(0, math.floor((x0 - pad) / page.scale))
    top = max(0, math.floor((y0 - pad) / page.scale))
    right = min(image.width, math.ceil((x1 + pad) / page.scale))
    bottom = min(image.height, math.ceil((y1 + pad) / page.scale))
    crop = image.crop((left, top, right, bottom)).convert("RGB")
    src_dpi = page.dpi / page.scale
    scale = min(1.0, MAX_CROP_DPI / src_dpi, math.sqrt(MAX_PIXELS / (crop.width * crop.height)))
    crop = crop.resize(
        (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS
    )

    draw = ImageDraw.Draw(crop)
    font = load_font(17, bold=True)
    ordered = sorted(lines, key=lambda line: (round(line.box[1] / max(line.height, 1.0)), line.box[0]))
    numbers: dict[int, int] = {}
    tags: list[tuple[float, float, float, float]] = []
    for number, line in enumerate(ordered, start=1):
        numbers[number] = line.index
        colour = MARK_COLOURS[(number - 1) % len(MARK_COLOURS)]
        points = [((x / page.scale - left) * scale, (y / page.scale - top) * scale) for x, y in line.polygon]
        draw.line([*points, points[0]], fill=colour, width=2)
        text = str(number)
        width, height = font.getlength(text) + 6, 20.0
        start = min(points, key=lambda point: point[0])
        x = min(max(0.0, start[0] - width - 3), crop.width - width)
        y = min(max(0.0, start[1] - height / 2), crop.height - height)
        # Плашки соседних строк не должны закрывать друг друга: занятое место обходим влево, затем вниз.
        for _ in range(12):
            clash = next((t for t in tags if x < t[2] and x + width > t[0] and y < t[3] and y + height > t[1]), None)
            if clash is None:
                break
            x = clash[0] - width - 1 if clash[0] - width - 1 >= 0 else x
            y = y if x + width <= clash[0] else clash[3] + 1
        tags.append((x, y, x + width, y + height))
        draw.rectangle((x, y, x + width, y + height), fill=(255, 255, 255), outline=colour, width=1)
        draw.text((x + 3, y), text, fill=colour, font=font)
    box = TileBox(index=index, col=0, row=index, left=left, top=top, right=right, bottom=bottom)
    return MarkedCrop(encode_tile_isotropic(crop, box, scale=1.0, quality=90), crop, numbers)


def marked_crops(image: Image.Image, page: InkPage, lines: Sequence[InkLine]) -> list[MarkedCrop]:
    """Все вырезки страницы с номерами."""
    return [render_crop(image, page, group, index) for index, group in enumerate(group_lines(lines, page))]


def parse_marks(text: str, crop: MarkedCrop) -> dict[int, LineClass]:
    """Разобрать ответ: индекс строки → класс.

    Raises:
        ParseError: Нет поля ``lines`` или модель ответила меньше чем на 80 % номеров.
    """
    data, _ = _extract_json_object(text)
    rows: Any = data.get("lines")
    if not isinstance(rows, list):
        raise ParseError("в JSON отсутствует поле 'lines'")
    answers: dict[int, LineClass] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            number = int(row.get("n", 0))
            answer = LineClass(str(row.get("class", "")).strip().lower())
        except (TypeError, ValueError):
            continue
        if number in crop.numbers:
            answers[crop.numbers[number]] = answer
    if len(answers) < 0.8 * len(crop.numbers):
        raise ParseError(f"классы только для {len(answers)} строк из {len(crop.numbers)}")
    return answers
