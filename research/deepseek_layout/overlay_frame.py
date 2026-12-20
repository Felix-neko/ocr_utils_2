"""Поля отладочных оверлеев: шапка и легенда в белых полосах ВНЕ страницы.

Повторяет конвенции навыка ``draw-overlay`` (перенесённого из ``ocr_utils``):
- шапка и легенда НИКОГДА не рисуются поверх страницы или вырезки — только белыми полосами
  сверху и снизу (:func:`framed`, :func:`header_strip`, :func:`legend_strip`);
- образец в легенде смешивается с белой бумагой с тем же ``alpha``, что и разметка на странице
  (:func:`on_paper`), чтобы цвет в легенде в точности совпадал с цветом на странице;
- шрифт ``DejaVuSans.ttf`` через PIL (полная кириллица и типографика «—», «×», «°»);
- склейка панелей «было | стало» (:func:`side_by_side`) с добивкой белым полем снизу.

Цвета задаются в BGR (как в OpenCV и таблице палитры навыка ``draw-overlay``) и при отрисовке
в PIL переводятся в RGB.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import math

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

HEADER_SIZE = 20
LEGEND_SIZE = 16
LABEL_SIZE = 14
HEADER_ROW = 28
LEGEND_ROW = 24
PAD = 10
SAMPLE_WIDTH = 34
SAMPLE_GAP = 10
LEGEND_COLUMN_WIDTH = 360

COLOUR_TEXT_BGR: tuple[int, int, int] = (20, 20, 20)
PAPER_RGB: tuple[int, int, int] = (255, 255, 255)
SEPARATOR_RGB: tuple[int, int, int] = (210, 210, 210)


class SampleStyle(Enum):
    """Способ показа образца в легенде: сплошная линия, пунктир или полупрозрачная область."""

    LINE = "линия"
    DASHED = "пунктир"
    BOX = "область"
    THICK_LINE = "жирная_линия"


@dataclass(frozen=True)
class LegendEntry:
    """Строка легенды: русская подпись, цвет BGR, прозрачность на странице и стиль образца."""

    text: str
    colour: tuple[int, int, int]
    alpha: float = 1.0
    style: SampleStyle = SampleStyle.LINE
    outline_alpha: float = 1.0


@lru_cache(maxsize=16)
def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Загрузить DejaVuSans указанного кегля с кэшированием."""
    candidates = [FONT_BOLD_PATH, FONT_PATH] if bold else [FONT_PATH]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def bgr_to_rgb(colour: tuple[int, int, int]) -> tuple[int, int, int]:
    """Перевести цвет BGR (OpenCV / палитра draw-overlay) в RGB (PIL)."""
    return colour[2], colour[1], colour[0]


def on_paper(colour: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    """Цвет полупрозрачной разметки BGR, как он выглядит на белой бумаге.

    Образец в легенде смешивается с белым тем же коэффициентом ``alpha``, что и слой разметки
    на скане — иначе легенда показывает насыщенный тон, а на странице виден светлый оттенок.
    """
    b = round(alpha * colour[0] + (1.0 - alpha) * 255.0)
    g = round(alpha * colour[1] + (1.0 - alpha) * 255.0)
    r = round(alpha * colour[2] + (1.0 - alpha) * 255.0)
    return (max(0, min(255, b)), max(0, min(255, g)), max(0, min(255, r)))


def _wrap_text(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    """Перенести длинную строку по словам, чтобы текст шапки не обрезался справа."""
    if max_width <= 80 or font.getlength(text) <= max_width:
        return [text]
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if font.getlength(candidate) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]


def header_strip(lines: Sequence[str], width: int, *, font_size: int = HEADER_SIZE) -> Image.Image:
    """Белая шапка сверху с русским заголовком и счётчиками (вне области страницы)."""
    font_bold = load_font(font_size, bold=True)
    font_reg = load_font(max(13, font_size - 2), bold=False)
    max_text_w = max(100, width - 2 * PAD)

    wrapped: list[tuple[str, bool]] = []
    for idx, raw in enumerate(lines):
        is_title = idx == 0
        f = font_bold if is_title else font_reg
        for part in _wrap_text(raw, f, max_text_w):
            wrapped.append((part, is_title))

    row_h = max(HEADER_ROW, font_size + 8)
    total_h = PAD + row_h * max(1, len(wrapped)) + PAD // 2
    strip = Image.new("RGB", (width, total_h), PAPER_RGB)
    draw = ImageDraw.Draw(strip)
    text_rgb = bgr_to_rgb(COLOUR_TEXT_BGR)
    for idx, (text, is_title) in enumerate(wrapped):
        f = font_bold if is_title else font_reg
        y = PAD // 2 + row_h * idx
        draw.text((PAD, y), text, font=f, fill=text_rgb)
    # Тонкая линия отделения шапки от самого скана.
    draw.line([(0, total_h - 1), (width - 1, total_h - 1)], fill=SEPARATOR_RGB, width=1)
    return strip


def _draw_sample(draw: ImageDraw.ImageDraw, x: int, y: int, entry: LegendEntry, row_h: int) -> None:
    """Нарисовать образец строки легенды с тем же ``alpha`` на белой бумаге."""
    fill_rgb = bgr_to_rgb(on_paper(entry.colour, entry.alpha))
    outline_rgb = bgr_to_rgb(on_paper(entry.colour, entry.outline_alpha))
    middle = y + row_h // 2

    if entry.style is SampleStyle.BOX:
        draw.rectangle(
            (x, middle - 8, x + SAMPLE_WIDTH, middle + 8),
            fill=fill_rgb,
            outline=outline_rgb,
            width=2,
        )
    elif entry.style is SampleStyle.DASHED:
        for start in range(0, SAMPLE_WIDTH, 9):
            draw.line(
                (x + start, middle, x + min(start + 5, SAMPLE_WIDTH), middle),
                fill=fill_rgb,
                width=3,
            )
    elif entry.style is SampleStyle.THICK_LINE:
        draw.line((x, middle, x + SAMPLE_WIDTH, middle), fill=fill_rgb, width=5)
    else:
        draw.line((x, middle, x + SAMPLE_WIDTH, middle), fill=fill_rgb, width=3)


def legend_strip(
    entries: Sequence[LegendEntry],
    width: int,
    title: str | None = None,
    *,
    font_size: int = LEGEND_SIZE,
) -> Image.Image:
    """Белая полоса легенды снизу в несколько колонок (вне области страницы)."""
    if not entries and not title:
        return Image.new("RGB", (width, 0), PAPER_RGB)

    font = load_font(font_size)
    font_title = load_font(font_size, bold=True)
    row_h = max(LEGEND_ROW, font_size + 8)

    longest = max((font.getlength(entry.text) for entry in entries), default=0.0)
    column_need = max(LEGEND_COLUMN_WIDTH, math.ceil(longest) + SAMPLE_WIDTH + SAMPLE_GAP + 2 * PAD)
    columns = max(1, min(len(entries), (width - PAD) // max(1, column_need))) if entries else 1
    rows = (len(entries) + columns - 1) // columns if entries else 0
    top = row_h if title else 0
    total_h = PAD + top + row_h * rows + PAD // 2

    strip = Image.new("RGB", (width, total_h), PAPER_RGB)
    draw = ImageDraw.Draw(strip)
    draw.line([(0, 0), (width - 1, 0)], fill=SEPARATOR_RGB, width=1)
    text_rgb = bgr_to_rgb(COLOUR_TEXT_BGR)
    if title:
        draw.text((PAD, PAD // 2 + 2), title, font=font_title, fill=text_rgb)

    column_width = width // columns
    for index, entry in enumerate(entries):
        column, row = divmod(index, rows)
        x = PAD + column * column_width
        y = PAD // 2 + top + row * row_h
        _draw_sample(draw, x, y, entry, row_h)
        draw.text((x + SAMPLE_WIDTH + SAMPLE_GAP, y + 2), entry.text, font=font, fill=text_rgb)
    return strip


def vstack(strips: Sequence[Image.Image]) -> Image.Image:
    """Сложить полосы одинаковой ширины вертикально (добивая при необходимости белым справа)."""
    non_empty = [s.convert("RGB") for s in strips if s.height > 0]
    if not non_empty:
        return Image.new("RGB", (1, 1), PAPER_RGB)
    width = max(s.width for s in non_empty)
    height = sum(s.height for s in non_empty)
    out = Image.new("RGB", (width, height), PAPER_RGB)
    y = 0
    for strip in non_empty:
        out.paste(strip, (0, y))
        y += strip.height
    return out


def framed(
    canvas: Image.Image,
    header: Sequence[str],
    legend: Sequence[LegendEntry],
    legend_title: str | None = None,
    *,
    header_size: int = HEADER_SIZE,
    legend_size: int = LEGEND_SIZE,
) -> Image.Image:
    """Приклеить белую шапку сверху и белую легенду снизу — страница остаётся открытой целиком."""
    rgb = canvas.convert("RGB")
    parts: list[Image.Image] = []
    if header:
        parts.append(header_strip(header, rgb.width, font_size=header_size))
    parts.append(rgb)
    if legend or legend_title:
        parts.append(legend_strip(legend, rgb.width, title=legend_title, font_size=legend_size))
    return vstack(parts)


def side_by_side(
    panels: Sequence[Image.Image],
    *,
    gap: int = 12,
    header: Sequence[str] = (),
    legend: Sequence[LegendEntry] = (),
    legend_title: str | None = None,
) -> Image.Image:
    """Склеить несколько панелей «было | стало» горизонтально, добив белым полем снизу."""
    if not panels:
        return Image.new("RGB", (1, 1), PAPER_RGB)
    rgbs = [p.convert("RGB") for p in panels]
    total_w = sum(p.width for p in rgbs) + gap * (len(rgbs) - 1)
    max_h = max(p.height for p in rgbs)
    row = Image.new("RGB", (total_w, max_h), PAPER_RGB)
    draw = ImageDraw.Draw(row)
    x = 0
    for idx, panel in enumerate(rgbs):
        row.paste(panel, (x, 0))
        x += panel.width
        if idx + 1 < len(rgbs):
            sep_x = x + gap // 2
            draw.line([(sep_x, 0), (sep_x, max_h - 1)], fill=SEPARATOR_RGB, width=2)
            x += gap
    return framed(row, header=header, legend=legend, legend_title=legend_title)


def draw_dashed_segment(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    fill: tuple[int, int, int] | tuple[int, int, int, int],
    width: int = 3,
    dash_on: float = 9.0,
    dash_off: float = 6.0,
) -> None:
    """Нарисовать пунктирный отрезок от ``p0`` до ``p1`` равномерными штрихами."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    ux, uy = dx / length, dy / length
    period = dash_on + dash_off
    pos = 0.0
    while pos < length:
        end = min(pos + dash_on, length)
        draw.line(
            [
                (round(p0[0] + ux * pos), round(p0[1] + uy * pos)),
                (round(p0[0] + ux * end), round(p0[1] + uy * end)),
            ],
            fill=fill,
            width=width,
        )
        pos += period


def draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int] | tuple[int, int, int, int],
    width: int = 3,
    dash_on: float = 9.0,
    dash_off: float = 6.0,
) -> None:
    """Нарисовать пунктирный прямоугольник."""
    x0, y0, x1, y1 = rect
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for i in range(4):
        draw_dashed_segment(
            draw,
            corners[i],
            corners[(i + 1) % 4],
            fill=fill,
            width=width,
            dash_on=dash_on,
            dash_off=dash_off,
        )


def draw_label_badge(
    overlay: Image.Image,
    x: int,
    y: int,
    text: str,
    *,
    accent_bgr: tuple[int, int, int],
    font_size: int = LABEL_SIZE,
    bg_alpha: int = 205,
) -> None:
    """Компактная русская подпись тёмным текстом на полупрозрачной белой подложке с цветным штрихом."""
    draw = ImageDraw.Draw(overlay, "RGBA")
    font = load_font(font_size)
    tb = draw.textbbox((0, 0), text, font=font)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    pad_x, pad_y = 4, 2
    bar_w = 4

    w, h = overlay.size
    bx0 = max(2, min(x, w - tw - 2 * pad_x - bar_w - 4))
    by0 = max(2, min(y, h - th - 2 * pad_y - 4))
    bx1 = bx0 + bar_w + tw + 2 * pad_x
    by1 = by0 + th + 2 * pad_y

    draw.rectangle((bx0, by0, bx1, by1), fill=(255, 255, 255, bg_alpha), outline=(180, 180, 180, 220), width=1)
    ar, ag, ab = bgr_to_rgb(accent_bgr)
    draw.rectangle((bx0, by0, bx0 + bar_w, by1), fill=(ar, ag, ab, 240))
    tr, tg, tb_c = bgr_to_rgb(COLOUR_TEXT_BGR)
    draw.text((bx0 + bar_w + pad_x, by0 + pad_y - tb[1]), text, font=font, fill=(tr, tg, tb_c, 255))


__all__ = [
    "COLOUR_TEXT_BGR",
    "LegendEntry",
    "SampleStyle",
    "bgr_to_rgb",
    "draw_dashed_rect",
    "draw_dashed_segment",
    "draw_label_badge",
    "framed",
    "header_strip",
    "legend_strip",
    "load_font",
    "on_paper",
    "side_by_side",
    "vstack",
]
