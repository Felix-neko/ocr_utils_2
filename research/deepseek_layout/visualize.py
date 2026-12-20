"""Отрисовка оверлеев найденных регионов (классы, чёткие рёбра, опасный Word Art) и сравнительных листов."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from research.deepseek_layout.tiling import load_image

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "photo": (0, 150, 255),  # синий
    "line_art": (160, 60, 220),  # фиолетовый
    "chart": (0, 180, 140),  # бирюзовый
    "table": (230, 140, 0),  # оранжевый
    "text_block": (70, 175, 70),  # зелёный
    "word_art": (235, 25, 45),  # ярко-красный
    "non_orthogonal_line": (220, 0, 140),  # малиновый
}


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int, int],
    width: int = 2,
    dash: int = 10,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    dist = max(1, int((dx * dx + dy * dy) ** 0.5))
    steps = max(1, dist // (dash * 2))
    for i in range(steps + 1):
        t0 = (2 * i * dash) / dist
        t1 = min(1.0, ((2 * i + 1) * dash) / dist)
        if t0 >= 1.0:
            break
        sx = round(x0 + dx * t0)
        sy = round(y0 + dy * t0)
        ex = round(x0 + dx * t1)
        ey = round(y0 + dy * t1)
        draw.line([(sx, sy), (ex, ey)], fill=color, width=width)


def render_overlay(
    image_path: Path,
    regions: list[dict[str, Any]],
    *,
    title: str = "",
    max_long_side: int = 1400,
) -> Image.Image:
    """Нарисовать цветные рамки регионов, чёткие рёбра и легенду поверх страницы."""
    img = load_image(image_path)
    scale = min(1.0, max_long_side / max(img.size))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)

    w, h = img.size
    header_h = 46
    base = Image.new("RGBA", (w, h + header_h), (30, 30, 38, 255))
    base.paste(img.convert("RGBA"), (0, header_h))

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_hdr = _font(18)
    font_lbl = _font(14)

    # Шапка и краткая легенда
    draw.text((10, 6), title or image_path.stem, fill=(255, 255, 255, 255), font=font_hdr)
    lx = 10
    for cls_name, rgb in CLASS_COLORS.items():
        draw.rectangle([lx, 28, lx + 12, 40], fill=(*rgb, 230))
        draw.text((lx + 16, 26), cls_name, fill=(230, 230, 230, 255), font=_font(12))
        lx += 16 + len(cls_name) * 7 + 14

    # Порядок отрисовки: сначала text_block, потом таблицы/фото/графика, сверху — опасные word_art/кривые линии.
    priority = {
        "text_block": 0,
        "table": 1,
        "photo": 2,
        "line_art": 3,
        "chart": 4,
        "non_orthogonal_line": 5,
        "word_art": 6,
    }
    ordered = sorted(regions, key=lambda r: priority.get(str(r.get("type")), 3))

    for reg in ordered:
        r_type = str(reg.get("type", "unknown"))
        rgb = CLASS_COLORS.get(r_type, (120, 120, 120))
        bbox = reg.get("bbox") or [0, 0, 0, 0]
        x0 = round(bbox[0] * w / 1000.0)
        y0 = header_h + round(bbox[1] * h / 1000.0)
        x1 = round(bbox[2] * w / 1000.0)
        y1 = header_h + round(bbox[3] * h / 1000.0)

        alpha = 55 if r_type in ("word_art", "non_orthogonal_line") else 24 if r_type == "text_block" else 36
        draw.rectangle([x0, y0, x1, y1], fill=(*rgb, alpha))

        crisp = set(reg.get("crisp_edges") or [])
        edge_segments = {
            "top": ((x0, y0), (x1, y0)),
            "right": ((x1, y0), (x1, y1)),
            "bottom": ((x0, y1), (x1, y1)),
            "left": ((x0, y0), (x0, y1)),
        }
        if r_type in ("photo", "line_art", "chart"):
            for side, (p0, p1) in edge_segments.items():
                if side in crisp:
                    draw.line([p0, p1], fill=(*rgb, 255), width=5)
                else:
                    _draw_dashed_line(draw, p0, p1, (*rgb, 210), width=2, dash=8)
        elif r_type in ("word_art", "non_orthogonal_line"):
            draw.rectangle([x0, y0, x1, y1], outline=(*rgb, 255), width=4)
            # Диагональная перечёркивающая линия — визуальный маркер «НЕ использовать как опору».
            draw.line([(x0, y0), (x1, y1)], fill=(*rgb, 150), width=2)
        else:
            line_w = 2 if r_type == "text_block" else 3
            draw.rectangle([x0, y0, x1, y1], outline=(*rgb, 230), width=line_w)

        # Короткая подпись на плашке
        sub = str(reg.get("subtype") or "")
        edges_tag = (
            f" [{''.join(e[0].upper() for e in ('top', 'right', 'bottom', 'left') if e in crisp)}]" if crisp else ""
        )
        label = f"{r_type}{':' + sub if sub else ''}{edges_tag}"
        tb = draw.textbbox((x0 + 3, y0 + 2), label, font=font_lbl)
        draw.rectangle([tb[0] - 2, tb[1] - 1, tb[2] + 3, tb[3] + 2], fill=(*rgb, 215))
        draw.text((x0 + 3, y0 + 2), label, fill=(255, 255, 255, 255), font=font_lbl)

    return Image.alpha_composite(base, overlay).convert("RGB")


def save_overlay_sheet(
    panels: list[Image.Image],
    out_path: Path,
    cols: int = 2,
    cell_w: int = 920,
    cell_h: int = 920,
) -> Path:
    """Собрать несколько готовых оверлеев на один контактный лист."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = max(1, (len(panels) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (235, 235, 235))
    for i, panel in enumerate(panels):
        r, c = divmod(i, cols)
        scale = min((cell_w - 16) / panel.width, (cell_h - 16) / panel.height)
        nw = max(1, round(panel.width * scale))
        nh = max(1, round(panel.height * scale))
        resized = panel.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = c * cell_w + (cell_w - nw) // 2
        oy = r * cell_h + (cell_h - nh) // 2
        sheet.paste(resized, (ox, oy))
    sheet.save(out_path, format="JPEG", quality=88)
    return out_path
