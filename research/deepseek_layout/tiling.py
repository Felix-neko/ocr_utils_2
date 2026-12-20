"""Нарезка полос/разворотов на тайлы, обратная проекция координат 0..1000 и сшивка рамок на стыках.

Адаптировано из ``ocr_utils/external_ocr_services/tiling.py`` с поддержкой:
- явной сетки (``ncols x nrows``) или авто-сетки по ``max_src_tile_px``;
- цветного (RGB) и ч/б (``L``) кодирования JPEG для абляции цены и качества;
- точного перевода локальных координат тайла (0..1000) в глобальные координаты страницы (0..1000);
- сшивки перекрывающихся рамок (per-tile mode -> единый список регионов страницы).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_MAX_MODEL_TILE = 1600
DEFAULT_MAX_DOWNSCALE = 2.0
DEFAULT_QUALITY = 85
TILE_OVERLAP = 0.12
DEFAULT_LAYOUT_TARGET_DPI = 125.0
DEFAULT_MAX_MODEL_PIXELS = 1_640_000
DEFAULT_OVERLAP_MM = 18.0
DEFAULT_MIN_TAIL_PX = 420
DEFAULT_GRID_STEP_PX = 100

# Стандартные физические форматы бумаги (ширина, высота) в мм — для расчёта DPI кадров без EXIF.
PAPER_SIZES_MM: dict[str, tuple[float, float]] = {
    "a3": (297.0, 420.0),
    "a3_spread": (594.0, 420.0),
    "a4": (210.0, 297.0),
    "mts_page": (145.0, 215.0),
    "mts_spread": (290.0, 215.0),
    "eg_page": (297.0, 420.0),
    "eg_spread": (594.0, 420.0),
}


@dataclass(frozen=True)
class DpiTilingPolicy:
    """Политика DPI-ориентированной нарезки неквадратных тайлов переменного размера.

    Тайлы масштабируются единым изотропным коэффициентом ``scale = min(1.0, target_dpi / src_dpi)``
    без искажения пропорций. Последний тайл по X/Y может быть меньше основного окна, но не тоньше
    ``min_tail_px`` (защита от вырожденных узких полос).
    """

    target_dpi: float = DEFAULT_LAYOUT_TARGET_DPI
    max_model_pixels: int = DEFAULT_MAX_MODEL_PIXELS
    max_model_side: int = DEFAULT_MAX_MODEL_TILE
    overlap_mm: float = DEFAULT_OVERLAP_MM
    min_tail_px: int = DEFAULT_MIN_TAIL_PX
    max_tile_aspect: float = 2.8


@dataclass(frozen=True)
class DpiGridPlan:
    """Результат планирования DPI-сетки для конкретного изображения."""

    boxes: list[TileBox]
    ncols: int
    nrows: int
    src_dpi: float
    effective_dpi: float
    scale: float
    model_width: int
    model_height: int


@dataclass(frozen=True)
class TileBox:
    """Один тайл в пикселях исходного изображения."""

    index: int
    col: int
    row: int
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class PreparedTile:
    """Готовый к отправке тайл (JPEG-байты, итоговые размеры и место в сетке)."""

    data: bytes
    width: int
    height: int
    box: TileBox
    grayscale: bool
    mime: str = "image/jpeg"

    def data_url(self) -> str:
        b64 = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime};base64,{b64}"


def load_image(path: Path) -> Image.Image:
    """Загрузить изображение с диска с учётом EXIF-ориентации."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img.load()
    return img.convert("RGB")


def make_grid(
    width: int,
    height: int,
    ncols: int,
    nrows: int,
    overlap: float = TILE_OVERLAP,
) -> list[TileBox]:
    """Построить сетку ``ncols x nrows`` в порядке чтения (по столбцам, сверху вниз)."""
    if ncols < 1 or nrows < 1:
        raise ValueError("ncols и nrows должны быть >= 1")
    margin_x = int(width * overlap / 2) if ncols > 1 else 0
    margin_y = int(height * overlap / 2) if nrows > 1 else 0
    boxes: list[TileBox] = []
    idx = 0
    for col in range(ncols):
        left = max(0, int(col * width / ncols) - margin_x)
        right = min(width, int((col + 1) * width / ncols) + margin_x)
        for row in range(nrows):
            top = max(0, int(row * height / nrows) - margin_y)
            bottom = min(height, int((row + 1) * height / nrows) + margin_y)
            boxes.append(TileBox(index=idx, col=col, row=row, left=left, top=top, right=right, bottom=bottom))
            idx += 1
    return boxes


def auto_grid_shape(
    width: int,
    height: int,
    max_src_tile_px: int | None = None,
    *,
    max_model_tile: int = DEFAULT_MAX_MODEL_TILE,
    max_downscale: float = DEFAULT_MAX_DOWNSCALE,
) -> tuple[int, int]:
    """Выбрать число ``(столбцов, строк)`` сетки динамически по размеру изображения ``(width, height)``.

    Никаких жёстких таблиц по типу документа: сетка определяется исключительно геометрией входа.
    Если ``max_src_tile_px`` не задан явно, шаг сетки вычисляется как
    ``round(max_model_tile * max_downscale)`` (по умолчанию ``1600 * 2.0 = 3200 px``), чтобы
    ни один тайл не ужимался сильнее ~2× относительно потолка визуального энкодера (1024 токена).

    Args:
        width: Ширина входного изображения, px.
        height: Высота входного изображения, px.
        max_src_tile_px: Явный максимальный шаг тайла в пикселях исходника (перекрывает
            расчёт через ``max_model_tile * max_downscale``; удобно, когда шаг задан в мм × DPI).
        max_model_tile: Целевая длинная сторона тайла для модели, px.
        max_downscale: Максимально допустимый коэффициент сжатия исходника до ``max_model_tile``.

    Returns:
        Кортеж ``(ncols, nrows)``, каждое значение >= 1.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Размеры изображения должны быть > 0, получено {width}x{height}")
    if max_src_tile_px is None:
        if max_model_tile <= 0:
            raise ValueError("max_model_tile должен быть > 0")
        if max_downscale <= 0:
            raise ValueError("max_downscale должен быть > 0")
        step = max(1, round(max_model_tile * max_downscale))
    else:
        if max_src_tile_px <= 0:
            raise ValueError("max_src_tile_px должен быть > 0")
        step = max_src_tile_px
    return max(1, math.ceil(width / step)), max(1, math.ceil(height / step))


def encode_tile(
    image: Image.Image,
    box: TileBox,
    max_model_tile: int = DEFAULT_MAX_MODEL_TILE,
    quality: int = DEFAULT_QUALITY,
    grayscale: bool = False,
) -> PreparedTile:
    """Уменьшить (только вниз) и сжать тайл в JPEG (цветной или ч/б)."""
    work = ImageOps.grayscale(image) if grayscale else image.convert("RGB")
    scale = max_model_tile / max(work.size)
    if scale < 1.0:
        new_w = max(1, round(work.width * scale))
        new_h = max(1, round(work.height * scale))
        work = work.resize((new_w, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=quality, optimize=True)
    return PreparedTile(
        data=buf.getvalue(),
        width=work.width,
        height=work.height,
        box=box,
        grayscale=grayscale,
    )


def prepare_tiles(
    image: Image.Image,
    ncols: int | None = None,
    nrows: int | None = None,
    max_model_tile: int = DEFAULT_MAX_MODEL_TILE,
    quality: int = DEFAULT_QUALITY,
    grayscale: bool = False,
    overlap: float = TILE_OVERLAP,
    *,
    max_src_tile_px: int | None = None,
    max_downscale: float = DEFAULT_MAX_DOWNSCALE,
) -> list[PreparedTile]:
    """Нарезать изображение на тайлы и закодировать каждый в JPEG.

    Если ``ncols`` или ``nrows`` не заданы (``None``), сетка подбирается автоматически по размеру
    ``(image.width, image.height)`` через :func:`auto_grid_shape`.
    """
    if ncols is None or nrows is None:
        auto_cols, auto_rows = auto_grid_shape(
            image.width,
            image.height,
            max_src_tile_px=max_src_tile_px,
            max_model_tile=max_model_tile,
            max_downscale=max_downscale,
        )
        ncols = auto_cols if ncols is None else ncols
        nrows = auto_rows if nrows is None else nrows
    boxes = make_grid(image.width, image.height, ncols=ncols, nrows=nrows, overlap=overlap)
    if len(boxes) == 1:
        return [encode_tile(image, boxes[0], max_model_tile=max_model_tile, quality=quality, grayscale=grayscale)]
    result: list[PreparedTile] = []
    for box in boxes:
        crop = image.crop((box.left, box.top, box.right, box.bottom))
        result.append(encode_tile(crop, box, max_model_tile=max_model_tile, quality=quality, grayscale=grayscale))
    return result


def resolve_src_dpi(
    image: Image.Image,
    *,
    src_dpi: float | None = None,
    page_size_mm: tuple[float, float] | None = None,
    default_dpi: float | None = None,
) -> float:
    """Определить исходный DPI изображения по строгой цепочке без молчаливых догадок.

    Приоритет:
    1. Явно переданный ``src_dpi``;
    2. Расчёт по физическому формату листа ``page_size_mm`` (автоматически ориентируется под
       портретную или альбомную ориентацию изображения);
    3. Тег ``dpi`` из метаданных файла (если ``>= 72``);
    4. Явный ``default_dpi``; иначе ``ValueError``.
    """
    if src_dpi is not None:
        if src_dpi <= 0:
            raise ValueError(f"src_dpi должен быть > 0, получено {src_dpi}")
        return float(src_dpi)

    if page_size_mm is not None:
        mm_a, mm_b = float(page_size_mm[0]), float(page_size_mm[1])
        if mm_a <= 0 or mm_b <= 0:
            raise ValueError(f"page_size_mm должны быть > 0, получено {page_size_mm}")
        # Согласуем короткую/длинную сторону формата с реальной ориентацией кадра.
        short_mm, long_mm = (mm_a, mm_b) if mm_a <= mm_b else (mm_b, mm_a)
        if image.width <= image.height:
            mm_w, mm_h = short_mm, long_mm
        else:
            mm_w, mm_h = long_mm, short_mm
        dpi_w = image.width / (mm_w / 25.4)
        dpi_h = image.height / (mm_h / 25.4)
        return 0.5 * (dpi_w + dpi_h)

    tag = image.info.get("dpi")
    if tag and isinstance(tag, (tuple, list)) and len(tag) >= 1:
        try:
            val = float(tag[0])
        except (TypeError, ValueError):
            val = 0.0
        if val >= 72.0:
            return val

    if default_dpi is not None:
        if default_dpi <= 0:
            raise ValueError(f"default_dpi должен быть > 0, получено {default_dpi}")
        return float(default_dpi)

    raise ValueError(
        "Failed to resolve source DPI (исходный DPI): no EXIF/PNG dpi tag and none of "
        "src_dpi, page_size_mm, or default_dpi provided"
    )


def _split_axis_variable(length: float, window: float, overlap: float, min_tail: float) -> list[tuple[float, float]]:
    """Разбить ось длины ``length`` окном ``window`` с перекрытием ``overlap`` и переменным хвостом.

    Последний отрезок может быть короче ``window``, но защищён от вырожденного тонкого остатка:
    - крошечный остаток (<= 12% окна) вбирается в предыдущий отрезок;
    - остаток меньше ``min_tail`` расширяется внутрь страницы до ``min_tail`` (чуть больший нахлёст).
    """
    if length <= window * 1.001:
        return [(0.0, length)]
    step_advance = window - overlap
    if step_advance <= 1.0:
        raise ValueError("Перекрытие не может быть больше или равно окну тайла")

    segs: list[tuple[float, float]] = []
    pos = 0.0
    while True:
        end = min(length, pos + window)
        rem = length - end
        if 0.0 < rem <= 0.12 * window:
            # Крошечный остаток вбираем в текущий тайл, чтобы не плодить лишний вызов API.
            segs.append((pos, length))
            break
        segs.append((pos, end))
        if end >= length - 1e-6:
            break
        nxt = end - overlap
        if length - nxt < min_tail:
            tail_start = max(0.0, length - min_tail)
            segs.append((tail_start, length))
            break
        pos = nxt
    return segs


def plan_dpi_grid(
    width: int,
    height: int,
    src_dpi: float,
    policy: DpiTilingPolicy | None = None,
) -> DpiGridPlan:
    """Построить план неквадратной DPI-нарезки переменного размера без искажения пропорций.

    Масштаб ``scale = min(1.0, policy.target_dpi / src_dpi)`` един для обеих осей и всех тайлов.
    Окно тайла подбирается в пределах ``policy.max_model_pixels`` (~1024 виз. токена) и
    ``policy.max_model_side`` так, чтобы минимизировать число тайлов без вырожденных полос.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Размеры изображения должны быть > 0, получено {width}x{height}")
    if src_dpi <= 0:
        raise ValueError(f"src_dpi должен быть > 0, получено {src_dpi}")

    pol = policy or DpiTilingPolicy()
    scale = min(1.0, pol.target_dpi / src_dpi)
    eff_dpi = src_dpi * scale
    model_w = max(1.0, width * scale)
    model_h = max(1.0, height * scale)
    ov_px = pol.overlap_mm / 25.4 * eff_dpi

    # Если вся страница целиком укладывается в один тайл при заданном DPI — резать не нужно.
    if model_w * model_h <= pol.max_model_pixels * 1.05 and max(model_w, model_h) <= pol.max_model_side * 1.05:
        box = TileBox(index=0, col=0, row=0, left=0, top=0, right=width, bottom=height)
        return DpiGridPlan(
            boxes=[box],
            ncols=1,
            nrows=1,
            src_dpi=src_dpi,
            effective_dpi=eff_dpi,
            scale=scale,
            model_width=round(model_w),
            model_height=round(model_h),
        )

    candidates: list[tuple[float, float]] = []
    # Вариант 1: уместить всю ширину без горизонтальных швов (1×N), если высота окна адекватна.
    if model_w <= pol.max_model_side:
        th = min(float(pol.max_model_side), pol.max_model_pixels / model_w)
        if th > ov_px + 200.0:
            candidates.append((model_w, th))
    # Вариант 2: уместить всю высоту без вертикальных швов (M×1), если ширина окна адекватна.
    if model_h <= pol.max_model_side:
        tw = min(float(pol.max_model_side), pol.max_model_pixels / model_h)
        if tw > ov_px + 200.0:
            candidates.append((tw, model_h))
    # Вариант 3: семейство неквадратных окон (от портретных до альбомных) в бюджете max_model_pixels.
    for ratio in (0.65, 0.75, 0.85, 1.0, 1.18, 1.33, 1.54):
        tw = min(float(pol.max_model_side), math.sqrt(pol.max_model_pixels * ratio))
        th = min(float(pol.max_model_side), pol.max_model_pixels / tw)
        if tw > ov_px + 200.0 and th > ov_px + 200.0:
            candidates.append((tw, th))

    best: tuple[tuple[int, int, float, float], list[tuple[float, float]], list[tuple[float, float]]] | None = None
    for tw, th in candidates:
        xs = _split_axis_variable(model_w, tw, ov_px, min(float(pol.min_tail_px), tw))
        ys = _split_axis_variable(model_h, th, ov_px, min(float(pol.min_tail_px), th))
        ntiles = len(xs) * len(ys)
        worst_ar = max(
            max((x1 - x0) / max(1.0, y1 - y0), (y1 - y0) / max(1.0, x1 - x0)) for x0, x1 in xs for y0, y1 in ys
        )
        bad_ar = 1 if worst_ar > pol.max_tile_aspect else 0
        total_area = sum((x1 - x0) * (y1 - y0) for x0, x1 in xs for y0, y1 in ys)
        score = (ntiles, bad_ar, round(total_area / 1000.0, 1), worst_ar)
        if best is None or score < best[0]:
            best = (score, xs, ys)

    assert best is not None
    _, best_xs, best_ys = best

    # Переводим модельные отрезки обратно в целочисленные пиксели исходного изображения.
    boxes: list[TileBox] = []
    idx = 0
    for col, (mx0, mx1) in enumerate(best_xs):
        left = max(0, min(width - 1, round(mx0 / scale)))
        right = max(left + 1, min(width, round(mx1 / scale)))
        for row, (my0, my1) in enumerate(best_ys):
            top = max(0, min(height - 1, round(my0 / scale)))
            bottom = max(top + 1, min(height, round(my1 / scale)))
            boxes.append(TileBox(index=idx, col=col, row=row, left=left, top=top, right=right, bottom=bottom))
            idx += 1

    return DpiGridPlan(
        boxes=boxes,
        ncols=len(best_xs),
        nrows=len(best_ys),
        src_dpi=src_dpi,
        effective_dpi=eff_dpi,
        scale=scale,
        model_width=round(model_w),
        model_height=round(model_h),
    )


def draw_pixel_grid(
    image: Image.Image,
    *,
    step_px: int = DEFAULT_GRID_STEP_PX,
    major_px: int = 500,
) -> Image.Image:
    """Нанести поверх тайла квадратную пиксельную координатную сетку с шагом ``step_px`` (100 px).

    Каждая клетка сетки — точный квадрат ``100×100 px`` независимо от соотношения сторон тайла.
    """
    if step_px <= 0:
        raise ValueError("step_px должен быть > 0")
    base = image.convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13
        )
    except OSError:
        font = ImageFont.load_default()

    for x in range(step_px, w, step_px):
        is_major = major_px > 0 and x % major_px == 0
        colour = (220, 40, 40, 155) if is_major else (30, 110, 220, 110)
        draw.line([(x, 0), (x, h)], fill=colour, width=2 if is_major else 1)
        lbl = str(x)
        tb = draw.textbbox((0, 0), lbl, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        lx = max(2, min(w - tw - 4, x - tw // 2))
        draw.rectangle([lx - 2, 1, lx + tw + 2, th + 5], fill=(255, 255, 255, 225))
        draw.text((lx, 2 - tb[1]), lbl, fill=(195, 25, 25, 255), font=font)
        draw.rectangle([lx - 2, h - th - 6, lx + tw + 2, h - 1], fill=(255, 255, 255, 225))
        draw.text((lx, h - th - 5 - tb[1]), lbl, fill=(195, 25, 25, 255), font=font)

    for y in range(step_px, h, step_px):
        is_major = major_px > 0 and y % major_px == 0
        colour = (220, 40, 40, 155) if is_major else (30, 110, 220, 110)
        draw.line([(0, y), (w, y)], fill=colour, width=2 if is_major else 1)
        lbl = str(y)
        tb = draw.textbbox((0, 0), lbl, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ly = max(2, min(h - th - 4, y - th // 2))
        draw.rectangle([1, ly - 1, tw + 5, ly + th + 3], fill=(255, 255, 255, 225))
        draw.text((3, ly - tb[1]), lbl, fill=(195, 25, 25, 255), font=font)
        draw.rectangle([w - tw - 6, ly - 1, w - 1, ly + th + 3], fill=(255, 255, 255, 225))
        draw.text((w - tw - 4, ly - tb[1]), lbl, fill=(195, 25, 25, 255), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def encode_tile_isotropic(
    image: Image.Image,
    box: TileBox,
    *,
    scale: float,
    quality: int = DEFAULT_QUALITY,
    grayscale: bool = False,
    with_pixel_grid: bool = False,
    grid_step_px: int = DEFAULT_GRID_STEP_PX,
) -> PreparedTile:
    """Сжать тайл строго с единым коэффициентом ``scale`` (без искажения пропорций) и закодировать JPEG."""
    if scale <= 0:
        raise ValueError(f"scale должен быть > 0, получено {scale}")
    work = ImageOps.grayscale(image) if grayscale else image.convert("RGB")
    eff_scale = min(1.0, scale)
    if eff_scale < 0.999:
        new_w = max(1, round(work.width * eff_scale))
        new_h = max(1, round(work.height * eff_scale))
        work = work.resize((new_w, new_h), Image.Resampling.LANCZOS)
    if with_pixel_grid:
        work = draw_pixel_grid(work, step_px=grid_step_px)
        if grayscale:
            work = ImageOps.grayscale(work)
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=quality, optimize=True)
    return PreparedTile(
        data=buf.getvalue(),
        width=work.width,
        height=work.height,
        box=box,
        grayscale=grayscale,
    )


def prepare_tiles_by_dpi(
    image: Image.Image,
    *,
    src_dpi: float | None = None,
    page_size_mm: tuple[float, float] | None = None,
    default_dpi: float | None = None,
    policy: DpiTilingPolicy | None = None,
    quality: int = DEFAULT_QUALITY,
    grayscale: bool = False,
    with_pixel_grid: bool = False,
    grid_step_px: int = DEFAULT_GRID_STEP_PX,
) -> tuple[list[PreparedTile], DpiGridPlan]:
    """Нарезать изображение по DPI-политике (неквадратные тайлы переменного размера без искажения пропорций)."""
    dpi = resolve_src_dpi(image, src_dpi=src_dpi, page_size_mm=page_size_mm, default_dpi=default_dpi)
    plan = plan_dpi_grid(image.width, image.height, dpi, policy=policy)
    tiles: list[PreparedTile] = []
    for box in plan.boxes:
        crop = (
            image
            if (box.left == 0 and box.top == 0 and box.right == image.width and box.bottom == image.height)
            else image.crop((box.left, box.top, box.right, box.bottom))
        )
        tiles.append(
            encode_tile_isotropic(
                crop,
                box,
                scale=plan.scale,
                quality=quality,
                grayscale=grayscale,
                with_pixel_grid=with_pixel_grid,
                grid_step_px=grid_step_px,
            )
        )
    return tiles, plan


def project_quad_to_page(
    local_quad: list[list[int]],
    tile_box: TileBox,
    page_w: int,
    page_h: int,
) -> list[list[int]]:
    """Перевести локальный 4-угольник тайла (0..1000) в глобальные координаты страницы (0..1000)."""
    out: list[list[int]] = []
    for x, y in local_quad:
        px = tile_box.left + (x / 1000.0) * tile_box.width
        py = tile_box.top + (y / 1000.0) * tile_box.height
        gx = max(0, min(1000, round(px * 1000.0 / page_w)))
        gy = max(0, min(1000, round(py * 1000.0 / page_h)))
        out.append([gx, gy])
    return out


def project_box_to_page(
    local_bbox: tuple[int, int, int, int],
    tile_box: TileBox,
    page_w: int,
    page_h: int,
) -> tuple[int, int, int, int]:
    """Перевести локальный bbox тайла (0..1000) в глобальные координаты страницы (0..1000)."""
    lx0, ly0, lx1, ly1 = local_bbox
    px0 = tile_box.left + (lx0 / 1000.0) * tile_box.width
    py0 = tile_box.top + (ly0 / 1000.0) * tile_box.height
    px1 = tile_box.left + (lx1 / 1000.0) * tile_box.width
    py1 = tile_box.top + (ly1 / 1000.0) * tile_box.height

    gx0 = max(0, min(1000, round(px0 * 1000.0 / page_w)))
    gy0 = max(0, min(1000, round(py0 * 1000.0 / page_h)))
    gx1 = max(0, min(1000, round(px1 * 1000.0 / page_w)))
    gy1 = max(0, min(1000, round(py1 * 1000.0 / page_h)))
    return (min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1))


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """IoU двух рамок ``(x0, y0, x1, y1)``."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def box_containment(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    """Доля площади ``inner``, попавшая внутрь ``outer``."""
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area = max(0, inner[2] - inner[0]) * max(0, inner[3] - inner[1])
    return inter / area if area > 0 else 0.0


def _touches_tile_cut(
    local_bbox: tuple[int, int, int, int],
    tile_box: TileBox,
    page_w: int,
    page_h: int,
    tol: int = 25,
) -> set[str]:
    """Какие стороны локального bbox касаются внутреннего разреза тайла (а не края всей страницы)."""
    sides: set[str] = set()
    lx0, ly0, lx1, ly1 = local_bbox
    if tile_box.left > 0 and lx0 <= tol:
        sides.add("left")
    if tile_box.right < page_w and lx1 >= 1000 - tol:
        sides.add("right")
    if tile_box.top > 0 and ly0 <= tol:
        sides.add("top")
    if tile_box.bottom < page_h and ly1 >= 1000 - tol:
        sides.add("bottom")
    return sides


def merge_tile_regions(
    projected: list[dict[str, Any]],
    iou_threshold: float = 0.25,
    contain_threshold: float = 0.65,
) -> list[dict[str, Any]]:
    """Сшить однотипные регионы, попавшие в перекрытие соседних тайлов или разрезанные стыком.

    Для ``crisp_edges`` отсекаются искусственные стороны, попавшие прямо на разрез тайла, а при слиянии
    берётся объединение валидных чётких сторон (и консервативное ``usable_as_support``).
    """
    if not projected:
        return []

    clusters: list[list[dict[str, Any]]] = []
    for reg in projected:
        r_type = reg["type"]
        r_box = tuple(reg["bbox"])
        merged = False
        for cluster in clusters:
            if cluster[0]["type"] != r_type:
                continue
            for member in cluster:
                m_box = tuple(member["bbox"])
                if (
                    box_iou(r_box, m_box) >= iou_threshold
                    or box_containment(r_box, m_box) >= contain_threshold
                    or box_containment(m_box, r_box) >= contain_threshold
                ):
                    cluster.append(reg)
                    merged = True
                    break
            if merged:
                break
        if not merged:
            clusters.append([reg])

    result: list[dict[str, Any]] = []
    for cluster in clusters:
        xs0 = [c["bbox"][0] for c in cluster]
        ys0 = [c["bbox"][1] for c in cluster]
        xs1 = [c["bbox"][2] for c in cluster]
        ys1 = [c["bbox"][3] for c in cluster]
        union_box = [min(xs0), min(ys0), max(xs1), max(ys1)]

        # Собираем валидные crisp_edges (исключая края, обрезанные стыком тайла).
        valid_edges: set[str] = set()
        for item in cluster:
            cut_sides = set(item.get("_cut_sides", ()))
            for edge in item.get("crisp_edges", []):
                if edge not in cut_sides:
                    valid_edges.add(edge)

        ordered_edges = [e for e in ("top", "right", "bottom", "left") if e in valid_edges]
        # Консервативно для опор: если хоть один тайл пометил объект непригодным — считаем непригодным.
        usable = all(bool(item.get("usable_as_support", False)) for item in cluster)
        subtypes = [str(item.get("subtype") or "") for item in cluster if item.get("subtype")]
        snippets = [str(item.get("text_snippet") or "") for item in cluster if item.get("text_snippet")]
        notes = [str(item.get("notes") or "") for item in cluster if item.get("notes")]
        quads = [item["quad"] for item in cluster if item.get("quad") and not item.get("_cut_sides")]
        if not quads:
            quads = [item["quad"] for item in cluster if item.get("quad")]

        merged_item: dict[str, Any] = {
            "type": cluster[0]["type"],
            "bbox": union_box,
            "subtype": subtypes[0] if subtypes else "",
            "usable_as_support": usable,
            "crisp_edges": ordered_edges,
            "text_snippet": max(snippets, key=len) if snippets else "",
            "notes": "; ".join(dict.fromkeys(notes)),
        }
        if quads:
            # Берём самый крупный неразрезанный полигон quad из кластера.
            merged_item["quad"] = max(
                quads,
                key=lambda q: (
                    (max(p[0] for p in q) - min(p[0] for p in q)) * (max(p[1] for p in q) - min(p[1] for p in q))
                ),
            )
        result.append(merged_item)
    return result


def tag_cut_sides(
    region: dict[str, Any],
    local_bbox: tuple[int, int, int, int],
    tile_box: TileBox,
    page_w: int,
    page_h: int,
) -> dict[str, Any]:
    """Прикрепить служебную метку ``_cut_sides`` перед сшивкой ``merge_tile_regions``."""
    return {
        **region,
        "_cut_sides": sorted(_touches_tile_cut(local_bbox, tile_box, page_w, page_h)),
    }
