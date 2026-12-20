"""Анализ резкости фотографий по пресету dom-si."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ocr_utils_2._review import Array
from ocr_utils_2.defocus_detection.dom import tile_sharpness
from ocr_utils_2.defocus_detection.tiles import detail_rms_map, make_grid, printed_mask
from ocr_utils_2.defocus_detection.zonal import ZonalResult, zonal_defocus

# Калибровка «Социалистической индустрии». Нижние границы строгие.
LEVELS = (
    (2.92, "defocus_heavy", "тяжёлый расфокус"),
    (2.96, "defocus_medium", "средний расфокус"),
    (3.00, "defocus_light", "лёгкий расфокус"),
    (3.04, "defocus_ultralight", "ультралёгкий расфокус"),
)
TITLES = {tag: title for _, tag, title in LEVELS}


@dataclass(frozen=True)
class FocusResult:
    """Резкость кадра и расположение размытия, либо ошибка чтения."""

    path: Path
    score: float = math.nan
    zonal: ZonalResult | None = None
    n_printed: int = 0
    n_tiles: int = 0
    width: int = 0
    height: int = 0
    error: str = ""

    @property
    def tag(self) -> str:
        """Возвращает класс кандидата для отсмотра."""
        if not math.isfinite(self.score):
            return ""
        return next((tag for threshold, tag, _ in LEVELS if self.score < threshold), "")


def _gray(image: Image.Image) -> Array:
    if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        values = np.asarray(image, dtype=np.float32)
        low, high = float(values.min()), float(values.max())
        if high <= low:
            return np.zeros(values.shape, dtype=np.uint8)
        return ((values - low) * (255.0 / (high - low))).astype(np.uint8)
    return np.asarray(image.convert("L"))


def analyze_file(path: Path, axis: str = "all") -> FocusResult:
    """Вычисляет 80-й процентиль DOM печатных плиток и худшую зону по профилям краёв."""
    try:
        with Image.open(path) as image:
            gray = _gray(ImageOps.exif_transpose(image))
    except (OSError, ValueError, SyntaxError) as error:
        return FocusResult(path, error=str(error))
    height, width = gray.shape
    if min(height, width) < 64:
        return FocusResult(path, error=f"Слишком маленький кадр {gray.shape}")
    grid = make_grid((height, width))
    printed = printed_mask(detail_rms_map(gray, grid))
    sharp = tile_sharpness(gray, grid)
    values = sharp[printed & np.isfinite(sharp)]
    if not values.size:
        values = sharp[np.isfinite(sharp)]
    score = float(np.quantile(values, 0.80)) if values.size else math.nan
    zone = zonal_defocus(gray, grid, axis=axis)
    return FocusResult(path, score, zone, int(printed.sum()), grid.ny * grid.nx, width, height)
