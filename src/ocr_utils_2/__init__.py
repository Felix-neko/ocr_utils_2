"""ocr_utils_2 — утилиты для OCR-пайплайнов."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ocr-utils-2")
except PackageNotFoundError:  # pragma: no cover - пакет не установлен
    __version__ = "0.0.0"

__all__ = ["__version__"]
