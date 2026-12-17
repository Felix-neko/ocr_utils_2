"""ocr_utils_2 — utilities for OCR pipelines."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ocr-utils-2")
except PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "0.0.0"

__all__ = ["__version__"]
