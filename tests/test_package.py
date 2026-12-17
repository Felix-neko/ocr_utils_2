"""Smoke tests for the package itself."""

from pathlib import Path

import ocr_utils_2


def test_version_is_set() -> None:
    assert isinstance(ocr_utils_2.__version__, str)
    assert ocr_utils_2.__version__ != "0.0.0"


def test_data_dir_exists(data_dir: Path) -> None:
    assert data_dir.is_dir()
