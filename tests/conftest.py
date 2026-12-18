"""Общие фикстуры pytest."""

from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Каталог статических тестовых данных (изображения, ожидаемые результаты, ...)."""
    return TESTS_DIR / "data"
