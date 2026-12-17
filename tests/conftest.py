"""Shared pytest fixtures."""

from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Directory with static test data (images, expected outputs, ...)."""
    return TESTS_DIR / "data"
