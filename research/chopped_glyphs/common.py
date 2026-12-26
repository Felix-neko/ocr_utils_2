"""Пути, чтение кадров и защита от записи на Яндекс.Диск."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

Array = NDArray[Any]

LIVE = Path("/mnt/dump3/yandex_disk_linux_baby_zergling")
EKO = LIVE / "Пробное/Отобранное/ЭКО/1971/06"
GLARE = Path("/mnt/hotstore/scan_processing/ink_glare")
EKO_DONE = GLARE / "restored/ЭКО_1971_06/результат"
OUT = GLARE / "chopped"
# torch зависимостью проекта не является, берётся только на чтение.
TORCH = "/home/felix/Projects/ocr_utils/.venv/lib/python3.11/site-packages"


def read(path: Path) -> Array:
    """Кадр как есть, без поворота по EXIF: так же читает ``restore_folder``."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Кадр не читается: {path}")
    return np.asarray(image)


def safe_output(path: Path) -> Path:
    """Папка вывода; на живом Яндекс.Диске писать нельзя, в том числе по ссылке."""
    if path.resolve().is_relative_to(LIVE):
        raise ValueError(f"Выход нельзя класть на Яндекс.Диск: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_png(path: Path, image: Array) -> None:
    """Пишет PNG через временный файл: соседний прогон не увидит недописанную картинку."""
    done, data = cv2.imencode(".png", image)
    if not done:
        raise OSError(f"не записан {path}")
    draft = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    draft.write_bytes(data.tobytes())
    draft.replace(path)
