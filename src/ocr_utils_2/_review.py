"""Настройка процессов анализа фотографий."""

from pathlib import Path
from typing import Any, TypeAlias

import click
import cv2
from numpy._core import multiarray
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]  # Без py.typed и пакета стабов.

# Массивы нескольких типов пикселей и произвольной размерности на границе с OpenCV.
Array: TypeAlias = NDArray[Any]


def init_worker() -> None:
    """Ограничивает вложенные пулы и уплотнение памяти при обработке крупных кадров."""
    set_hugepage = getattr(multiarray, "_set_madvise_hugepage", None)
    if set_hugepage is not None:
        set_hugepage(False)
    cv2.setNumThreads(1)
    threadpool_limits(1)


def output_path(ctx: click.Context, param: click.Parameter, value: Path | None) -> Path | None:
    """Отклоняет выходы под живой синхронизацией, включая ссылки на неё."""
    if value is not None and value.resolve().is_relative_to("/mnt/dump3/yandex_disk_linux_baby_zergling"):
        raise click.BadParameter("Укажи рабочий каталог вне Яндекс.Диска.", ctx=ctx, param=param)
    return value
