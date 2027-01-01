"""Кадры по убыванию дефекта краски: python research/ink_glare/scan.py OUT.csv КАДР_ИЛИ_ПАПКА..."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import multiprocessing as mp
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare import raster
from ink_glare.detect import find_glare, without_library_marks
from ink_glare.restore_fast import keep_heap
from ocr_utils_2._review import init_worker


def one(path: Path, *, raster_table: Path | None = None) -> list[object]:
    """Тяжесть дефекта на кадре; тяжесть, площадь явного дефекта (см²) и высшая оценка на каждой половине."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Кадр не читается: {path}")
    guard = raster.from_source(image, path, raster_table)
    guard, (image,) = raster.orient(path, guard, image)
    (visible,) = without_library_marks(path, image)
    found = find_glare(visible, guard)
    half = found.score.shape[1] // 2
    row: list[object] = [str(path), round(found.severity(), 2)]
    for side in (slice(None, half), slice(half, None)):
        row += [round(found.severity(side), 2), round(found.area(side), 1), round(found.top(side), 3)]
    return row


def start() -> None:
    """Готовит процесс пула."""
    init_worker()
    keep_heap()


def main(out: Path, sources: list[Path], raster_table: Path | None = None) -> None:
    """Считает все кадры и пишет таблицу, худшие сверху."""
    if out.resolve().is_relative_to("/mnt/dump3/yandex_disk_linux_baby_zergling"):
        raise ValueError("Выход нельзя класть на Яндекс.Диск")
    if raster_table is not None:
        # Точно тот же список, что при подготовке контуров, включая исключение .removed.
        from ink_glare.residual import inputs

        paths = inputs(sources, out)
    else:
        paths = [p for s in sources for p in (sorted(s.rglob("*.jpg")) if s.is_dir() else [s])]
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(8, mp_context=context, initializer=start) as pool, out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "severity", "l_severity", "l_area", "l_top", "r_severity", "r_area", "r_top"])
        writer.writerows(
            sorted(
                pool.map(partial(one, raster_table=raster_table), paths, chunksize=2),
                key=lambda row: -float(str(row[1])),
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--raster", type=Path, help="Таблица контуров растра")
    args = parser.parse_args()
    main(args.out, args.sources, args.raster)
