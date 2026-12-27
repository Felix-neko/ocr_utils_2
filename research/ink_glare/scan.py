"""Кадры по убыванию дефекта краски: python research/ink_glare/scan.py OUT.csv КАДР_ИЛИ_ПАПКА..."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import find_glare, without_library_marks
from ink_glare.restore_fast import keep_heap
from ocr_utils_2._review import init_worker


def one(path: Path) -> list[object]:
    """Тяжесть дефекта на кадре; тяжесть, площадь явного дефекта (см²) и высшая оценка на каждой половине."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Кадр не читается: {path}")
    (visible,) = without_library_marks(path, image)
    found = find_glare(visible)
    half = found.score.shape[1] // 2
    row: list[object] = [str(path), round(found.severity(), 2)]
    for side in (slice(None, half), slice(half, None)):
        row += [round(found.severity(side), 2), round(found.area(side), 1), round(found.top(side), 3)]
    return row


def start() -> None:
    """Готовит процесс пула."""
    init_worker()
    keep_heap()


def main(out: Path, sources: list[Path]) -> None:
    """Считает все кадры и пишет таблицу, худшие сверху."""
    if out.resolve().is_relative_to("/mnt/dump3/yandex_disk_linux_baby_zergling"):
        raise ValueError("Выход нельзя класть на Яндекс.Диск")
    paths = [p for s in sources for p in (sorted(s.rglob("*.jpg")) if s.is_dir() else [s])]
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(8, mp_context=context, initializer=start) as pool, out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "severity", "l_severity", "l_area", "l_top", "r_severity", "r_area", "r_top"])
        writer.writerows(sorted(pool.map(one, paths, chunksize=2), key=lambda row: -float(str(row[1]))))


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]])
