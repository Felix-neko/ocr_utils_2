"""Контуры растра на исходных кадрах и таблица для уточнения границ перед восстановлением."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare import raster
from ink_glare.residual import inputs
from ocr_utils_2._review import init_worker
from ocr_utils_2._sidecar import file_sha256


def inspect(path: Path, out: Path, table: Path | None = None) -> list[object]:
    """Проверить исходник до EXIF, записать его размер и точные координаты маски."""
    raw = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if raw is None:
        raise ValueError(f"Кадр не читается: {path}")
    h, w = raw.shape[:2]
    digest = file_sha256(path)
    areas = raster.detect(raw) if table is None else raster.load_areas(path, raw.shape, table)
    preview = ""
    if areas:
        preview = f"{path.stem}_{digest[:12]}.jpg"
        scale = min(1.0, 1500 / max(h, w))
        image = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for area in areas:
            colour = (0, 90, 255) if area.review else (50, 200, 30)
            cv2.polylines(
                image, [np.rint(np.asarray(area.polygon) * scale).astype(np.int32)], True, colour, 2, cv2.LINE_AA
            )
        if not cv2.imwrite(str(out / preview), image):
            raise OSError(out / preview)
    polygons = json.dumps([area.polygon for area in areas], separators=(",", ":"))
    return [str(path), digest, w, h, raster.SKIP if areas else "", int(any(a.review for a in areas)), polygons, preview]


def main() -> None:
    """Отдельный прогон без восстановления, с возможностью уточнить таблицу."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--raster", type=Path, help="Показать контуры из таблицы после уточнения")
    args = parser.parse_args()
    paths = inputs(args.sources, args.out)
    if not paths or args.workers < 1:
        parser.error("Нужны кадры и хотя бы один рабочий процесс")
    args.out.mkdir(parents=True, exist_ok=False)
    with (
        ProcessPoolExecutor(args.workers, mp_context=mp.get_context("forkserver"), initializer=init_worker) as pool,
        (args.out / raster.TABLE).open("w", encoding="utf-8-sig", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(["path", "sha256", "width", "height", "status", "review", "polygons", "preview"])
        writer.writerows(pool.map(partial(inspect, out=args.out, table=args.raster), paths))


if __name__ == "__main__":
    main()
