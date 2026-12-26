"""Листы для слепой разметки блика: python research/ink_glare/label_sheets.py

Половины разворотов перемешаны, на листе только номер. Соответствие номеров кадрам — в ``labels_key.csv``,
при разметке его не открывать.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import Array, ink_depth
from ocr_utils_2._review import init_worker

HOME = Path("/mnt/hotstore/scan_processing/ink_glare")
HIP = Path("/mnt/hotstore/scan_processing/hp_1990_defects/src/1990")
DISK = Path("/mnt/dump3/yandex_disk_linux_baby_zergling/Пробное/Отобранное/ЭКО")
OUT = HOME / "labels"
# Вырезок на половину: столбцов и строк; сторона вырезки, px.
GRID = (4, 5)
CROP = 150
# Выборки: имя, часть, половин.
KNOWN = ("1970/05", "1970/06", "1981/06", "1994/02", "1994/03")
FRESH = ("1971", "1972/01", "1972/02", "1972/03", "1972/04", "1972/06", "1973")


def crops(task: tuple[Path, str]) -> Array:
    """Вырезки одной половины: в каждой клетке сетки — место, где больше всего тонких тёмных штрихов."""
    path, side = task
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    half = image.shape[1] // 2
    page = image[:, :half] if side == "l" else image[:, half:]
    depth, _ = ink_depth(page)
    # Перепады, а не глубина: иначе выбор тянуло бы к фото и фону стола.
    edges = np.abs(cv2.Laplacian(cv2.GaussianBlur(depth, (0, 0), 1), cv2.CV_32F))
    amount = cv2.blur(np.minimum(edges, 0.2), (CROP, CROP))
    rows = []
    for row in range(GRID[1]):
        line = []
        for col in range(GRID[0]):
            y0, y1 = (row * page.shape[0] // GRID[1], (row + 1) * page.shape[0] // GRID[1])
            x0, x1 = (col * page.shape[1] // GRID[0], (col + 1) * page.shape[1] // GRID[0])
            r = CROP // 2
            inner = amount[y0 + r : y1 - r, x0 + r : x1 - r]
            y, x = np.unravel_index(int(inner.argmax()), inner.shape)
            line.append(page[y0 + y : y0 + y + CROP, x0 + x : x0 + x + CROP])
        rows.append(np.hstack(line))
    return np.vstack(rows)


def choose() -> list[tuple[str, Path, str]]:
    """Случайные половины: настройка (dev) и отложенные (hold)."""
    rng = random.Random(1225)
    picked: list[tuple[str, Path, str]] = []

    def take(part: str, paths: list[Path], count: int) -> None:
        picked.extend((part, p, rng.choice("lr")) for p in rng.sample(sorted(paths), min(count, len(paths))))

    take("dev", list((HIP / "09").glob("*.jpg")), 24)
    take("dev", list((HOME / "src/ЭКО/1972/05").glob("*.jpg")), 24)
    take("hold", [p for m in ("10", "11") for p in (HIP / m).glob("*.jpg")], 20)
    take("hold", [p for m in ("05", "06", "07", "08", "12") for p in (HIP / m).glob("*.jpg")], 8)
    fresh = [p for name in FRESH for p in (DISK / name).rglob("*.jpg") if ".removed" not in p.parts]
    chosen = rng.sample(sorted(fresh), min(20, len(fresh)))
    for path in chosen:
        copy = HOME / "src/ЭКО" / path.relative_to(DISK)
        copy.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            shutil.copyfile(path, copy)
        picked.append(("hold", copy, rng.choice("lr")))
    for name in KNOWN:
        picked.extend(("known", p, s) for p in (HOME / "src/ЭКО" / name).glob("*.jpg") for s in "lr")
    rng.shuffle(picked)
    return picked


def main() -> None:
    """Собирает листы по четыре половины и ключ."""
    OUT.mkdir(exist_ok=True)
    picked = choose()
    with (OUT / "labels_key.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "part", "path", "side"])
        writer.writerows([i, part, path, side] for i, (part, path, side) in enumerate(picked))
    with ProcessPoolExecutor(8, mp_context=mp.get_context("forkserver"), initializer=init_worker) as pool:
        tiles = list(pool.map(crops, [(path, side) for _, path, side in picked]))
    framed = []
    for i, tile in enumerate(tiles):
        box = cv2.copyMakeBorder(tile, 26, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(box, str(i), (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        framed.append(box)
    while len(framed) % 4:
        framed.append(np.full_like(framed[0], 255))
    for k in range(0, len(framed), 4):
        sheet = np.vstack([np.hstack(framed[k : k + 2]), np.hstack(framed[k + 2 : k + 4])])
        cv2.imwrite(str(OUT / f"sheet_{k // 4:02d}.png"), sheet)
    print(len(tiles), "половин,", len(framed) // 4, "листов")


if __name__ == "__main__":
    main()
