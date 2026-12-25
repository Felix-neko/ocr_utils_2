"""Собирает эталон: страница с бликом и чистая копия с соседнего кадра в тех же координатах.

python research/ink_glare/build_pairs.py  — ХиП 1990/09 (настройка) и 10–11 (проверка).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.align import align, match_page
from ocr_utils_2._review import init_worker

DEFECTS = Path("/mnt/hotstore/scan_processing/hp_1990_defects")
OUT = Path("/mnt/hotstore/scan_processing/ink_glare/pairs")


def one(job: tuple[str, int, int]) -> list[object]:
    """Лучший из соседних кадров, совмещённый со страницей."""
    month, number, fold = job
    folder = DEFECTS / "src/1990" / month
    glare = cv2.imread(str(folder / f"IMG_{number:04d}.jpg"))
    grey = cv2.cvtColor(glare, cv2.COLOR_BGR2GRAY)
    best = None
    for step in (-1, 1, -2, 2):
        path = folder / f"IMG_{number + step:04d}.jpg"
        clean = cv2.imread(str(path)) if path.exists() else None
        if clean is None:
            continue
        found = match_page(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), grey, (0, fold))
        if found and (best is None or found[1] > best[0][1]):
            best = (found, clean, step)
        if best and best[0][1] > 150:
            break
    key = f"{month}_{number:04d}"
    if best is None:
        return [key, "", 0, 0, 0]
    result = align(best[1], glare, (0, fold), best[0])
    good = result.quality[result.quality > 0]
    cv2.imwrite(str(OUT / f"{key}_glare.png"), glare[:, :fold], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cv2.imwrite(str(OUT / f"{key}_clean.png"), result.image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    np.save(OUT / f"{key}_quality.npy", result.quality)
    return [key, number + best[2], result.inliers, len(good), round(float((good > 0.8).mean()), 3)]


def main() -> None:
    """Пары для списка поднятых страниц прежней приёмки."""
    OUT.mkdir(parents=True, exist_ok=True)
    folds = {r["key"]: r["fold_x"] for r in csv.DictReader((DEFECTS / "exposure.csv").open())}
    jobs = []
    for link in sorted((DEFECTS / "links/игнор_брак_на_поднятой_странице").iterdir()):
        _, month, _, number = link.stem.split("_")
        if month in ("09", "10", "11"):
            jobs.append((month, int(number), int(float(folds[f"1990/{month}/IMG_{number}.jpg"]))))
    context = mp.get_context("forkserver")
    with (
        ProcessPoolExecutor(12, mp_context=context, initializer=init_worker) as pool,
        (OUT / "pairs.csv").open("w", newline="") as fh,
    ):
        writer = csv.writer(fh)
        writer.writerow(["key", "clean_frame", "inliers", "tiles", "good_share"])
        writer.writerows(pool.map(one, jobs))


if __name__ == "__main__":
    main()
