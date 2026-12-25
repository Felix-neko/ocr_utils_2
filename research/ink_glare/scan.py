"""Прогон детектора: python research/ink_glare/scan.py OUT.csv КАДР_ИЛИ_ПАПКА..."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import glare_tiles, ink_depth, picture_mask, sheet_mask
from ocr_utils_2._review import init_worker


def one(path: Path) -> list[object]:
    """Сила блика левой и правой половины: квантили доли светлых середин по плиткам."""
    image = cv2.imread(str(path))
    if image is None:
        return [str(path)] + [""] * 6
    depth, paper = ink_depth(image)
    share = glare_tiles(depth, sheet_mask(image, paper) & ~picture_mask(image, depth)).pale
    row: list[object] = [str(path)]
    half = share.shape[1] // 2
    for part in (share[:, :half], share[:, half:]):
        good = part[np.isfinite(part)]
        row += [round(float(np.quantile(good, q)), 4) for q in (0.5, 0.95)] if len(good) > 20 else ["", ""]
        row.append(len(good))
    return row


def main(out: Path, sources: list[Path]) -> None:
    """Считает все кадры и пишет таблицу."""
    paths = [p for s in sources for p in (sorted(s.rglob("*.jpg")) if s.is_dir() else [s])]
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(12, mp_context=context, initializer=init_worker) as pool, out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "l50", "l95", "ln", "r50", "r95", "rn"])
        writer.writerows(pool.map(one, paths, chunksize=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]])
