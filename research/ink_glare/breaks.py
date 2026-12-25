"""Главный показатель: разрывы штрихов по чистой копии. python research/ink_glare/breaks.py dev|holdout ВАРИАНТ...

Для сращивания (вариант ``…b`` рядом с вариантом без него) ещё считает, куда легла добавленная краска.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import glare_tiles, ink_depth, picture_mask, sheet_mask, stroke_axis
from ink_glare.restore import glare_strength, zone_weight
from ink_glare.score import PAIRS, make, pair_keys
from ocr_utils_2._review import init_worker

REGIONS = ("сильный блик", "слабый блик")


def one(job: tuple[str, list[str]]) -> tuple[Any, Any]:
    """Счётчики страницы: по вариантам и областям, затем по парам «вариант без сращивания — с ним»."""
    key, variants = job
    glare = cv2.imread(str(PAIRS / f"{key}_glare.png"))
    clean = cv2.imread(str(PAIRS / f"{key}_clean.png"))
    depth, paper = ink_depth(glare)
    # Области заданы мерой, которая не зависит от проверяемых вариантов.
    sheet = sheet_mask(glare, paper) & ~picture_mask(glare, depth)
    weight = zone_weight(glare_tiles(depth, sheet).pale, depth.shape)
    strength = glare_strength(depth, sheet)
    size = (depth.shape[1], depth.shape[0])
    aligned = cv2.resize(
        np.load(PAIRS / f"{key}_quality.npy").astype(np.float32), size, interpolation=cv2.INTER_NEAREST
    )
    good = (aligned > 0.8) & (weight > 0.9)
    truth = ink_depth(clean)[0]
    axis = stroke_axis(truth, good)[0]
    images = {"до": glare} | {v: make(key, v, glare) for v in variants}
    ink = {v: 1 - cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) / np.maximum(paper, 1) for v, i in images.items()}
    table = []
    for value in ink.values():
        near = cv2.dilate(value.astype(np.float32), np.ones((3, 3), np.uint8))
        for area in (strength > 0.6, strength < 0.3):
            here = axis & area
            dark, real = (value > 0.475) & area & good, (truth > 0.475) & area & good
            table.append([((near < 0.5) & here).sum(), here.sum(), dark.sum(), real.sum()])
    wide = cv2.dilate((truth > 0.4).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    added = []
    for name in variants:
        if name + "b" in variants:
            extra = (ink[name + "b"] > 0.475) & (ink[name] <= 0.475) & good
            added.append([cv2.connectedComponents(extra.astype(np.uint8))[0] - 1, extra.sum(), (extra & wide).sum()])
    return np.array(table, float), np.array(added, float)


def main(part: str, variants: list[str]) -> None:
    """Печатает сводку по страницам части."""
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(8, mp_context=context, initializer=init_worker) as pool:
        rows = list(pool.map(one, [(k, variants) for k in pair_keys(part)]))
    table = np.sum([r[0] for r in rows], axis=0).reshape(-1, len(REGIONS), 4)
    for name, areas in zip(["до", *variants], table, strict=True):
        text = [
            f"{region}: разрывы {broken / max(total, 1):.2%}, чёрного {dark / max(real, 1):.2f}"
            for region, (broken, total, dark, real) in zip(REGIONS, areas, strict=True)
        ]
        print(f"{name:8}", " | ".join(text))
    names = [v for v in variants if v + "b" in variants]
    for name, (spots, pixels, right) in zip(names, np.sum([r[1] for r in rows], axis=0), strict=True):
        share = right / max(pixels, 1)
        print(f"{name}b добавил {spots:.0f} мест, {pixels:.0f} px, из них на краске чистой копии {share:.0%}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
