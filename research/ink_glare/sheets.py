"""Листы «до / после / чистая копия»: python research/ink_glare/sheets.py ВАРИАНТ ПАПКА — страницы настройки ХиП 09."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.align import QUALITY_TILE
from ink_glare.detect import TILE, glare_tiles, ink_depth, picture_mask, sheet_mask
from ink_glare.judge import SCHEME
from ink_glare.restore import restore
from ink_glare.score import PAIRS, make, pair_keys
from ocr_utils_2._review import init_worker
from ocr_utils_2.spread_defects.overlay_frame import header_strip

WIDTH, HEIGHT, ROWS = 640, 300, 6


def row(job: tuple[str, str]) -> Any:
    """Одно и то же место страницы: блик, вариант, чистая копия; место — самое бледное из хорошо совмещённых."""
    key, variant = job
    glare = cv2.imread(str(PAIRS / f"{key}_glare.png"))
    clean = cv2.imread(str(PAIRS / f"{key}_clean.png"))
    depth, paper = ink_depth(glare)
    tiles = glare_tiles(depth, sheet_mask(glare, paper) & ~picture_mask(glare, depth))
    quality = np.load(PAIRS / f"{key}_quality.npy")
    assert TILE == QUALITY_TILE
    # Окно вырезки — 5 × 2 плитки; пустые поля не показываем.
    value = np.nan_to_num(tiles.pale) * (quality > 0.75) * np.minimum(tiles.axis / 1500, 1)
    pooled = cv2.boxFilter(value.astype(np.float32), -1, (5, 2), anchor=(0, 0), normalize=False)
    pooled = pooled[: value.shape[0] - 2, : value.shape[1] - 4]
    r, c = np.unravel_index(int(pooled.argmax()), pooled.shape)
    y = min(int(r) * TILE, glare.shape[0] - HEIGHT)
    x = min(int(c) * TILE, glare.shape[1] - WIDTH)
    box = np.s_[y : y + HEIGHT, x : x + WIDTH]
    gap = np.full((HEIGHT, 12, 3), 90, np.uint8)
    line = np.hstack([glare[box], gap, make(key, variant, glare)[box], gap, clean[box]])
    title = header_strip(
        [f"1990/{key[:2]} IMG_{key[3:]}, x={x}, y={y}: до | после ({variant}) | чистая копия"], line.shape[1]
    )
    return np.vstack([title, line])


def main(variant: str, out: Path) -> None:
    """Пишет листы по шесть страниц и отдельно схему, у которой чистой копии нет."""
    out.mkdir(parents=True, exist_ok=True)
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(8, mp_context=context, initializer=init_worker) as pool:
        rows = list(pool.map(row, [(k, variant) for k in pair_keys("dev")]))
    for k in range(0, len(rows), ROWS):
        cv2.imwrite(str(out / f"{variant}_{k // ROWS + 1}.png"), np.vstack(rows[k : k + ROWS]))
    init_worker()
    frame = cv2.imread(str(SCHEME))
    predicted = None
    if variant in ("net", "mimo"):  # Ответы сетей посчитаны заранее: наша отдаёт глубину краски, MIMO — картинку.
        saved = cv2.imread(str(PAIRS.parent / f"{variant}_554.png"))
        if saved is None:
            raise FileNotFoundError(f"нет ответа {variant} для схемы")
        predicted = saved[..., 0].astype(np.float32) / 255 if variant == "net" else ink_depth(saved)[0]
    after = restore(frame, variant, predicted)[0]
    for name, box in {"left": np.s_[1280:2080, 2320:2790], "right": np.s_[1280:2080, 2940:3410]}.items():
        pair = np.hstack([frame[box], np.full((800, 12, 3), 90, np.uint8), after[box]])
        title = header_strip([f"1972/05 IMG_0554: до | после ({variant})"], pair.shape[1])
        cv2.imwrite(str(out / f"{variant}_scheme_{name}.png"), np.vstack([title, pair]))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
