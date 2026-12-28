"""Проверка цветной ветки на всех кадрах старого high, на исходных местах и новых рамках H3."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

from chopped_glyphs.common import read, safe_output, write_png
import numpy as np
from PIL import Image

from ink_glare import color_ink as ci
from ink_glare.detect import without_library_marks
from ink_glare.residual import rank, refine, select
from ink_glare.residual_features import both_regions, split_regions
from ink_glare.residual_page import fold_line, read_pair
from ink_glare.review_data import Row, key, load, save, start
from ocr_utils_2.spread_marks import pages_to_process


def inspect(job: tuple[Path, list[Row]]) -> list[Row]:
    """Дорогой пересчёт нужен, только если на кадре есть цветная строка."""
    root, rows = job
    target = root / "pages" / (rows[0]["id"] + ".json")
    if target.exists():
        return load(target)["rows"]
    path = Path(rows[0]["src"])
    sides = pages_to_process(path)
    if not {r["side"] for r in rows}.issubset(sides):
        raise ValueError(f"Изменилась разметка {path}")
    blocks = ci.paragraphs(read(path), path)
    if not blocks:
        save(target, dict(rows=[], blocks=0))
        return []
    before, after, _ = read_pair(path)
    with Image.open(path) as image:
        orientation = image.getexif().get(274, 1)
    if orientation != 1:
        color = read_pair(path, color_ink="edges")[1]
    else:
        color, _ = ci.apply(before, after, blocks, "edges")
    line = fold_line(before) if sides != ["whole"] else np.zeros(2)
    before, after, color = without_library_marks(path, before, after, color)
    y, x = np.nonzero(np.any(after != color, axis=2))
    changes = {s: int(np.sum((x > np.polyval(line, y)) == (s == "right"))) if s != "whole" else len(x) for s in sides}
    affected = [r for r in rows if changes[r["side"]]]
    output = []
    if affected:
        size, flat, sloped, depth = both_regions(before, color)
        flat_sides = split_regions(flat, line, sides)
        alternatives = split_regions(sloped, line, sides)
        for side in sorted({r["side"] for r in affected}):
            batch = [r for r in affected if r["side"] == side]
            prototype = batch[0]
            ranking = rank(flat_sides[side], size)
            letters = refine(rank(alternatives[side], size), depth, size)
            chosen = select(ranking, letters)
            extra = [list(map(int, o.region.box)) for o in chosen.prefix + chosen.added]
            initial = [r["box"] for r in batch]
            sequence = initial + [box for box in extra if box not in initial]
            for j, box in enumerate(sequence, 1):
                a, b, w, h = box
                cut = np.s_[b : b + h, a : a + w]
                different = bool(np.any(after[cut] != color[cut]))
                item = {
                    **prototype,
                    "rank": j,
                    "box": box,
                    "changed": different,
                    "added": j > len(batch),
                    "old": batch[j - 1]["old"] if j <= len(batch) else "",
                }
                output.append(item)
                write_png(root / "raw" / (key(item) + ".png"), np.vstack([before[cut], color[cut]]))
    save(target, dict(rows=output, changes=changes))
    return output


def prepare(high: Path, root: Path, workers: int) -> None:
    """Сохранить отложенный материал отдельно от исходного отсмотра."""
    safe_output(root / "pages")
    safe_output(root / "raw")
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in load(high / "rows.json"):
        groups[row["src"]].append(row)
    data = []
    with ProcessPoolExecutor(workers, initializer=start, mp_context=mp.get_context("forkserver")) as pool:
        for i, batch in enumerate(pool.map(inspect, [(root, rows) for rows in groups.values()]), 1):
            data += batch
            if i % 20 == 0 or i == len(groups):
                print(i, len(data), flush=True)
    save(root / "rows.json", data)
    save(root / "ready.json", len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("high", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    prepare(args.high, args.root, args.workers)
