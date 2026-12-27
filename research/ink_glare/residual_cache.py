"""Повтор опыта на неизменных пикселях. Вход — каталог первого прогона, выход — отдельная папка."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output

from ink_glare.residual_features import belongs, regions
from ocr_utils_2._review import init_worker


def extract(job: tuple[Path, Path, int]) -> int:
    """Сохранить только дополнительные признаки. Базовые доступны в *.features первого прогона."""
    old, out, i = job
    target = out / "cache" / f"{i:03}.json"
    if target.exists():
        return i
    name, side, *_ = json.loads((old / "sample.json").read_text())[i - 1]
    line = np.array(json.loads((old / f"{i:03}.json").read_text())["line"])
    before = cv2.imread(name)
    after = cv2.imread(str(old / f"{i:03}.png"))
    if before is None or after is None or before.shape != after.shape:
        raise ValueError(f"Некорректная пара {i}")
    start = time.monotonic()
    size, items = regions(before, after, tilted=True)
    words = []
    for item in items:
        x, y, w, h = item.box
        if belongs(x + w / 2, y + h / 2, line, side):
            words.append(asdict(item))
    draft = target.with_suffix(".tmp")
    draft.write_text(json.dumps(dict(size=size, words=words, seconds=time.monotonic() - start)))
    draft.replace(target)
    return i


if __name__ == "__main__":
    root = Path(sys.argv[1])
    output = safe_output(Path(sys.argv[2]))
    if output.resolve() == root.resolve():
        raise ValueError("Нужна новая папка")
    (output / "cache").mkdir(exist_ok=True)
    n = len(json.loads((root / "sample.json").read_text()))
    with ProcessPoolExecutor(10, initializer=init_worker) as workers:
        for index in workers.map(extract, [(root, output, i) for i in range(1, n + 1)]):
            print(index, flush=True)
