"""Измерение на фиксированных примерах residual_sample.py."""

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

from ink_glare.residual_features import baselines, measure
from ocr_utils_2._review import init_worker


def extract(job: tuple[Path, int]) -> None:
    """Кэшируем признаки один раз, чтобы сравнения использовали одинаковые пиксели."""
    out, index = job
    root = out / f"{index:03d}"
    target = root.with_suffix(".features")
    if target.exists():
        return
    path, side, *_ = json.loads((out / "sample.json").read_text())[index - 1]
    meta = json.loads(root.with_suffix(".json").read_text())
    line = np.array(meta["line"])
    before = cv2.imread(path)
    after = cv2.imread(str(root.with_suffix(".png")))
    if before is None or after is None or before.shape != after.shape:
        raise ValueError(f"Ошибка чтения пары для {root}")
    start = time.monotonic()
    regions, size = measure(before, after, line, [side])
    seconds = time.monotonic() - start
    base = baselines(before, after, line, side)
    target.write_text(
        json.dumps(
            dict(
                size=size,
                words=[asdict(r) for r in regions[side]],
                base=base,
                restore=meta["seconds"],
                seconds=seconds,
            )
        )
    )


if __name__ == "__main__":
    folder = safe_output(Path(sys.argv[1]))
    with ProcessPoolExecutor(7, initializer=init_worker) as pool:
        for i, _ in enumerate(pool.map(extract, [(folder, j) for j in range(int(sys.argv[2]), int(sys.argv[3]) + 1)])):
            print(i + 1, flush=True)
