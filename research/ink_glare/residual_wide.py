"""Проверка вариантов поиска остаточных разрывов на других кадрах ЭКО и ХиП."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output

from ink_glare.residual import assessment, rank, refine, select
from ink_glare.residual_features import both_regions, split_regions
from ink_glare.residual_page import fold_line, read_pair
from ink_glare.residual_sample import Sample, panels
from ocr_utils_2._review import init_worker
from ocr_utils_2.spread_marks import pages_to_process

SEED = 271229


def sample(root: Path) -> list[Sample]:
    """Отобрать кадры по максимальной тяжести доступных сторон, сохранить обе стороны."""
    rng = random.Random(SEED)
    excluded = {Path(r[0]) for r in json.loads((root / "residual_20261227/sample.json").read_text())}
    issues = {p.parent for p in excluded if "ЭКО" in p.parts}
    other = root / "dataset_chopped_20261227"
    with (other / "источники.csv").open() as file:
        excluded.update(Path(r["исходный_кадр"]) for r in csv.DictReader(file))
    result = []
    for group, table, limits in [
        ("eko", other / ".работа/тяжесть_ЭКО_1970-73.csv", (50, 35, 25)),
        ("hp", root / "ranking.csv", (50, 25, 15)),
    ]:
        pools: list[list[list[Sample]]] = [[], [], []]
        with table.open() as file:
            for row in csv.DictReader(file):
                path = Path(row["path"])
                if group == "hp" and path.parts[-3] != "1990":
                    continue
                if path in excluded or path.parent in issues or ".removed" in path.parts or not path.is_file():
                    continue
                sides = pages_to_process(path)
                if not sides:
                    continue
                excluded.add(path)
                frame = [(str(path), s, float(row.get(s[0] + "_severity", row["severity"])), group) for s in sides]
                peak = max(r[2] for r in frame)
                pools[0 if peak >= 5 else 1 if peak >= 1 else 2].append(frame)
        a, b, c = limits
        number = min(a, len(pools[0]))
        for bucket, n in zip(pools, (number, b + a - number, c), strict=True):
            for frame in rng.sample(bucket, n):
                result.extend(frame)
    rng.shuffle(result)
    return result


def prepare(job: tuple[Path, list[tuple[int, Sample]]]) -> int:
    """Обработать снимок один раз, отдельно оставить независимые пробы для эталона."""
    out, frame = job
    number = frame[0][0]
    target = out / "frames" / f"{number:03}.png"
    if all((out / "data" / f"{i:03}.json").exists() for i, _ in frame) and target.exists():
        return number
    path = Path(frame[0][1][0])
    before, after, elapsed = read_pair(path)
    sides = [r[1] for _, r in frame]
    if sorted(sides) != sorted(pages_to_process(path)):
        raise ValueError(f"Изменился XMP {path}")
    line = fold_line(before) if sides != ["whole"] else np.zeros(2)
    if not cv2.imwrite(str(target), after, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(target)
    coords = {}
    for i, (_, side, _, _) in frame:
        board, coords[i] = panels(before, after, line, side, SEED + i)
        dest = out / "reference" / f"{i:03}.jpg"
        if not cv2.imwrite(str(dest), board, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(dest)
    start = time.monotonic()
    size, base, tilted, depth = both_regions(before, after)
    plain = split_regions(base, line, sides)
    alt = split_regions(tilted, line, sides)
    for i, (_, side, _, _) in frame:
        e = rank(plain[side], size)
        v = refine(rank(alt[side], size), depth, size)
        views = {"E": (e, select(e)), "E2": (v, select(v))}
        for n in (1, 2, 3):
            views[f"H{n}"] = (e, select(e, v, n))
        methods = {}
        for name, (ranked, view) in views.items():
            level, confidence, total, count = assessment(ranked, size, view)
            visible = view.prefix + view.added
            methods[name] = dict(
                level=level,
                confidence=confidence,
                score=total,
                suspects=count,
                added=len(view.added),
                words=[asdict(item) for item in visible],
            )
        dst = out / "data" / f"{i:03}.json"
        draft = dst.with_suffix(".tmp")
        draft.write_text(
            json.dumps(
                dict(
                    frame=number,
                    line=line.tolist(),
                    size=size,
                    boxes=coords[i],
                    restore=elapsed,
                    search=time.monotonic() - start,
                    methods=methods,
                )
            )
        )
        draft.replace(dst)
    return number


def run(root: Path, out: Path, workers: int) -> None:
    """Обработать новую выборку или продолжить прерванный расчёт по тому же списку."""
    manifest = out / "sample.json"
    if not manifest.exists():
        if any(out.iterdir()):
            raise ValueError("Нужна новая папка")
        manifest.write_text(json.dumps(sample(root), ensure_ascii=False, indent=1))
    rows = json.loads(manifest.read_text())
    for name in ("reference", "data", "frames"):
        (out / name).mkdir(exist_ok=True)
    jobs: dict[str, list[tuple[int, Sample]]] = {}
    for i, row in enumerate(rows, 1):
        jobs.setdefault(row[0], []).append((i, row))
    init_worker()
    first, *rest = jobs.values()
    print(len(jobs), len(rows), flush=True)
    print("pilot", prepare((out, first)), flush=True)
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        futures = [pool.submit(prepare, (out, frame)) for frame in rest]
        for j, future in enumerate(as_completed(futures), 2):
            print(j, future.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.root, safe_output(args.out), args.workers)
