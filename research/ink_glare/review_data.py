"""Подготовить слепое сравнение H3 на старой разметке и повторную проверку прежней выдачи."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path
import re
from typing import Any

from chopped_glyphs.common import safe_output, write_png
import cv2
import numpy as np

from ink_glare.detect import without_library_marks
from ink_glare.residual_page import read_pair
from ink_glare.residual_wide_report import keys, read_marks
from ink_glare.restore_fast import keep_heap
from ocr_utils_2._review import init_worker
from ocr_utils_2.spread_marks import pages_to_process

Row = dict[str, Any]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def save(path: Path, obj: Any) -> None:
    draft = path.with_suffix(".part")
    draft.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    draft.replace(path)


def control(wide: Path) -> list[Row]:
    """Рамки H3, включая резерв, и неизменяемые метки широкого контроля."""
    order = load(wide / "order.json")
    labels = read_marks(wide / "review.txt", len(order), sparse=True)
    truth = {tuple(key): " lmh"[level].strip() for key, level in zip(order, labels, strict=True)}
    rows = []
    for i, (path, side, _, journal) in enumerate(load(wide / "sample.json"), 1):
        info = load(wide / "data" / f"{i:03}.json")
        method = info["methods"]["H3"]
        for rank, key in enumerate(keys(i, method), 1):
            rows.append(
                dict(
                    id=f"w{i:03}",
                    rank=rank,
                    src=path,
                    side=side,
                    group=journal,
                    box=key[1:],
                    old=truth[key],
                    frame=str(wide / "frames" / f"{info['frame']:03}.png"),
                )
            )
    return rows


def high(base: Path, examples: bool = False) -> list[Row]:
    """У обзорных листов уточнённые координаты лежат в реестре проб."""
    pages = read_csv(base / "после_отсмотра/проверено.csv")
    areas: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    rows = []
    for issue in sorted({p["issue"] for p in pages if p["visual"] == "high"}):
        targets = [
            p
            for p in pages
            if p["issue"] == issue
            and p["visual"] == "high"
            and (not examples or p["id"] in {"1991-10__IMG_0660__right", "1993-09__IMG_1684__right"})
        ]
        if not targets:
            continue
        for r in read_csv(base / "результаты" / issue / "области.csv"):
            if r["on_sheet"] == "True":
                areas[r["path"], r["side"]].append(r)
        for p in targets:
            ident = p["id"]
            boxes = areas[p["src"], p["side"]]
            if not boxes:
                boxes = load(base / "просмотр/пробы" / issue / (ident + ".json"))["boxes"]
            marks = {
                int(n): (v, list(map(int, coords.split(","))))
                for n, v, coords in re.findall(r"(\d+)([hlm?]) \(([0-9,]+)\)", p["positions"])
            }
            if not boxes or not marks:
                raise ValueError(f"Нет координат {ident}")
            for b in boxes:
                j = int(b["rank"])
                box = [int(b[k]) for k in ("x", "y", "w", "h")]
                old, pos = marks.pop(j, ("", box))
                if pos != box:
                    raise ValueError(f"Рамка изменилась {ident} {j}")
                rows.append(dict(id=ident, rank=j, box=box, src=p["src"], side=p["side"], group=p["auto"], old=old))
            if marks:
                raise ValueError(f"Потеряны отметки {ident} {marks}")
        areas.clear()
    return rows


def key(row: Row) -> str:
    return f"{row['id']}_{row['rank']:02}"


def start() -> None:
    init_worker()
    keep_heap()


def extract(job: tuple[Path, list[Row]]) -> int:
    out, rows = job
    path = Path(rows[0]["src"])
    if not {r["side"] for r in rows}.issubset(pages_to_process(path)):
        raise ValueError(f"Изменилась сторона XMP {path}")
    if all((out / (key(r) + ".png")).is_file() for r in rows):
        return len(rows)
    if "frame" in rows[0]:
        before = cv2.imread(str(path))
        after = cv2.imread(rows[0]["frame"])
        if before is None or after is None or before.shape != after.shape:
            raise ValueError(path)
    else:
        before, after, _ = read_pair(path)
    before, after = without_library_marks(path, before, after)
    for r in rows:
        x, y, w, h = r["box"]
        rect = np.s_[y : y + h, x : x + w]
        if before[rect].shape[:2] != (h, w):
            raise ValueError(r)
        write_png(out / (key(r) + ".png"), np.vstack([before[rect], after[rect]]))
    return len(rows)


def prepare(out: Path, rows: list[Row], workers: int) -> None:
    raw = safe_output(out / "raw")
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row["src"]].append(row)
    if len(set(map(key, rows))) != len(rows):
        raise ValueError("Повтор идентификатора")
    manifest = out / "rows.json"
    if manifest.exists() and load(manifest) != json.loads(json.dumps(rows)):
        raise ValueError("Нужна новая папка для изменившегося списка")
    save(manifest, rows)
    print("Кадров, вырезок", len(groups), len(rows), flush=True)
    jobs = [(raw, g) for g in groups.values()]
    with ProcessPoolExecutor(workers, initializer=start, mp_context=mp.get_context("forkserver")) as pool:
        total = 0
        for i, count in enumerate(pool.map(extract, jobs), 1):
            total += count
            if i % 20 == 0 or i == len(jobs):
                print(i, total, flush=True)
    save(out / "ready.json", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=["control", "examples", "high"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    opts = parser.parse_args()
    records = control(opts.source) if opts.sample == "control" else high(opts.source, opts.sample == "examples")
    prepare(opts.output, records, opts.workers)
