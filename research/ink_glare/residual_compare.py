"""Сравнить поиск разрывов с первой версией на зафиксированных пикселях и эталонах."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output
from chopped_glyphs.find import Box

from ink_glare.detect import ink_depth
from ink_glare.residual import LEVELS, Page, Ranked, classify, describe, rank, refine, tables
from ink_glare.residual_features import Region
from ink_glare.residual_report import annotations, blind_sheet, case, counts
from ocr_utils_2._review import init_worker

METHODS = ("E", "tilt", "multi", "letter", "E2")


def contains(box: Box | None, x: int, y: int) -> bool:
    """Проверить попадание точки эталона в рамку."""
    return box is not None and box[0] <= x < box[0] + box[2] and box[1] <= y < box[1] + box[3]


def locate(ranked: list[Ranked], x: int, y: int, *, focus: bool = False) -> int:
    """Первый ранг слова либо выделенной буквы. Ноль означает пропуск."""
    for k, item in enumerate(ranked, 1):
        box = item.region.box
        if focus:
            if not item.details or not item.details.letters22:
                continue
            box = item.details.focus
        if contains(box, x, y):
            return k
    return 0


def compare(job: tuple[Path, Path, int, int]) -> tuple[dict[str, Any], Page, list[Ranked]]:
    """Сравнить варианты при одном сгибе и общем результате zones5."""
    old, out, i, number = job
    sample = case(old, i)
    data = json.loads((out / "cache" / f"{i:03}.json").read_text())
    if data["size"] != sample.size:
        raise ValueError(f"Изменилась высота букв {i}")
    tilted = rank([Region(**item) for item in data["words"]], sample.size)
    before = cv2.imread(str(sample.path))
    after = cv2.imread(str(old / f"{i:03}.png"))
    if before is None or after is None or before.shape != after.shape:
        raise ValueError(f"Ошибка чтения пары {i}")
    depth = ink_depth(after)[0]
    methods = {
        "E": sample.ranked,
        "tilt": tilted,
        "multi": refine(sample.ranked, depth, sample.size, letters=False),
        "letter": refine(sample.ranked, depth, sample.size, multi=False),
        "E2": refine(tilted, depth, sample.size),
    }
    full = methods["E2"]
    page, shown = describe(out / "поиск", f"{i:03}", sample.path, sample.side, before, after, full, sample.size)
    blind_sheet(after, full, out / "blind" / f"{number:03}.png")
    result: dict[str, Any] = dict(
        index=i,
        path=str(sample.path),
        side=sample.side,
        part=sample.part,
        blind=number,
        sheet=page.sheet,
        crops=min(10, len(full)),
    )
    for method, items in methods.items():
        result[method] = classify(items, sample.size)[0]
    if sample.part == "hp":
        with (out / "hp_reference.csv").open() as file:
            reference = next(row for row in csv.DictReader(file) if int(row["index"]) == i)
        if reference["examples"]:
            x, y, _ = reference["examples"].split(":", 2)
            for method, items in methods.items():
                result[method + "_word"] = locate(items, int(x), int(y))
            result["E2_focus"] = locate(full, int(x), int(y), focus=True)
    return result, page, shown


def make(old: Path, out: Path, workers: int) -> None:
    """Перемешать все стороны. Сохранить ответы детекторов до визуальной проверки."""
    if (out / "review.txt").exists() or (out / "predictions.json").exists():
        raise ValueError("Для нового прогона нужна отдельная папка")
    sample = json.loads((old / "sample.json").read_text())
    if sample != json.loads((out / "orig/sample.json").read_text()):
        raise ValueError("Состав выборки изменился")
    order = list(range(1, len(sample) + 1))
    random.Random(271227).shuffle(order)
    (out / "order.json").write_text(json.dumps(order))
    (out / "blind").mkdir(exist_ok=True)
    (out / "поиск").mkdir(exist_ok=True)
    jobs = [(old, out, i, k) for k, i in enumerate(order, 1)]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        results = list(pool.map(compare, jobs))
    results.sort(key=lambda result: result[0]["index"])
    tables(out / "поиск", [(p, shown) for _, p, shown in results], hybrid=False)
    (out / "predictions.json").write_text(json.dumps([r for r, _, _ in results], ensure_ascii=False, indent=2))


def summarize(rows: list[dict[str, Any]], truth_key: str) -> dict[str, Any]:
    """Считать попадания в топ только среди направленных на просмотр страниц."""
    truth = [LEVELS.index(row[truth_key]) for row in rows]
    metrics = {key: counts(truth, [LEVELS.index(row[key]) for row in rows]) for key in (*METHODS, "F", "F2")}
    for auto, hit in (("E", "first_hit"), ("E2", "first_hit2")):
        for limit in (3, 5, 10):
            metrics[auto][f"top{limit}"] = sum(
                level >= 2 and row[auto] != "clean" and 0 < row[hit] <= limit
                for level, row in zip(truth, rows, strict=True)
            )
    for limit in (3, 5, 10):
        metrics["E2"][f"crops{limit}"] = sum(min(limit, row["crops"]) for row in rows if row["E2"] != "clean")
    return metrics


def evaluate(out: Path) -> None:
    """Свести результаты с двумя версиями разметки, сохранив попарное сравнение."""
    order = json.loads((out / "order.json").read_text())
    _, review = annotations(out, order)
    rows = json.loads((out / "predictions.json").read_text())
    with (out / "orig/comparison.csv").open() as file:
        original = list(csv.DictReader(file))
    with (out / "hp_reference.csv").open() as file:
        hp = list(csv.DictReader(file))
    if [int(r["index"]) for r in hp] != [r["index"] for r in rows if r["part"] == "hp"]:
        raise ValueError("Разметка ХиП должна содержать каждую сторону в порядке выборки")
    expanded = {int(r["index"]): r["level"] for r in hp}
    for row, old in zip(rows, original, strict=True):
        i = row["index"]
        if (
            order[row["blind"] - 1] != i
            or int(old["index"]) != i
            or old["auto"] != row["E"]
            or any(old[k] != row[k] for k in ("path", "side", "part"))
        ):
            raise ValueError(f"Изменилась выборка или результат E на {i}")
        checked, first = review.get(i, (0, 0))
        row.update(
            truth=old["truth"],
            expanded=expanded.get(i, old["truth"]),
            F=old["checked"],
            first_hit=int(old["first_hit"]),
            F2=LEVELS[checked] if row["E2"] != "clean" else "clean",
            first_hit2=first,
        )
    groups = {"dev": ["dev"], "test": ["test", "extra"], "extra": ["extra"], "hp_old": ["hp"], "hp_full": ["hp"]}
    metrics = {
        group: summarize([r for r in rows if r["part"] in parts], "expanded" if group == "hp_full" else "truth")
        for group, parts in groups.items()
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with (out / "проверено.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["index", "part", "path", "side", "E2", "F2", "first_hit2", "sheet"], extrasaction="ignore"
        )
        writer.writeheader()
        for row in sorted(rows, key=lambda r: -LEVELS.index(r["F2"])):
            if row["F2"] != "clean":
                writer.writerow(dict(row, sheet="поиск/" + row["sheet"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.old.resolve() == args.out.resolve():
        parser.error("Нужна новая папка")
    out_dir = safe_output(args.out)
    if args.evaluate:
        evaluate(out_dir)
    else:
        make(args.old, out_dir, args.workers)
