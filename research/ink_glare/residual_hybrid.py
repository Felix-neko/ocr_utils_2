"""Сравнение добавок к неизменным первым десяти строкам на сторонах двух предыдущих опытов."""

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
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output

from ink_glare.detect import Array, ink_depth
from ink_glare.residual import LEVELS, Page, Ranked, assessment, describe, rank, refine, select, tables
from ink_glare.residual_compare import contains
from ink_glare.residual_features import Region
from ink_glare.residual_report import case, counts
from ocr_utils_2._review import init_worker

LIMITS = (1, 2, 3)


def compare(job: tuple[Path, Path, Path, int]) -> tuple[dict[str, Any], Page, list[Ranked], list[Array]]:
    """Сверить весь старый лист по пикселям, скрыть происхождение дополнений при отсмотре."""
    old, v2, out, i = job
    sample = case(old, i)
    data = json.loads((v2 / "cache" / f"{i:03}.json").read_text())
    before = cv2.imread(str(sample.path))
    after = cv2.imread(str(old / f"{i:03}.png"))
    if before is None or after is None or before.shape != after.shape or data["size"] != sample.size:
        raise ValueError(f"Некорректная пара {i}")
    tilted = rank([Region(**item) for item in data["words"]], sample.size)
    letters = refine(tilted, ink_depth(after)[0], sample.size)
    base, size = sample.ranked, sample.size
    original = select(base)
    e = assessment(base, size, original)[0]
    selected = [select(base, letters, n) for n in LIMITS]
    full = selected[-1]
    result: dict[str, Any] = dict(
        index=i,
        path=str(sample.path),
        side=sample.side,
        part=sample.part,
        E=e,
        prefix=len(original.prefix),
        added=len(full.added),
    )
    for k, item in zip(LIMITS, selected, strict=True):
        if item.added != full.added[:k] or item.prefix != full.prefix:
            raise ValueError(f"Нарушена вложенность дополнений {i}")
        result[f"H{k}"] = assessment(base, size, item)[0]
    key = f"{i:03}"
    page, rows = describe(out / "поиск", key, sample.path, sample.side, before, after, base, size, selection=full)
    result["sheet"] = page.sheet
    result["boxes"] = [item.region.box for item in full.prefix + full.added]
    result["focus"] = [item.details.focus for item in full.added if item.details]
    patches = []
    if page.sheet:
        board = cv2.imread(str(out / "поиск" / page.sheet))
        if original.prefix:
            folder = "резерв" if e == "clean" else "контактные_листы"
            previous = cv2.imread(str(old / "поиск" / folder / f"{key}_{sample.side}.png"))
            if previous is None or not np.array_equal(previous, board[: 45 + 126 * len(original.prefix)]):
                raise ValueError(f"Изменился исходный лист {i}")
        if page.suspects:
            start = len(full.prefix) if e != "clean" else 0
            for k in range(start, len(full.prefix) + len(full.added)):
                top = 45 + 126 * k
                row = board[top : top + 120, 556:1566]
                patches.append(
                    cv2.resize(cv2.cvtColor(row, cv2.COLOR_BGR2GRAY), (758, 90), interpolation=cv2.INTER_AREA)
                )
    return result, page, rows, patches


def make(old: Path, v2: Path, out: Path, workers: int) -> None:
    """Сохранить новые листы и перемешанные строки после zones5 без баллов и имён."""
    if any(out.iterdir()):
        raise ValueError("Нужна новая пустая папка для сравнения")
    sample = json.loads((old / "sample.json").read_text())
    if sample != json.loads((v2 / "orig/sample.json").read_text()):
        raise ValueError("Изменилась выборка")
    (out / "поиск").mkdir()
    (out / "blind").mkdir()
    jobs = [(old, v2, out, i) for i in range(1, len(sample) + 1)]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        results = list(pool.map(compare, jobs))
    tables(out / "поиск", [(p, rows) for _, p, rows, _ in results], hybrid=True)
    (out / "predictions.json").write_text(json.dumps([r for r, _, _, _ in results], ensure_ascii=False, indent=2))
    crops = []
    for r, _, _, patches in results:
        start = 0 if r["E"] == "clean" else r["prefix"]
        crops.extend((r["index"], k, patch) for k, patch in enumerate(patches, start + 1))
    random.Random(271228).shuffle(crops)
    (out / "order.json").write_text(json.dumps([(i, k) for i, k, _ in crops]))
    for pos in range(0, len(crops), 12):
        batch = crops[pos : pos + 12]
        sheet = np.full((len(batch) * 94, 816), 235, np.uint8)
        for j, (_, _, patch) in enumerate(batch):
            cv2.putText(sheet, str(pos + j + 1), (4, j * 94 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 40, 2, cv2.LINE_AA)
            sheet[j * 94 : j * 94 + 90, 55:813] = patch
        if not cv2.imwrite(str(out / "blind" / f"{pos // 12 + 1:03}.png"), sheet):
            raise OSError(f"Ошибка записи листа {pos // 12 + 1}")
    print(len(results), len(crops))


def combine(prior: str, marks: list[str]) -> str:
    """Объединить прежнюю оценку и разметку вырезок разных слов, не снижая уровень."""
    levels = [LEVELS.index(level) for level in [prior, *marks]]
    words = sum(value > 0 for value in levels)
    return LEVELS[max(max(levels), 3 if words >= 5 else 2 if words >= 2 else 0)]


def answers(out: Path, rows: list[dict[str, Any]]) -> dict[tuple[int, int], str]:
    """Принять ровно один ответ c/l/m/h на каждую новую строку, включая чистые."""
    order = [tuple(pair) for pair in json.loads((out / "order.json").read_text())]
    expected = {
        (r["index"], k)
        for r in rows
        if r["H3"] != "clean"
        for k in range(1 if r["E"] == "clean" else r["prefix"] + 1, r["prefix"] + r["added"] + 1)
    }
    marks = "".join((out / "review.txt").read_text().split())
    if set(order) != expected or len(order) != len(expected) or len(marks) != len(order) or set(marks) - set("clmh"):
        raise ValueError("Нарушена нумерация или разметка добавленных строк")
    return {key: LEVELS["clmh".index(mark)] for key, mark in zip(order, marks, strict=True)}


def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Сравнить отбор, результат просмотра, попадания и фактическую длину листов."""
    truth = [LEVELS.index(r[key]) for r in rows]
    metrics = {}
    for auto, checked, first, crops, reserve in [
        ("E", "F", "first_hit", "prefix", "reserve"),
        ("E2", "F2", "first_hit2", "crops2", "reserve2"),
        *((f"H{k}", f"FH{k}", f"hit{k}", f"crops{k}h", "prefix") for k in LIMITS),
    ]:
        for method in (auto, checked):
            metrics[method] = counts(truth, [LEVELS.index(r[method]) for r in rows])
        selected = [r for r in rows if r[auto] != "clean"]
        extra = [r for r in rows if r[auto] == "clean" and r[reserve]]
        report = metrics[auto]
        report["crops"] = sum(r[crops] for r in selected)
        report["reserve_pages"] = len(extra)
        report["reserve_crops"] = sum(r[reserve] for r in extra)
        report["added_pages"] = sum(r["E"] == "clean" for r in selected)
        for limit in (3, 5, 10, 13):
            report[f"top{limit}"] = sum(r[key] in ("high", "medium") and 0 < r[first] <= limit for r in selected)
    return metrics


def evaluate(old: Path, v2: Path, out: Path) -> None:
    """Сверить состав выборки, оценки обоих опытов и неподвижные эталоны по сторонам."""
    rows = json.loads((out / "predictions.json").read_text())
    marks = answers(out, rows)
    with (v2 / "comparison.csv").open() as file:
        previous = list(csv.DictReader(file))
    with (v2 / "hp_reference.csv").open() as file:
        hp = {int(r["index"]): r for r in csv.DictReader(file)}
    with (old / "comparison.csv").open() as file:
        original = list(csv.DictReader(file))
    for row, prev, orig in zip(rows, previous, original, strict=True):
        i = row["index"]
        if (
            any(str(row[k]) != prev[k] or prev[k] != orig[k] for k in ("index", "path", "side", "part"))
            or row["E"] != prev["E"]
            or prev["E"] != orig["auto"]
            or prev["F"] != orig["checked"]
            or prev["truth"] != orig["truth"]
            or prev["expanded"] != (hp[i]["level"] if row["part"] == "hp" else orig["truth"])
        ):
            raise ValueError(f"Расхождение на стороне {i}")
        boxes = row.pop("boxes")
        focus = row.pop("focus")
        row.update(
            truth=prev["truth"],
            expanded=prev["expanded"],
            F=prev["F"],
            E2=prev["E2"],
            F2=prev["F2"],
            first_hit=int(prev["first_hit"]),
            first_hit2=int(prev["first_hit2"]),
            crops2=int(prev["crops"]),
            reserve=row["prefix"] if row["E"] == "clean" else 0,
            reserve2=int(prev["crops"]) if prev["sheet"].startswith("резерв/") else 0,
        )
        prefix = row["prefix"]
        row["new_marks"] = "".join(marks[i, k][0] for k in range(prefix + 1, len(boxes) + 1))
        if i in hp and hp[i]["examples"]:
            x, y, _ = hp[i]["examples"].split(":", 2)
            row["E_word"] = int(prev["E_word"])
            row["E2_word"] = int(prev["E2_word"])
            row["H_word"] = next((n for n, box in enumerate(boxes, 1) if contains(box, int(x), int(y))), 0)
            row["H_focus"] = next((n for n, box in enumerate(focus, prefix + 1) if contains(box, int(x), int(y))), 0)
        for k in LIMITS:
            end = prefix + min(k, row["added"])
            row[f"crops{k}h"] = end
            start = 1 if row["E"] == "clean" else prefix + 1
            added = [marks[i, n] for n in range(start, end + 1)] if row[f"H{k}"] != "clean" else []
            row[f"FH{k}"] = combine(row["F"], added)
            first = row["first_hit"] if row["E"] != "clean" else 0
            row[f"hit{k}"] = first or next((n for n, v in enumerate(added, start) if v != "clean"), 0)
    groups = {"dev": ["dev"], "test": ["test", "extra"], "extra": ["extra"], "hp_old": ["hp"], "hp_full": ["hp"]}
    metrics = {
        name: summarize([r for r in rows if r["part"] in parts], "expanded" if name == "hp_full" else "truth")
        for name, parts in groups.items()
    }
    prior = json.loads((v2 / "metrics.json").read_text())
    for name in groups:
        for key in ("E", "F", "E2", "F2"):
            if metrics[name][key]["matrix"] != prior[name][key]["matrix"]:
                raise ValueError(f"Изменилась матрица {name} {key}")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with (out / "проверено.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["index", "path", "side", "part", "H3", "FH3", "hit3", "added", "sheet"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in sorted(rows, key=lambda r: -LEVELS.index(r["FH3"])):
            if row["FH3"] != "clean":
                writer.writerow(dict(row, sheet="поиск/" + row["sheet"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.out.resolve() in (args.old.resolve(), args.v2.resolve()):
        parser.error("Нужна новая папка для гибрида")
    if args.workers < 1:
        parser.error("--workers должен быть положительным")
    folder = safe_output(args.out)
    if args.evaluate:
        evaluate(args.old, args.v2, folder)
    else:
        make(args.old, args.v2, folder, args.workers)
