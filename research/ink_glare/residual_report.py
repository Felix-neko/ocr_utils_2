"""Листы, слепой пересмотр и сравнение по зафиксированной разметке."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output

from ink_glare.detect import Array
from ink_glare.residual import LEVELS, LIMIT, REVIEW, Page, Ranked, classify, crop, describe, rank, tables
from ink_glare.residual_features import Region
from ocr_utils_2._review import init_worker


@dataclass(frozen=True)
class Case:
    """Номер примера в sample.json и результаты предвычисления."""

    index: int
    path: Path
    side: str
    part: str
    scores: dict[str, float]
    ranked: list[Ranked]
    size: float


def case(out: Path, i: int) -> Case:
    """Прочитать результаты без повторного запуска восстановления."""
    path, side, _, part = json.loads((out / "sample.json").read_text())[i - 1]
    row = json.loads((out / f"{i:03d}.features").read_text())
    items = rank([Region(**item) for item in row["words"]], row["size"])
    scores = row["base"] | {"restore": row["restore"], "words": row["seconds"]}
    for name in ("c", "d", "score"):
        values = sorted([getattr(r, name) for r in items], reverse=True)
        scores[name] = sum(values[:5])
        scores[name + "_max"] = max(values, default=0)
        scores[name + "_count"] = sum(x >= REVIEW for x in values)
    return Case(i, Path(path), side, part, scores, items, row["size"])


def sheet(job: tuple[Path, int, int]) -> tuple[Page, list[Ranked]]:
    """Лист с исходником и результатом, для слепого просмотра также только слова после zones5."""
    out, number, i = job
    sample = case(out, i)
    before = cv2.imread(str(sample.path))
    after = cv2.imread(str(out / f"{i:03d}.png"))
    if before is None or after is None or before.shape != after.shape:
        raise ValueError(f"Ошибка чтения пары для {sample.path}")
    page, shown = describe(
        out / "поиск", f"{i:03d}", sample.path, sample.side, before, after, sample.ranked, sample.size
    )
    # Отложенное местоположение оцениваем и при пропуске страницы.
    blind_sheet(after, sample.ranked, out / "blind" / f"{number:03d}.png")
    return page, shown


def blind_sheet(after: Array, ranked: list[Ranked], target: Path) -> None:
    """По пять слов в столбце, без имён кадров и оценок детектора."""
    board = np.full((5 * 68, 2 * 335), 245, np.uint8)
    for j, item in enumerate(ranked[:LIMIT]):
        patch = cv2.cvtColor(crop(after, item.region, 10), cv2.COLOR_BGR2GRAY)
        h, w = patch.shape
        scale = min(328 / w, 63 / h, 1.4)
        patch = cv2.resize(
            patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        )
        h, w = patch.shape
        x, y = j // 5 * 335 + (335 - w) // 2, j % 5 * 68 + (68 - h) // 2
        board[y : y + h, x : x + w] = patch
    if not cv2.imwrite(str(target), board):
        raise OSError(target)


def make(out: Path) -> None:
    """Скрыть идентификаторы и вывод автоматической классификации при пересмотре."""
    (out / "blind").mkdir(exist_ok=True)
    (out / "поиск").mkdir(exist_ok=True)
    if len(json.loads((out / "sample.json").read_text())) != 146:
        raise ValueError("Для этого протокола нужны 146 страниц")
    order = []
    for lo, hi in ((1, 37), (37, 73), (73, 109), (109, 147)):
        group = list(range(lo, hi))
        random.Random(73000 + lo).shuffle(group)
        order += group
    (out / "order.json").write_text(json.dumps(order))
    jobs = sorted([(out, k, i) for k, i in enumerate(order, 1)], key=lambda job: job[2])
    with ProcessPoolExecutor(4, initializer=init_worker) as pool:
        rows = list(pool.map(sheet, jobs))
    tables(out / "поиск", rows, hybrid=False)


def learn(cases: list[Case], truth: list[int]) -> dict[str, float]:
    """Простой линейный прогноз с регуляризацией. Стандартизация и пороги только по настройке."""
    train = np.array([item.part == "dev" for item in cases])
    y = np.array(truth)[train]
    matrix = np.array([[item.scores[k] for k in ("raw", "c", "d", "score_max")] for item in cases])
    scaled = (matrix - matrix[train].mean(axis=0)) / matrix[train].std(axis=0).clip(1e-6)
    x = scaled[train]
    weights = np.linalg.solve(x.T @ x + 5 * np.eye(4), x.T @ y)
    for item, value in zip(cases, scaled @ weights, strict=True):
        item.scores["ridge"] = float(value)
    # Единая рабочая точка: пропустить на просмотр все размеченные dev, включая low.
    return {
        key: min(case.scores[key] for case, level in zip(cases, truth, strict=True) if level and case.part == "dev")
        for key in (
            "severity",
            "area",
            "top",
            "post",
            "raw",
            "peak",
            "c",
            "c_max",
            "c_count",
            "d",
            "d_max",
            "d_count",
            "score",
            "score_max",
            "score_count",
            "ridge",
        )
    }


def counts(truth: list[int], predictions: list[int]) -> dict[str, Any]:
    """Строка — эталон, столбец — ответ, порядок clean, low, medium, high."""
    table = np.zeros((4, 4), int)
    np.add.at(table, (truth, predictions), 1)
    return dict(
        matrix=table.tolist(),
        found=table[1:, 1:].sum(axis=1).tolist(),
        total=table[1:].sum(axis=1).tolist(),
        tp=int(table[1:, 1:].sum()),
        fp=int(table[0, 1:].sum()),
        flagged=int(table[:, 1:].sum()),
    )


def annotations(out: Path, order: list[int]) -> tuple[dict[int, tuple[str, int, str, str]], dict[int, tuple[int, int]]]:
    """Метки по номеру примера и слепые ответы по номеру листа. Пустые страницы в списки не входят."""
    if sorted(order) != list(range(1, len(order) + 1)):
        raise ValueError("Нарушена нумерация листов")
    reference: dict[int, tuple[str, int, str, str]] = {}
    for line in (out / "reference.txt").read_text().splitlines():
        if line.strip():
            number, level, words, boxes, note = line.split()
            i = int(number)
            if i not in order or i in reference or level not in ("l", "m", "h") or int(words) < 1:
                raise ValueError(f"Проверьте эталон: {line}")
            if not all(1 <= int(b) <= 12 for b in boxes.split(",")):
                raise ValueError(f"Проверьте номера фрагментов: {line}")
            reference[i] = (level, int(words), boxes, note)
    review: dict[int, tuple[int, int]] = {}
    for line in (out / "review.txt").read_text().splitlines():
        if line.strip():
            number, level, first = line.split()
            if int(number) not in order or level not in ("l", "m", "h") or not 1 <= int(first) <= LIMIT:
                raise ValueError(f"Проверьте ответ по листу: {line}")
            i = order[int(number) - 1]
            if i in review:
                raise ValueError(f"Повторный ответ по листу {number}")
            review[i] = ("clmh".index(level), int(first))
    return reference, review


def evaluate(out: Path) -> None:
    """Сводка и примеры ошибок без изменения исходных меток."""
    order = json.loads((out / "order.json").read_text())
    if len(order) != len(json.loads((out / "sample.json").read_text())):
        raise ValueError("Число листов отличается от числа страниц")
    reference, review = annotations(out, order)
    examples = out / "ошибки"
    examples.mkdir(exist_ok=True)
    cases = [case(out, i) for i in range(1, len(order) + 1)]
    truth = ["clmh".index(reference.get(item.index, ("c",))[0]) for item in cases]
    cut = learn(cases, truth)
    methods = {k: [int(item.scores[k] >= v) for item in cases] for k, v in cut.items()}
    automatic = [LEVELS.index(classify(item.ranked, item.size)[0]) for item in cases]
    methods["E"] = automatic
    methods["cascade"] = [v if item.scores["raw"] >= 12 else 0 for item, v in zip(cases, automatic, strict=True)]
    checked = [review.get(item.index, (0, 0))[0] if v else 0 for item, v in zip(cases, automatic, strict=True)]
    methods["F"] = checked
    result: dict[str, Any] = {"thresholds": cut}
    for group, parts in {"dev": ["dev"], "test": ["test", "extra"], "extra": ["extra"], "hp": ["hp"]}.items():
        ids = [j for j, item in enumerate(cases) if item.part in parts]
        values = [truth[j] for j in ids]
        report: dict[str, Any] = {k: counts(values, [pred[j] for j in ids]) for k, pred in methods.items()}
        for limit in (3, 5, 10):
            report[f"top{limit}"] = sum(
                1 for j in ids if truth[j] >= 2 and automatic[j] and 0 < review.get(j + 1, (0, 0))[1] <= limit
            )
            report[f"crops{limit}"] = sum(min(limit, len(cases[j].ranked)) for j in ids if automatic[j])
        report["time"] = {
            k: float(np.median([cases[j].scores[k] for j in ids]))
            for k in ("restore", "words", "raw_time", "base_time")
        }
        result[group] = report
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    with (out / "проверено.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "path", "side", "part", "checked", "first_hit", "auto", "sheet"])
        for i in sorted(review, key=lambda k: -checked[k - 1]):
            if checked[i - 1]:
                item = cases[i - 1]
                sheet_name = f"поиск/контактные_листы/{i:03d}_{item.side}.png"
                writer.writerow(
                    [
                        i,
                        item.path,
                        item.side,
                        item.part,
                        LEVELS[checked[i - 1]],
                        review[i][1],
                        LEVELS[automatic[i - 1]],
                        sheet_name,
                    ]
                )
    with (out / "comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "index",
                "path",
                "side",
                "part",
                "truth",
                "min_words",
                "panels",
                "note",
                "auto",
                "checked",
                "first_hit",
                *cases[0].scores,
            ]
        )
        for item, actual, pred, final in zip(cases, truth, automatic, checked, strict=True):
            i = item.index
            _, n, panels, note = reference.get(i, ("c", 0, "", ""))
            writer.writerow(
                [
                    i,
                    item.path,
                    item.side,
                    item.part,
                    LEVELS[actual],
                    n,
                    panels,
                    note,
                    LEVELS[pred],
                    LEVELS[final],
                    review.get(i, (0, 0))[1],
                    *item.scores.values(),
                ]
            )
            if actual != pred or actual != final:
                key = f"{i:03d}_{LEVELS[actual]}_{LEVELS[pred]}_{LEVELS[final]}"
                shutil.copyfile(out / f"{i:03d}.jpg", examples / (key + ".jpg"))
                shutil.copyfile(out / "blind" / f"{order.index(i) + 1:03d}.png", examples / (key + ".png"))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        make(safe_output(Path(sys.argv[1])))
    elif len(sys.argv) == 3 and sys.argv[2] == "evaluate":
        evaluate(safe_output(Path(sys.argv[1])))
    else:
        raise SystemExit("Использование: residual_report.py OUT [evaluate]")
