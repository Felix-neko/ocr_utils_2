"""Слепой просмотр объединения вырезок и оценка поиска на зафиксированных пробах."""

from __future__ import annotations

import argparse
from collections import defaultdict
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

from ink_glare.detect import Array
from ink_glare.residual import LEVELS
from ink_glare.residual_report import counts
from ink_glare.residual_wide import SEED
from ocr_utils_2._review import init_worker

Key = tuple[int, int, int, int, int]
MODES = ("E", "E2", "H1", "H2", "H3")
SHEET = 32


def keys(index: int, method: dict[str, Any]) -> list[Key]:
    """Рамка на конкретной стороне задаёт одну вырезку для всех вариантов."""
    return [(index, *word["region"]["box"]) for word in method["words"]]


def collect(out: Path) -> dict[int, list[Key]]:
    """Объединить прямоугольники по кадрам, без баллов и признаков метода."""
    frames: dict[int, list[Key]] = defaultdict(list)
    for i, _ in enumerate(json.loads((out / "sample.json").read_text()), 1):
        data = json.loads((out / "data" / f"{i:03}.json").read_text())
        sets = {name: keys(i, data["methods"][name]) for name in MODES}
        for name in ("H1", "H2", "H3"):
            if sets[name][: len(sets["E"])] != sets["E"] or sets["H3"][: len(sets[name])] != sets[name]:
                raise ValueError(f"Нарушена вложенность {i}, {name}")
        frames[data["frame"]].extend(sorted(set().union(*sets.values())))
    return frames


def boards(out: Path) -> None:
    """Составить слепые листы с номерами, без указания страницы и порядка кандидатов."""
    init_worker()
    images: dict[Key, Array] = {}
    for frame, boxes in collect(out).items():
        if not boxes:
            continue
        path = out / "frames" / f"{frame:03}.png"
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(path)
        for key in boxes:
            _, x, y, w, h = key
            crop = gray[max(y - 4, 0) : y + h + 4, max(x - 4, 0) : x + w + 4]
            scale = min(1.6, 218 / crop.shape[1], 52 / crop.shape[0])
            images[key] = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            )
    order = list(images)
    random.Random(SEED + 1).shuffle(order)
    manifest = out / "order.json"
    if manifest.exists() and json.loads(manifest.read_text()) != [list(k) for k in order]:
        raise ValueError("Изменился порядок вырезок")
    manifest.write_text(json.dumps(order))
    dest = out / "words"
    dest.mkdir(exist_ok=True)
    for offset in range(0, len(order), SHEET):
        board = np.full((SHEET // 4 * 56, 4 * 260), 229, np.uint8)
        for j, key in enumerate(order[offset : offset + SHEET]):
            x, y = j % 4 * 260, j // 4 * 56
            cv2.putText(board, str(offset + j + 1), (x + 1, y + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.44, 25, 1, cv2.LINE_AA)
            a = images[key]
            h, w = a.shape
            top = y + (56 - h) // 2
            board[top : top + h, x + 39 : x + 39 + w] = a
        target = dest / f"{offset // SHEET + 1:03}.png"
        if not cv2.imwrite(str(target), board):
            raise OSError(target)
    print(len(order), "вырезок")


def read_marks(path: Path, count: int, *, sparse: bool) -> list[int]:
    """Проверить сплошное покрытие. В списках слов явно указываются границы просмотренной партии."""
    result: list[int] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 2 or fields[0] != str(len(result) + 1):
            raise ValueError(f"Нарушена нумерация в {path} — {line}")
        start, values, *rest = fields
        if sparse:
            if not values.isdecimal() or not int(start) <= int(values) <= count:
                raise ValueError(f"Неверный диапазон в {path} — {line}")
            last = int(values)
            result.extend([0] * (last - len(result)))
            for mark in rest:
                if mark[-1] not in "lmh" or not mark[:-1].isdecimal():
                    raise ValueError(f"Неверная отметка в {path} — {mark}")
                number = int(mark[:-1])
                if not int(start) <= number <= last or result[number - 1]:
                    raise ValueError(f"Повтор или выход за границы в {path} — {mark}")
                result[number - 1] = 1 + "lmh".index(mark[-1])
        else:
            if rest or set(values) - set("clmh"):
                raise ValueError(f"Неверная разметка в {path} — {line}")
            result.extend("clmh".index(c) for c in values)
    if len(result) != count:
        raise ValueError(f"{path} размечено {len(result)} из {count}")
    return result


def reviewed(levels: list[int]) -> int:
    """Класс по худшему слову и числу повреждённых вырезок."""
    affected = sum(value > 0 for value in levels)
    return max(max(levels, default=0), 3 if affected >= 5 else 2 if affected >= 2 else 0)


def masks(path: Path) -> dict[int, list[bool]]:
    """Загрузить решения о переносе в резерв для основного списка H3."""
    result = {}
    with path.open() as file:
        for row in csv.DictReader(file):
            i = int(row["index"])
            if i in result or set(row["mask"]) - set("01"):
                raise ValueError(row)
            result[i] = [c == "1" for c in row["mask"]]
    return result


def results(out: Path, context: Path | None = None) -> list[dict[str, Any]]:
    """Сопоставить слепые ответы по координатам. Резерв не входит в основной просмотр."""
    sample = json.loads((out / "sample.json").read_text())
    truth = read_marks(out / "truth.txt", len(sample), sparse=False)
    order = json.loads((out / "order.json").read_text())
    labels = read_marks(out / "review.txt", len(order), sparse=True)
    words = dict(zip(map(tuple, order), labels, strict=True))
    if len(words) != len(order) or set(words) != {k for group in collect(out).values() for k in group}:
        raise ValueError("Вырезки изменились после просмотра")
    mask = masks(context) if context else {}
    rows = []
    for i, ((path, side, severity, group), ref) in enumerate(zip(sample, truth, strict=True), 1):
        data = json.loads((out / "data" / f"{i:03}.json").read_text())
        row = dict(index=i, path=path, side=side, severity=severity, group=group, truth=ref)
        for name in (*MODES, "K") if context else MODES:
            method = data["methods"]["H3" if name == "K" else name]
            prediction = LEVELS.index(method["level"])
            levels = [words[key] for key in keys(i, method)]
            main = levels if prediction else []
            reserve = [] if prediction else levels
            if name == "K" and prediction:
                if i not in mask or len(mask[i]) != len(levels):
                    raise ValueError(f"Маска контекста не соответствует листу {i}")
                pairs = list(zip(levels, mask[i], strict=True))
                main = [value for value, keep in pairs if keep]
                reserve = [value for value, keep in pairs if not keep]
                if not main:
                    prediction = 0
            row[name] = prediction
            row[name + "_main"] = len(main)
            row[name + "_reserve"] = len(reserve)
            row[name + "_review"] = reviewed(main)
            row[name + "_all"] = reviewed(main + reserve)
            row[name + "_first"] = next((j for j, v in enumerate(main, 1) if v), 0)
            row[name + "_hits"] = sum(v > 0 for v in main)
        rows.append(row)
    return rows


def metrics(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """Сравнить поиск до и после проверки, а также с полным просмотром резерва."""
    truth = [r["truth"] for r in rows]
    report = {
        s or "auto": counts(truth, [r[name + ("_" + s if s else "")] for r in rows]) for s in ("", "review", "all")
    }
    for queue in ("main", "reserve"):
        sizes = [r[name + "_" + queue] for r in rows]
        report[queue] = {"sheets": sum(n > 0 for n in sizes), "words": sum(sizes)}
    report["top"] = {str(k): sum(r["truth"] >= 2 and 0 < r[name + "_first"] <= k for r in rows) for k in (3, 5, 10, 13)}
    report["severe"] = sum(v >= 2 for v in truth)
    report["hits"] = sum(r[name + "_hits"] for r in rows)
    return report


def evaluate(out: Path, context: Path | None = None) -> None:
    """Сохранить таблицу по сторонам и сводные метрики по журналам."""
    rows = results(out, context)
    with (out / "report.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names = (*MODES, "K") if context else MODES
    groups = {g: [r for r in rows if g == "both" or r["group"] == g] for g in ("eko", "hp", "both")}
    report = {g: {name: metrics(group, name) for name in names} for g, group in groups.items()}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    for group, methods in report.items():
        print(group, methods["E"]["auto"]["total"])
        for name, r in methods.items():
            print(
                name,
                *(str(r[s]["found"]) + "+" + str(r[s]["fp"]) for s in ("auto", "review", "all")),
                r["main"],
                r["reserve"],
                r["top"],
                r["hits"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--boards", action="store_true")
    args = parser.parse_args()
    out = safe_output(args.out)
    if args.boards:
        boards(out)
    else:
        evaluate(out, args.context)
