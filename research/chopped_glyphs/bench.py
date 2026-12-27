"""Измерение линий :gaps на одинаковых окнах синтетики. Истина доступна только при подсчёте."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.apply import Page
from chopped_glyphs.ask import Effort, Question, QuotaStopError, Run, ask_all, items, render
from chopped_glyphs.common import Array, read, safe_output, write_png
from chopped_glyphs.glyphs import INK
from chopped_glyphs.lines import VARIANTS, Target, groups_of, rows_of, targets_of
from chopped_glyphs.pen import Task, draw_task, question_of, window_around
from chopped_glyphs.score import positions
from chopped_glyphs.study import depths, frame_images, library
from chopped_glyphs.truth import axis_of, broken
from chopped_glyphs.views import Window
from ocr_utils_2._review import init_worker

SINGLE = ("single", "single_grid", "single_plain", "single_native")


def single_question(page: Page, task: Task, k: int, work: Path, mode: str) -> Question:
    """Один глиф. Изолируем вклад полосы с образцом, сетки и масштаба на неизменном окне."""
    if mode not in SINGLE or len(task.letters) != 1:
        raise ValueError(f"Нужна одна буква и один из режимов {SINGLE}")
    variant = VARIANTS["gaps"]
    if mode in ("single_plain", "single_native"):
        variant = replace(variant, grid=0)
    q = question_of(page, task, variant, k, work, reference=mode == "single")
    if mode == "single_native":
        # Уменьшаем весь лист, включая разметку. Внешних полей и полосы образцов здесь нет.
        size = (task.window.w, task.window.h)
        write_png(q.image, cv2.resize(read(q.image), size, interpolation=cv2.INTER_AREA))
    return q


def pair(first: Question, second: Question, path: Path) -> Question:
    """Два окна в исходном разрешении с независимыми сетками и нумерацией."""
    a, b = read(first.image), read(second.image)
    w = max(a.shape[1], b.shape[1])
    strip = np.zeros((30, w, 3), np.uint8)

    def pad(image: Array) -> Array:
        return cv2.copyMakeBorder(image, 0, 0, 0, w - image.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))

    write_png(path, np.vstack([pad(a), strip, pad(b)]))
    fields = first.schema["properties"]["items"]["items"]["properties"]
    prompt = render("pair", first=first.prompt, second=second.prompt)
    return Question(path, prompt, items({"task": {"type": "integer"}, **fields}), first.tag + "+" + second.tag)


def split_pairs(data: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Распределяет ломаные по заданиям. Строка без номера не должна попасть в соседнее окно."""
    rows = [r for r in data["items"] if isinstance(r, dict) and type(r.get("task")) is int]
    return [rows_of({"items": [r for r in rows if r["task"] == i]}) for i in (1, 2)]


def task_of(group: Sequence[Target]) -> Task:
    """Рамки получены от одного замороженного чтеца для всех рисовальщиков."""
    first = group[0]
    letters = [(g.index, g.placed.char, g.box) for g in group]
    return Task(first.item.frame, first.item.box, first.text, window_around([g.box for g in group]), letters)


def reframe(data: dict[str, Any], small: Window, whole: Window, number: int) -> list[dict[str, Any]]:
    """Возвращает линии одной буквы в общую сетку без округления до пикселя и повторного сглаживания."""

    def point(p: Sequence[float]) -> list[float]:
        x, y = small.to_frame(p)
        return [(x + 0.5 - whole.x) * 1000 / whole.w, (y + 0.5 - whole.y) * 1000 / whole.h]

    return [
        dict(row, n=number, lines=[[point(p) for p in line] for line in row["lines"]])
        for row in rows_of(data)
        if row["n"] == 1
    ]


def measure(group: Sequence[Target], page: Page, task: Task, rows: list[dict[str, Any]]) -> list[int]:
    """Потерянные и оставшиеся точки оси, добавка краски и выход за допуск в два пикселя."""
    item = group[0].item
    before, after, truth = depths(item.part, item.frame)
    _, (x, y, w, h), added = draw_task(page, task, rows, before, after, True)
    area = np.zeros((h, w), bool)
    for target in group:
        pos = positions(target.text, item.case.text).get(target.index)
        if pos is not None:
            a, b, c, d = item.case.frames[pos]
            area[max(0, b - y) : d - y, max(0, a - x) : c - x] = True
    view = np.s_[y : y + h, x : x + w]
    axis = axis_of(truth[view]) & area
    wide = cv2.dilate((truth[view] > 0.4).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    extra = (added > INK) & (after[view] <= INK)
    masks = (broken(axis, after[view]), broken(axis, np.maximum(after[view], added)), extra, extra & ~wide)
    return [int(m.sum()) for m in masks]


def compare(part: str, folder: Path, specs: Sequence[str], run: Run, limit: int = 0) -> None:
    """Сравнивает независимые и парные запросы на одних и тех же местах."""
    groups = groups_of(targets_of(part, "read_opus_en_off_5"), False)
    if limit:
        groups = groups[:limit]
    tasks = [task_of(g) for g in groups]
    pages = {
        name: Page(name, *frame_images(part, name)[:2], [], library(part, name)) for name in {t.page for t in tasks}
    }
    print(part, len(groups), "окон", sum(map(len, groups)), "букв", flush=True)
    for spec in specs:
        model, mode = spec.split(":")
        if mode not in ("base", "low", "high", "brief", "pair", *SINGLE, "strokes", "strokes_brief"):
            raise ValueError(f"Вариант {mode} неизвестен")
        work = safe_output(folder / spec.replace(":", "_"))
        variant = replace(VARIANTS["gaps"], describe=mode not in ("brief", "pair"))
        if mode in ("strokes", "strokes_brief"):
            variant = VARIANTS[mode]
        if mode in SINGLE:
            units = [task_of([target]) for group in groups for target in group]
            qs = [single_question(pages[t.page], t, k, work, mode) for k, t in enumerate(units)]
        else:
            qs = [question_of(pages[t.page], t, variant, k, work) for k, t in enumerate(tasks)]
        if mode == "pair":
            qs = [
                pair(qs[i], qs[i + 1], work / f"pair_{i}.png") if i + 1 < len(qs) else qs[i]
                for i in range(0, len(qs), 2)
            ]
        level = Effort.LOW if mode == "low" else Effort.HIGH if mode == "high" else Effort.OFF
        answers = ask_all(qs, model, effort=level, run=run)
        rows: list[list[dict[str, Any]]] = []
        if mode in SINGLE:
            # Считаем на прежних окнах, чтобы одна и та же ось не попала в счёт несколько раз.
            parts = iter(zip(units, answers, strict=True))
            for task in tasks:
                merged = []
                for n in range(1, len(task.letters) + 1):
                    unit, answer = next(parts)
                    merged.extend(reframe(answer.data, unit.window, task.window, n))
                rows.append(merged)
        else:
            for q, a in zip(qs, answers, strict=True):
                rows.extend(split_pairs(a.data) if q.image.name.startswith("pair_") else [rows_of(a.data)])
        counts = [measure(g, pages[t.page], t, r) for g, t, r in zip(groups, tasks, rows, strict=True)]
        lost, left, extra, stray = np.sum(counts, axis=0)
        result = {
            "letters": sum(map(len, groups)),
            "closed": 1 - left / max(lost, 1),
            "outside": stray / max(extra, 1),
            "counts": counts,
            "usage": [a.usage for a in answers],
        }
        (work / "result.json").write_text(json.dumps(result), encoding="utf-8")
        print(spec, 1 - left / max(lost, 1), stray / max(extra, 1), flush=True)


if __name__ == "__main__":
    init_worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["dev", "holdout"])
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "specs", nargs="+", help="sol:base, sol:low, sol:brief, sol:pair, sol:single[_grid|_plain|_native]"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--codex-week", type=float, default=10)
    parser.add_argument("--agy-week", type=float, default=10)
    parser.add_argument("--agy-session", type=float, default=10)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    args = parser.parse_args()
    control = Run(
        args.out / "usage.jsonl",
        offline=args.offline,
        compact=args.compact,
        codex_week=args.codex_week,
        agy_week=args.agy_week,
        agy_session=args.agy_session,
        workers=args.workers,
    )
    try:
        compare(args.part, safe_output(args.out), args.specs, control, args.limit)
    except QuotaStopError as exc:
        control.finish(stopped=True)
        parser.exit(3, f"{exc}. Ответы сохранены.\n")
    control.finish()
