"""Сопоставить чтения, не смешивая имеющийся эталон, первичный отсмотр и арбитраж."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from typing import Any

from ink_glare.review_data import Row, key, load, save
from ink_glare.word_review import LOC, MARKS, ReviewLimit, grade, queue, resolve, run


def confirmed(mark: str) -> bool:
    return mark in {"l", "m", "h"}


def page_level(words: list[tuple[Row, str, str]]) -> str:
    """Считать разные слова, не включая сомнительные места или повторные рамки одной буквы."""
    boxes = []
    levels = []
    for row, mark, evidence in sorted(words, key=lambda r: MARKS.find(r[1]), reverse=True):
        if not confirmed(mark):
            continue
        x, y, w, h = row["box"]
        parts = evidence.split("|") if grade(evidence) == mark else [""]
        for part in parts:
            points = [x + int(m[2]) * w / 100 for m in LOC.finditer(part)]
            if h > 2 * w:
                points = []
            left, right = (min(points), max(points)) if points else (x + w / 2, x + w / 2)
            if any(
                j != key(row)
                and min(y + h, b + d) - max(y, b) > 0.5 * min(h, d)
                and (
                    (a <= left <= right <= a + c and x <= p <= q <= x + w)
                    or min(x + w, a + c) - max(x, a) > 0.85 * min(w, c)
                )
                for j, a, b, c, d, p, q in boxes
            ):
                continue
            boxes.append((key(row), x, y, w, h, left, right))
            levels.append(MARKS.index(grade(part.strip()) if part.strip() else mark))
    if not levels and any(v == "?" for _, v, _ in words):
        return "uncertain"
    return ("clean", "low", "medium", "high")[
        max(max(levels, default=0), 3 if len(levels) >= 5 else 2 if len(levels) >= 2 else 0)
    ]


def score(labels: dict[str, str], truth: dict[str, str]) -> dict[str, Any]:
    hits = sum(confirmed(labels[k]) and confirmed(t) for k, t in truth.items())
    alarms = sum(confirmed(labels[k]) for k in truth)
    positives = sum(confirmed(t) for t in truth.values())
    return dict(
        n=len(truth),
        tp=hits,
        fp=alarms - hits,
        fn=positives - hits,
        uncertain=sum(labels[k] == "?" for k in truth),
        recall=round(hits / max(1, positives), 4),
        precision=round(hits / max(1, alarms), 4),
    )


def previous(root: Path, rows: list[Row], control: bool) -> dict[str, str]:
    if control:
        return load(root / "old/results.json")
    return {key(row): row["old"] for row in rows}


def details(root: Path, workers: int, limit: ReviewLimit, control: bool) -> None:
    """Перепроверить объединение двух первичных списков. Эталон не участвует в отборе."""
    rows = load(root / "rows.json")
    if control and not (root / "old/results.json").exists():
        run(root, "old", workers, limit)
    first = previous(root, rows, control)
    second = (
        load(root / "new/results.json") if (root / "new/results.json").exists() else run(root, "new", workers, limit)
    )
    if first.keys() != second.keys():
        raise ValueError("Списки не совпали")
    keys = list(first)
    union = {keys[i] for i in queue([first[k] or second[k] for k in keys])}
    detail = run(root, "detail", workers, limit, union)
    doubtful = {
        k
        for k in union
        if "?" in (first[k], second[k], grade(detail[k]))
        or first[k] != grade(detail[k])
        or second[k] != grade(detail[k])
    }
    run(root, "judge", workers, limit, doubtful)
    if control and not (root / "independent/results.json").exists():
        # Отдельная проверка исходных тревог и размеченных мест без показа ответов.
        audit = {key(r) for r in rows if r["old"] or first[key(r)]}
        run(root, "independent", workers, limit, audit)


def report(root: Path, control: bool) -> dict[str, Any]:
    rows = load(root / "rows.json")
    old = previous(root, rows, control)
    new, detail, judge = [load(root / name / "results.json") for name in ("new", "detail", "judge")]
    result = {}
    issues: dict[str, list[tuple[Row, str, str]]] = defaultdict(list)
    csv_rows = []
    for row in rows:
        k = key(row)
        readings = [detail.get(k, ""), judge.get(k, "")]
        votes = [grade(v) for v in readings]
        if k not in judge:
            mark = votes[0]
        else:
            # При расхождении приоритет двух подробных чтений. Без локализации дефект не подтверждён.
            mark = resolve([new[k], *votes])
            if confirmed(mark) and mark not in votes:
                mark = next(v for v in votes if confirmed(v))
        evidence = next((v for v in readings if grade(v) == mark), "")
        result[k] = mark
        issues[row["id"]].append((row, mark, evidence))
        csv_rows.append(
            dict(
                key=k,
                old=old[k],
                new=new[k],
                detail=detail.get(k),
                judge=judge.get(k),
                final=mark,
                evidence=evidence,
            )
        )
    levels = {i: page_level(group) for i, group in issues.items()}
    save(root / "levels.json", levels)
    save(root / "final.json", result)
    with (root / "words.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    summary: dict[str, Any] = dict(
        levels=Counter(levels.values()), candidates=len(rows), detail=len(detail), judge=len(judge)
    )
    if control:
        for journal in ("eko", "hp"):
            truth = {key(r): r["old"] for r in rows if r["group"] == journal}
            summary[journal] = {name: score(v, truth) for name, v in [("old", old), ("new", new), ("final", result)]}
            summary[journal]["lost"] = [
                k for k, t in truth.items() if t and confirmed(old[k]) and not confirmed(result[k])
            ]
        audit = load(root / "independent/results.json")
        reference = {k: grade(v) for k, v in audit.items() if grade(v) != "?"}
        summary["independent"] = {
            name: score(v, reference) for name, v in [("old", old), ("new", new), ("final", result)]
        }
        summary["lost_independent"] = [
            k for k, t in reference.items() if t and confirmed(old[k]) and not confirmed(result[k])
        ]
    save(root / "report.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--week")
    parser.add_argument("--workers", type=int, default=3)
    opts = parser.parse_args()
    if opts.week:
        details(opts.root, opts.workers, ReviewLimit(opts.week), opts.control)
    print(report(opts.root, opts.control))
