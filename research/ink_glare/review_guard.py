"""Осторожное снятие прежних отметок. Отдельно сохраняется версия без страховки."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ink_glare.detect import Array
from ink_glare.review_compare import confirmed, page_level, previous, score
from ink_glare.review_data import Row, key, load, save
from ink_glare.word_review import grade

THRESHOLDS = (48, 125, 179)
GUARD_VERSION = 3


def components(gray: Array) -> tuple[int, ...]:
    """Число островков краски без пыли. Устойчивость лишь разрешает второе мнение."""
    counts = []
    for threshold in THRESHOLDS:
        stats = cv2.connectedComponentsWithStats((gray <= threshold).astype(np.uint8), connectivity=4)[2]
        counts.append(int(np.count_nonzero(stats[1:, 4] >= 5)))
    return tuple(counts)


def allow_clear(counts: tuple[int, ...], votes: list[str]) -> bool:
    """Два полных отрицательных ответа и отсутствие распада при ужесточении порога."""
    return len(counts) == 3 and len(set(counts)) == 1 and len(votes) >= 2 and votes.count("") >= 2 and not any(votes)


def veto(gray: Array) -> str:
    """Резерв для разомкнутых овалов и оторванных деталей, даже при постоянном числе компонент."""
    previous = None
    # У почти разорванной дуги остаётся очень светлая перемычка. На последнем
    # пороге ищем только замыкание просвета, не добавляем эти пиксели к краске.
    for threshold in (*THRESHOLDS, 210):
        paper = np.pad((gray > threshold).astype(np.uint8), 1, constant_values=1)
        _, regions, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=8)
        if previous is not None:
            # Разорванная «о» остаётся одним компонентом. При добавлении полутонов
            # её просвет отделяется от внешней бумаги. Не считаем точки сглаживания.
            # У «В» с повреждённой перекладиной один внутренний просвет
            # разделится на два. В обоих случаях распадается область бумаги.
            large = stats[:, 4] >= 16
            large[0] = False
            ids, first = np.unique(regions, return_index=True)
            parents = previous.ravel()[first[large[ids]]]
            if len(np.unique(parents)) < len(parents):
                return "замыкание просвета"
        previous = regions

    stats = cv2.connectedComponentsWithStats((gray <= 125).astype(np.uint8), connectivity=4)[2][1:]
    parts = stats[stats[:, 4] >= 5]
    if len(parts) < 2:
        return ""
    x, y, w, h, areas = parts.T
    tall = h > max(8, np.quantile(h, 0.8) * 0.65)
    if not tall.any():
        return ""
    top, bottom = np.median(y[tall]), np.median((y + h)[tall])
    size = bottom - top
    for a, b, c, d, area in parts:
        # Кратка «й» и точки «ё» обычно выше строки. Верхняя дуга «а» лежит
        # внутри неё и пересекается по горизонтали с нижней частью буквы.
        if not top - 0.1 * size <= b + d / 2 <= bottom + 0.1 * size:
            continue
        overlap = np.minimum(x + w, a + c) - np.maximum(x, a)
        gap = np.maximum(b, y) - np.minimum(b + d, y + h)
        nearby = (areas > area) & (overlap > min(4, c * 0.35)) & (gap < 0.25 * size)
        if np.any(nearby & ((d < 0.70 * size) | (area < 0.16 * areas))):
            return "отдельная часть внутри строки"
    return ""


def guard(root: Path, control: bool) -> dict[str, Any]:
    rows = load(root / "rows.json")
    original = previous(root, rows, control)
    current = load(root / "final.json")
    detail = load(root / "detail/results.json")
    judge = load(root / "judge/results.json")
    results = {}
    items = []
    groups: dict[str, list[tuple[Row, str, str]]] = defaultdict(list)
    for row in rows:
        k = key(row)
        initial = original[k]
        votes = [grade(m[k]) for m in (detail, judge) if k in m]
        counts = ()
        evidence = ""
        reason = ""
        label = initial
        action = "unchanged"
        if confirmed(initial):
            if k not in detail:
                raise ValueError(f"Нет второго чтения {k}")
            if confirmed(current[k]):
                label = current[k]
                evidence = next(m[k] for m in (detail, judge) if k in m and grade(m[k]) == label)
                action = "verified"
            else:
                img = cv2.imread(str(root / "raw" / f"{k}.png"))
                if img is None:
                    raise OSError(k)
                gray = cv2.cvtColor(img[img.shape[0] // 2 :], cv2.COLOR_BGR2GRAY)
                counts = components(gray)
                eligible = allow_clear(counts, votes)
                if eligible:
                    reason = veto(gray)
                if eligible and not reason:
                    label = ""
                    action = "cleared"
                else:
                    action = "retained"
        elif confirmed(current[k]):
            # Проверка снятия и поиск новых слов имеют разный риск. Не повышаем класс по новым тревогам.
            action = "extra"
        results[k] = label
        groups[row["id"]].append((row, label, evidence))
        items.append(
            dict(
                key=k,
                old=initial,
                proposed=current[k],
                label=label,
                action=action,
                evidence=evidence,
                components=" ".join(map(str, counts)),
                reason=reason,
            )
        )
    pages = {name: page_level(entries) for name, entries in groups.items()}
    save(root / "protected.json", results)
    save(root / "protected_levels.json", pages)
    with (root / "protected.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    summary: dict[str, Any] = dict(
        version=GUARD_VERSION, levels=Counter(pages.values()), actions=Counter(item["action"] for item in items)
    )
    if control:
        independent = load(root / "independent/results.json")
        refs = {j: {key(row): row["old"] for row in rows if row["group"] == j} for j in ("eko", "hp")}
        refs["independent"] = {k: grade(v) for k, v in independent.items() if grade(v) != "?"}
        including_extra = {k: current[k] if confirmed(current[k]) else v for k, v in results.items()}
        for name, truth in refs.items():
            summary[name] = dict(
                old=score(original, truth),
                protected=score(results, truth),
                with_extra=score(including_extra, truth),
                lost=[
                    k for k, t in truth.items() if confirmed(t) and confirmed(original[k]) and not confirmed(results[k])
                ],
            )
    save(root / "guard.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    print(guard(args.root, args.control))
