"""Приоритет вырезок по соседним буквам после zones5, проверка на сохранённых результатах."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output
from chopped_glyphs.find import Box

from ink_glare.detect import Array


@dataclass(frozen=True)
class Context:
    """Число опор на строке и возможная примесь тёмного сгиба."""

    letters: int
    crease: bool

    @property
    def supported(self) -> bool:
        """Нужна группа букв без примыкающей линии корешка."""
        return self.letters >= 3 and not self.crease


def aligned(centers: Array, half: float) -> int:
    """Найти несколько букв на одной прямой через слово. Все размеры в высотах строчной."""
    if not len(centers):
        return 0
    x, y = centers.T
    # Допускаем выносные элементы и несколько наклонов, в том числе у сгиба.
    slopes = np.linspace(-0.4, 0.4, 21)
    distance = y - slopes[:, None] * x
    same = np.abs(distance[:, None, :] - np.array([-0.2, 0, 0.2])[None, :, None]) <= 0.34
    count = same.sum(axis=2)
    # Отдельные обрывки одной буквы не должны подтвердить друг друга.
    span = np.max(np.where(same, x, -np.inf), axis=2) - np.min(np.where(same, x, np.inf), axis=2)
    near = (same & (np.abs(x) <= half + 1.65)).any(axis=2)
    return int(np.where((span >= 1.25) & near, count, 0).max())


def inspect(after: Array, size: float, box: Box, line: Sequence[float]) -> Context:
    """Проверить строку вокруг слова на полном кадре и наличие тёмной черты у сгиба."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    # Захватываем соседние слова, но не обрезаем черту корешка по верхнему и нижнему краю слова.
    margin = round(4.5 * size)
    left, top = max(x - margin, 0), max(y - margin, 0)
    patch = after[top : y + h + margin, left : x + w + margin]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    paper = cv2.dilate(gray, np.ones((round(1.6 * size) | 1,) * 2, np.uint8))
    ink = (gray < 0.60 * paper).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    u, v, a, b, area = stats.T.astype(float)
    dx, dy = (u + left + a / 2 - cx) / size, (v + top + b / 2 - cy) / size
    shape = (a >= 0.21 * size) & (a <= 1.95 * size) & (b >= 0.64 * size) & (b <= 1.78 * size)
    solid = (area >= 0.065 * size**2) & (area <= 0.9 * a * b)
    keep = shape & solid
    crease = False
    if line[0] or line[1]:
        fold = line[0] * cy + line[1]
        # Буквы на соседней странице могут продлить фальшивую строку через сгиб.
        on_left = u + left + a / 2 < line[0] * (v + top + b / 2) + line[1]
        keep &= on_left == (cx < fold)
        if abs(cx - fold) <= w / 2 + 2.0 * size:
            # Вертикальная трещина на бумаге продолжается выше и ниже строки.
            edge = cx + (w / 2 if cx < fold else -w / 2)
            half = round(size * 1.35)
            row = round(cy - top)
            col = round(edge - left)
            reach = round(size * 0.50)
            band = ink[max(0, row - half) : row + half, max(0, col - reach) : col + reach]
            if band.size:
                closed = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((round(0.18 * size) | 1, 1), np.uint8))
                crease = bool(closed.sum(axis=0).max() >= 2.35 * size)
    centers = np.column_stack((dx[keep], dy[keep]))
    return Context(aligned(centers, w / (2 * size)), crease)


def primary(contexts: Sequence[Context], suspects: Sequence[bool]) -> list[bool]:
    """Сохранить поддержанные строкой вырезки, если они подтверждают хотя бы одну тревогу."""
    confirmed = [c.supported and flag for c, flag in zip(contexts, suspects, strict=True)]
    return [c.supported for c in contexts] if any(confirmed) else [False] * len(contexts)


def _decisions(
    after: Array, size: float, words: list[dict[str, Any]], line: Sequence[float]
) -> tuple[list[bool], list[Context]]:
    from ink_glare.residual import REVIEW

    contexts = [inspect(after, size, item["region"]["box"], line) for item in words]
    return primary(contexts, [item["score"] >= REVIEW for item in words]), contexts


def main_mask(after: Array, size: float, words: list[dict[str, Any]], line: Sequence[float]) -> list[bool]:
    """Определить строки основной очереди по данным residual_wide.py."""
    return _decisions(after, size, words, line)[0]


def load_after(path: Path) -> Array:
    """Прочитать PNG без повторного запуска восстановления."""
    after = cv2.imread(str(path))
    if after is None:
        raise OSError(f"Ошибка чтения {path}")
    return after


def wide_masks(root: Path, out: Path) -> None:
    """Записать маски очереди H3 в порядке вырезок из новой выборки."""
    rows = json.loads((root / "sample.json").read_text())
    frames: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for i in range(1, len(rows) + 1):
        data = json.loads((root / "data" / f"{i:03}.json").read_text())
        frames[data["frame"]].append((i, data))

    def frame_masks(frame: int) -> list[tuple[int, str, str, str]]:
        after = load_after(root / "frames" / f"{frame:03}.png")
        result = []
        for i, data in frames[frame]:
            words = data["methods"]["H3"]["words"]
            mask, contexts = _decisions(after, data["size"], words, data["line"])
            flags = "".join("1" if flag else "0" for flag in mask)
            letters = " ".join(str(c.letters) for c in contexts)
            crease = " ".join(str(k) for k, c in enumerate(contexts, 1) if c.crease)
            result.append((i, flags, letters, crease))
        return result

    with ThreadPoolExecutor(4) as pool:
        masks = sorted(item for group in pool.map(frame_masks, frames) for item in group)
    with (out / "wide_details.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "mask", "letters", "crease"])
        writer.writerows(masks)
    with (out / "wide.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "mask"])
        writer.writerows((i, flags) for i, flags, _, _ in masks)


def old_masks(old: Path, hybrid: Path, out: Path) -> None:
    """Сверить попадания прошлой проверки на неизменных листах H3."""
    with (hybrid / "comparison.csv").open() as file:
        rows = list(csv.DictReader(file))
    with (hybrid / "поиск/области.csv").open() as file:
        words: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for word in csv.DictReader(file):
            if word["on_sheet"] == "True":
                words[word["path"], word["side"]].append(word)
    for row in rows:
        number = f"{int(row['index']):03}"
        items = words[row["path"], row["side"]]
        if len(items) != int(row["prefix"]) + int(row["added"]):
            raise ValueError(f"Изменилась длина списка {number}")
        size = json.loads((old / f"{number}.features").read_text())["size"]
        line = json.loads((old / f"{number}.json").read_text())["line"]
        boxes = [(int(w["x"]), int(w["y"]), int(w["w"]), int(w["h"])) for w in items]
        contexts = []
        if boxes:
            after = load_after(old / f"{number}.png")
            contexts = [inspect(after, size, box, line) for box in boxes]
        suspects = [w["suspect"] == "True" for w in items]
        if any(suspects) != (row["H3"] != "clean"):
            raise ValueError(f"Расхождение листа H3 {number}")
        mask = primary(contexts, suspects)
        hit = int(row["hit3"])
        row["mask"] = "".join("1" if flag else "0" for flag in mask)
        row["letters"] = " ".join(str(c.letters) for c in contexts)
        row["crease"] = " ".join(str(k) for k, c in enumerate(contexts, 1) if c.crease)
        row["kept"] = str(sum(mask))
        row["deferred"] = str(len(mask) - sum(mask))
        row["new_hit"] = str(sum(mask[:hit]) if hit and mask[hit - 1] else 0)
    with (out / "old.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = {}
    for group, parts, truth in (
        ("dev", ("dev",), "truth"),
        ("eko", ("test", "extra"), "truth"),
        ("hp", ("hp",), "truth"),
        ("hp_expanded", ("hp",), "expanded"),
    ):
        selected = [r for r in rows if r["part"] in parts]
        for mode, hit in (("H3", "hit3"), ("context", "new_hit")):
            main = [r for r in selected if r["H3"] != "clean" and (mode == "H3" or int(r["kept"]))]
            pos = [r for r in main if r[truth] != "clean"]
            actual = [r for r in pos if int(r[hit])]
            reserve = [r for r in selected if int(r["deferred"]) and (mode == "context" or r["H3"] == "clean")]
            crops = sum(int(r["crops3h" if mode == "H3" else "kept"]) for r in main)
            metrics[group, mode] = dict(
                sides=len(selected),
                main=len(main),
                crops=crops,
                extra_sheets=len(reserve),
                extra_crops=sum(int(r["deferred"]) for r in reserve),
                tp=len(pos),
                fp=len(main) - len(pos),
                kept_hit=len(actual),
                extra_hit=sum(bool(int(r[hit])) and r[truth] == "clean" for r in main),
                top5=sum(r[truth] in ("high", "medium") and int(r[hit]) <= 5 for r in actual),
            )
    report = {f"{g}_{m}": values for (g, m), values in metrics.items()}
    with (out / "metrics.json").open("x") as file:
        json.dump(report, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--old", nargs=2, type=Path, metavar=("CACHE", "HYBRID"))
    source.add_argument("--wide", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.wide:
        wide_masks(args.wide, safe_output(args.out))
    else:
        old_masks(*args.old, safe_output(args.out))
