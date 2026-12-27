"""Выбор страниц и слепые листы фрагментов после zones5, без оценок детекторов."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output

from ink_glare.detect import Array
from ink_glare.residual_page import fold_line, read_pair
from ocr_utils_2._review import init_worker
from ocr_utils_2.spread_marks import pages_to_process

SEED = 271226
BASE = Path("/mnt/hotstore/scan_processing/ink_glare")
Sample = tuple[str, str, float, str]


def sample() -> list[Sample]:
    """Настройка, отложенные выпуски и переносимость в раздельных случайных порядках."""
    rng = random.Random(SEED)
    parts: dict[str, list[Sample]] = {"dev": [], "test": [], "hp": []}
    for table in (BASE / "dataset_chopped_20261227/.работа/тяжесть_ЭКО_1970-73.csv", BASE / "ranking.csv"):
        with table.open() as f:
            for row in csv.DictReader(f):
                path = Path(row["path"])
                issue = "/".join(path.parts[-3:-1])
                if ".removed" in path.parts:
                    continue
                if table.name == "ranking.csv":
                    if not issue.startswith("1990/"):
                        continue
                    part = "hp"
                elif issue in ("1971/06", "1972/05"):
                    part = "dev"
                elif issue in ("1972/01", "1972/02", "1972/06", "1973/04"):
                    part = "test"
                else:
                    continue
                if path.exists():
                    for side in pages_to_process(path):
                        value = float(row.get(side[0] + "_severity", row["severity"]))
                        parts[part].append((str(path), side, value, part))
    pilot = []
    result = []
    for part, pool in parts.items():
        rng.shuffle(pool)
        if part == "dev":
            for name in (
                "0661",
                "0669",
                "0678",
                "0657",
                "0663",
                "0718",
                "0624",
                "0647",
                "0656",
                "0638",
                "0685",
                "0730",
            ):
                chosen = max(
                    (s for s in pool if "1971/06" in s[0] and s[0].endswith(name + ".jpg")), key=lambda s: s[2]
                )
                pilot.append(chosen)
                pool.remove(chosen)
            rng.shuffle(pilot)
        high = [s for s in pool if s[2] >= 5]
        mid = [s for s in pool if 1 <= s[2] < 5]
        low = [s for s in pool if s[2] < 1]
        a, b, c = {"dev": (8, 8, 8), "test": (30, 30, 30), "hp": (10, 5, 5)}[part]
        extra = sorted(mid, key=lambda s: -s[2])[: max(0, a - len(high))]
        batch = (
            high[:a] + [(p, s, v, "extra") for p, s, v, _ in extra] + [s for s in mid if s not in extra][:b] + low[:c]
        )
        if len(batch) != a + b + c:
            raise ValueError(f"Мало страниц {part}")
        rng.shuffle(batch)
        result.extend(batch)
    return pilot + result


def panels(before: Array, after: Array, line: Array, side: str, seed: int) -> tuple[Array, list[tuple[int, int]]]:
    """Пробы по разным частям страницы. Восемь участков светлой печати и четыре случайных участка с краской."""
    h, w = before.shape[:2]
    gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    # Независимая от поиска слов выборка по локальной яркости. Сравниваем с фоном над текстом.
    paper = cv2.dilate(gray, np.ones((23, 23), np.uint8))
    diff = cv2.subtract(paper, gray)
    pale = (diff > 32) & (diff < 104)
    black = diff >= 104
    edge = (paper < np.percentile(paper[::12, ::12], 85) * 0.82) | (
        cv2.subtract(cv2.max(before[:, :, 0], before[:, :, 2]), cv2.min(before[:, :, 0], before[:, :, 2])) > 65
    )
    maps = [
        cv2.integral(m.astype(np.uint8))
        for m in (pale, black, edge, cv2.subtract(gray, cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)) > 35)
    ]
    width, height = 390, 144
    cells = []
    for y in range(120, h - height - 100, 92):
        fold = np.polyval(line, y + height / 2)
        for x in range(120, w - width - 100, 225):
            if (side == "left" and x + width / 2 >= fold) or (side == "right" and x + width / 2 < fold):
                continue
            light, dark, foreign, gain = [
                float(m[y + height, x + width] - m[y, x + width] - m[y + height, x] + m[y, x]) for m in maps
            ]
            if (
                2450 < light + dark < 15000
                and dark > 220
                and foreign < 750
                and (side == "whole" or abs(fold - x - width / 2) > width / 2 - 30)
            ):
                cells.append((light / (dark + 1400), gain, x, y))
    rng = random.Random(seed)
    chosen = []
    for group in (sorted(cells, key=lambda item: -item[1]), sorted(cells, reverse=True), rng.sample(cells, len(cells))):
        for _, _, x, y in group:
            if all(abs(x - u) > 230 or abs(y - v) > 105 for u, v in chosen):
                chosen.append((x, y))
                if len(chosen) in (4, 8, 12):
                    break
    board = np.full((6 * 110, 2 * 300, 3), 235, np.uint8)
    for i, (x, y) in enumerate(chosen[:12]):
        u, v = i % 2 * 300, i // 2 * 110
        board[v : v + 107, u : u + 296] = cv2.resize(
            after[y : y + height, x : x + width], (296, 107), interpolation=cv2.INTER_AREA
        )
    return board, chosen


def prepare(job: tuple[Path, int, Sample]) -> None:
    """Сохранить эталонный прогон без повторного JPEG и координаты вырезок."""
    out, index, (path, side, _, _) = job
    root = out / f"{index:03d}"
    if all(root.with_suffix(ext).is_file() for ext in (".json", ".jpg", ".png")):
        return
    before, after, elapsed = read_pair(Path(path))
    line = fold_line(before)
    board, boxes = panels(before, after, line, side, SEED + index)
    if not cv2.imwrite(str(root.with_suffix(".png")), after, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(root)
    if not cv2.imwrite(str(root.with_suffix(".jpg")), board, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(root)
    root.with_suffix(".json").write_text(json.dumps(dict(seconds=elapsed, line=line.tolist(), boxes=boxes)))


if __name__ == "__main__":
    folder = safe_output(Path(sys.argv[1]))
    manifest = folder / "sample.json"
    if not manifest.exists():
        manifest.write_text(json.dumps(sample(), ensure_ascii=False, indent=1))
    rows = json.loads(manifest.read_text())
    with ProcessPoolExecutor(6, initializer=init_worker) as workers:
        for i, _ in enumerate(
            workers.map(
                prepare, [(folder, k, r) for k, r in enumerate(rows, 1) if int(sys.argv[2]) <= k <= int(sys.argv[3])]
            )
        ):
            print(i + 1, flush=True)
