"""Возобновляемые партии повторного отсмотра high. Все старые оценки на входе неизменяемы."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import random

from chopped_glyphs.common import safe_output

from ink_glare.review_compare import details, report
from ink_glare.review_data import Row, load, save
from ink_glare.review_guard import GUARD_VERSION, guard
from ink_glare.word_review import SEED, ReviewLimit


def process(root: Path, workers: int, limit: ReviewLimit, size: int = 80) -> None:
    pages: dict[str, list[Row]] = defaultdict(list)
    rows = load(root / "rows.json")
    if len(rows) != load(root / "ready.json"):
        raise ValueError("Неполный набор")
    for row in rows:
        pages[row["id"]].append(row)
    ids = sorted(pages)
    random.Random(SEED).shuffle(ids)
    ids.sort(key=lambda i: i not in {"1991-10__IMG_0660__right", "1993-09__IMG_1684__right"})
    for n in range(0, len(ids), size):
        path = safe_output(root / f"batch{n:04}")
        subset = [row for i in ids[n : n + size] for row in pages[i]]
        if (path / "rows.json").exists() and load(path / "rows.json") != subset:
            raise ValueError("Изменились номера или состав пакета")
        if (path / "guard.json").exists():
            if load(path / "guard.json").get("version") != GUARD_VERSION:
                guard(path, False)
            continue
        save(path / "rows.json", subset)
        save(path / "ready.json", len(subset))
        if not (path / "raw").exists():
            (path / "raw").symlink_to((root / "raw").resolve(), target_is_directory=True)
        print(path.name, len(subset), flush=True)
        details(path, workers, limit, False)
        report(path, False)
        print(path.name, guard(path, False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--week", required=True)
    parser.add_argument(
        "--weekly-floor",
        type=int,
        default=ReviewLimit.floor,
        help="Остановиться при этом остатке недельной квоты в процентах",
    )
    args = parser.parse_args()
    process(args.root, args.workers, ReviewLimit(args.week, args.weekly_floor))
