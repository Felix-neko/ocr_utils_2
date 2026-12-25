"""Сверка разметки с эталоном: точка эталона должна попасть в контур пометы.

uv run --extra review python research/library_marks/score.py OUT
"""

import csv
from pathlib import Path
import sys

import cv2
import numpy as np

from ocr_utils_2.library_marks.tables import load_marks

# Точка эталона ставилась на глаз: столько мимо контура ещё прощаем, доля кадра.
SLACK = 0.012


def main(out: Path) -> None:
    """Печатает найденные и пропущенные пометы и контуры без пары в эталоне."""
    with (out / "frames.csv").open(encoding="utf-8") as fh:
        paths = {(r["issue"], int(r["n"])): Path(r["path"]).resolve() for r in csv.DictReader(fh)}
    frames = load_marks(sorted((out / "parts").glob("*.marks.csv")))
    with Path(__file__).with_name("gold.csv").open(encoding="utf-8") as fh:
        gold = [r for r in csv.DictReader(fh) if (r["issue"], int(r["n"])) in paths]
    hit = {"0": 0, "1": 0}
    total = {"0": 0, "1": 0}
    used: set[tuple[Path, int]] = set()
    for row in gold:
        path = paths[row["issue"], int(row["n"])]
        point = (float(row["x"]), float(row["y"]))
        found = False
        for i, mark in enumerate(frames[path].marks if path in frames else []):
            contour = np.array(mark.points, np.float32)
            if cv2.pointPolygonTest(contour, point, True) >= -SLACK:
                found = True
                used.add((path, i))
        total[row["required"]] += 1
        hit[row["required"]] += found
        if not found:
            print(
                "нет" if row["required"] == "1" else "нет (необяз.)",
                row["issue"],
                row["n"],
                row["kind"],
                row["comment"],
            )
    for path, frame in frames.items():
        for i, mark in enumerate(frame.marks):
            if (path, i) not in used:
                print(
                    "лишний или мелкий:", path.parent.parent.name, path.parent.name, path.name, mark.kind, mark.comment
                )
    missing = [p for p in paths.values() if p not in frames]
    print(
        f"обязательных {hit['1']}/{total['1']}, необязательных {hit['0']}/{total['0']}, кадров без строк {len(missing)}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
