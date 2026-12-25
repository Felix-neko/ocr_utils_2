"""Пакетная работа разметчика: меньше команд, картинок и текста, чем по одной на кадр и вырез.

``overview`` — сетки всех кадров части; ``crops`` — вырезы по списку рамок, по четыре на картинку; ``build`` — таблица
``regions.csv`` из коротких строк, её проверка, оверлеи и монтаж зон.
"""

import argparse
from collections import defaultdict
from collections.abc import Sequence
import csv
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from ocr_utils_2.baseline_exclusions.frames import display_size
from ocr_utils_2.baseline_exclusions.model import RegionsError, format_points, parse_points
from ocr_utils_2.baseline_exclusions.overlay import frame_overlay
from ocr_utils_2.baseline_exclusions.render import grid_picture, parse_box, save_jpeg
from ocr_utils_2.baseline_exclusions.ring import RING_WIDTH, ring_halves
from ocr_utils_2.baseline_exclusions.tables import check_hashes, forbid_logos, load_regions

PER_SHEET = 4
CROP_SIDE = 760

Picture = NDArray[np.uint8]


def read_task(path: Path) -> list[dict[str, str]]:
    """Кадры части; номер кадра в командах — его место в этом списке, с единицы."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def montage(paths: Sequence[Path], out: Path, side: int) -> Path:
    """Картинки в сетку 2×N, каждая вписана в квадрат ``side``."""
    tiles: list[Picture] = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        scale = min(side / max(image.shape[:2]), 1.0)
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tile = np.full((side, side, 3), 255, dtype=np.uint8)
        tile[: small.shape[0], : small.shape[1]] = small
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.full((side, side, 3), 255, dtype=np.uint8))
    rows = [np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
    return save_jpeg(np.vstack(rows), out)


def sheets(pictures: Sequence[Path], work: Path, name: str, side: int) -> None:
    """Разложить картинки по монтажам и напечатать пути."""
    for i in range(0, len(pictures), PER_SHEET):
        print(montage(pictures[i : i + PER_SHEET], work / f"{name}{i // PER_SHEET + 1}.jpg", side))


def overview(rows: list[dict[str, str]], work: Path) -> None:
    """Сетка каждого кадра целиком."""
    for n, row in enumerate(rows, 1):
        print(f"{n}: {grid_picture(Path(row['path']), None, work / f'{n}.jpg')}  триаж: {row['note']}")


def crops(rows: list[dict[str, str]], work: Path, boxes: Sequence[str], name: str) -> None:
    """Вырезы ``номер:x0,y0,x1,y1`` монтажами по четыре."""
    pictures = []
    for i, item in enumerate(boxes, 1):
        number, box = item.split(":")
        path = Path(rows[int(number) - 1]["path"])
        pictures.append(grid_picture(path, parse_box(box), work / "crops" / f"{name}_{i}.jpg", CROP_SIDE))
    sheets(pictures, work, name, CROP_SIDE + 60)


def build(rows: list[dict[str, str]], work: Path, short: Path, out: Path, decider: str) -> None:
    """Собрать ``regions.csv`` из строк ``номер|вид|точки|комментарий``, проверить и нарисовать зоны."""
    table: defaultdict[int, list[tuple[str, str, str]]] = defaultdict(list)
    for line in short.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        number, kind, points, comment = (part.strip() for part in line.split("|", 3))
        if kind == "ring":
            size = display_size(Path(rows[int(number) - 1]["path"]))
            for half in ring_halves(parse_points(points), size, RING_WIDTH):
                table[int(number)].append(("curved_line", format_points(half, digits=3), comment))
        else:
            table[int(number)].append((kind, points, comment))
    absent = sorted(set(range(1, len(rows) + 1)) ^ set(table))
    if absent:
        raise RegionsError(f"нет строк или лишние номера кадров: {absent}")
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "sha256", "kind", "points", "comment", "decider"])
        for frame_number in sorted(table):
            row = rows[frame_number - 1]
            for kind, points, comment in table[frame_number]:
                writer.writerow([row["path"], row["sha256"], kind, points, comment, decider])
    frames = list(load_regions([out]).values())
    forbid_logos(frames)
    errors = check_hashes([(frame.path, frame.sha256) for frame in frames])
    if errors:
        raise RegionsError("\n".join(errors))
    zones = []
    for frame in frames:
        n = next(i for i, row in enumerate(rows, 1) if Path(row["path"]) == frame.path)
        zones += frame_overlay(frame.path, list(frame.regions), work / "overlays" / f"{n}.jpg")[1:]
    print(f"ok: кадров {len(frames)}, зон {sum(len(frame.regions) for frame in frames)}; оверлеи {work / 'overlays'}")
    sheets(zones, work, "zones", 1000)


def main() -> None:
    """Разобрать команду."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["overview", "crops", "build"])
    parser.add_argument("--out", type=Path, required=True, help="каталог партии: tasks, parts, work")
    parser.add_argument("--part", required=True)
    parser.add_argument("--box", nargs="+", default=[], help="номер:x0,y0,x1,y1")
    parser.add_argument("--name", default="c", help="имя монтажей вырезов")
    parser.add_argument("--short", type=Path, help="строки номер|вид|точки|комментарий")
    parser.add_argument("--decider", default="claude-sonnet-5-6")
    args = parser.parse_args()
    rows = read_task(args.out / "tasks" / f"{args.part}.csv")
    work = args.out / "work" / args.part
    try:
        if args.command == "overview":
            overview(rows, work)
        elif args.command == "crops":
            crops(rows, work, args.box, args.name)
        else:
            build(rows, work, args.short, args.out / "parts" / f"{args.part}.regions.csv", args.decider)
    except (RegionsError, ValueError) as exc:
        raise SystemExit(f"ошибка: {exc}") from exc


if __name__ == "__main__":
    main()
