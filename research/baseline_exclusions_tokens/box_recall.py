"""Хватает ли рамок с контактного листа: сверка рамок, поставленных вслепую, с готовыми полигонами."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

TILE_X = (10, 527, 1044)
TILE_Y = (91, 532)
TILE_WIDTH = 505
RASTER = (1500, 1000)
MARGINS = (0.0, 0.01, 0.02, 0.04)
FOUND_SHARE = 0.5
WHOLE_SHARE = 0.98

Box = tuple[float, float, float, float]
Zone = tuple[str, str, list[tuple[float, float]]]


def to_frame(box: list[int], tile_height: int) -> Box:
    """Пиксели листа → доли кадра."""
    left = max(x for x in TILE_X if x <= box[0] + 5)
    top = max(y for y in TILE_Y if y <= box[1] + 5)
    x0, x1 = ((x - left) / TILE_WIDTH for x in (box[0], box[2]))
    y0, y1 = ((y - top) / tile_height for y in (box[1], box[3]))
    return x0, y0, x1, y1


def zone_mask(points: list[tuple[float, float]]) -> Image.Image:
    """Полигон на растре в долях кадра."""
    mask = Image.new("L", RASTER)
    ImageDraw.Draw(mask).polygon([(x * RASTER[0], y * RASTER[1]) for x, y in points], fill=1)
    return mask


def covered_share(zone: Image.Image, boxes: list[Box], margin: float) -> float:
    """Какая доля зоны попала в рамки, расширенные на margin."""
    outside = zone.copy()
    draw = ImageDraw.Draw(outside)
    for x0, y0, x1, y1 in boxes:
        corners = [
            (x0 - margin) * RASTER[0],
            (y0 - margin) * RASTER[1],
            (x1 + margin) * RASTER[0],
            (y1 + margin) * RASTER[1],
        ]
        draw.rectangle(corners, fill=0)
    total = zone.histogram()[1]
    return 1 - outside.histogram()[1] / total if total else 0.0


def read_zones(paths: list[Path]) -> dict[tuple[str, str], list[Zone]]:
    """Готовые зоны по ключу «год/номер, имя кадра»; у кадра `none` список пустой."""
    zones: dict[tuple[str, str], list[Zone]] = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                frame = Path(row["path"])
                key = f"{frame.parent.parent.name}/{frame.parent.name}", frame.stem
                frame_zones = zones[key]
                if row["kind"] != "none":
                    points = [(float(x), float(y)) for x, y in (point.split(",") for point in row["points"].split())]
                    frame_zones.append((row["kind"], row["comment"], points))
    return zones


def main() -> None:
    """Напечатать долю зон, попавших в рамки, при разном запасе."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boxes", type=Path)
    parser.add_argument("--regions", nargs="+", type=Path, required=True)
    args = parser.parse_args()

    zones = read_zones(args.regions)
    issues = json.loads(args.boxes.read_text(encoding="utf-8"))
    found: dict[float, int] = dict.fromkeys(MARGINS, 0)
    whole: dict[float, int] = dict.fromkeys(MARGINS, 0)
    total = 0
    for issue, data in issues.items():
        if issue == "_":
            continue
        for name, raw_boxes in data["boxes"].items():
            boxes = [to_frame(box, data["height"]) for box in raw_boxes]
            frame_zones = zones.get((issue, name))
            if frame_zones is None:
                print(f"{issue} {name}: рамок {len(boxes)}, в готовой разметке кадра нет")
                continue
            for kind, comment, points in frame_zones:
                mask = zone_mask(points)
                shares = [covered_share(mask, boxes, margin) for margin in MARGINS]
                total += 1
                for margin, share in zip(MARGINS, shares, strict=True):
                    found[margin] += share >= FOUND_SHARE
                    whole[margin] += share >= WHOLE_SHARE
                print(f"{issue} {name} {kind:13} {' '.join(f'{share:.2f}' for share in shares)}  {comment[:90]}")
    for margin in MARGINS:
        print(f"запас {margin:.2f}: зон {total}, накрыто наполовину {found[margin]}, целиком {whole[margin]}")


if __name__ == "__main__":
    main()
