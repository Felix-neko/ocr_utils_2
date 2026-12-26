"""Лист сравнения способов: python research/chopped_glyphs/sheets.py ЧАСТЬ ЧТЕНИЕ ЛИНИИ ВЫХОД.png [СТРОК]

Столбцы: до правки, ``zones5``, линии модели красным, ``vlm``, ``donor``, ``vlm+donor``, чистая копия. Слева — буква,
доля закрытых разрывов и краски вне буквы каждым способом.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import ink_depth

from chopped_glyphs.common import Array, write_png
from chopped_glyphs.draw import ink_colour, paint
from chopped_glyphs.lines import Target, layers_of, pool, targets_of
from chopped_glyphs.study import depths, folder, frame_images
from chopped_glyphs.views import cut, zoom
from ocr_utils_2._review import init_worker

NAMES = ("до правки", "zones5", "линии модели", "vlm", "donor", "vlm+donor", "чистая копия")
WAYS = ("vlm", "donor", "vlm+donor")
TILE = (330, 150)


def label(canvas: Array, text: str, place: tuple[int, int], size: int = 18) -> None:
    """Русская подпись: шрифты OpenCV кириллицы не знают."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    image = Image.fromarray(canvas[..., ::-1])
    ImageDraw.Draw(image).text(place, text, (0, 0, 0), font=font)
    canvas[:] = np.asarray(image)[..., ::-1]


def row(group: list[Target], answers: dict[str, dict[str, list[object]]]) -> Array:
    """Строка листа: буквы одного слова рядом."""
    first = group[0].item
    before, after, truth = frame_images(first.part, first.frame)
    depth = depths(first.part, first.frame)[1]
    x0, y0 = min(t.box[0] for t in group) - 24, min(t.box[1] for t in group) - 24
    x1, y1 = max(t.box[0] + t.box[2] for t in group) + 24, max(t.box[1] + t.box[3] for t in group) + 24
    view = np.s_[y0:y1, x0:x1]
    small = after[view]
    paper = ink_depth(after[max(y0 - 100, 0) : y1 + 100, max(x0 - 100, 0) : x1 + 100])[1]
    paper = paper[y0 - max(y0 - 100, 0) :, x0 - max(x0 - 100, 0) :][: y1 - y0, : x1 - x0]
    scale = min(TILE[0] / (x1 - x0), TILE[1] / (y1 - y0))
    sums = {w: np.zeros((y1 - y0, x1 - x0), np.float32) for w in WAYS}
    lined = zoom(small, scale)
    for target in group:
        answer = answers.get(f"{first.key}:{target.index}")
        (x, y, _, _), layers = layers_of(target, answer)
        for way in WAYS:
            layer = sums[way]
            a, b = max(y - y0, 0), max(x - x0, 0)
            part = layers[way][max(y0 - y, 0) :, max(x0 - x, 0) :]
            part = part[: layer.shape[0] - a, : layer.shape[1] - b]
            spot = np.s_[a : a + part.shape[0], b : b + part.shape[1]]
            layer[spot] = np.maximum(layer[spot], part)
        for line in (answer or {}).get("lines", []):
            points = np.round((np.array(line, float) - (x0, y0) + 0.5) * scale).astype(np.int32)
            cv2.polylines(lined, [points], False, (0, 0, 255), 2, cv2.LINE_AA)
    colour = ink_colour(small, depth[view])
    painted = [zoom(paint(small, sums[w], paper, colour), scale) for w in WAYS]
    box = (x0, y0, x1 - x0, y1 - y0)
    tiles = [zoom(cut(before, box), scale), zoom(small, scale), lined, *painted, zoom(cut(truth, box), scale)]
    out = np.full((TILE[1] + 8, (TILE[0] + 8) * len(tiles) + 130, 3), 255, np.uint8)
    for k, tile in enumerate(tiles):
        left = 130 + k * (TILE[0] + 8)
        out[4 : 4 + tile.shape[0], left : left + tile.shape[1]] = tile[: TILE[1], : TILE[0]]
    label(out, group[0].text, (4, 10))
    label(out, "буквы: " + "".join(t.placed.char for t in group), (4, 40), 14)
    out[-1] = 170
    return out


def main(part: str, read: str, lines: str, out: str, limit: str = "40") -> None:
    """Собирает лист."""
    answers = json.loads((folder(part) / f"{lines}.json").read_text(encoding="utf-8"))
    words: dict[int, list[Target]] = defaultdict(list)
    for target in targets_of(part, read):
        words[target.item.key].append(target)
    groups = []
    for targets in words.values():
        # Широкое слово делится на куски, чтобы буквы остались крупными.
        for target in targets:
            if groups and groups[-1][0].item.key == target.item.key and target.box[0] - groups[-1][0].box[0] < 75:
                groups[-1].append(target)
            else:
                groups.append([target])
    head = np.full((34, (TILE[0] + 8) * len(NAMES) + 130, 3), 235, np.uint8)
    for k, name in enumerate(NAMES):
        label(head, name, (134 + k * (TILE[0] + 8), 6))
    chosen = groups[: int(limit)]
    with pool() as workers:
        rows = list(workers.map(row, chosen, [answers] * len(chosen)))
    write_png(Path(out), np.vstack([head, *rows]))


if __name__ == "__main__":
    init_worker()
    main(*sys.argv[1:])
