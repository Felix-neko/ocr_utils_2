"""Оценка на размеченных словах ЭКО. Детектор получает только исходный разворот, защиту и копию zones5."""

from __future__ import annotations

import argparse
import csv
from itertools import groupby
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output

from ink_glare import color_ink
from ink_glare.detect import without_library_marks
from ink_glare.pale_ink import supplement
from ink_glare.restore_fast import restore_fast
from ocr_utils_2.spread_marks import pages_to_process

LABELS = Path(__file__).with_name("pale_ink.csv")


def evaluate(path: Path, trial: Path, samples: list[dict[str, str]], out: Path) -> list[dict[str, object]]:
    """Проверить рамки на полном снимке с исходной версией защиты и с дополнением."""
    with Image.open(path) as raw:
        if raw.getexif().get(274, 1) != 1:
            raise ValueError(f"Контроль требует неповёрнутый кадр {path}")
    if (src := cv2.imread(str(path))) is None:
        raise ValueError(f"Нет кадра {path}")
    if trial.exists():
        base = cv2.imread(str(trial))
        if base is None or base.shape != src.shape:
            raise ValueError(f"Непригодный результат {trial}")
    else:
        base = restore_fast(src, color_ink="edges", source=path)[0]
    old = np.zeros(src.shape[:2], bool)
    for block in color_ink.paragraphs(src, path):
        for item in (*block.punctuation, *block.protection):
            old[item.rect] |= item.letters
        old[block.rect] |= color_ink.estimate(src[block.rect], block, "edges", base[block.rect])[1]
    (masked,) = without_library_marks(path, src)
    if masked is not src:
        old |= np.any(masked != src, axis=2)
    width = src.shape[1]
    sides = pages_to_process(path)
    spans = (
        [(0, width)]
        if sides == ["whole"]
        else [(0, width // 2) if side == "left" else (width // 2, width) for side in sides]
    )
    result, new, decisions = supplement(masked, base, old, spans=spans)
    delta = (result != base).any(2)
    if np.any(delta & (old | ~new)):
        raise ValueError(f"Изменение вне новой защиты {path}")
    with (out / "строки.csv").open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for d in decisions:
            writer.writerow(
                [
                    trial.stem,
                    *d.line.box,
                    round(d.line.size, 2),
                    round(d.line.tilt, 3),
                    *[round(v, 2) for v in d.line.hue],
                    d.line.depth,
                    d.donor.box if d.donor else "",
                    d.changed,
                ]
            )
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    ink = cv2.subtract(cv2.dilate(gray, np.ones((25, 25), np.uint8)), gray) >= 25
    rows = []
    for item in samples:
        x, y, w, h = [int(item[t]) for t in "xywh"]
        rect = np.s_[y : y + h, x : x + w]
        fg = ink[rect]
        row: dict[str, object] = dict(item)
        row["changed"] = int(delta[rect].sum())
        for key, image, mask in (("before", base, old), ("after", result, new)):
            row[f"{key}_cover"] = round(float(mask[rect][fg].mean()), 5)
            row[f"{key}_new_black"] = int(((src[rect].max(2) >= 10) & (image[rect].max(2) < 10)).sum())
        for key, image in (("source", src), ("result", result)):
            row[f"{key}_value"] = round(float(np.median(image[rect][fg].mean(1))), 1)
        rows.append(row)
        tile = np.hstack([img[rect] for img in (src, base, result)])
        if not cv2.imwrite(str(out / "вырезки" / f"{item['id']}.png"), tile):
            raise OSError("Ошибка записи вырезки")
    print(trial.stem, len(decisions), int(delta.sum()), flush=True)
    return rows


def board(out: Path, rows: list[dict[str, object]], title: str, name: str) -> None:
    """Сохранить сопоставление стадий без пересжатия."""
    image = Image.new("RGB", (1620, 101 + 100 * len(rows)), "white")
    draw = ImageDraw.Draw(image)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    regular = ImageFont.truetype("DejaVuSans.ttf", 18)
    draw.rectangle((0, 0, 1620, 47), fill="#173c50")
    draw.text((20, 8), title, font=heading, fill="white")
    for x, label in zip((14, 161, 650, 1140), ("Кадр", "Исходник", "Цветная zones5", "Новая защита"), strict=True):
        draw.text((x, 57), label, fill="#183748", font=heading)
    for i, item in enumerate(rows):
        y = 97 + i * 100
        if i % 2 == 0:
            draw.rectangle((0, y, 1620, y + 99), fill="#eef4f7")
        draw.text((15, y + 21), str(item["frame"])[:7], font=regular, fill="#27566b")
        draw.text((15, y + 50), "IMG_" + str(item["frame"])[-4:], font=regular, fill="#27566b")
        with Image.open(out / "вырезки" / f"{item['id']}.png") as strip:
            w, h = strip.width // 3, strip.height
            scale = min(473 / w, 89 / h, 1.8)
            for k in range(3):
                crop = strip.crop((k * w, 0, (k + 1) * w, h)).resize(
                    (round(w * scale), round(h * scale)), Image.Resampling.BICUBIC
                )
                image.paste(crop, (159 + 490 * k + (473 - crop.width) // 2, y + (100 - crop.height) // 2))
    image.save(out / name)


def run(root: Path, stages: Path, out: Path, dev: bool) -> None:
    """Записать метрики, все вырезки и отдельные контрольные листы."""
    if out.resolve().is_relative_to(root.resolve()) or out.resolve().is_relative_to(stages.resolve()):
        raise ValueError("Нужен каталог вне источника и кэша")
    if any(safe_output(out).iterdir()):
        raise ValueError("Нужен пустой каталог")
    (out / "вырезки").mkdir()
    with LABELS.open(encoding="utf-8") as file:
        labels = [
            dict(row, id=f"{i:02d}")
            for i, row in enumerate(csv.DictReader(file), 1)
            if not dev or row["split"] == "dev"
        ]
    (out / "строки.csv").write_text("frame,x,y,w,h,height,tilt,rg,rb,depth,reference,changed\n")
    rows = []
    cv2.setNumThreads(1)
    for key, group in groupby(labels, key=lambda a: a["frame"]):
        source = root / key[:4] / key[5:7] / (key[9:] + ".jpg")
        rows.extend(evaluate(source, stages / "zones5" / (key + ".png"), list(group), out))
    with (out / "слова.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pale = [r for r in rows if r["frame"] == "1992-12__IMG_0153" and r["group"] == "pale_color"]
    board(out, pale, "ЭКО   ·   Слабая красная печать на левой странице", "IMG_0153.png")
    if not dev:
        selection = [
            r for r in rows if r["id"] in {"11", "23", "34", "43", "53", "58", "60", "65", "68", "74", "77", "84", "90"}
        ]
        board(out, selection, "ЭКО   ·   Контроль цветного и чёрного текста", "контроль.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stages", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run(args.root, args.stages, args.out, args.dev)
