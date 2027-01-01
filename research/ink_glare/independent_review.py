"""Применение проверенных предложений вне исходного каталога. Без вызовов моделей."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image as Picture
from PIL import ImageDraw, ImageFont

from ink_glare.auto_samples import Box
from ink_glare.independent import Reading, Verdict, confirmed, readings, verdicts
from ink_glare.letter_samples import Image, Mask


@dataclass(frozen=True)
class Trial:
    """Единственная правка, которую видел проверяющий, в координатах вырезки кадра."""

    page: str
    word: int
    position: int
    box: Box
    control: bool


def _tile(index: int, word: Image, box: Box, after: Image) -> Image:
    x, y, w, h = box
    before = word[y : y + h, x : x + w]
    if min(x, y) < 0 or before.shape != after.shape or before.shape[:2] != (h, w):
        raise ValueError(f"Вариант {index} выходит за границы слова")
    proposed = word.copy()
    proposed[y : y + h, x : x + w] = after
    changes = before.copy()
    changes[cv2.absdiff(before, after).max(2) > 18] = (224, 108, 0)
    tile = np.full((108, 1520, 3), 245 if index % 2 == 0 else 255, np.uint8)
    cv2.putText(tile, str(index), (6, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (55, 45, 36), 2)

    def center(image: Image, location: int, width: int, height: int) -> None:
        scale = min(width / image.shape[1], height / image.shape[0])
        enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        rows, cols = enlarged.shape[:2]
        top, left = 53 - rows // 2, location - cols // 2
        tile[top : top + rows, left : left + cols] = enlarged

    center(word, 355, 554, 100)
    center(proposed, 925, 554, 100)
    center(before, 1265, 92, 94)
    center(after, 1365, 92, 94)
    center(changes, 1467, 92, 94)
    return tile


def prepare(
    folder: Path, words: Mapping[int, Box], proposals: Sequence[tuple[Trial, Image]], *, seed: int = 1837
) -> None:
    """Заморозить варианты и подготовить перемешанные листы для второго агента.

    Args:
        folder: Партия с вырезками в source/<номер>.png и двумя независимыми TSV.
        words: Рамки слов x, y, ширина, высота в координатах соответствующей вырезки.
        proposals: Изменения по одной букве и пиксели именно её новой рамки.
        seed: Для воспроизводимости слепой проверки. Передавать агенту только judge и его чтение.
    """
    first, second = readings(folder / "first.tsv"), readings(folder / "second.tsv")
    if set(first) != set(second):
        raise ValueError("Наборы прочитанных слов различаются")
    ordered = list(proposals)
    random.Random(seed).shuffle(ordered)
    masked = folder / "judge"
    if any((folder / name).exists() for name in ("manifest.json", "patches.npz", "verdict.tsv")):
        raise FileExistsError("Для новой партии нужна отдельная папка")
    masked.mkdir()
    header = Picture.new("RGB", (1520, 46), "#183749")
    draw = ImageDraw.Draw(header)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    for label, center in [("№", 22), ("До", 355), ("Предложение", 925), ("До", 1265), ("После", 1365), ("Вклад", 1467)]:
        draw.text((center, 21), label, font=font, anchor="mm", fill="white")
    tiles = []
    sources: dict[str, Image] = {}
    patches = {}
    keys = []
    for n, (trial, after) in enumerate(ordered, 1):
        key = trial.page
        if not key.isdecimal() or trial.word not in first:
            raise ValueError(f"Неизвестный кадр или слово в пробе {n}")
        if key not in sources:
            frame = cv2.imread(str(folder / "source" / f"{key}.png"))
            if frame is None:
                raise ValueError(f"Нет вырезки {key}")
            sources[key] = frame
        x, y, w, h = trial.box
        left, top, width, height = words[trial.word]
        word = sources[key][top : top + height, left : left + width]
        tiles.append(_tile(n, word, (x - left, y - top, w, h), after))
        patches[f"before{n}"] = sources[key][y : y + h, x : x + w]
        patches[f"after{n}"] = after
        keys.append(f"{n}\t{trial.word}\t{trial.position}\n")
        if len(tiles) == 12 or n == len(ordered):
            image = np.vstack([np.asarray(header)[:, :, ::-1], *tiles])
            if not cv2.imwrite(str(masked / f"{(n + 11) // 12:02d}.png"), image):
                raise OSError("Ошибка записи листа")
            tiles.clear()
    (masked / "context.tsv").write_text("".join(keys))
    np.savez_compressed(folder / "patches.npz", allow_pickle=False, **patches)
    records = [asdict(trial) for trial, _ in ordered]
    (folder / "manifest.json").write_text(json.dumps(records, indent=1))


def decide(first: Reading, second: Reading, trial: Trial, answer: Verdict) -> str:
    """Изолировать контроли, разногласия, подмены и не подтверждённые разрывы."""
    if trial.control:
        return "control"
    if answer.decision == "reject":
        return "reject"
    if confirmed(first, second, trial.position, answer):
        return "accept"
    return "reserve"


def merge(canvas: Image, occupied: Mask, box: Box, before: Image, after: Image) -> None:
    """Перенести только изменения из проверенной пробы. При столкновении остановиться."""
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) < 1 or x + w > canvas.shape[1] or y + h > canvas.shape[0]:
        raise ValueError("Рамка выходит за границы кадра")
    region = canvas[y : y + h, x : x + w]
    marked = occupied[y : y + h, x : x + w]
    if region.shape != before.shape or after.shape != before.shape or occupied.shape != canvas.shape[:2]:
        raise ValueError("Размер вырезки отличается от проверенной рамки")
    changes = np.any(before != after, axis=2)
    if np.any(marked & changes) or not np.array_equal(region[~marked], before[~marked]):
        raise ValueError("Конфликт правок или изменился исходник")
    region[changes] = after[changes]
    marked[changes] = True


def apply(folder: Path, out: Path) -> dict[int, str]:
    """Собрать новые PNG из замороженной партии и TSV независимых чтений.

    Args:
        folder: Партия с source, manifest.json, patches.npz, first.tsv, second.tsv и verdict.tsv.
        out: Новая папка для вырезок и журнала решений.

    Returns:
        Решение по каждому проверенному ID с единицы.
    """
    first = readings(folder / "first.tsv")
    second = readings(folder / "second.tsv")
    records = json.loads((folder / "manifest.json").read_text())
    answers = verdicts(folder / "verdict.tsv", len(records))
    pages: dict[str, Image] = {}
    marks: dict[str, Mask] = {}
    decisions = {}
    with np.load(folder / "patches.npz", allow_pickle=False) as bundle:
        for index, row in enumerate(records, 1):
            trial = Trial(**row)
            key = trial.page
            if not key.isdecimal():
                raise ValueError(f"Недопустимый номер кадра {key}")
            if key not in pages:
                sheet = cv2.imread(str(folder / "source" / f"{key}.png"))
                if sheet is None:
                    raise ValueError(f"Нет вырезки {key}")
                pages[key] = sheet
                marks[key] = np.zeros(sheet.shape[:2], dtype=bool)
            decision = decide(first[trial.word], second[trial.word], trial, answers[index])
            decisions[index] = decision
            if decision == "accept":
                merge(pages[key], marks[key], trial.box, bundle[f"before{index}"], bundle[f"after{index}"])
    out.mkdir(parents=True, exist_ok=False)
    # Кадр без единого предложения также нужен для контроля отсутствия правок.
    for path in (folder / "source").glob("*.png"):
        if path.stem not in pages and path.stem.isdecimal():
            (out / path.name).write_bytes(path.read_bytes())
    for k, page in pages.items():
        if not cv2.imwrite(str(out / f"{k}.png"), page):
            raise OSError(f"Ошибка записи кадра {k}")
    (out / "decisions.json").write_text(json.dumps(decisions, indent=2) + "\n")
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    apply(args.folder, args.out)
