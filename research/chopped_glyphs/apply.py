"""Дорисовка на настоящих кадрах: python research/chopped_glyphs/apply.py МОДЕЛЬ ВЫХОД КАДР...

Берёт исходник и результат ``zones5``, находит изрубленные слова, читает их дважды, проверяет буквы краской и
дорисовывает образцом с той же страницы. ВЫХОД: ``дорисовано`` (копии),
``было-стало`` (исходник, ``zones5``, дорисовка), ``маска`` (что добавлено),
``места`` (слова крупно), ``список.csv`` — все спорные места, и дорисованные, и нет.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
from dataclasses import dataclass, field
from functools import partial
import hashlib
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare import bleed_guard, raster
from ink_glare.detect import ink_depth
from ink_glare.restore_folder import write_jpeg

from chopped_glyphs.ask import Effort, Question, Run, ask_all, render
from chopped_glyphs.common import EKO, EKO_DONE, OUT, Array, read, safe_output, write_png
from chopped_glyphs.draw import donor_layer, ink_colour, paint
from chopped_glyphs.find import SCORE, Word, find_words
from chopped_glyphs.glyphs import Library, letters_of
from chopped_glyphs.score import accepted_word
from chopped_glyphs.study import LOST, READ_LETTERS, READ_LINE, READ_PER_SHEET, judge_word, plain
from chopped_glyphs.views import cut, joint_sheet, letter_sheet, line_sheet, zoom
from ocr_utils_2._review import init_worker

# В слове, где есть изрубленная буква, у остальных букв закрывается и такой разрыв, px.
SHORT_GAP = 2
HEADER = ("кадр", "x", "y", "w", "h", "слово", "дорисованы", "не_дорисованы", "решение", "основание", "модель")


@dataclass
class Page:
    """Кадр в работе."""

    name: str
    before: Array
    after: Array
    words: list[Word]
    library: Library
    protected: tuple[bleed_guard.Box, ...] = ()
    guard: raster.Protection = field(default_factory=raster.Protection)


def open_page(name: str, source: Path = EKO, done: Path = EKO_DONE, work: Path | None = None) -> Page:
    """Читает кадр, ищет слова на проверку и собирает образцы букв; ``work`` — где держать распознанные слова."""
    before, after = read(source / f"{name}.jpg"), read(done / f"{name}.jpg")
    cache = OUT / "cache" / f"eko_{name}_after.json"
    if work is not None:
        mark = hashlib.sha256((done / f"{name}.jpg").read_bytes()).hexdigest()[:12]
        cache = work / f"{name}_{mark}.json"
    table = done / bleed_guard.TABLE
    path = source / f"{name}.jpg"
    protected = bleed_guard.load(table, [path])[path] if table.exists() else ()
    contours = done / raster.TABLE
    guard = raster.from_source(before, path, contours if contours.exists() else None)
    if guard.mask is not None:
        mark = hashlib.sha256(guard.mask).hexdigest()[:16]
        cache = cache.with_stem(f"{cache.stem}_raster_{mark}")
    visible = guard.hide(after)
    words = [
        w
        for w in find_words(guard.hide(before), visible)[0]
        if w.suspect and not guard.intersects(w.box) and not bleed_guard.intersects(w.box, protected)
    ]
    return Page(name, before, after, words, letters_of(visible, cache), protected, guard)


def read_words(
    page: Page,
    model: str,
    work: Path,
    seed: int = 0,
    *,
    run: Run | None = None,
    size: int = READ_PER_SHEET,
    effort: Effort = Effort.OFF,
    reading: str = "vote",
) -> list[dict[str, Any]]:
    """Один запрос на лист или независимые чтения по строке и отдельным буквам."""
    rows: list[dict[str, Any]] = [{} for _ in page.words]
    groups = [range(k, min(k + size, len(rows))) for k in range(0, len(rows), size)]
    joint = reading in ("joint", "adaptive")
    first_sheet = partial(joint_sheet, native=reading == "adaptive") if joint else line_sheet
    steps = [("read_line", READ_LINE, first_sheet)]
    if reading == "vote":
        steps.append(("read_letters", READ_LETTERS, letter_sheet))
    for prompt, schema, sheet in steps:
        questions = []
        for k, group in enumerate(groups):
            path = work / f"{page.name}_{prompt}_{k}.png"
            places = [(page.before, page.after, page.words[i].box) for i in group]
            write_png(path, sheet(places))
            questions.append(
                Question(
                    path,
                    render(prompt, count=len(group), joint=joint),
                    schema,
                    f"{page.name}:{prompt}:{seed}",
                )
            )
        for group, reply in zip(groups, ask_all(questions, model, seed, effort, run=run), strict=True):
            for row in reply.data.get("items", []):
                if isinstance(row, dict) and type(row.get("n")) is int and 1 <= row["n"] <= len(group):
                    rows[group[row["n"] - 1]][prompt] = row
    return rows


def restore_page(page: Page, rows: Sequence[dict[str, Any]], model: str) -> tuple[Array, Array, list[list[Any]]]:
    """Дорисованный кадр, добавленная краска и строки списка."""
    before, (after, paper) = ink_depth(page.before)[0], ink_depth(page.after)
    layer = np.zeros(after.shape, np.float32)
    out, notes = page.after.copy(), []
    for word, row in zip(page.words, rows, strict=True):
        note = [page.name, *word.box]
        common = accepted_word(row)
        # Без согласия двух чтений слово не дорисовывается, но изрубленность проверяется по чтению в строке.
        line = str(row.get("read_line", {}).get("text", ""))
        text, disputed = common or (plain(line), set())
        judged = judge_word(page.library, before, after, word.box, text, disputed)
        if judged is None:
            if word.score >= SCORE:
                why = "нет образца буквы на странице" if text else "не прочитано"
                notes.append([*note, text, "", "", "не дорисовано", why, model])
            continue
        fit, letters = judged
        broken = [letter for letter in letters if letter.gap >= LOST]
        if not broken:
            continue
        if common is None:
            spelled = "".join(str(c) for c in row.get("read_letters", {}).get("letters", []))
            left = "".join(letter.char for letter in broken)
            notes.append([*note, f"{line} / {spelled}", "", left, "не дорисовано", "чтения разошлись", model])
            continue
        # В изрубленном слове заодно закрываются и короткие разрывы: добавка не выходит за место разрыва.
        good = [letter for letter in letters if letter.accepted and letter.gap >= SHORT_GAP]
        bad = [letter for letter in broken if not letter.accepted and letter.char.isalpha()]
        x, y, w, h = word.box
        view = np.s_[max(y - 40, 0) : y + h + 40, max(x - 40, 0) : x + w + 40]
        added = donor_layer([fit.letters[letter.index] for letter in good], after.shape, after)
        if good:
            colour = ink_colour(page.after[view], after[view])
            out[view] = paint(out[view], added[view], paper[view], colour)
            layer = np.maximum(layer, added)
        done = "".join(letter.char for letter in good)
        left = "".join(letter.char for letter in bad)
        verdict = "дорисовано" if good and not bad else "частично" if good else "не дорисовано"
        weakest = min((letter.margin for letter in good), default=0.0)
        why = [f"два чтения, краска за букву (худший запас {weakest:.0f})"] if good else []
        notes.append([*note, text, done, left, verdict, "; ".join(why + [f"{b.char}: {b.why}" for b in bad]), model])
    bleed_guard.preserve(page.before, out, page.protected, layer)
    page.guard.preserve(page.before, out, layer)
    return out, layer, notes


def places(page: Page, done: Array, notes: Sequence[Sequence[Any]]) -> Array | None:
    """Дорисованные слова крупно: исходник, ``zones5``, дорисовка."""
    tiles = []
    for note in notes:
        if not note[6]:
            continue
        x, y, w, h = note[1:5]
        box = (x - 12, y - 10, min(w + 24, 330), h + 20)
        tile = np.vstack([cut(image, box) for image in (page.before, page.after, done)])
        canvas = np.full((250, 336, 3), 255, np.uint8)
        canvas[: min(tile.shape[0], 250), : tile.shape[1]] = tile[:250]
        tiles.append(zoom(canvas, 2))
    if not tiles:
        return None
    blank = np.full_like(tiles[0], 255)
    tiles += [blank] * (-len(tiles) % 3)
    return np.vstack([np.hstack(tiles[k : k + 3]) for k in range(0, len(tiles), 3)])


def main(model: str, target: str, *names: str) -> None:
    """Обрабатывает кадры и дописывает общий список."""
    out = safe_output(Path(target))
    folders = {name: safe_output(out / name) for name in ("дорисовано", "было-стало", "маска", "места")}
    work = safe_output(OUT / "cache" / "sheets")
    listed: list[list[Any]] = []
    for name in names:
        page = open_page(name)
        done, layer, notes = restore_page(page, read_words(page, model, work), model)
        with Image.open(EKO_DONE / f"{name}.jpg") as source:
            write_jpeg(folders["дорисовано"] / f"{name}.jpg", done, 98, source)
        gap = np.full((done.shape[0], 40, 3), (0, 0, 255), np.uint8)
        write_jpeg(folders["было-стало"] / f"{name}.jpg", np.hstack([page.before, gap, page.after, gap, done]), 90)
        write_png(folders["маска"] / f"{name}.png", (layer * 255).astype(np.uint8))
        sheet = places(page, done, notes)
        if sheet is not None:
            write_png(folders["места"] / f"{name}.png", sheet)
        listed += notes
        drawn = sum(len(n[6]) for n in notes)
        kinds = {k: sum(n[8] == k for n in notes) for k in ("дорисовано", "частично", "не дорисовано")}
        changed = int((done != page.after).any(2).sum())
        print(
            name, "слов на проверку", len(page.words), kinds, "букв дорисовано", drawn, "пикселей", changed, flush=True
        )
    with (out / "список.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(listed)


if __name__ == "__main__":
    init_worker()
    cv2.setNumThreads(4)
    main(*sys.argv[1:])
