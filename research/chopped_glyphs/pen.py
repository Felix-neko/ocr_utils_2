"""Дорисовка линиями моделей, без букв-образцов: pen.py --before ПАПКА --after ПАПКА --out ВЫХОД КАДР...

Штрихи проводит только модель. Целые буквы страницы она видит как референс, а рамка буквы — подсказка;
если место ненадёжно, модель ищет изрубленные буквы в слове сама. Линии притягиваются к уцелевшей краске,
и она же их проверяет.
ВЫХОД: ``МОДЕЛЬ/дорисовано``, ``МОДЕЛЬ/маска``, ``МОДЕЛЬ/было-стало`` (исходник, ``zones5``, итог),
``сравнение/КАДР_N.png`` — все модели на одних словах, ``список.csv``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from dataclasses import dataclass, field, replace
import math
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare import bleed_guard
from ink_glare.detect import ink_depth
from ink_glare.restore_folder import write_jpeg

from chopped_glyphs.apply import Page, open_page, read_words
from chopped_glyphs.ask import (
    AGY,
    CLAUDE,
    CODEX,
    Answer,
    Effort,
    Question,
    QuotaStopError,
    Run,
    ask_all,
    credits,
    items,
    render,
)
from chopped_glyphs.common import Array, safe_output, write_png
from chopped_glyphs.draw import (
    SNAP,
    framed_axis,
    ink_colour,
    keep_real,
    line_layer,
    paint,
    seen_ink,
    snap,
    stroke_width,
)
from chopped_glyphs.find import SCORE
from chopped_glyphs.lines import LINES, SIDE, VARIANTS, WIDE, Variant, anatomy, rows_of
from chopped_glyphs.sheets import label
from chopped_glyphs.study import LOST, judge_word, plain
from chopped_glyphs.views import Box, Window, cut, word_view, zoom
from ocr_utils_2._review import init_worker

# Полный скелет остаётся доступен по явному имени старого варианта.
DEFAULT_VARIANT = {"deepseek": "low_anatomy", **dict.fromkeys((*CODEX, *CLAUDE, *AGY), "gaps")}


def variant_of(name: str) -> Variant:
    """По умолчанию модели подписок достраивают только пропуски."""
    model, _, chosen = name.partition(":")
    return VARIANTS[chosen or DEFAULT_VARIANT[model]]


# Место буквы по образцу ненадёжно: рамок модели не даём, буквы в слове она ищет сама.
MISPLACED = ("шрифт слова не похож на образцы", "образец не лёг на краску")
# Краска не подтвердила букву: рисуем, если за неё решило голосование прочтений.
UNSURE = "краска не отличает"
# В окне есть что дорисовывать, если у какой-то буквы разрыв не короче, px.
SHORT_GAP = 1.5
MARKS = "«»,.;:-()!?"
# Доля линий буквы, лежащая на уцелевшей краске, и доля этой краски, накрытая линиями; ниже — не рисуем.
ON_INK, COVERED = 0.35, 0.6
# На столько px штрих может выйти за рамку буквы.
SPILL = 4
HEADER = (
    "кадр",
    "x",
    "y",
    "w",
    "h",
    "слово",
    "буквы",
    "рамка",
    "модель",
    "дорисованы",
    "отклонены",
    "основание",
    "не_отданы",
    "отличие",
)


@dataclass
class Task:
    """Соседние изрубленные буквы одного слова в одном окне; без ``letters`` модель ищет их сама."""

    page: str
    box: Box
    text: str
    window: Window
    letters: list[tuple[int, str, Box]] = field(default_factory=list)
    # Изрубленные буквы, которые модели не отданы, и почему.
    skipped: str = ""


@dataclass
class Drawn:
    """Что вышло у модели на одной задаче."""

    lines: list[Array] = field(default_factory=list)
    done: str = ""
    refused: list[str] = field(default_factory=list)
    # Отличие каждой нарисованной буквы от целой, доли высоты.
    errors: list[float] = field(default_factory=list)


def window_around(boxes: Sequence[Box]) -> Window:
    """Окно с полем вокруг рамок."""
    x0, y0 = min(b[0] for b in boxes) - 10, min(b[1] for b in boxes) - 8
    x1, y1 = max(b[0] + b[2] for b in boxes) + 10, max(b[1] + b[3] for b in boxes) + 8
    return Window(x0, y0, x1 - x0, y1 - y0, min(SIDE / max(x1 - x0, y1 - y0), 14))


def passes_of(row: dict[str, Any]) -> list[str]:
    """Прочтения слова одной моделью: в строке и по буквам."""
    line = plain(str(row.get("read_line", {}).get("text", "")))
    return [line, plain("".join(str(c) for c in row.get("read_letters", {}).get("letters", [])))]


def vote(passes: Sequence[str]) -> tuple[str, list[int]] | None:
    """Слово, за которое большинство прочтений, и число несогласных по каждой букве; пустое прочтение — несогласие."""
    cores = [p.strip(MARKS) for p in passes]
    lengths = Counter(len(c) for c in cores if c)
    if not lengths:
        return None
    size, _ = lengths.most_common(1)[0]
    fit = [c for c in cores if len(c) == size]
    word, against = "", []
    for column in zip(*fit, strict=True):
        best, count = Counter(c.lower() for c in column).most_common(1)[0]
        # Регистр — по первому прочтению с этой буквой: оно сделано по строке.
        word += next(c for c in column if c.lower() == best)
        against.append(len(cores) - count)
    source = next((p for p in passes if len(p.strip(MARKS)) == size), word)
    start = len(source) - len(source.lstrip(MARKS))
    whole = source[:start] + word + source[start + size :]
    return whole, [0] * start + against + [0] * (len(whole) - start - size)


def tied(passes: Sequence[str]) -> bool:
    """Нужно ли третье мнение: есть буква, за которую меньше трёх прочтений из четырёх."""
    voted = vote(passes)
    return voted is None or max(voted[1], default=0) > 1


def tasks_of(page: Page, readings: Sequence[Sequence[str]]) -> list[Task]:
    """Слова с изрубленными буквами; ``readings`` — прочтения каждого слова кадра."""
    before, after = ink_depth(page.before)[0], ink_depth(page.after)[0]
    out = []
    for word, passes in zip(page.words, readings, strict=True):
        voted = vote(passes)
        if voted is None:
            continue
        text, against = voted
        # Из четырёх прочтений допустимо одно несогласное, из шести — два.
        disputed = {k for k, n in enumerate(against) if n > (len(passes) - 1) // 2}
        core = text.strip(MARKS)
        # Цифры, обозначения и имена смыслом не проверить.
        if not core.replace("-", "").isalpha() or len(core) < 2 or not core[1:].islower():
            continue
        judged = judge_word(page.library, before, after, word.box, text, disputed)
        letters = judged[1] if judged else []
        bad = [k for k in letters if k.gap >= LOST and k.char.isalpha()]
        if judged is None or any(k.why in MISPLACED for k in bad):
            if (word.score >= SCORE or bad) and not disputed:
                out.append(Task(page.name, word.box, text, window_around([word.box])))
            continue
        if not bad:
            continue
        start = len(out)
        given = set()
        chunks: list[list[tuple[int, str, Box]]] = []
        group: list[tuple[int, str, Box]] = []
        for letter in letters:
            unsure = letter.why.startswith(UNSURE) and letter.index not in disputed
            if not (letter.accepted or unsure):
                continue
            given.add(letter.index)
            placed = judged[0].letters[letter.index]
            h, w = placed.glyph.depth.shape
            box = (placed.left, placed.top, w, h)
            if group and box[0] + w - group[0][2][0] >= WIDE - 20:
                chunks.append(group)
                group = []
            group.append((letter.index, letter.char, box))
        chunks.append(group)
        # Окно, где все буквы целые, не спрашиваем: это только расход.
        torn = {k.index for k in letters if k.gap >= SHORT_GAP}
        for chunk in chunks:
            if any(g[0] in torn for g in chunk):
                out.append(Task(page.name, word.box, text, window_around([g[2] for g in chunk]), chunk))
        left = "; ".join(f"{k.char}: {k.why}" for k in bad if k.index not in given)
        for task in out[start:]:
            task.skipped = left
    return out


def single_pass(row: dict[str, Any]) -> list[str]:
    """При единственном чтении пропускаем все неуверенные слова, голос не дублируем."""
    line = passes_of(row)[0]
    return [line] if row.get("read_line", {}).get("sure") is True and "?" not in line and line else []


def repeat_indices(page: Page, first: Sequence[dict[str, Any]]) -> list[int]:
    """Повторяем при сомнении чтеца, неполном согласии или слабой опоре на краску."""
    before, after = ink_depth(page.before)[0], ink_depth(page.after)[0]
    again = []
    for k, (word, row) in enumerate(zip(page.words, first, strict=True)):
        line, letters = passes_of(row)
        sure = row.get("read_line", {}).get("sure") is True
        if not sure or not line or line != letters or "?" in line:
            again.append(k)
            continue
        judged = judge_word(page.library, before, after, word.box, line)
        if not judged or not all(g.accepted for g in judged[1] if g.char.isalpha()):
            again.append(k)
    return again


def readings_of(
    pages: Sequence[Page],
    work: Path,
    readers: Sequence[str],
    judge: str,
    *,
    run: Run | None = None,
    size: int = 5,
    effort: Effort = Effort.OFF,
    selective: bool = False,
    reading: str = "vote",
) -> list[list[list[str]]]:
    """Один запрос на лист или голосование с дополнительным чтением в спорных местах."""

    def read(turn: int, model: str, chosen: Sequence[Page], *, enlarge: bool = False) -> list[list[dict[str, Any]]]:
        suffix = "_крупно" if enlarge else ""
        folder = safe_output(work / f"чтение_{turn}_{model}{suffix}")
        # Кадры по очереди: иначе процессов моделей слишком много. Повтор той же модели — новый вопрос, не из кэша.
        seed = [*readers, judge][:turn].count(model)
        return [
            read_words(
                page,
                model,
                folder,
                seed,
                run=run,
                size=size,
                effort=effort if model != "deepseek" else Effort.OFF,
                reading="joint" if enlarge else reading,
            )
            if page.words
            else []
            for page in chosen
        ]

    first = read(0, readers[0], pages)
    if reading == "adaptive":
        # Один ответ на слово. Меняем масштаб только при сомнении или пропуске, не дублируем голоса.
        missing = [[k for k, row in enumerate(rows) if not single_pass(row)] for rows in first]
        retry = [replace(p, words=[p.words[k] for k in ks]) for p, ks in zip(pages, missing, strict=True)]
        for rows, ks, extra in zip(first, missing, read(0, readers[0], retry, enlarge=True), strict=True):
            for k, reply in zip(ks, extra, strict=True):
                rows[k] = reply
    if reading != "vote":
        return [[single_pass(a) for a in one] for one in first]
    out = [[passes_of(a) for a in one] for one in first]
    if selective:
        needed = [repeat_indices(page, one) for page, one in zip(pages, first, strict=True)]
    else:
        needed = [list(range(len(one))) for one in first]
    again = [replace(page, words=[page.words[k] for k in ks]) for page, ks in zip(pages, needed, strict=True)]
    for rows, ks, extra in zip(out, needed, read(1, readers[1], again), strict=True):
        for k, row in zip(ks, extra, strict=True):
            rows[k] += passes_of(row)
    hard = [[k for k, passes in enumerate(rows) if len(passes) == 4 and tied(passes)] for rows in out]
    print("слов", sum(map(len, out)), "повторно", sum(map(len, needed)), "спорных", sum(map(len, hard)), flush=True)
    parts = [replace(page, words=[page.words[k] for k in ks]) for page, ks in zip(pages, hard, strict=True)]
    for rows, ks, extra in zip(out, hard, read(2, judge, parts), strict=True):
        for k, row in zip(ks, extra, strict=True):
            rows[k] += passes_of(row)
    return out


def sample_of(page: Page, char: str, box: Box) -> Array | None:
    """Целая буква этой страницы: модель смотрит на неё, в кадр она не попадает."""
    found = page.library.near(char, box[0] + box[2] / 2, box[1] + box[3] / 2)
    return cv2.copyMakeBorder(found[0].depth, 6, 6, 6, 6, cv2.BORDER_CONSTANT) if found else None


def strip_of(samples: Sequence[Array], width: int) -> Array:
    """Полоса целых букв с осью штрихов зелёным."""
    scale, high, tiles = 5, max(s.shape[0] for s in samples), []
    for sample in samples:
        depth = cv2.copyMakeBorder(sample, 0, high - sample.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        grey = np.asarray(255 - np.clip(depth, 0, 1) * 200, np.uint8)
        tile = zoom(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), scale)
        axis = cv2.resize(
            framed_axis(depth).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
        )
        tile[axis > 0] = (0, 170, 0)
        tiles.append(tile)
    row = np.hstack(tiles)
    if row.shape[1] > width:
        row = zoom(row, width / row.shape[1])[:, :width]
    return cv2.copyMakeBorder(row, 6, 14, 0, width - row.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))


def shape_error(lines: Sequence[Array], sample: Array) -> float:
    """Насколько линии отличаются от оси целой буквы, в долях её высоты: среднее расстояние в обе стороны."""
    axis = np.argwhere(framed_axis(sample))[:, ::-1].astype(np.float32)
    canvas = np.zeros((400, 400), np.uint8)
    points = np.vstack(lines)
    low = points.min(0) - 5
    for line in lines:
        cv2.polylines(canvas, [np.round(line - low).astype(np.int32)], False, 1, 1)
    drawn = np.argwhere(canvas)[:, ::-1].astype(np.float32)
    if len(axis) < 5 or len(drawn) < 5:
        return 1.0
    size = float(np.ptp(axis[:, 1]))
    one, two = axis - (axis.min(0) + axis.max(0)) / 2, drawn - (drawn.min(0) + drawn.max(0)) / 2
    apart = np.hypot(*np.moveaxis(one[:, None] - two[None], -1, 0))
    return float((apart.min(0).mean() + apart.min(1).mean()) / 2 / size)


def focused_question(
    page: Page, task: Task, n: int, box: Box, k: int, work: Path, *, crop: bool, grid: bool = True
) -> tuple[Task, Question]:
    """Запрос на одну известную букву. Номер в слове от 1, рамка в координатах кадра, проверена отдельно.

    Возвращает задание для draw_task с тем же окном. При grid=False шкала 0..1000 занимает всю картинку.
    """
    if not 1 <= n <= len(task.text) or not task.text[n - 1].isalpha():
        raise ValueError(f"Слово {task.text!r} не содержит буквы под номером {n}")
    x, y, w, h = box
    left, top, width, height = task.box
    if (
        page.name != task.page
        or min(w, h) <= 0
        or not left <= x + w / 2 < left + width
        or not top <= y + h / 2 < top + height
    ):
        raise ValueError(f"Рамка {box} не соответствует слову {task.text!r} на кадре {page.name}")
    char = task.text[n - 1]
    window = window_around([box if crop else task.box])
    target = replace(task, window=window, letters=[(n - 1, char, box)], skipped="")
    caption = char if crop else task.text
    variant = VARIANTS["gaps"] if grid else replace(VARIANTS["gaps"], grid=0)
    question = question_of(page, target, variant, k, work, target_text=caption)
    return target, question


def question_of(
    page: Page,
    task: Task,
    variant: Variant,
    k: int,
    work: Path,
    *,
    target_text: str | None = None,
    reference: bool = True,
) -> Question:
    """Увеличенное слово с сеткой и рамками; в тексте — какую букву получить в каждой рамке."""
    glyphs = []
    for n, (_, char, (x, y, w, h)) in enumerate(task.letters, 1):
        (x0, y0), (x1, y1) = task.window.to_model(x - 0.5, y - 0.5), task.window.to_model(x + w - 0.5, y + h - 0.5)
        note = anatomy("en").get(char.lower(), "")
        glyphs.append({"n": n, "char": char, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "anatomy": note})
    frames = [(n, box) for n, (_, _, box) in enumerate(task.letters, 1)]
    path = safe_output(work / "линии") / f"{page.name}_{variant.name}_{k}.png"
    picture = word_view(page.after, task.window, frames, variant.grid)
    # Без сетки промпт задаёт координаты от краёв картинки. Любая полоса сверху сместит все точки по y.
    samples = {}
    if variant.grid and reference:
        chars = dict.fromkeys(g[1] for g in task.letters) if task.letters else dict.fromkeys(task.text.lower())
        samples = {c: s for c in chars if c.isalpha() and (s := sample_of(page, c, task.box)) is not None}
    if samples:
        picture = np.vstack([strip_of(list(samples.values()), picture.shape[1]), picture])
    write_png(path, picture)
    word = task.text[task.letters[0][0] : task.letters[-1][0] + 1] if task.letters else task.text
    prompt = render(
        "lines",
        word=word if target_text is None else target_text,
        grid=bool(variant.grid),
        glyphs=glyphs,
        anatomy=variant.anatomy,
        describe=variant.describe,
        example=False,
        may_refuse=variant.may_refuse,
        review=False,
        choose=target_text is None,
        reference=" ".join(samples),
        gaps=variant.gaps,
        main_only=variant.main_only,
        previous="[]",
    )
    fields: dict[str, Any] = {"n": {"type": "integer"}, "refuse": {"type": "boolean"}, "lines": LINES}
    if variant.describe:
        fields = {"n": fields["n"], "seen": {"type": "string"}, **fields}
    return Question(path, prompt, items(fields), f"{page.name}:pen:{k}")


def support(lines: Sequence[Array], seen: Array, width: float, box: Box) -> tuple[float, float]:
    """Доля линий на уцелевшей краске и доля краски рамки, накрытая линиями."""
    thin, wide = np.zeros(seen.shape, np.uint8), np.zeros(seen.shape, np.uint8)
    for line in lines:
        spots = np.round(line * 16).astype(np.int32)
        cv2.polylines(thin, [spots], False, 1, 1, cv2.LINE_8, 4)
        cv2.polylines(wide, [spots], False, 1, round(width) + 4, cv2.LINE_8, 4)
    x, y, w, h = box
    inside = seen[y : y + h, x : x + w]
    covered = wide[y : y + h, x : x + w] > 0
    return float(seen[thin > 0].mean()) if thin.any() else 0.0, float((inside & covered).sum() / max(inside.sum(), 1))


def expected(task: Task, n: int, box: Box, left: int) -> bool:
    """Стоит ли найденная моделью буква примерно там, где ей место в слове."""
    step = task.box[2] / len(task.text)
    return abs(left + box[0] + box[2] / 2 - (task.box[0] + (n + 0.5) * step)) < 1.3 * step


def fill(line: Array, depth: Array) -> Array:
    """Добавка у разрывов: серое рядом закрашивается, целые штрихи не утолщаются, край круче прежнего полутонового."""
    near = cv2.dilate((keep_real(line, depth) > 0.3).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # Модель иногда продлевает линию вдоль уцелевшего штриха. За пределами стыка оставляем его как был.
    sharp = np.clip((line - 0.25) / 0.5, 0, 1)
    return np.where(near, sharp, 0)


def join_ends(lines: Sequence[Sequence[tuple[float, float]]], seen: Array) -> list[Array]:
    """Концы линий, проведённых через разрывы, ставятся на ближайшую краску; линия, не тронувшая краску, выпадает."""
    ink = np.argwhere(seen)[:, ::-1].astype(np.float32)
    out = []
    for line in lines:
        points = np.array(line, np.float32)
        if len(points) < 2 or not len(ink):
            continue
        touched = 0
        for end in (0, -1):
            away = np.hypot(*(ink - points[end]).T)
            nearest = int(away.argmin())
            if away[nearest] <= SNAP:
                points[end] = ink[nearest]
                touched += 1
        if touched:
            out.append(points)
    return out


def draw_task(
    page: Page, task: Task, rows: Sequence[dict[str, Any]], before: Array, after: Array, gaps: bool = False
) -> tuple[Drawn, Box, Array]:
    """Линии модели на краске: притягивание, проверка, добавка в окне вокруг слова."""
    window = task.window
    x0, y0 = max(window.x - 20, 0), max(window.y - 20, 0)
    x1, y1 = min(window.x + window.w + 20, after.shape[1]), min(window.y + window.h + 20, after.shape[0])
    view = np.s_[y0:y1, x0:x1]
    depth, seen = after[view], seen_ink(before[view], after[view])
    width = stroke_width(after[max(y0 - 40, 0) : y1 + 40, max(x0 - 180, 0) : x1 + 180])
    layer, drawn = np.zeros_like(depth), Drawn()
    for row in rows:
        n = row["n"] - 1
        if not 0 <= n < len(task.letters or task.text):
            continue
        char = task.letters[n][1] if task.letters else task.text[n]
        if row["refuse"] or not row["lines"]:
            drawn.refused.append(f"{char}: отказ модели")
            continue
        local = [[(p[0] - x0, p[1] - y0) for p in (window.to_frame(q) for q in line)] for line in row["lines"]]
        pulled = join_ends(local, seen) if gaps else snap(local, seen, width)
        if not pulled:
            drawn.refused.append(f"{char}: мимо краски")
            continue
        if task.letters:
            x, y, w, h = task.letters[n][2]
            box = (max(x - x0, 0), max(y - y0, 0), w, h)
        else:
            points = np.vstack(pulled)
            (a, b), (c, d) = np.floor(points.min(0) - width / 2), np.ceil(points.max(0) + width / 2)
            box = (max(int(a), 0), max(int(b), 0), int(c - a) + 1, int(d - b) + 1)
        on_ink, covered = support(pulled, seen, width, box)
        # Кусок штриха может стоять у края буквы, поэтому место сверяем только у целого скелета.
        if not gaps and not task.letters and not expected(task, n, box, x0):
            drawn.refused.append(f"{char}: не на своём месте")
            continue
        if not gaps and (on_ink < ON_INK or covered < COVERED):
            drawn.refused.append(f"{char}: мимо краски ({on_ink:.2f}, {covered:.2f})")
            continue
        x, y, w, h = box
        own = np.zeros_like(depth)
        part = np.s_[max(y - SPILL, 0) : y + h + SPILL, max(x - SPILL, 0) : x + w + SPILL]
        blank = np.zeros_like(depth)
        own[part] = fill(line_layer(pulled, depth.shape, width, blank), depth)[part]
        if not (own > 0.02).any():
            drawn.refused.append(f"{char}: нет добавки в разрыве")
            continue
        layer = np.maximum(layer, own)
        drawn.done += char
        sample = sample_of(page, char, task.box)
        drawn.errors.append(shape_error(pulled, sample) if sample is not None and not gaps else 0.0)
        drawn.lines += [line + np.array([x0, y0], np.float32) for line in pulled]
    return drawn, (x0, y0, x1 - x0, y1 - y0), layer


def restore(
    page: Page, tasks: Sequence[Task], replies: Sequence[list[dict[str, Any]]], gaps: Sequence[bool] = ()
) -> tuple[Array, Array, list[Drawn]]:
    """Кадр с линиями одной модели, добавка и итог по задачам."""
    before, (after, paper) = ink_depth(page.before)[0], ink_depth(page.after)
    out, layer, results = page.after.copy(), np.zeros(after.shape, np.float32), []
    for k, (task, rows) in enumerate(zip(tasks, replies, strict=True)):
        only = bool(gaps) and gaps[k]
        drawn, (x, y, w, h), added = draw_task(page, task, rows, before, after, only)
        view = np.s_[y : y + h, x : x + w]
        out[view] = paint(out[view], added, paper[view], ink_colour(page.after[view], after[view]))
        layer[view] = np.maximum(layer[view], added)
        results.append(drawn)
    bleed_guard.preserve(page.before, out, page.protected, layer)
    page.guard.preserve(page.before, out, layer)
    return out, layer, results


def with_lines(image: Array, box: Box, lines: Sequence[Array], scale: int) -> Array:
    """Вырез с линиями модели красным."""
    tile = zoom(cut(image, box), scale)
    for line in lines:
        spots = np.round((line - np.array(box[:2]) + 0.5) * scale * 16).astype(np.int32)
        cv2.polylines(tile, [spots], False, (0, 0, 230), 2, cv2.LINE_AA, 4)
    return tile


def sheets(page: Page, tasks: Sequence[Task], done: dict[str, tuple[Array, list[Drawn]]], per: int = 10) -> list[Array]:
    """Строка на задачу: исходник, ``zones5``, затем линии и итог каждой модели; всё подписано."""
    # Одной модели хватает места на слово пошире.
    scale, wide, high = 2, 320 if len(done) == 1 else 215, 62
    names = ["исходник", "zones5", *(f"{m}: {w}" for m in done for w in ("линии", "итог"))]
    rows = []
    for k, task in enumerate(tasks):
        w = task.window
        # У слова без рамок целевая буква может оказаться на самом краю окна.
        width, height = max(wide, w.w), max(high, w.h)
        box = (w.x - (width - w.w) // 2, w.y - (height - w.h) // 2, width, height)
        tiles = [zoom(cut(page.before, box), scale), zoom(cut(page.after, box), scale)]
        for image, results in done.values():
            tiles += [
                with_lines(page.after, box, [line for r in results for line in r.lines], scale),
                zoom(cut(image, box), scale),
            ]
        if width > wide:
            size = (wide * scale, max(1, round(height * scale * wide / width)))
            tiles = [cv2.resize(t, size, interpolation=cv2.INTER_AREA) for t in tiles]
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        body = np.hstack(tiles)
        head = np.full((30, body.shape[1], 3), 255, np.uint8)
        need = "".join(c for _, c, _ in task.letters) or "ищет модель"
        notes = "   ".join(f"{m}: {r[k].done or '—'}" for m, (_, r) in done.items())
        left = f"   не отданы — {task.skipped}" if task.skipped else ""
        label(head, f"{k + 1}. {task.text}   нужны: {need}   дорисованы — {notes}{left}", (4, 4))
        rows.append(np.vstack([head, body]))
    out = []
    for start in range(0, len(rows), per):
        top = np.full((30, rows[0].shape[1], 3), 225, np.uint8)
        for column, name in enumerate(names):
            label(top, name, (column * (wide * scale + 6) + 4, 4))
        out.append(np.vstack([top, *rows[start : start + per]]))
    return out


def drawer(name: str, task: Task) -> str:
    """Кто проводит линии: у пары ``первая+вторая`` слова без рамок, они труднее, достаются второй."""
    first, _, second = name.partition("+")
    return second if second and not task.letters else first


def validate(models: str, readers: Sequence[str], judge: str, reading: str = "vote") -> None:
    """Проверяем все имена перед первым запросом, включая запасные варианты."""
    if reading not in ("line", "joint", "vote", "adaptive"):
        raise ValueError(f"Неизвестный режим чтения: {reading}")
    if reading != "vote" and len(readers) != 1:
        raise ValueError("Для режима без голосования укажите одного чтеца")
    if reading == "vote" and len(readers) != 2:
        raise ValueError("Нужно два чтеца, например terra,astra")
    for model in (*readers, judge):
        if model not in DEFAULT_VARIANT:
            raise ValueError(f"Неизвестная модель чтения: {model}")
    for pair in models.split(","):
        parts = pair.split("+")
        if len(parts) > 2:
            raise ValueError(f"Ожидалась модель или пара: {pair}")
        for spec in parts:
            model, sep, variant = spec.partition(":")
            if model not in DEFAULT_VARIANT or (sep and variant not in VARIANTS):
                raise ValueError(f"Неизвестная модель или вариант: {spec}")


def estimate_page(count: int, size: int, readers: Sequence[str], models: str, reading: str = "vote") -> str:
    """Грубая оценка без кэша, по журналу 0661. Судья и доля повторов заранее неизвестны."""
    sheets_count = (2 if reading == "vote" else 1) * math.ceil(count / size)
    windows = round(39 * count / 154)
    message = f"слов {count}, на чтеца {sheets_count} запросов, ориентир для линий {windows} окон"
    if reading == "adaptive":
        message += f", повторное чтение крупно ≈{math.ceil(round(count * 7 / 118) / size)} листов"
    if all(m in CODEX for m in readers) and all(
        part.split(":")[0] in CODEX for pair in models.split(",") for part in pair.split("+")
    ):

        def cost(model: str, draw: bool) -> float:
            # Ровно те же счётчики, что в codex.md, включая попадания в кэш провайдера.
            if draw and model == "sol":
                stats = (1688396, 1338814, 41239, 39)
            elif draw:
                stats = (818787, 327636, 30935, 39)
            elif model == "sol" and reading == "adaptive":
                # На 118 словах 24 листа 1:1 и два повторных с увеличением, в расчёте на 24 исходных.
                stats = (336813 + 34432, 254976 + 21248, 3539 + 811, 24)
            elif model == "sol" and reading == "joint":
                stats = (620551, 329344, 2931, 31)
            elif model == "sol" and reading == "line":
                stats = (515236, 286848, 3470, 31)
            else:
                stats = (1796838, 102912, 13633, 126)
            inputs, hits, outputs, calls = stats
            usage = dict(input_tokens=inputs, cached_input_tokens=hits, output_tokens=outputs)
            return credits(model, usage) / calls

        amount = sheets_count * sum(cost(m, False) for m in readers)
        for pair in models.split(","):
            rates = [cost(spec.split(":")[0], True) for spec in pair.split("+")]
            amount += windows * (rates[0] * 28 + rates[-1] * 11) / 39
        message += f", ≈{amount:.1f} кредитов Standard без судьи и повторных попыток"
    return message


def main(
    source: Path,
    done: Path,
    target: Path,
    models: str,
    readers: Sequence[str],
    judge: str,
    names: Sequence[str],
    *,
    run: Run | None = None,
    size: int = 5,
    effort: Effort = Effort.OFF,
    draw_effort: Effort | None = None,
    selective: bool = False,
    reading: str = "vote",
    estimate: bool = False,
) -> None:
    """Дорисовывает кадры ``names``: ``source`` — исходники, ``done`` — они же после ``zones5``."""
    validate(models, readers, judge, reading)
    if not names or len(set(names)) != len(names) or any(Path(n).name != n or not n for n in names):
        raise ValueError("Нужны уникальные имена кадров без пути")
    if target.resolve().is_relative_to(source.resolve()) or target.resolve().is_relative_to(done.resolve()):
        raise ValueError("Папка выхода должна быть вне входных папок")
    out = safe_output(target)
    run = run or Run(log=out / "расход.jsonl")
    work = safe_output(out / ".работа")
    many = len(names)
    with ProcessPoolExecutor(8, mp_context=mp.get_context("forkserver"), initializer=init_worker) as pool:
        pages = list(pool.map(open_page, names, [source] * many, [done] * many, [work] * many))
        if estimate:
            for page in pages:
                print(page.name, estimate_page(len(page.words), size, readers, models, reading))
            return
        readings = readings_of(
            pages, work, readers, judge, run=run, size=size, effort=effort, selective=selective, reading=reading
        )
        ready = list(zip(pages, pool.map(tasks_of, pages, readings), strict=True))
    wanted = [m for m in models.split(",") if m]
    print(
        {p.name: (len(t), sum(len(k.letters) for k in t), sum(not k.letters for k in t)) for p, t in ready}, flush=True
    )
    results: dict[str, dict[str, tuple[Array, list[Drawn]]]] = {p.name: {} for p, _ in ready}
    listed = []
    flat = [(page, k, task) for page, tasks in ready for k, task in enumerate(tasks)]
    asked = {
        (name, single): [
            (at, question_of(page, task, variant_of(single), k, work))
            for at, (page, k, task) in enumerate(flat)
            if drawer(name, task) == single
        ]
        for name in wanted
        for single in name.split("+")
    }

    def ask(name: str) -> list[Answer]:
        found: dict[int, Answer] = {}
        for single in name.split("+"):
            mine = asked[name, single]
            level = draw_effort if draw_effort is not None else effort
            if level is Effort.OFF or single.partition(":")[0] == "deepseek":
                level = variant_of(single).effort
            tokens = 16000 if level is not Effort.OFF else 8000
            replies = ask_all([q for _, q in mine], single.partition(":")[0], 0, level, tokens, run=run) if mine else []
            found |= dict(zip([at for at, _ in mine], replies, strict=True))
        return [found[at] for at in range(len(flat))]

    with ThreadPoolExecutor(max(len(wanted), 1)) as threads:
        everything = list(threads.map(ask, wanted))
    for model, answers in zip(wanted, everything, strict=True):
        replies = [rows_of(a.data) for a in answers]
        usd = sum(a.usd for a in answers if not a.cached)
        letters = refused = 0
        for page, tasks in ready:
            mine, replies = replies[: len(tasks)], replies[len(tasks) :]
            image, layer, drawn = restore(page, tasks, mine, [variant_of(drawer(model, t)).gaps for t in tasks])
            results[page.name][model] = image, drawn
            home = out / model.replace(":", "_")
            with Image.open(done / f"{page.name}.jpg") as origin:
                write_jpeg(safe_output(home / "дорисовано") / f"{page.name}.jpg", image, 98, origin)
            gap = np.full((image.shape[0], 40, 3), (0, 0, 255), np.uint8)
            both = np.hstack([page.before, gap, page.after, gap, image])
            write_jpeg(safe_output(home / "было-стало") / f"{page.name}.jpg", both, 90)
            write_png(
                safe_output(home / "маска") / f"{page.name}.png",
                (layer * 255).astype(np.uint8),
            )
            for task, got in zip(tasks, drawn, strict=True):
                need = "".join(c for _, c, _ in task.letters)
                kind = "код" if task.letters else "модель"
                listed.append(
                    [
                        page.name,
                        *task.box,
                        task.text,
                        need,
                        kind,
                        model,
                        got.done,
                        len(got.refused),
                        "; ".join(got.refused),
                        task.skipped,
                        " ".join(f"{e:.3f}" for e in got.errors),
                    ]
                )
                letters, refused = letters + len(got.done), refused + len(got.refused)
        price = f", ${usd:.2f}" if usd else ""
        print(f"{model}: дорисовано букв {letters}, отклонено {refused}{price}", flush=True)
    folder = safe_output(out / "сравнение")
    for page, tasks in ready:
        for k, sheet in enumerate(sheets(page, tasks, results[page.name]), 1):
            write_png(folder / f"{page.name}_{k}.png", sheet)
    with (out / "список.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(listed)


def resolve_effort(level: str) -> Effort:
    """Историческое имя off означает штатный уровень CLI, для Codex это medium."""
    return Effort.OFF if level == "medium" else Effort(level)


def parse_args(arguments: Sequence[str]) -> argparse.Namespace:
    """Ключи командной строки."""
    parser = argparse.ArgumentParser(description="Дорисовка изрубленных букв линиями модели")
    parser.add_argument("--before", type=Path, required=True, help="папка исходных кадров, только чтение")
    parser.add_argument("--after", type=Path, required=True, help="те же кадры после zones5: ВЫХОД/результат")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--profile",
        choices=["astra", "economy", "sol"],
        default="astra",
        help="полная Astra, чтение Sol и линии Astra или только Sol",
    )
    parser.add_argument("--models", help="кто рисует: astra:gaps, terra:gaps+astra:gaps, ...")
    parser.add_argument(
        "--reading",
        choices=["vote", "line", "joint", "adaptive"],
        help="голосование, строки, строки и вырезки или 1:1 и увеличение сомнительных слов",
    )
    parser.add_argument("--readers", help="для vote два чтеца через запятую, для остальных режимов один")
    parser.add_argument("--judge", help="третье чтение спорных слов")
    levels = ["low", "medium", "high"]
    parser.add_argument("--effort", choices=levels, default="medium", help="усилие Codex и Claude (medium = штатное)")
    parser.add_argument("--read-effort", choices=levels, help="заменить усилие для чтения и суда")
    parser.add_argument("--draw-effort", choices=levels, help="заменить усилие для линий")
    parser.add_argument("--sheet-size", type=int, choices=[1, 2, 3, 5, 10, 15], default=5, help="слов на лист чтения")
    parser.add_argument(
        "--selective", action=argparse.BooleanOptionalAction, help="повторять только сомнительные места"
    )
    parser.add_argument("--compact", action="store_true", help="отключить поиск и оболочку во вложенном Codex")
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9), help="запросов между проверками лимита")
    parser.add_argument("--codex-week", type=float, default=10, help="минимальный остаток недели Codex в процентах")
    parser.add_argument("--claude-week", type=float, default=10, help="минимальный остаток недели Claude")
    parser.add_argument("--claude-session", type=float, default=10, help="минимальный остаток пятичасового окна Claude")
    parser.add_argument("--agy-week", type=float, default=10, help="минимальный остаток недели Gemini (Antigravity)")
    parser.add_argument(
        "--agy-session", type=float, default=10, help="минимальный остаток пятичасового окна Gemini (Antigravity)"
    )
    parser.add_argument("--reference", type=Path, help="листам из старой .работа разрешить различие округления OpenCV")
    parser.add_argument("--offline", action="store_true", help="только сохранённые ответы Codex и Claude")
    parser.add_argument("--estimate", action="store_true", help="оценить объём без обращения к моделям")
    parser.add_argument("frames", nargs="+", help="имена кадров без расширения")
    args = parser.parse_args(arguments)
    economy = args.profile == "economy"
    sol = args.profile == "sol"
    if args.reading is None:
        args.reading = "joint" if sol else "vote"
    if args.readers is None:
        first = "sol" if economy or sol else "astra"
        args.readers = f"{first},{first}" if args.reading == "vote" else first
    if args.reading != "vote":
        if args.selective or args.judge:
            parser.error("--selective и --judge применимы только при голосовании")
        args.selective = False
    if args.selective is None:
        args.selective = economy
    if args.judge is None:
        args.judge = "sol" if sol else "astra"
    if args.models is None:
        args.models = "sol:gaps" if sol else "astra:gaps"
    try:
        validate(args.models, args.readers.split(","), args.judge, args.reading)
    except ValueError as exc:
        parser.error(str(exc))
    args.read_effort = resolve_effort(args.read_effort or args.effort)
    args.draw_effort = resolve_effort(args.draw_effort or args.effort)
    return args


if __name__ == "__main__":
    # Один поток даёт воспроизводимые PNG при интерполяции, вплоть до ключей кэша.
    init_worker()
    given = parse_args(sys.argv[1:])
    options = Run(
        given.out / "расход.jsonl",
        offline=given.offline,
        compact=given.compact,
        codex_week=given.codex_week,
        claude_week=given.claude_week,
        claude_session=given.claude_session,
        agy_week=given.agy_week,
        agy_session=given.agy_session,
        workers=given.workers,
        reference=given.reference,
    )
    try:
        main(
            given.before,
            given.after,
            given.out,
            given.models,
            given.readers.split(","),
            given.judge,
            given.frames,
            run=options,
            size=given.sheet_size,
            effort=given.read_effort,
            draw_effort=given.draw_effort,
            selective=given.selective,
            reading=given.reading,
            estimate=given.estimate,
        )
        options.finish()
    except QuotaStopError as exc:
        options.finish(stopped=True)
        print(f"{exc}. Ответы сохранены, продолжите той же командой.", file=sys.stderr)
        sys.exit(3)
