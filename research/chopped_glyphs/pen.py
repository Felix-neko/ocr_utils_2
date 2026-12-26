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
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import ink_depth
from ink_glare.restore_folder import write_jpeg

from chopped_glyphs.apply import Page, open_page, read_words
from chopped_glyphs.ask import Answer, Effort, Question, ask_all, items, render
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
from chopped_glyphs.glyphs import INK
from chopped_glyphs.lines import LINES, SIDE, VARIANTS, WIDE, Variant, anatomy, rows_of
from chopped_glyphs.sheets import label
from chopped_glyphs.study import LOST, judge_word, plain
from chopped_glyphs.views import Box, Window, cut, word_view, zoom
from ocr_utils_2._review import init_worker

# Лучший промпт каждой модели по настройке на синтетике (README, «Подбор промптов»).
BEST = {
    "deepseek": "low_anatomy",
    "haiku": "must_describe_anatomy",
    "sonnet": "describe_anatomy",
    "opus": "hint",
    "astra": "gaps",
}


def variant_of(name: str) -> Variant:
    """Настройки запроса: ``sonnet`` — лучший промпт модели, ``sonnet:gaps`` — названный."""
    model, _, chosen = name.partition(":")
    return VARIANTS[chosen or BEST[model]]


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
        disputed = {k for k, n in enumerate(against) if n > len(passes) // 2 - 1}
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


def readings_of(pages: Sequence[Page], work: Path, readers: Sequence[str], judge: str) -> list[list[list[str]]]:
    """Прочтения слов двумя чтецами; где они не сошлись, ещё два делает третий. Одна модель может читать дважды."""

    def read(turn: int, model: str, chosen: Sequence[Page]) -> list[list[dict[str, Any]]]:
        folder = safe_output(work / f"чтение_{turn}_{model}")
        # Кадры по очереди: иначе процессов моделей слишком много. Повтор той же модели — новый вопрос, не из кэша.
        seed = [*readers, judge][:turn].count(model)
        return [read_words(page, model, folder, seed) if page.words else [] for page in chosen]

    with ThreadPoolExecutor(2) as threads:
        both = list(threads.map(lambda turn: read(turn, readers[turn], pages), range(2)))
    out = [[passes_of(a) + passes_of(b) for a, b in zip(one, two, strict=True)] for one, two in zip(*both, strict=True)]
    hard = [[k for k, passes in enumerate(rows) if tied(passes)] for rows in out]
    print("слов", sum(map(len, out)), "спорных", sum(map(len, hard)), flush=True)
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


def question_of(page: Page, task: Task, variant: Variant, k: int, work: Path) -> Question:
    """Увеличенное слово с сеткой и рамками; в тексте — какую букву получить в каждой рамке."""
    glyphs = []
    for n, (_, char, (x, y, w, h)) in enumerate(task.letters, 1):
        (x0, y0), (x1, y1) = task.window.to_model(x - 0.5, y - 0.5), task.window.to_model(x + w - 0.5, y + h - 0.5)
        note = anatomy("en").get(char.lower(), "")
        glyphs.append({"n": n, "char": char, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "anatomy": note})
    frames = [(n, box) for n, (_, _, box) in enumerate(task.letters, 1)]
    path = safe_output(work / "линии") / f"{page.name}_{variant.name}_{k}.png"
    picture = word_view(page.after, task.window, frames, variant.grid)
    chars = dict.fromkeys(g[1] for g in task.letters) if task.letters else dict.fromkeys(task.text.lower())
    samples = {c: s for c in chars if c.isalpha() and (s := sample_of(page, c, task.box)) is not None}
    if samples:
        picture = np.vstack([strip_of(list(samples.values()), picture.shape[1]), picture])
    write_png(path, picture)
    word = task.text[task.letters[0][0] : task.letters[-1][0] + 1] if task.letters else task.text
    prompt = render(
        "lines",
        word=word,
        grid=bool(variant.grid),
        glyphs=glyphs,
        anatomy=variant.anatomy,
        describe=variant.describe,
        example=False,
        may_refuse=variant.may_refuse,
        review=False,
        choose=True,
        reference=" ".join(samples),
        gaps=variant.gaps,
        previous="[]",
    )
    fields: dict[str, Any] = {"n": {"type": "integer"}, "refuse": {"type": "boolean"}, "lines": LINES}
    if variant.describe:
        fields = {"n": fields["n"], "seen": {"type": "string"}, **fields}
    return Question(path, prompt, items(fields), "eko:pen")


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
    # Под линией бывает и серая краска вдали от разрыва: она темнеет, но шире не становится.
    sharp = np.clip((line - 0.25) / 0.5, 0, 1)
    return np.where(near | (depth > INK), sharp, 0) if near.any() else np.zeros_like(line)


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
        box = (w.x + w.w // 2 - wide // 2, w.y + w.h // 2 - high // 2, wide, high)
        tiles = [zoom(cut(page.before, box), scale), zoom(cut(page.after, box), scale)]
        for image, results in done.values():
            tiles += [
                with_lines(page.after, box, [line for r in results for line in r.lines], scale),
                zoom(cut(image, box), scale),
            ]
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


def main(
    source: Path, done: Path, target: Path, models: str, readers: Sequence[str], judge: str, names: Sequence[str]
) -> None:
    """Дорисовывает кадры ``names``: ``source`` — исходники, ``done`` — они же после ``zones5``."""
    if len(readers) != 2:
        raise ValueError("Чтецов должно быть двое, можно одну модель дважды: astra,astra")
    out = safe_output(target)
    work = safe_output(out / ".работа")
    many = len(names)
    with ProcessPoolExecutor(8, mp_context=mp.get_context("forkserver"), initializer=init_worker) as pool:
        pages = list(pool.map(open_page, names, [source] * many, [done] * many, [work] * many))
        readings = readings_of(pages, work, readers, judge)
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
            effort = variant_of(single).effort
            tokens = 16000 if effort is not Effort.OFF else 8000
            replies = ask_all([q for _, q in mine], single.partition(":")[0], 0, effort, tokens) if mine else []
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
        print(f"{model}: дорисовано букв {letters}, отклонено {refused}, ${usd:.2f}", flush=True)
    folder = safe_output(out / "сравнение")
    for page, tasks in ready:
        for k, sheet in enumerate(sheets(page, tasks, results[page.name]), 1):
            write_png(folder / f"{page.name}_{k}.png", sheet)
    with (out / "список.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(listed)


def parse_args(arguments: Sequence[str]) -> argparse.Namespace:
    """Ключи командной строки."""
    parser = argparse.ArgumentParser(description="Дорисовка изрубленных букв линиями модели")
    parser.add_argument("--before", type=Path, required=True, help="папка исходных кадров, только чтение")
    parser.add_argument("--after", type=Path, required=True, help="те же кадры после zones5: ВЫХОД/результат")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", default="astra:gaps", help="кто рисует: astra:gaps, sonnet:gaps+opus:gaps, ...")
    parser.add_argument("--readers", default="astra,astra", help="два чтеца через запятую")
    parser.add_argument("--judge", default="astra", help="третье чтение спорных слов")
    parser.add_argument("frames", nargs="+", help="имена кадров без расширения")
    return parser.parse_args(arguments)


if __name__ == "__main__":
    init_worker()
    cv2.setNumThreads(4)
    given = parse_args(sys.argv[1:])
    main(given.before, given.after, given.out, given.models, given.readers.split(","), given.judge, given.frames)
