"""Линии восстановления: python research/chopped_glyphs/lines.py ЧАСТЬ ЧТЕНИЕ МОДЕЛЬ ВАРИАНТ... [--small] [--seed N]

Спрашиваем только буквы, принятые чтением и проверкой краской; какой буквы ждать, берётся оттуда же, а не из истины.
Три способа на одних буквах: ``vlm`` (ломаные модели), ``donor`` (целая буква с той же страницы), ``vlm+donor``
(ломаные задают место образцу). Ответы и числа — в ``chopped/study_ЧАСТЬ/``.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
import json
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.ask import PROMPTS, Effort, Question, ask_all, items, render
from chopped_glyphs.common import Array, write_png
from chopped_glyphs.draw import donor_layer, line_layer, seen_ink, snap, stroke_width
from chopped_glyphs.glyphs import INK, Glyph, Placed, scene_of, score_map
from chopped_glyphs.score import accepted_word, positions
from chopped_glyphs.study import LOST, answers_of, depths, folder, frame_images, judge, library, load, save
from chopped_glyphs.truth import Item, axis_of, broken
from chopped_glyphs.views import Box, Window, word_view
from ocr_utils_2._review import init_worker

# Окно не шире, px кадра: шире — буквы мельчают.
WIDE = 190
SIDE = 1400
SMALL = 13

POINT = {"type": "array", "items": {"type": "number"}}
LINES = {"type": "array", "items": {"type": "array", "items": POINT}}


@dataclass(frozen=True)
class Variant:
    """Настройки запроса; ``name`` — имя в таблице."""

    name: str
    grid: int = 100
    hint: bool = True
    lang: str = "en"
    describe: bool = False
    anatomy: bool = False
    review: bool = False
    single: bool = False
    image_first: bool = True
    effort: Effort = Effort.OFF
    side: int = SIDE
    example: bool = False
    may_refuse: bool = True
    # Только недостающие куски штрихов, а не весь скелет буквы.
    gaps: bool = False
    main_only: bool = False


VARIANTS = {
    v.name: v
    for v in (
        Variant("plain", grid=0, hint=False),
        Variant("grid", hint=False),
        Variant("hint"),
        Variant("hint_nogrid", grid=0),
        Variant("hint_grid50", grid=50),
        Variant("hint_ru", lang="ru"),
        Variant("hint_textfirst", image_first=False),
        Variant("hint_describe", describe=True),
        Variant("hint_anatomy", anatomy=True),
        Variant("hint_single", single=True),
        Variant("hint_single_anatomy", single=True, anatomy=True),
        Variant("hint_small", side=700),
        Variant("hint_low", effort=Effort.LOW),
        Variant("hint_high", effort=Effort.HIGH),
        Variant("grid_low", hint=False, effort=Effort.LOW),
        Variant("low_nogrid", grid=0, effort=Effort.LOW),
        Variant("low_anatomy", anatomy=True, effort=Effort.LOW),
        Variant("low_single", single=True, effort=Effort.LOW),
        Variant("hint_must", may_refuse=False),
        Variant("must_anatomy_single", may_refuse=False, anatomy=True, single=True),
        Variant("must_describe_anatomy", may_refuse=False, anatomy=True, describe=True),
        Variant("must_high", may_refuse=False, effort=Effort.HIGH),
        Variant("hint_example", example=True),
        Variant("describe_ru", describe=True, lang="ru"),
        Variant("describe_small", describe=True, side=700),
        Variant("describe_nogrid", describe=True, grid=0),
        Variant("describe_single", describe=True, single=True),
        Variant("describe_anatomy", describe=True, anatomy=True),
        Variant("describe_example", describe=True, example=True),
        Variant("describe_all", describe=True, anatomy=True, example=True, side=700),
        Variant("gaps", describe=True, anatomy=True, gaps=True),
        Variant("strokes", describe=True, anatomy=True, gaps=True, main_only=True),
        Variant("strokes_brief", anatomy=True, gaps=True, main_only=True),
        Variant("describe_review", describe=True, review=True),
        Variant("hint_review", review=True),
        Variant("hint_anatomy_review", anatomy=True, review=True),
        Variant("hint_single_anatomy_review", single=True, anatomy=True, review=True),
    )
}


@dataclass(frozen=True)
class Target:
    """Буква, которую надо дорисовать."""

    item: Item
    text: str
    index: int
    placed: Placed

    @property
    def box(self) -> Box:
        """Рамка образца в кадре."""
        h, w = self.placed.glyph.depth.shape
        return self.placed.left, self.placed.top, w, h


@cache
def anatomy(lang: str) -> dict[str, str]:
    """Описания строения букв."""
    name = "anatomy.ru.md.j2" if lang == "ru" else "anatomy.md.j2"
    rows = (PROMPTS / name).read_text(encoding="utf-8").splitlines()
    return {r[0]: r[3:] for r in rows if r}


def _targets(job: tuple[Item, dict[str, Any]]) -> list[Target]:
    item, row = job
    common = accepted_word(row)
    judged = judge(item, *common) if common else None
    if common is None or judged is None:
        return []
    text = common[0]
    fit, letters = judged
    return [
        Target(item, text, letter.index, fit.letters[letter.index])
        for letter in letters
        if letter.accepted and letter.gap >= LOST
    ]


def pool() -> ProcessPoolExecutor:
    """Шесть процессов без вложенных потоков."""
    return ProcessPoolExecutor(6, mp_context=mp.get_context("forkserver"), initializer=init_worker)


def targets_of(part: str, read: str) -> list[Target]:
    """Все буквы на дорисовку по чтению ``read``."""
    answers = answers_of(part, read)
    with pool() as workers:
        rows = workers.map(_targets, [(i, answers.get(i.key, {})) for i in load(part)], chunksize=4)
        return [t for row in rows for t in row]


def groups_of(targets: Sequence[Target], single: bool) -> list[list[Target]]:
    """Буквы одного слова, помещающиеся в одно окно; ``single`` — по одной."""
    out: list[list[Target]] = []
    for target in targets:
        last = out[-1] if out else []
        fits = (
            bool(last)
            and not single
            and last[0].item.key == target.item.key
            and target.box[0] + target.box[2] - last[0].box[0] < WIDE - 20
        )
        if fits:
            last.append(target)
        else:
            out.append([target])
    return out


def window_of(group: Sequence[Target], side: int) -> Window:
    """Окно вокруг букв группы с полем."""
    x0 = min(t.box[0] for t in group) - 10
    y0 = min(t.box[1] for t in group) - 8
    x1 = max(t.box[0] + t.box[2] for t in group) + 10
    y1 = max(t.box[1] + t.box[3] for t in group) + 8
    return Window(x0, y0, x1 - x0, y1 - y0, min(side / max(x1 - x0, y1 - y0), 14))


def _question(part: str, group: list[Target], variant: Variant, k: int, previous: Any = None) -> Question:
    window = window_of(group, variant.side)
    glyphs = []
    for n, target in enumerate(group, 1):
        x, y, w, h = target.box
        (x0, y0), (x1, y1) = window.to_model(x - 0.5, y - 0.5), window.to_model(x + w - 0.5, y + h - 0.5)
        note = anatomy(variant.lang).get(target.placed.char.lower(), "")
        glyphs.append({"n": n, "char": target.placed.char, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "anatomy": note})
    # В окно попадает часть слова; без подсказки модель должна знать, что именно видит.
    first, last = group[0], group[-1]
    drawn = [line for row in previous or [] for line in row.get("lines", [])]
    image = word_view(
        frame_images(part, first.item.frame)[1],
        window,
        [(n, t.box) for n, t in enumerate(group, 1)] if variant.hint else [],
        variant.grid,
        drawn,
    )
    path = folder(part) / "lines" / f"{variant.name}_{k}{'_r' if previous is not None else ''}.png"
    path.parent.mkdir(exist_ok=True)
    write_png(path, image)
    prompt = render(
        "lines",
        variant.lang,
        word=first.text[first.index : last.index + 1],
        grid=bool(variant.grid),
        glyphs=glyphs if variant.hint else [],
        anatomy=variant.anatomy,
        describe=variant.describe,
        example=variant.example,
        may_refuse=variant.may_refuse,
        review=previous is not None,
        choose=False,
        reference="",
        gaps=variant.gaps,
        main_only=variant.main_only,
        previous=json.dumps(previous or [], ensure_ascii=False),
    )
    fields: dict[str, Any] = {"n": {"type": "integer"}, "refuse": {"type": "boolean"}, "lines": LINES}
    if variant.describe:
        fields = {"n": fields["n"], "seen": {"type": "string"}, **fields}
    return Question(path, prompt, items(fields), f"{part}:lines:{variant.name}", variant.image_first)


def rounded(points: Sequence[Sequence[float]], steps: int = 6, corner: float = 75) -> list[list[float]]:
    """Плавная кривая через редкие точки ломаной (Катмулл — Ром); повороты круче ``corner`` градусов остаются углами."""
    if not len(points):
        return []
    p = np.asarray(points, float)
    p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
    if len(p) < 3:
        return p.tolist()
    way = np.diff(p, axis=0)
    size = np.hypot(way[:, 0], way[:, 1])
    unit = way / size[:, None]
    turn = np.degrees(np.arccos(np.clip((unit[:-1] * unit[1:]).sum(1), -1, 1)))
    slope = np.zeros_like(p)
    slope[1:-1] = unit[:-1] + unit[1:]
    slope[1:-1] /= np.maximum(np.hypot(slope[1:-1, 0], slope[1:-1, 1]), 1e-6)[:, None]
    smooth = np.r_[False, turn < corner, False]
    t = np.arange(steps)[:, None] / steps
    out: list[list[float]] = []
    for k in range(len(way)):
        # У конца и угла касательная такая, чтобы дуга к соседней точке шла без перегиба.
        first, last = slope[k], slope[k + 1]
        if not smooth[k] and not smooth[k + 1]:
            first = last = unit[k]
        elif not smooth[k]:
            first = 2 * (unit[k] @ last) * unit[k] - last
        elif not smooth[k + 1]:
            last = 2 * (unit[k] @ first) * unit[k] - first
        a, b = first * size[k], last * size[k]
        curve = (2 * t**3 - 3 * t**2 + 1) * p[k] + (t**3 - 2 * t**2 + t) * a
        curve = curve + (3 * t**2 - 2 * t**3) * p[k + 1] + (t**3 - t**2) * b
        out += curve.tolist()
    return [*out, p[-1].tolist()]


def rows_of(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Испорченную линию отбрасываем целиком, иначе можно соединить несмежные точки."""
    out = []
    for row in data.get("items", []):
        if not isinstance(row, dict) or type(row.get("n")) is not int:
            continue
        lines = []
        raw = row.get("lines", [])
        for line in raw if isinstance(raw, list) else []:
            if not isinstance(line, list) or len(line) < 2:
                continue
            if not all(
                isinstance(p, list)
                and len(p) == 2
                and all(isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v <= 1000 for v in p)
                for p in line
            ):
                continue
            curve = rounded(line)
            if len(curve) > 1:
                lines.append(curve)
        out.append({"n": row["n"], "refuse": bool(row.get("refuse")), "lines": lines})
    return out


def ask_lines(
    part: str, model: str, variant: Variant, targets: Sequence[Target], seed: int = 0
) -> dict[tuple[int, int], dict[str, Any]]:
    """Ломаные модели в пикселях кадра: ключ — номер слова и буквы."""
    groups = groups_of(targets, variant.single)
    first = replace(variant, review=False)
    questions = [_question(part, g, first, k) for k, g in enumerate(groups)]
    effort, tokens = variant.effort, 16000 if variant.effort is not Effort.OFF else 8000
    replies = [rows_of(a.data) for a in ask_all(questions, model, seed, effort, tokens)]
    if variant.review:
        questions = [_question(part, g, first, k, r) for k, (g, r) in enumerate(zip(groups, replies, strict=True))]
        second = [rows_of(a.data) for a in ask_all(questions, model, seed, effort, tokens)]
        replies = [new or old for new, old in zip(second, replies, strict=True)]
    out = {}
    for group, rows in zip(groups, replies, strict=True):
        window = window_of(group, variant.side)
        for row in rows:
            n = row["n"] - 1
            if 0 <= n < len(group):
                lines = [[window.to_frame(p) for p in line] for line in row["lines"]]
                out[group[n].item.key, group[n].index] = {"refuse": row["refuse"], "lines": lines}
    return out


def placed_by_lines(target: Target, lines: Sequence[Sequence[Sequence[float]]]) -> Placed:
    """Образец, поставленный по рамке ломаных и подвинутый к краске рядом: код укладки слова здесь не участвует."""
    points = np.array([p for line in lines for p in line])
    before, after, _ = depths(target.item.part, target.item.frame)
    lib = library(target.item.part, target.item.frame)
    scene = scene_of(before, after, target.item.box, lib.size)
    middle = points.min(0) / 2 + points.max(0) / 2
    best: tuple[float, Glyph, int, int] | None = None
    for glyph in lib.near(target.placed.char, *middle):
        h, w = glyph.depth.shape
        table = score_map(scene, glyph)
        x, y = round(middle[0] - w / 2) - scene.x, round(middle[1] - h / 2) - scene.y
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                if 0 <= y + dy < table.shape[0] and 0 <= x + dx < table.shape[1]:
                    value = float(table[y + dy, x + dx])
                    if best is None or value > best[0]:
                        best = value, glyph, x + dx, y + dy
    if best is None:
        return target.placed
    return Placed(target.placed.char, best[1], best[2] + scene.x, best[3] + scene.y, best[0])


def layers_of(target: Target, answer: dict[str, Any] | None, snapped: bool = True) -> tuple[Box, dict[str, Array]]:
    """Добавляемая краска каждым способом в окне вокруг буквы."""
    before, after, _ = depths(target.item.part, target.item.frame)
    x, y, w, h = target.box
    x0, y0 = max(x - 20, 0), max(y - 20, 0)
    x1, y1 = min(x + w + 20, after.shape[1]), min(y + h + 20, after.shape[0])
    view = np.s_[y0:y1, x0:x1]
    depth = after[view]
    empty = np.zeros_like(depth)

    def shifted(placed: Placed) -> Placed:
        return replace(placed, left=placed.left - x0, top=placed.top - y0)

    layers = {"donor": donor_layer([shifted(target.placed)], depth.shape, depth), "vlm": empty, "vlm+donor": empty}
    lines = (answer or {}).get("lines", [])
    if lines and not (answer or {}).get("refuse"):
        width = stroke_width(after[max(y - 60, 0) : y + h + 60, max(x - 200, 0) : x + w + 200])
        local = [[(p[0] - x0, p[1] - y0) for p in line] for line in lines]
        seen = seen_ink(before[view], depth)
        pulled = snap(local, seen, width) if snapped else [np.array(line, np.float32) for line in local]
        layers["vlm"] = line_layer(pulled, depth.shape, width, depth)
        layers["vlm+donor"] = donor_layer([shifted(placed_by_lines(target, lines))], depth.shape, depth)
    return (x0, y0, x1 - x0, y1 - y0), layers


def count_letter(job: tuple[Target, dict[str, Any] | None, bool]) -> dict[str, list[float]]:
    """По способам: точек оси потеряно, осталось, добавлено краски, из неё вне буквы."""
    target, answer, snapped = job
    _, after, truth = depths(target.item.part, target.item.frame)
    (x, y, w, h), layers = layers_of(target, answer, snapped)
    view = np.s_[y : y + h, x : x + w]
    place = positions(target.text, target.item.case.text).get(target.index)
    area = np.zeros((h, w), bool)
    if place is not None:
        a0, b0, a1, b1 = target.item.case.frames[place]
        area[max(b0 - y, 0) : b1 - y, max(a0 - x, 0) : a1 - x] = True
    clean = axis_of(truth[max(y - 5, 0) : y + h + 5, max(x - 5, 0) : x + w + 5])[
        y - max(y - 5, 0) :, x - max(x - 5, 0) :
    ]
    clean = clean[:h, :w] & area
    # Допуск 2 px от краски чистой копии.
    wide = cv2.dilate((truth[view] > 0.4).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    lost = broken(clean, after[view])
    out = {}
    for name, layer in layers.items():
        done = np.maximum(after[view], layer)
        extra = (layer > INK) & (after[view] <= INK)
        out[name] = [float(v.sum()) for v in (lost, broken(clean, done), extra, extra & ~wide)]
    return out


def summary(rows: Sequence[dict[str, list[float]]]) -> dict[str, tuple[float, float]]:
    """По способам: доля закрытых разрывов и доля краски вне буквы."""
    out = {}
    for name in ("vlm", "donor", "vlm+donor"):
        lost, left, extra, stray = np.sum([r[name] for r in rows], axis=0)
        out[name] = (round(float(1 - left / max(lost, 1)), 3), round(float(stray / max(extra, 1)), 3))
    return out


def main(part: str, read: str, model: str, *rest: str) -> None:
    """Прогон вариантов и таблица."""
    seed = int(rest[rest.index("--seed") + 1]) if "--seed" in rest else 0
    names = [r for r in rest if r in VARIANTS]
    targets = targets_of(part, read)
    words = sorted({t.item.key for t in targets})
    if "--small" in rest:
        targets = [t for t in targets if t.item.key in words[:SMALL]]
    if "--rest" in rest:
        targets = [t for t in targets if t.item.key in words[SMALL:]]
    print(f"букв {len(targets)}, слов {len({t.item.key for t in targets})}, модель {model}, повтор {seed}")
    for name in names:
        answers = ask_lines(part, model, VARIANTS[name], targets, seed)
        if "--small" not in rest and "--rest" not in rest:
            keyed = {f"{k[0]}:{k[1]}": v for k, v in answers.items()}
            save(part, f"lines_{model}_{name}_{seed}", keyed)
        jobs = [(t, answers.get((t.item.key, t.index)), s) for s in (True, False) for t in targets]
        with pool() as workers:
            rows = list(workers.map(count_letter, jobs, chunksize=8))
        half = len(targets)
        raw = summary(rows[half:])["vlm"]
        refused = sum(bool(a["refuse"]) for a in answers.values())
        missing = half - len(answers)
        print(f"{name:28} {summary(rows[:half])} без притягивания {raw} отказов {refused} без ответа {missing}")


if __name__ == "__main__":
    init_worker()
    main(*sys.argv[1:])
