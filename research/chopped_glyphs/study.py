"""Сравнение моделей и способов на синтетике: python research/chopped_glyphs/study.py ЧАСТЬ ЭТАП МОДЕЛЬ [ВАРИАНТ]

Этапы: ``items`` (выборка слов), ``detect``, ``read``, ``lines``. Каждый пишет ответы в ``chopped/study_ЧАСТЬ/``.
"""

from __future__ import annotations

from collections.abc import Sequence, Set
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import re
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_glare.detect import ink_depth

from chopped_glyphs.ask import Effort, Question, ask_all, items, render
from chopped_glyphs.common import OUT, Array, read, safe_output, write_png
from chopped_glyphs.draw import lost_length
from chopped_glyphs.find import Word, find_words
from chopped_glyphs.glyphs import (
    Fit,
    Library,
    Placed,
    Scene,
    fit_word,
    letters_of,
    line_near,
    refine,
    rivals,
    scene_of,
    score_map,
    stray_ink,
)
from chopped_glyphs.synth import FRAMES
from chopped_glyphs.truth import Case, Item, cases_of
from chopped_glyphs.views import detect_sheet, letter_sheet, line_sheet
from ocr_utils_2._review import init_worker

# Насколько прочитанная буква должна выигрывать у любой другой по уцелевшей краске (подобрано на настройке).
MARGIN = 6.0
# Средний по образцам разрыв оси, px, с которого буква названа изрубленной (подобрано на настройке).
LOST = 3.25
# Срединная по слову доля краски вне образцов; больше — чужой шрифт.
FOREIGN = 0.035
SINGLE = "авикосуя"
# Имя смыслом фразы не подтверждается: у слов с заглавной буквы краска должна говорить за букву намного сильнее.
NAME_MARGIN = 40.0
# Больше такой доли целой краски вне образца — он лёг не на своё место, дорисовка удвоит контур.
STRAY_SHARE = 0.12
DETECT_PER_SHEET, READ_PER_SHEET = 15, 5
WORDS, INTACT = 40, 15
STRING, WHOLE = {"type": "string"}, {"type": "integer"}
DETECT = items({"n": WHOLE, "text": STRING, "damaged": {"type": "array", "items": WHOLE}})
READ_LINE = items({"n": WHOLE, "text": STRING, "sure": {"type": "boolean"}})
READ_LETTERS = items({"n": WHOLE, "letters": {"type": "array", "items": STRING}})


@dataclass(frozen=True)
class Letter:
    """Решение по букве: читается ли она надёжно и изрублена ли."""

    index: int
    char: str
    margin: float
    rival: str
    gap: float
    accepted: bool
    stray: float = 0.0
    why: str = ""


@cache
def frame_images(part: str, frame: str) -> tuple[Array, Array, Array]:
    """До, после, истина."""
    before, after, truth = (read(OUT / f"synth_{part}" / f"{frame}_{k}.png") for k in ("before", "after", "truth"))
    return before, after, truth


@cache
def depths(part: str, frame: str) -> tuple[Array, Array, Array]:
    """Глубина краски до, после, истина."""
    before, after, truth = (ink_depth(i)[0] for i in frame_images(part, frame))
    return before, after, truth


@cache
def library(part: str, frame: str) -> Library:
    """Образцы букв страницы после правки."""
    return letters_of(frame_images(part, frame)[1], OUT / "cache" / f"{part}_{frame}_after.json")


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """IoU рамок ``x, y, w, h``."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / (a[2] * a[3] + b[2] * b[3] - both)


def _frame_cases(job: tuple[str, str]) -> tuple[str, list[Case], list[Word]]:
    part, frame = job
    before, after, truth = frame_images(part, frame)
    letters_of(after, OUT / "cache" / f"{part}_{frame}_after.json")
    return (
        frame,
        cases_of(before, after, truth, OUT / "cache" / f"{part}_{frame}_truth.json"),
        find_words(before, after)[0],
    )


def folder(part: str) -> Path:
    """Папка ответов части."""
    return safe_output(OUT / f"study_{part}")


def build(part: str, every: bool = False) -> None:
    """Выборка: слова, которые искатель отдал на проверку и для которых есть истина."""
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(6, mp_context=context, initializer=init_worker) as pool:
        rows = list(pool.map(_frame_cases, [(part, f) for f in FRAMES[part]]))
    rng = np.random.default_rng(20261226)
    found: list[tuple[str, tuple[int, int, int, int], Case]] = []
    total = reached = sent = 0
    for frame, cases, words in rows:
        for case in cases:
            total += len(case.chopped)
            near = max(words, key=lambda w: overlap(w.box, case.box))
            matched = overlap(near.box, case.box) > 0.3
            reached += len(case.chopped) if near.suspect else 0
            if near.suspect and matched:
                sent += len(case.chopped)
                found.append((frame, near.box, case))
    print(f"букв изрублено {total}, их слова отобраны кодом {reached}, рамка слова верна {sent}")
    chopped = [f for f in found if f[2].chopped]
    whole = [f for f in found if not f[2].chopped]
    if not every:
        chopped = [chopped[k] for k in sorted(rng.permutation(len(chopped))[:WORDS])]
        whole = [whole[k] for k in sorted(rng.permutation(len(whole))[:INTACT])]
    both = chopped + whole
    chosen = [Item(n, part, *both[k]) for n, k in enumerate(rng.permutation(len(both)))]
    (folder(part) / "items.pkl").write_bytes(pickle.dumps((chosen, total, reached, sent)))
    count = sum(len(i.case.chopped) for i in chosen)
    print(f"слов {len(chosen)}, из них изрублено {len(chopped)}; букв {count}")


def load(part: str) -> list[Item]:
    """Выборка части."""
    chosen: list[Item] = pickle.loads((folder(part) / "items.pkl").read_bytes())[0]
    return chosen


def batches(chosen: Sequence[Item], size: int) -> list[list[Item]]:
    """Партии на один лист."""
    return [list(chosen[k : k + size]) for k in range(0, len(chosen), size)]


def save(part: str, name: str, data: Any) -> None:
    """Ответы этапа."""
    (folder(part) / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def answers_of(part: str, name: str) -> dict[int, Any]:
    """Ответы этапа по номеру слова."""
    return {int(k): v for k, v in json.loads((folder(part) / f"{name}.json").read_text(encoding="utf-8")).items()}


def _collect(groups: list[list[Item]], replies: Sequence[Any]) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for group, reply in zip(groups, replies, strict=True):
        for row in reply.data.get("items", []):
            if isinstance(row, dict) and isinstance(row.get("n"), int) and 1 <= row["n"] <= len(group):
                out[group[row["n"] - 1].key] = row
    return out


def detect(part: str, model: str, lang: str = "en", effort: Effort = Effort.OFF, size: int = DETECT_PER_SHEET) -> str:
    """Выявление по листам."""
    chosen, name = load(part), f"detect_{model}_{lang}_{effort.value}_{size}"
    groups, questions = batches(chosen, size), []
    for k, group in enumerate(groups):
        path = folder(part) / f"sheet_detect{size}_{k}.png"
        write_png(path, detect_sheet([(frame_images(part, i.frame)[1], i.box) for i in group]))
        questions.append(Question(path, render("detect", lang, count=len(group)), DETECT, f"{part}:{name}"))
    save(part, name, _collect(groups, ask_all(questions, model, effort=effort)))
    return name


def reading(part: str, model: str, lang: str = "en", effort: Effort = Effort.OFF, size: int = READ_PER_SHEET) -> str:
    """Два независимых чтения: слово в строке и слово по буквам без соседей; у прогонов нет общей истории."""
    chosen, name = load(part), f"read_{model}_{lang}_{effort.value}_{size}"
    groups = batches(chosen, size)
    result: dict[int, dict[str, Any]] = {i.key: {} for i in chosen}
    for prompt, schema, sheet in (("read_line", READ_LINE, line_sheet), ("read_letters", READ_LETTERS, letter_sheet)):
        questions = []
        for k, group in enumerate(groups):
            path = folder(part) / f"sheet_{prompt}{size}_{k}.png"
            write_png(path, sheet([(*frame_images(part, i.frame)[:2], i.box) for i in group]))
            questions.append(Question(path, render(prompt, lang, count=len(group)), schema, f"{part}:{name}"))
        for key, row in _collect(groups, ask_all(questions, model, effort=effort)).items():
            result[key][prompt] = row
    save(part, name, result)
    return name


def plain(text: str) -> str:
    """Слово для сверки: без пробелов, латинские двойники — кириллицей, тире и кавычки одного вида."""
    twins = str.maketrans("aceopxyABCEHKMOPTXykmtbn", "асеорхуАВСЕНКМОРТХукмтьп")
    text = re.sub(r"\s", "", text).translate(twins)
    return text.replace("—", "-").replace("–", "-").replace("„", "«").replace("“", "»")  # noqa: RUF001


def agreed(first: str, second: Sequence[str]) -> tuple[str, set[int]] | None:
    """Общее чтение и номера спорных букв; ``None``, если чтения разошлись сильнее.

    Знак препинания на краю мог не попасть в одно из чтений, регистр решает чтение в строке. Спорная буква не
    рисуется, остальные — могут.
    """
    one, two = plain(first), plain("".join(second))
    marks = "«»,.;:-()!?"
    core, other = one.strip(marks), two.strip(marks.replace("?", ""))
    if len(core) != len(other):
        other = two.strip(marks)
    if not core or len(core) != len(other):
        return None
    start = one.index(core)
    disputed = {start + k for k, (a, b) in enumerate(zip(core, other, strict=True)) if a.lower() != b.lower()}
    return (one, disputed) if len(disputed) <= max(1, len(core) // 4) else None


def judge(item: Item, text: str, disputed: Set[int] = frozenset()) -> tuple[Fit, list[Letter]] | None:
    """Укладка слова на краску и решение по каждой букве."""
    before, after, _ = depths(item.part, item.frame)
    lib = library(item.part, item.frame)
    return judge_word(lib, before, after, item.box, text, disputed)


def typical_gap(lib: Library, scene: Scene, placed: Placed, after: Array) -> float:
    """Разрыв оси, средний по нескольким образцам этой буквы: у одного образца своя неровность оси даёт ложные."""
    h, w = placed.glyph.depth.shape
    gaps = []
    for glyph in lib.near(placed.char, placed.left + w / 2, placed.top + h / 2):
        table = score_map(scene, glyph)
        y0, x0 = max(placed.top - scene.y - 3, 0), max(placed.left - scene.x - 3, 0)
        around = table[y0 : placed.top - scene.y + 4, x0 : placed.left - scene.x + 4]
        if around.size == 0:
            continue
        dy, dx = np.unravel_index(int(around.argmax()), around.shape)
        spot = Placed(placed.char, glyph, x0 + int(dx) + scene.x, y0 + int(dy) + scene.y, 0.0)
        gaps.append(lost_length(spot, after))
    return float(np.mean(gaps)) if gaps else float(lost_length(placed, after))


def judge_word(
    lib: Library,
    before: Array,
    after: Array,
    box: tuple[int, int, int, int],
    text: str,
    disputed: Set[int] = frozenset(),
) -> tuple[Fit, list[Letter]] | None:
    """То же для любого кадра: образцы страницы, глубины краски, рамка слова, прочитанный текст."""
    if not text:
        return None
    scene = scene_of(before, after, box, lib.size)
    fit = fit_word(lib, scene, text, line_near(lib, box), box[1] + box[3])
    if fit is None:
        return None
    # Цифры, формулы и чужой алфавит смыслом не подтверждаются, поэтому слово с ними не дорисовывается.
    core = text.strip("«»,.;:-()!?")
    printable = re.fullmatch(r"[А-Яа-яЁё]+(-[А-Яа-яЁё]+)*", core) is not None  # noqa: RUF001
    # Одинокая буква — либо слово из одной буквы, либо обломок или обозначение, а их смысл не проверяет.
    printable = printable and (len(core) > 1 or core.lower() in SINGLE)
    name = core[:1].isupper()
    needed = NAME_MARGIN if name else MARGIN
    fit = Fit([refine(lib, scene, placed) for placed in fit.letters], fit.score)
    strays = [stray_ink(scene, fit.letters, k) for k in range(len(fit.letters))]
    # Краска, систематически вылезающая за образцы, — чужой шрифт: подпись к схеме, курсив, рукописное.
    native = float(np.median(strays)) <= FOREIGN
    out = []
    for k, placed in enumerate(fit.letters):
        scores = rivals(lib, scene, fit, k) if placed.char.isalpha() else {}
        own = scores.pop(placed.char, -1e6)
        rival = max(scores, key=lambda c: scores[c]) if scores else ""
        margin = own - scores[rival] if rival else 0.0
        # Сосед лёг мимо краски — место и этой буквы сомнительно.
        steady = max(strays[max(k - 1, 0) : k + 2]) <= STRAY_SHARE
        why = ""
        if not placed.char.isalpha() or not printable:
            why = "смыслом не подтверждается"
        elif k in disputed or (name and disputed):
            why = "чтения разошлись"
        elif not native:
            why = "шрифт слова не похож на образцы"
        elif not steady:
            why = "образец не лёг на краску"
        elif margin < needed:
            why = f"краска не отличает от «{rival}» ({margin:.0f})"
        gap = round(typical_gap(lib, scene, placed, after), 2)
        out.append(Letter(k, placed.char, round(margin, 1), rival, gap, not why, round(strays[k], 3), why))
    return fit, out


def main(part: str, stage: str, model: str = "", variant: str = "") -> None:
    """Запускает этап."""
    if stage == "items":
        build(part, every=part == "holdout")
    elif stage == "detect":
        print(detect(part, model, variant or "en"))
    elif stage == "read":
        print(reading(part, model, variant or "en"))
    else:
        raise ValueError(f"неизвестный этап {stage}")


if __name__ == "__main__":
    init_worker()
    main(*sys.argv[1:])
