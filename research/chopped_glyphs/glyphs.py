"""Целые буквы страницы как образцы и проверка прочитанного слова уцелевшей краской.

Tesseract читает страницу после ``zones5``; там, где число кусков краски в слове равно числу букв, каждая буква
получает свой кусок. Из этих кусков складывается библиотека: буква — несколько ближайших целых экземпляров. Слово
укладывается на обрывки динамическим программированием: буквы идут по порядку вдоль строки, краска внутри буквы даёт
очки, пустота внутри буквы — штраф тем меньше, чем сильнее здесь выпала краска.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
from pathlib import Path
from typing import Any

import cv2
from ink_glare.detect import ink_depth
import numpy as np
from scipy import ndimage

from chopped_glyphs.common import Array
from chopped_glyphs.find import INK, letter_height
from ocr_utils_2.spread_defects.tesseract import tesseract_tsv

LETTERS = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
# Буквы, у которых два куска краски рядом, а не один над другим.
PIECES = {"ы": 2, "Ы": 2}
MIN_CONF = 80
# Экземпляров буквы на примерку и сколько всего рассматривать рядом.
KEEP, POOL = 4, 16
# Вероятность краски там, где буквы нет: пятна и сдвиг края.
STRAY = 0.03
# След в исходнике, который считаем краской.
SEEN = 0.25
# Штраф за отклонение просвета между буквами, очков на px.
GAP_COST = 1.2


@dataclass(frozen=True)
class Glyph:
    """Целая буква: глубина краски 0..1, центр по x, нижний край относительно базовой линии."""

    char: str
    depth: Array
    x: int
    y: int
    drop: float
    base: float


@dataclass
class Library:
    """Образцы букв одной страницы."""

    glyphs: list[Glyph]
    gap: float
    size: float
    by_char: dict[str, list[Glyph]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for glyph in self.glyphs:
            self.by_char.setdefault(glyph.char, []).append(glyph)

    def near(self, char: str, x: float, y: float) -> list[Glyph]:
        """Ближайшие экземпляры буквы, похожие друг на друга: чужой шрифт и ошибки чтения отсеиваются."""
        found = sorted(self.by_char.get(char, []), key=lambda g: (g.x - x) ** 2 + 4 * (g.y - y) ** 2)[:POOL]
        if len(found) < 3:
            return found
        height = np.median([g.depth.shape[0] for g in found])
        width = np.median([g.depth.shape[1] for g in found])
        side = (int(width), int(height))
        views = np.stack([cv2.resize(g.depth, side, interpolation=cv2.INTER_AREA) for g in found])
        middle = np.median(views, axis=0)
        error = np.abs(views - middle).mean((1, 2))
        shape = [abs(g.depth.shape[0] - height) / height + abs(g.depth.shape[1] - width) / width for g in found]
        order = np.argsort(error / max(float(np.median(error)), 0.01) + 8 * np.array(shape))
        return [found[k] for k in order[:KEEP]]


@dataclass(frozen=True)
class Placed:
    """Буква, уложенная на обрывки: рамка образца в кадре и очки."""

    char: str
    glyph: Glyph
    left: int
    top: int
    score: float


@dataclass(frozen=True)
class Fit:
    """Слово, уложенное на обрывки."""

    letters: list[Placed]
    score: float


def page_words(after: Array, cache: Path | None = None) -> list[tuple[str, float, int, int, int, int]]:
    """Слова tesseract с двух половин разворота: текст как есть, уверенность, рамка."""
    if cache is not None and cache.exists():
        return [(str(w[0]), *w[1:]) for w in json.loads(cache.read_text())]
    gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    middle = gray.shape[1] // 2
    words: list[Any] = []
    halves = ((0, gray),) if gray.shape[1] < 3000 else ((0, gray[:, :middle]), (middle, gray[:, middle:]))
    for shift, half in halves:
        for line in tesseract_tsv(half, psm=3):
            cell = line.split("\t")
            if len(cell) == 12 and cell[0] == "5" and cell[11].strip():
                x, y, w, h = (int(v) for v in cell[6:10])
                words.append((cell[11].strip(), float(cell[10]), x + shift, y, w, h))
    if cache is not None:
        cache.write_text(json.dumps(words, ensure_ascii=False))
    return words


def split_word(text: str, spots: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]] | None:
    """Рамки букв слова или ``None``, если кусков не столько, сколько букв. Рамки — ``x0, y0, x1, y1``."""
    merged: list[list[int]] = []
    for spot in sorted(spots):
        if merged and spot[0] < merged[-1][2] - 2:
            last = merged[-1]
            merged[-1] = [last[0], min(last[1], spot[1]), max(last[2], spot[2]), max(last[3], spot[3])]
        else:
            merged.append(list(spot))
    if len(merged) != sum(PIECES.get(c, 1) for c in text):
        return None
    out, k = [], 0
    for char in text:
        part = np.array(merged[k : k + PIECES.get(char, 1)])
        k += len(part)
        out.append((int(part[:, 0].min()), int(part[:, 1].min()), int(part[:, 2].max()), int(part[:, 3].max())))
    return out


def cut_words(
    after: Array, cache: Path | None = None, min_conf: float = MIN_CONF
) -> tuple[list[tuple[str, list[tuple[int, int, int, int]]]], Array]:
    """Слова, где каждой букве достался свой кусок краски: текст, рамки букв; и номера кусков."""
    ink = ink_depth(after)[0] > INK
    labels, count = ndimage.label(ink, np.ones((3, 3)))
    area = np.bincount(labels.ravel(), minlength=count + 1)
    boxes = ndimage.find_objects(labels)
    words: list[tuple[str, list[tuple[int, int, int, int]]]] = []
    for text, conf, x, y, w, h in page_words(after, cache):
        if conf < min_conf:
            continue
        inside = np.unique(labels[y : y + h, x : x + w])
        spots = []
        for k in inside[inside > 0]:
            box = boxes[k - 1]
            if box is None or area[k] < 12:
                continue
            spot = (box[1].start, box[0].start, box[1].stop, box[0].stop)
            if x - 3 <= (spot[0] + spot[2]) / 2 <= x + w + 3 and y - 3 <= (spot[1] + spot[3]) / 2 <= y + h + 3:
                spots.append(spot)
        frames = split_word(text, spots)
        if frames is not None:
            words.append((text, frames))
    return words, labels


def letters_of(after: Array, cache: Path | None = None) -> Library:
    """Библиотека целых букв страницы."""
    depth = ink_depth(after)[0]
    ink = depth > INK
    words, labels = cut_words(after, cache)
    glyphs: list[Glyph] = []
    gaps: list[int] = []
    for text, frames in words:
        # Базовая линия — нижний край букв без хвостов.
        flat = [((f[0] + f[2]) / 2, f[3]) for f, c in zip(frames, text, strict=True) if c in "абвгежзиклмнопстчшъыьэюя"]
        if not flat:
            continue
        slope, start = (
            np.polyfit(*zip(*flat, strict=True), 1) if len(flat) > 3 else (0.0, np.median([p[1] for p in flat]))
        )
        gaps += [b[0] - a[2] for a, b in itertools.pairwise(frames)]
        for char, (x0, y0, x1, y1) in zip(text, frames, strict=True):
            line = start + slope * (x0 + x1) / 2
            own = np.isin(labels[y0:y1, x0:x1], np.unique(labels[y0:y1, x0:x1][ink[y0:y1, x0:x1]]))
            patch = np.where(own, depth[y0:y1, x0:x1], 0).astype(np.float32)
            glyphs.append(Glyph(char, patch, (x0 + x1) // 2, y1, y1 - line, line))
    return Library(glyphs, float(np.median(gaps)) if gaps else 3.0, letter_height(ink))


@dataclass(frozen=True)
class Scene:
    """Обрывки вокруг слова: краска, вероятность её уцелеть и место окна в кадре."""

    seen: Array
    after: Array
    alive: Array
    x: int
    y: int
    gain: Array
    cost: Array


def scene_of(depth_before: Array, depth_after: Array, box: tuple[int, int, int, int], size: float) -> Scene:
    """Окно слова с полем в букву по краям."""
    pad = int(size * 0.9)
    x0, y0 = max(box[0] - pad, 0), max(box[1] - pad, 0)
    y1, x1 = min(box[1] + box[3] + pad, depth_after.shape[0]), min(box[0] + box[2] + pad, depth_after.shape[1])
    before, after = depth_before[y0:y1, x0:x1], depth_after[y0:y1, x0:x1]
    seen = (after > 0.4) | (before > SEEN)
    # Сколько краски уцелело рядом: доля чёрного против обычной для строки (около четверти площади).
    top, bottom = max(box[1] - y0, 0), box[1] - y0 + box[3]
    column = seen[top:bottom].mean(0).astype(np.float32)
    wide = cv2.blur(column[None], (int(size * 1.6) | 1, 1), borderType=cv2.BORDER_REPLICATE)[0]
    alive = np.clip(wide / 0.36, 0.25, 0.95)
    gain = np.log(alive / STRAY)
    cost = -np.log((1 - alive) / (1 - STRAY))
    return Scene(seen, after, alive, x0, y0, np.asarray(gain), np.asarray(cost))


def score_map(scene: Scene, glyph: Glyph) -> Array:
    """Очки образца во всех положениях окна; значение стоит в левом верхнем углу образца."""
    mask = (glyph.depth > INK).astype(np.float32)
    core = cv2.erode(mask, np.ones((3, 3), np.uint8), borderValue=0)
    h, w = mask.shape
    if h >= scene.seen.shape[0] or w >= scene.seen.shape[1]:
        return np.full(scene.seen.shape, -1e6, np.float32)
    seen = scene.seen.astype(np.float32)
    plus = cv2.matchTemplate(seen * scene.gain.astype(np.float32), mask, cv2.TM_CCORR)
    minus = cv2.matchTemplate((1 - seen) * scene.cost.astype(np.float32), core, cv2.TM_CCORR)
    out = np.full(scene.seen.shape, -1e6, np.float32)
    out[: plus.shape[0], : plus.shape[1]] = plus - minus
    return out


def line_near(library: Library, box: tuple[int, int, int, int]) -> tuple[float, float] | None:
    """Базовая линия строки по целым буквам рядом: наклон и сдвиг, или ``None``."""
    x, y, w, h = box
    cx, bottom = x + w / 2, y + h
    points = [(g.x, g.base) for g in library.glyphs if abs(g.x - cx) < w / 2 + 330 and abs(g.base - bottom) < 14]
    if len(points) < 5:
        return None
    px, py = np.array(points, float).T
    slope, start = np.polyfit(px, py, 1)
    good = np.abs(py - slope * px - start) < 4
    if good.sum() < 5:
        return None
    slope, start = np.polyfit(px[good], py[good], 1)
    return (float(slope), float(start)) if abs(slope) < 0.35 else None


def fit_word(library: Library, scene: Scene, text: str, line: tuple[float, float] | None, bottom: float) -> Fit | None:
    """Укладывает ``text`` на обрывки; ``None``, если для какой-то буквы на странице нет образца."""
    height, width = scene.seen.shape
    columns = np.arange(width)
    slope, start = line if line is not None else (0.0, bottom)
    base = slope * (columns + scene.x) + start - scene.y
    shifts = range(-5, 6) if line is not None else range(-14, 9, 1)
    options: dict[str, list[tuple[Glyph, Array]]] = {}
    middle = (scene.x + width / 2, scene.y + height / 2)
    for char in dict.fromkeys(text):
        near = library.near(char, *middle)
        if not near:
            return None
        options[char] = [(g, score_map(scene, g)) for g in near]
    best: Fit | None = None
    # Сначала через один сдвиг, потом рядом с лучшим.
    tried: dict[int, float] = {}
    for stage in (list(shifts)[::2], None):
        steps = stage if stage is not None else [max(tried, key=lambda k: tried[k]) + d for d in (-1, 1)]
        for shift in steps:
            fit = _fit_line(options, scene, text, base + shift, library.gap)
            tried[shift] = fit.score
            if best is None or fit.score > best.score:
                best = fit
    return best


def _fit_line(options: dict[str, list[tuple[Glyph, Array]]], scene: Scene, text: str, base: Array, gap: float) -> Fit:
    width = scene.seen.shape[1]
    columns = np.arange(width)
    # Очки буквы по положению её левого края и выбранный экземпляр.
    cache: dict[str, tuple[Array, Array, Array]] = {}
    for char, variants in options.items():
        scores, tops = [], []
        for glyph, table in variants:
            h, w = glyph.depth.shape
            level = base[np.clip(columns + w // 2, 0, width - 1)] + glyph.drop - h
            rows = np.stack([np.round(level).astype(int) + d for d in (-1, 0, 1)])
            inside = (rows >= 0) & (rows < table.shape[0])
            values = np.where(inside, table[np.clip(rows, 0, table.shape[0] - 1), columns], -1e6)
            pick = values.argmax(0)
            scores.append(values[pick, columns])
            tops.append(rows[pick, columns])
        which = np.stack(scores).argmax(0)
        cache[char] = (np.stack(scores)[which, columns], which, np.stack(tops)[which, columns])
    spaces = np.arange(-3, 9)
    total, back = cache[text[0]][0].copy(), []
    previous = float(np.median([g.depth.shape[1] for g, _ in options[text[0]]]))
    for char in text[1:]:
        steps = np.round(previous + spaces).astype(int)
        moved = np.full((len(steps), width), -1e6)
        for k, step in enumerate(steps):
            moved[k, step:] = total[: width - step] - GAP_COST * abs(spaces[k] - gap)
        pick = moved.argmax(0)
        back.append(columns - steps[pick])
        total = moved[pick, columns] + cache[char][0]
        previous = float(np.median([g.depth.shape[1] for g, _ in options[char]]))
    place = int(total.argmax())
    score = float(total[place])
    letters = []
    for k in range(len(text) - 1, -1, -1):
        points, which, tops = cache[text[k]]
        place = int(np.clip(place, 0, width - 1))
        glyph = options[text[k]][int(which[place])][0]
        letters.append(Placed(text[k], glyph, place + scene.x, int(tops[place]) + scene.y, float(points[place])))
        if k:
            place = int(back[k - 1][place])
    return Fit(letters[::-1], score)


def refine(library: Library, scene: Scene, placed: Placed) -> Placed:
    """Двигает образец буквы на несколько px: строка у сгиба изогнута, а укладка слова считает её прямой."""
    best = placed
    h, w = placed.glyph.depth.shape
    middle, bottom = placed.left + w / 2 - scene.x, placed.top + h - scene.y
    for glyph in library.near(placed.char, placed.left, placed.top):
        gh, gw = glyph.depth.shape
        table = score_map(scene, glyph)
        for dy in range(-5, 6):
            for dx in range(-2, 3):
                y, x = bottom - gh + dy + round(glyph.drop - placed.glyph.drop), round(middle - gw / 2) + dx
                if 0 <= y < table.shape[0] and 0 <= x < table.shape[1] and table[y, x] > best.score:
                    best = Placed(placed.char, glyph, x + scene.x, y + scene.y, float(table[y, x]))
    return best


def stray_ink(scene: Scene, letters: list[Placed], index: int) -> float:
    """Доля целой краски на месте буквы, которую образцы слова не объясняют: много — образец лёг не туда."""
    own = letters[index]
    h, w = own.glyph.depth.shape
    y, x = own.top - scene.y, own.left - scene.x
    solid = scene.after > INK
    cover = np.zeros(solid.shape, np.uint8)
    for placed in letters[max(index - 1, 0) : index + 2]:
        gh, gw = placed.glyph.depth.shape
        a, b = placed.top - scene.y, placed.left - scene.x
        if a >= 0 and b >= 0 and a + gh <= cover.shape[0] and b + gw <= cover.shape[1]:
            cover[a : a + gh, b : b + gw] |= (placed.glyph.depth > INK).astype(np.uint8)
    cover = cv2.dilate(cover, np.ones((3, 3), np.uint8))
    view = np.s_[max(y - 3, 0) : y + h + 3, max(x, 0) : x + w]
    ink = solid[view]
    return float((ink & (cover[view] == 0)).sum() / max(ink.sum(), 1))


def rivals(library: Library, scene: Scene, fit: Fit, index: int, alphabet: str = LETTERS) -> dict[str, float]:
    """Очки буквы ``index`` и всех других букв на её месте: краска вне образца считается против него."""
    own = fit.letters[index]
    left = fit.letters[index - 1] if index else None
    right = fit.letters[index + 1] if index + 1 < len(fit.letters) else None
    h, w = own.glyph.depth.shape
    x0 = left.left + left.glyph.depth.shape[1] if left else own.left - 3
    x1 = right.left if right else own.left + w + 3
    line = own.top + h - own.glyph.drop
    y0, y1 = int(line - library.size * 1.75) - scene.y, int(line + library.size * 0.6) - scene.y
    y0, y1 = max(y0, 0), min(y1, scene.seen.shape[0])
    x0, x1 = max(x0 - scene.x, 0), min(max(x1 - scene.x, x0 - scene.x + 4), scene.seen.shape[1])
    ink = np.where(scene.seen, scene.gain[None], 0)
    cell = np.zeros_like(ink)
    cell[y0:y1, x0:x1] = ink[y0:y1, x0:x1]
    everything = float(cell.sum())
    result: dict[str, float] = {}
    letters = dict.fromkeys(own.char + (alphabet.upper() if own.char.isupper() else alphabet))
    for char in letters:
        best = -1e6
        for glyph in library.near(char, own.left, own.top):
            gh, gw = glyph.depth.shape
            # Буква не может быть шире своего места: иначе «ш» выигрывает у «и», накрывая соседей.
            crowd = max(gw - (x1 - x0) - 1, 0)
            mask = (glyph.depth > INK).astype(np.uint8)
            solid = cv2.copyMakeBorder(mask, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
            soft = cv2.dilate(solid, np.ones((3, 3), np.uint8))
            core = cv2.erode(solid, np.ones((3, 3), np.uint8))
            level = round(line + glyph.drop - gh) - scene.y
            middle = (x0 + x1 - gw) // 2
            for dy in (-2, -1, 0, 1, 2):
                for dx in range(-4, 5):
                    top, start = level + dy - 2, middle + dx - 2
                    if top < 0 or start < 0 or top + gh + 4 > ink.shape[0] or start + gw + 4 > ink.shape[1]:
                        continue
                    view = np.s_[top : top + gh + 4, start : start + gw + 4]
                    covered = float((cell[view] * soft).sum())
                    empty = float((~scene.seen[view] * scene.cost[start : start + gw + 4][None] * core).sum())
                    best = max(best, 2 * covered - everything - empty - 6.0 * crowd)
        if best > -1e6:
            result[char] = best
    return result
