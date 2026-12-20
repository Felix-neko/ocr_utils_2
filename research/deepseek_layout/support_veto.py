"""Запретная зона для опор: какие строки нельзя брать в опоры второго распрямления и какую площадь вокруг них закрыть.

Вход — строки по краске (:mod:`ink_lines`), грубые рамки модели и классы строк по номерам (:mod:`marks`). Геометрия
берётся только из краски. Ошибка «пропустили надпись» дороже ошибки «сняли честную строку», поэтому при споре модели
и измеренного угла строка в опоры не идёт. Исключение — загиб листа: там наклон общий с соседями, и такие строки как
раз и нужно выпрямлять (``continuity_guard`` из ``ocr_utils/research/word_art/combine.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from research.deepseek_layout.ink_lines import BoolArray, FloatArray, InkLine, InkPage, is_curved, slant_deg
from research.deepseek_layout.skew_strokes import can_be_skewed, skewed_pieces, stroke_mask

HAZARD_SEEDS = frozenset({"word_art", "non_orthogonal_line"})
PICTURE_SEEDS = frozenset({"photo", "line_art", "chart"})

# Вертикальная строка: угол дальше этого от горизонтали, градусы.
VERTICAL_DEG = 70.0
# Строка подозрительна (о ней спрашиваем модель) с такого наклона против соседей, градусы.
ASK_SLANT_DEG = 4.5
# Измеренный наклон, при котором строка не идёт в опоры, даже если модель назвала её прямой.
DISPUTE_SLANT_DEG = 7.0
DISPUTE_MIN_MM = 7.0
# Спорить с моделью может только надёжная строка: буквы в полосе почти все свои, и их не меньше четырёх.
DISPUTE_PURITY = 0.85
DISPUTE_MIN_GLYPHS = 4
# Вертикальная строка против общего направления вертикальных строк страницы («КОММЕРЧЕСКАЯ ИНФОРМАЦИЯ»), градусы.
VERTICAL_SLANT_DEG = 2.0
# Загиб листа: у стольких соседей (от BEND_MIN_GLYPHS букв, не дальше BEND_REACH высот строки) наклон на общем участке
# по x тот же (± допуск), и согласных больше, чем несогласных.
BEND_NEIGHBOURS = 2
BEND_MIN_GLYPHS = 5
BEND_REACH = 12.0
BEND_TOLERANCE_DEG = 4.0
BEND_MAX_DEG = 22.0
# Поле вокруг запрещённой строки и припуск к грубой рамке модели, мм бумаги.
MARGIN_MM = 1.0
SEED_PAD_MM = 5.0
# Фигура (лента, плашка), лежащая в грубой рамке на эту долю, закрывается целиком, но не дальше такой доли размера
# рамки за её край. Линейки тоньше WHOLE_SHAPE_THIN_MM отрезаются: через них плашка слипается с рамкой страницы.
WHOLE_SHAPE_SHARE = 0.3
WHOLE_SHAPE_REACH = 0.5
WHOLE_SHAPE_THIN_MM = 1.0
# Доля краски рамки word art вне разобранных строк, до которой бумагу не закрываем: надпись уже найдена по буквам.
# Выше — знак, лента, рисованные буквы: рамка остаётся, но подрезается до неразобранной краски.
LOOSE_INK_SHARE = 0.5
# Соседние куски неразобранной краски ближе этого сливаются в одно пятно, мм.
LOOSE_CLOSE_MM = 3.0
# Прямая линейка: тоньше и длиннее этого, мм. Горизонтальная или вертикальная линейка — опора, а не надпись.
RULING_MM = (1.2, 8.0)
# Логотип возвращаем в опоры, если он набран ровно: наклон к соседям (градусы) и стрелка оси (высоты строки) малы, а низ
# и верх букв отходят от прямой не больше чем на EVEN_EDGE медианной высоты. «НИИМС» и «Экономическая газета» — до 0.03,
# рисованные «САДКО» и «Маркетинг» — от 0.08.
EVEN_SLANT_DEG = 3.0
EVEN_SAGITTA = 0.25
EVEN_EDGE = 0.05
EVEN_MIN_LETTERS = 4
# Обломок из стольких букв внутри рамки word art опорой не считаем: это куски рисованных букв.
SEED_MIN_GLYPHS = 5


class LineClass(StrEnum):
    """Класс строки по ответу модели."""

    STRAIGHT = "straight"
    SLANTED = "slanted"
    CURVED = "curved"
    LOGO = "logo"
    VERTICAL = "vertical"
    NOT_TEXT = "not_text"


HAZARD_CLASSES = frozenset({LineClass.SLANTED, LineClass.CURVED, LineClass.LOGO})


class LineStatus(StrEnum):
    """Что делать со строкой во втором распрямлении."""

    SUPPORT = "support"  # опора
    VETO = "veto"  # надпись под углом, по дуге, логотип: в опоры нельзя
    VERTICAL = "vertical"  # прямой вертикальный текст: опора только для вертикалей
    PICTURE = "picture"  # внутри рисунка или не текст
    UNSURE = "unsure"  # геометрии нельзя верить, а модель надписи не видит: ни опора, ни запретная зона


@dataclass(frozen=True)
class LineDecision:
    """Решение по строке: статус, причина и измеренный наклон против соседей."""

    status: LineStatus
    reason: str
    slant: float


@dataclass(frozen=True)
class VetoResult:
    """Решения по строкам (по ``InkLine.index``) и маска запретной зоны в пикселях рабочей копии.

    ``skewed`` — краска наклонных и кривых кусков рамок; в ``mask`` она уже входит с полем.
    """

    decisions: dict[int, LineDecision]
    mask: BoolArray
    skewed: BoolArray


def seed_box(region: Mapping[str, Any], page: InkPage) -> tuple[float, float, float, float]:
    """Рамка модели (0..1000) в пикселях рабочей копии."""
    width, height = page.size
    x0, y0, x1, y1 = region["bbox"]
    return x0 * width / 1000.0, y0 * height / 1000.0, x1 * width / 1000.0, y1 * height / 1000.0


def share_inside(points: FloatArray, box: tuple[float, float, float, float], pad: float = 0.0) -> float:
    """Доля точек внутри рамки с припуском."""
    inside = (points[:, 0] >= box[0] - pad) & (points[:, 0] <= box[2] + pad)
    inside &= (points[:, 1] >= box[1] - pad) & (points[:, 1] <= box[3] + pad)
    return float(inside.mean())


def axis_points(line: InkLine, count: int = 25) -> FloatArray:
    """Равномерные точки вдоль оси строки."""
    position = np.linspace(0.0, len(line.axis) - 1.0, count)
    knots = np.arange(len(line.axis), dtype=np.float64)
    return np.column_stack([np.interp(position, knots, line.axis[:, axis]) for axis in (0, 1)])


def is_vertical(line: InkLine) -> bool:
    """Текст, повёрнутый примерно на 90°."""
    return abs(line.angle_deg) >= VERTICAL_DEG


def vertical_slant(lines: Sequence[InkLine], line: InkLine) -> float:
    """Отклонение вертикальной строки от общего направления вертикалей страницы, градусы."""

    def off_vertical(angle: float) -> float:
        return angle - 90.0 if angle > 0 else angle + 90.0

    others = [
        off_vertical(o.angle_deg) for o in lines if o.index != line.index and is_vertical(o) and len(o.glyphs) >= 5
    ]
    base = float(np.median(others)) if len(others) >= 3 else 0.0
    return off_vertical(line.angle_deg) - base


def _local_angle(line: InkLine, left: float, right: float) -> float:
    """Наклон оси строки на участке ``[left, right]`` по x, градусы."""
    y0, y1 = np.interp([left, right], line.axis[:, 0], line.axis[:, 1])
    return math.degrees(math.atan2(float(y0 - y1), right - left))


def shares_bend(lines: Sequence[InkLine], line: InkLine) -> bool:
    """Наклон общий с соседними строками на том же участке по x — это загиб листа, а не надпись.

    На загибе наклон меняется вдоль строки, поэтому средние углы длинной и короткой строки не сравнимы: сравнивается
    локальный наклон на общем участке. У наклонной фразы в две строки согласный сосед один, а обычный текст рядом
    с ней не согласен.
    """
    if abs(line.angle_deg) > BEND_MAX_DEG:
        return False
    x0, y0, x1, y1 = line.box
    agree = disagree = 0
    for other in lines:
        if other.index == line.index or len(other.glyphs) < BEND_MIN_GLYPHS or abs(other.angle_deg) > 45.0:
            continue
        ox0, oy0, ox1, oy1 = other.box
        left, right = max(x0, ox0), min(x1, ox1)
        unit = max(line.height, other.height)
        gap = max(oy0 - y1, y0 - oy1, 0.0)
        if right - left < max(0.5 * min(x1 - x0, ox1 - ox0), unit) or gap > BEND_REACH * unit:
            continue
        if abs(_local_angle(other, left, right) - _local_angle(line, left, right)) <= BEND_TOLERANCE_DEG:
            agree += 1
        else:
            disagree += 1
    return agree >= BEND_NEIGHBOURS and agree > disagree


def in_picture(line: InkLine, page: InkPage, regions: Sequence[Mapping[str, Any]]) -> bool:
    """Строка целиком внутри фото, рисунка или графика."""
    points = axis_points(line)
    return any(r["type"] in PICTURE_SEEDS and share_inside(points, seed_box(r, page)) >= 0.9 for r in regions)


def text_lines(page: InkPage, regions: Sequence[Mapping[str, Any]]) -> list[InkLine]:
    """Строки вне фото, рисунков и графиков: только по ним судим об обычном наклоне вокруг.

    Штрихи рисунка тоже собираются в «строки», и их общий наклон делал прямой заголовок над рисунком наклонным.
    """
    return [line for line in page.lines if not in_picture(line, page, regions)]


def lines_to_ask(page: InkPage, regions: Sequence[Mapping[str, Any]]) -> list[InkLine]:
    """Строки, о которых спрашиваем модель: рядом с грубыми рамками word art или подозрительные по геометрии."""
    pad = page.px(SEED_PAD_MM)
    seeds = [seed_box(r, page) for r in regions if r["type"] in HAZARD_SEEDS]
    heights = [line.height for line in page.lines if len(line.glyphs) >= 8]
    usual_height = float(np.median(heights)) if heights else 0.0
    body = text_lines(page, regions)
    asked: list[InkLine] = []
    for line in page.lines:
        points = axis_points(line)
        near_seed = any(share_inside(points, box, pad) >= 0.3 for box in seeds)
        if is_vertical(line):
            large = usual_height > 0 and line.height >= 1.8 * usual_height
            suspicious = large or abs(vertical_slant(page.lines, line)) >= VERTICAL_SLANT_DEG
        else:
            suspicious = abs(slant_deg(body, line)) >= ASK_SLANT_DEG or is_curved(line)
            suspicious = suspicious and not shares_bend(body, line)
        if near_seed or (suspicious and not in_picture(line, page, regions)):
            asked.append(line)
    return asked


def _edge_spread(xs: FloatArray, ys: FloatArray) -> float:
    """Отклонение края букв от прямой (75-й перцентиль): хвосты и заглавные в прямую не входят."""
    centred = xs - xs.mean()
    residual = np.abs(ys - np.polyval(np.polyfit(centred, ys, 1), centred))
    common = residual <= 3.0 * float(np.median(residual)) + 1e-6
    if common.sum() >= 3:
        residual = np.abs(ys - np.polyval(np.polyfit(centred[common], ys[common], 1), centred))
    return float(np.percentile(residual, 75))


def is_even(line: InkLine, page: InkPage, slant: float) -> bool:
    """Буквы стоят ровно, как в обычном заголовке: такая надпись годится в опоры, даже если это логотип."""
    if abs(slant) > EVEN_SLANT_DEG or abs(line.sagitta) > EVEN_SAGITTA:
        return False
    boxes = page.boxes[list(line.glyphs)]
    heights = boxes[:, 3] - boxes[:, 1]
    usual = float(np.median(heights))
    letters = boxes[heights > 0.6 * usual]
    if len(letters) < EVEN_MIN_LETTERS:
        return False
    xs = 0.5 * (letters[:, 0] + letters[:, 2])
    return max(_edge_spread(xs, letters[:, 3]), _edge_spread(xs, letters[:, 1])) <= EVEN_EDGE * usual


def decide_line(
    line: InkLine,
    page: InkPage,
    regions: Sequence[Mapping[str, Any]],
    answer: LineClass | None,
    body: list[InkLine] | None = None,
) -> LineDecision:
    """Решить судьбу строки по измеренной геометрии и классу модели.

    ``body`` — готовый результат ``text_lines``, чтобы не считать его для каждой строки страницы.
    """
    body = text_lines(page, regions) if body is None else body
    if is_vertical(line):
        slant = vertical_slant(page.lines, line)
        if answer is LineClass.NOT_TEXT:
            return LineDecision(LineStatus.PICTURE, "не текст", slant)
        if answer in HAZARD_CLASSES:
            return LineDecision(LineStatus.VETO, f"модель: {answer}", slant)
        if abs(slant) >= VERTICAL_SLANT_DEG and _disputes(line, page, regions):
            return LineDecision(LineStatus.VETO, "наклонная вертикаль", slant)
        if len(line.glyphs) < SEED_MIN_GLYPHS and _in_seed(line, page, regions):
            return LineDecision(LineStatus.VETO, "обломок внутри word art", slant)
        if abs(slant) >= VERTICAL_SLANT_DEG or not _reliable(line, page, regions):
            return LineDecision(LineStatus.UNSURE, "сомнительная вертикаль", slant)
        return LineDecision(LineStatus.VERTICAL, "вертикальный текст", slant)

    slant = slant_deg(body, line)
    if answer is LineClass.NOT_TEXT or (answer is None and in_picture(line, page, regions)):
        return LineDecision(LineStatus.PICTURE, "рисунок или не текст", slant)
    if answer is LineClass.LOGO and is_even(line, page, slant):
        return LineDecision(LineStatus.SUPPORT, "ровный логотип", slant)
    if answer in HAZARD_CLASSES:
        # В рамке word art о надписи говорят уже двое, и похожий наклон соседей (таких же обломков) их не перевесит.
        bent = answer is not LineClass.LOGO and not _in_seed(line, page, regions) and shares_bend(body, line)
        if bent:
            return LineDecision(LineStatus.SUPPORT, "загиб листа: соседи наклонены так же", slant)
        return LineDecision(LineStatus.VETO, f"модель: {answer}", slant)
    if abs(slant) >= DISPUTE_SLANT_DEG and _disputes(line, page, regions) and not shares_bend(body, line):
        return LineDecision(LineStatus.VETO, "измеренный наклон", slant)
    if len(line.glyphs) < SEED_MIN_GLYPHS and abs(slant) >= ASK_SLANT_DEG and _in_seed(line, page, regions):
        return LineDecision(LineStatus.VETO, "обломок внутри word art", slant)
    if abs(slant) >= DISPUTE_SLANT_DEG and not shares_bend(body, line):
        return LineDecision(LineStatus.UNSURE, "сомнительный наклон", slant)
    return LineDecision(LineStatus.SUPPORT, "прямая строка", slant)


def _reliable(line: InkLine, page: InkPage, regions: Sequence[Mapping[str, Any]]) -> bool:
    """Можно ли верить геометрии строки.

    В рамке word art чистота не нужна: о надписи говорят уже двое — сама модель и наклон краски.
    """
    return line.purity >= DISPUTE_PURITY or _in_seed(line, page, regions)


def _disputes(line: InkLine, page: InkPage, regions: Sequence[Mapping[str, Any]]) -> bool:
    """Достаточно ли надёжна измеренная геометрия, чтобы перевесить ответ модели."""
    return (
        _reliable(line, page, regions)
        and len(line.glyphs) >= DISPUTE_MIN_GLYPHS
        and line.length >= page.px(DISPUTE_MIN_MM)
    )


def _in_seed(line: InkLine, page: InkPage, regions: Sequence[Mapping[str, Any]]) -> bool:
    points = axis_points(line)
    return any(r["type"] == "word_art" and share_inside(points, seed_box(r, page)) >= 0.5 for r in regions)


def whole_shapes(page: InkPage, box: tuple[float, float, float, float]) -> tuple[slice, slice, BoolArray]:
    """Толстые фигуры, которые рамка модели накрыла частично: окно вокруг рамки и их маска в этом окне."""
    width, height = page.size
    x0, y0, x1, y1 = box
    dx, dy = WHOLE_SHAPE_REACH * (x1 - x0), WHOLE_SHAPE_REACH * (y1 - y0)
    left, top = max(0, round(x0 - dx)), max(0, round(y0 - dy))
    rows = slice(top, min(height, round(y1 + dy)))
    cols = slice(left, min(width, round(x1 + dx)))
    size = max(3, round(page.px(WHOLE_SHAPE_THIN_MM)))
    thick = cv2.morphologyEx(page.ink[rows, cols].astype(np.uint8), cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    count, labels = cv2.connectedComponents(thick, connectivity=8)
    totals = np.bincount(labels.ravel(), minlength=count)
    inner = labels[max(0, round(y0) - top) : round(y1) - top, max(0, round(x0) - left) : round(x1) - left]
    covered = np.bincount(inner.ravel(), minlength=count)
    chosen = covered >= WHOLE_SHAPE_SHARE * np.maximum(totals, 1)
    chosen[0] = False
    return rows, cols, np.asarray(chosen[np.asarray(labels, dtype=np.int32)], dtype=np.bool_)


def _fill(mask: np.ndarray[Any, Any], polygon: FloatArray, value: int) -> None:
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], value)


def _curve_seeds(
    page: InkPage, regions: Sequence[Mapping[str, Any]], decisions: Mapping[int, LineDecision]
) -> tuple[BoolArray, list[tuple[float, float, float, float]]]:
    """Кривые линии модели: краска наклонных кусков и рамки, где длинного штриха нет (их закрываем целиком)."""
    boxes = [seed_box(r, page) for r in regions if r["type"] == "non_orthogonal_line"]
    boxes = [box for box in boxes if can_be_skewed(box)]
    strokes, seen = stroke_mask(page, boxes, [seed_box(r, page) for r in regions if r["type"] in PICTURE_SEEDS])
    trusted = [line for line in page.lines if decisions[line.index].status is LineStatus.SUPPORT]
    skewed = skewed_pieces(page, trusted, strokes, seen)
    unresolved = [
        (x0, y0, x1, y1)
        for x0, y0, x1, y1 in boxes
        if not strokes[max(0, round(y0)) : max(0, round(y1)), max(0, round(x0)) : max(0, round(x1))].any()
    ]
    return skewed, unresolved


def _disc(radius: int) -> NDArray[np.uint8]:
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)), dtype=np.uint8)


def _word_art_zone(
    page: InkPage, regions: Sequence[Mapping[str, Any]], decisions: Mapping[int, LineDecision]
) -> NDArray[np.uint8]:
    """Что закрыть в рамках word art помимо запрещённых строк: краску, которая в строки не собралась.

    Рамка модели грубая, и если надпись внутри уже разобрана по буквам, закрывать пустую бумагу незачем.
    """
    count = len(page.boxes)
    supports = np.zeros(count, np.bool_)
    solved = np.zeros(count, np.bool_)
    for line in page.lines:
        status = decisions[line.index].status
        if status in (LineStatus.SUPPORT, LineStatus.VERTICAL):
            supports[list(line.glyphs)] = solved[list(line.glyphs)] = True
        elif status is LineStatus.VETO:
            solved[list(line.glyphs)] = True
    sides = np.sort(page.boxes[:, 2:] - page.boxes[:, :2], axis=1)
    ruling = (sides[:, 0] <= page.px(RULING_MM[0])) & (sides[:, 1] > page.px(RULING_MM[1]))

    zone = np.zeros(page.ink.shape, np.uint8)
    for region in regions:
        if region["type"] != "word_art":
            continue
        box = seed_box(region, page)
        rows, cols, shapes = whole_shapes(page, box)
        labels = page.labels[rows, cols]
        inside = np.zeros(labels.shape, np.bool_)
        top, left = max(0, round(box[1])) - rows.start, max(0, round(box[0])) - cols.start
        inside[top : round(box[3]) - rows.start, left : round(box[2]) - cols.start] = True
        ink = inside & (labels > 0)
        loose = ink & ~solved[labels] & ~ruling[labels]
        if loose.sum() <= LOOSE_INK_SHARE * ink.sum():
            part = (loose | (shapes & ~supports[labels])).astype(np.uint8)
            part = np.asarray(
                cv2.morphologyEx(part, cv2.MORPH_CLOSE, _disc(round(page.px(LOOSE_CLOSE_MM)))), dtype=np.uint8
            )
        else:
            part = shapes.astype(np.uint8)
            ys, xs = np.nonzero(ink & ~supports[labels])
            # Перцентиль, а не край: одна точка грязи не должна держать рамку раздутой.
            x0, x1 = (int(v) for v in np.percentile(xs, (0.2, 99.8)))
            y0, y1 = (int(v) for v in np.percentile(ys, (0.2, 99.8)))
            part[y0 : y1 + 1, x0 : x1 + 1] = 1
        zone[rows, cols] |= part
    return zone


def build_veto(page: InkPage, regions: Sequence[Mapping[str, Any]], answers: Mapping[int, LineClass]) -> VetoResult:
    """Собрать решения по строкам и маску запретной зоны.

    Маска — контуры запрещённых строк, краска рамок word art, не собравшаяся в строки (знак, рисованные буквы), и
    наклонные или кривые куски рамок. Строки-опоры из неё вырезаны. Прямые стороны рамок в маску не входят: это опоры.
    """
    body = text_lines(page, regions)
    decisions = {line.index: decide_line(line, page, regions, answers.get(line.index), body) for line in page.lines}
    kernel = _disc(max(1, round(page.px(MARGIN_MM))))
    skewed, unresolved = _curve_seeds(page, regions, decisions)
    seeds = _word_art_zone(page, regions, decisions)
    for box in unresolved:
        x0, y0, x1, y1 = (round(v) for v in box)
        cv2.rectangle(seeds, (x0, y0), (x1, y1), 1, -1)
    # Сначала поле вокруг зоны, потом вырезаем опоры: иначе поле снимает честные строки рядом с надписью.
    seeds = np.asarray(cv2.dilate(seeds, kernel), dtype=np.uint8)
    vetoed = skewed.astype(np.uint8)
    for line in page.lines:
        status = decisions[line.index].status
        # Сомнительная строка зону не открывает: в рамке word art это обычно обломки самой надписи.
        if status in (LineStatus.SUPPORT, LineStatus.VERTICAL):
            _fill(seeds, line.polygon, 0)
        elif status is LineStatus.VETO:
            _fill(vetoed, line.polygon, 1)
    mask = cv2.bitwise_or(seeds, cv2.dilate(vetoed, kernel))
    return VetoResult(decisions, np.asarray(mask > 0, dtype=np.bool_), skewed)
