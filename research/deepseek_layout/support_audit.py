"""Проверка самих опор: настоящие ли это строки и много ли текста они накрывают.

Меры накрытия надписей не видят ложную опору — цепочку, прошедшую наискось через несколько строк. У настоящей строки
сверху и снизу по всей длине есть просвет, а случайная цепочка режет соседние ряды, и просвета у неё нет.

Вторая мера, доля краски текстовых блоков под опорами, не даёт «исправить» ошибки простым выбрасыванием строк.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from research.deepseek_layout.ink_lines import GLYPH_MAX_MM, GLYPH_MIN_MM, BoolArray, InkLine, InkPage
from research.deepseek_layout.support_veto import LineDecision, LineStatus, axis_points, seed_box

# Просветы ищем поперёк строки: от середины оси до стольких высот строки в каждую сторону.
PROFILE_REACH = 1.3
# Ядро строки — полоса вокруг оси, доля высоты; просвет ищем за ней.
CORE_HALF = 0.25
# Опора ложная, если краски в более грязном из двух просветов больше этой доли от краски в ядре. Порог выбран глазами по
# 110 образцам: у 99.7 % прямых строк доля ниже 0.15, а выше почти все цепочки режут соседние ряды.
FALSE_GAP = 0.15


@dataclass(frozen=True)
class SupportAudit:
    """Итог проверки страницы: сколько опор, какие из них ложные, сколько текста накрыто."""

    supports: int
    verticals: int
    false_supports: tuple[int, ...]
    false_verticals: tuple[int, ...]
    text_ink: int
    covered_ink: int


def letter_ink(page: InkPage) -> BoolArray:
    """Краска размером с букву или слово: без рамок, фото и пыли. Не зависит от сборки строк."""
    width = page.boxes[:, 2] - page.boxes[:, 0]
    height = page.boxes[:, 3] - page.boxes[:, 1]
    small = np.sqrt(width * height)
    keep = (
        (small >= page.px(0.6 * GLYPH_MIN_MM))
        & (height <= page.px(GLYPH_MAX_MM))
        & (width <= page.px(2 * GLYPH_MAX_MM))
    )
    keep[0] = False
    return np.asarray(keep[page.labels], dtype=np.bool_)


def gap_ratio(line: InkLine, ink: BoolArray) -> float:
    """Сколько краски в просветах над и под строкой относительно её ядра: ~0 у настоящей, ~1 у случайной диагонали.

    Считается вся краска страницы в координатах, выпрямленных по оси строки. Берётся худший из двух просветов: у края
    колонки или таблицы с одной стороны от ложной цепочки может быть чистая бумага.
    """
    points = axis_points(line, max(16, round(line.length)))
    step = np.gradient(points, axis=0)
    step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([-step[:, 1], step[:, 0]])
    offsets = np.arange(-PROFILE_REACH, PROFILE_REACH + 1e-9, 1.0 / max(line.height, 8.0))
    at = points[None, :, :] + offsets[:, None, None] * line.height * normal[None, :, :]
    xs, ys = np.round(at[..., 0]).astype(np.int64), np.round(at[..., 1]).astype(np.int64)
    known = (xs >= 0) & (ys >= 0) & (xs < ink.shape[1]) & (ys < ink.shape[0])
    values = ink[np.clip(ys, 0, ink.shape[0] - 1), np.clip(xs, 0, ink.shape[1] - 1)] & known
    profile = values.mean(axis=1)
    core = float(profile[np.abs(offsets) <= CORE_HALF].mean())
    if core <= 0:
        return 1.0
    above = float(profile[offsets < -CORE_HALF].min())
    below = float(profile[offsets > CORE_HALF].min())
    return max(above, below) / core


def is_false_line(line: InkLine, ink: BoolArray) -> bool:
    """Режет ли строка соседние ряды."""
    return gap_ratio(line, ink) > FALSE_GAP


def audit_supports(
    page: InkPage, decisions: Mapping[int, LineDecision], regions: Sequence[Mapping[str, Any]]
) -> SupportAudit:
    """Проверить опоры страницы; ``regions`` — области модели, из них берутся текстовые блоки."""
    ink = letter_ink(page)
    supports = [line for line in page.lines if decisions[line.index].status is LineStatus.SUPPORT]
    verticals = [line for line in page.lines if decisions[line.index].status is LineStatus.VERTICAL]
    text = np.zeros(page.ink.shape, np.uint8)
    for region in regions:
        if region["type"] == "text_block":
            x0, y0, x1, y1 = (round(v) for v in seed_box(region, page))
            cv2.rectangle(text, (x0, y0), (x1, y1), 1, -1)
    covered = np.zeros(page.ink.shape, np.uint8)
    false_supports = {line.index for line in supports if is_false_line(line, ink)}
    false_verticals = tuple(line.index for line in verticals if is_false_line(line, ink))
    for line in supports:
        # Ложная опора текст не накрывает: иначе диагональ засчиталась бы как удача.
        if line.index not in false_supports:
            cv2.fillPoly(covered, [np.round(line.polygon).astype(np.int32)], 1)
    wanted = ink & (text > 0)
    return SupportAudit(
        supports=len(supports),
        verticals=len(verticals),
        false_supports=tuple(sorted(false_supports)),
        false_verticals=false_verticals,
        text_ink=int(wanted.sum()),
        covered_ink=int((wanted & (covered > 0)).sum()),
    )


def format_audit(audits: Sequence[SupportAudit]) -> str:
    """Сводная строка по нескольким кадрам."""
    supports = sum(a.supports for a in audits)
    false = sum(len(a.false_supports) for a in audits)
    verticals = sum(a.verticals for a in audits)
    false_verticals = sum(len(a.false_verticals) for a in audits)
    covered = sum(a.covered_ink for a in audits) / max(1, sum(a.text_ink for a in audits))
    return (
        f"опор {supports}, ложных {false} ({false / max(1, supports):.2%}); "
        f"вертикалей {verticals}, ложных {false_verticals}; текста под опорами {covered:.1%}"
    )
