"""Проверка готовой разметки по оверлею и опыт с нарочно внесёнными ошибками."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
import random
from typing import Any, Final

import cv2
import numpy as np
from research.deepseek_exclusions.agent import (
    MAX_TOKENS,
    RULES_FILE,
    SEND_SIDE,
    VIEW_TOOL,
    ZONE_SIDE,
    Box,
    Sender,
    anonymous,
    around,
    parse_box_argument,
)
from research.deepseek_exclusions.messages import MODEL, Effort, image_block, text_block, thinking_fields
from research.deepseek_exclusions.prompts import render

from ocr_utils_2.baseline_exclusions.model import Region
from ocr_utils_2.baseline_exclusions.overlay import draw_regions, frame_overlay
from ocr_utils_2.baseline_exclusions.render import save_jpeg, window, with_grid

_MASK_SIDE: Final = 1000


class Problem(StrEnum):
    """Вид ошибки разметки; ``NONE`` — ошибок нет."""

    MISSED = "missed"
    EXTRA = "extra"
    SHIFTED = "shifted"
    NONE = "none"


@dataclass(frozen=True)
class Finding:
    """Замечание проверяющего: вид и место."""

    problem: Problem
    box: Box
    note: str


@dataclass(frozen=True)
class Case:
    """Кадр с одной внесённой ошибкой (или без неё).

    Attributes:
        name: Имя случая.
        frame: Кадр.
        regions: Разметка, которую видит проверяющий.
        problem: Что внесено.
        box: Где искать ошибку (``None`` у чистых случаев).
    """

    name: str
    frame: Path
    regions: tuple[Region, ...]
    problem: Problem
    box: Box | None


@dataclass
class Verdict:
    """Ответ проверяющего и цена."""

    findings: list[Finding] = field(default_factory=list)
    valid: bool = False
    steps: int = 0
    usd_peak: float = 0.0


_REPORT: Final = {
    "name": "report",
    "description": "Report the errors of the markup. An empty list means the markup is acceptable.",
    "input_schema": {
        "type": "object",
        "properties": {
            "errors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "problem": {"type": "string", "enum": ["missed", "extra", "shifted"]},
                        "box": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": "[x0, y0, x1, y1] of the object or the wrong zone, fractions of the frame.",
                        },
                        "note": {"type": "string", "description": "What is wrong, short, in Russian."},
                    },
                    "required": ["problem", "box", "note"],
                },
            }
        },
        "required": ["errors"],
    },
}


def region_box(region: Region) -> Box:
    """Габарит зоны."""
    xs, ys = [p[0] for p in region.points], [p[1] for p in region.points]
    return min(xs), min(ys), max(xs), max(ys)


def _mask(regions: Sequence[Region]) -> np.ndarray:
    mask = np.zeros((_MASK_SIDE, _MASK_SIDE), np.uint8)
    for region in regions:
        cv2.fillPoly(mask, [np.round(np.array(region.points) * _MASK_SIDE).astype(np.int32)], 1)
    return mask


def covered(region: Region, others: Sequence[Region]) -> float:
    """Доля зоны, накрытая другими зонами."""
    own = _mask([region])
    return float((own & _mask(others)).sum()) / max(1, int(own.sum()))


def _moved(region: Region, dx: float, dy: float) -> Region | None:
    points = [(round(x + dx, 3), round(y + dy, 3)) for x, y in region.points]
    if any(not 0.02 <= v <= 0.98 for p in points for v in p):
        return None
    return Region(kind=region.kind, points=points, comment=region.comment)


def _shifted(region: Region, others: Sequence[Region], rng: random.Random) -> Region | None:
    """Сдвигает зону, пока исходное место не окажется накрыто меньше чем наполовину, но рядом (не дальше размера)."""
    x0, y0, x1, y1 = region_box(region)
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    rng.shuffle(directions)
    for sx, sy in directions:
        for part in (0.3, 0.45, 0.6, 0.8, 1.0):
            moved = _moved(region, sx * part * (x1 - x0), sy * part * (y1 - y0))
            if moved and covered(region, [moved, *others]) < 0.45 and covered(moved, others) < 0.2:
                return moved
    return None


def make_cases(reference: Mapping[Path, Sequence[Region]], per_problem: int, clean: int, seed: int = 0) -> list[Case]:
    """Готовит случаи: убрать зону, сдвинуть зону, добавить чужую; и нетронутые кадры.

    Args:
        reference: Эталонная разметка.
        per_problem: Случаев на каждый вид ошибки.
        clean: Случаев без ошибок.
        seed: Зерно.

    Returns:
        Случаи; кадр для каждого берётся по очереди, поэтому один кадр может войти в несколько видов.
    """
    rng = random.Random(seed)
    frames = [p for p, regions in reference.items() if regions]
    donors = [r for regions in reference.values() for r in regions]
    cases: list[Case] = []
    for problem in (Problem.MISSED, Problem.SHIFTED, Problem.EXTRA):
        made = 0
        order = rng.sample(frames, len(frames))
        for attempt in range(20 * per_problem):
            if made == per_problem:
                break
            frame = order[attempt % len(order)]
            regions = list(reference[frame])
            index = rng.randrange(len(regions))
            target, rest = regions[index], regions[:index] + regions[index + 1 :]
            changed: Region | None = None
            if problem is Problem.MISSED:
                if covered(target, rest) > 0.3:
                    continue
            elif problem is Problem.SHIFTED:
                changed = _shifted(target, rest, rng)
                if changed is None:
                    continue
            else:
                donor = rng.choice(donors)
                dx, dy = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)
                changed = _moved(donor, dx, dy)
                if changed is None or covered(changed, regions) > 0.02 or not _on_page(changed):
                    continue
                rest = regions
            shown = (*rest, changed) if changed else tuple(rest)
            place = region_box(changed if problem is Problem.EXTRA and changed else target)
            cases.append(Case(f"{problem.value}_{made:02d}", frame, tuple(shown), problem, place))
            made += 1
    for number in range(clean):
        frame = frames[number % len(frames)]
        cases.append(Case(f"clean_{number:02d}", frame, tuple(reference[frame]), Problem.NONE, None))
    return cases


def _on_page(region: Region) -> bool:
    """Зона внутри страниц, а не на чёрном фоне вокруг книги (иначе лишнюю зону видно без знания правил)."""
    x0, y0, x1, y1 = region_box(region)
    return x0 > 0.15 and x1 < 0.85 and y0 > 0.2 and y1 < 0.8


def _near(a: Box, b: Box, slack: float = 0.03) -> bool:
    return a[0] < b[2] + slack and b[0] < a[2] + slack and a[1] < b[3] + slack and b[1] < a[3] + slack


def is_caught(case: Case, findings: Sequence[Finding]) -> bool:
    """Замечание указывает на внесённую ошибку: рядом и того же рода (``missed`` и ``shifted`` взаимозаменяемы)."""
    if case.box is None:
        return False
    same = {Problem.EXTRA, Problem.SHIFTED} if case.problem is Problem.EXTRA else {Problem.MISSED, Problem.SHIFTED}
    if case.problem is Problem.SHIFTED:
        same = {Problem.MISSED, Problem.SHIFTED, Problem.EXTRA}
    return any(f.problem in same and _near(f.box, case.box) for f in findings)


def case_pictures(case: Case, work: Path) -> list[Path]:
    """Картинки случая: оверлей кадра и вырез каждой зоны."""
    page = anonymous(case.frame, work)
    numbers = list(range(1, len(case.regions) + 1))
    paths = [frame_overlay(page, case.regions, work / "overlay.jpg", crops=False)[0]]
    for number, region in enumerate(case.regions, 1):
        image, view = window(page, around(region), ZONE_SIDE)
        drawn = with_grid(draw_regions(image, view, case.regions, numbers), view)
        paths.append(save_jpeg(drawn, work / f"zone_{number:02d}.jpg"))
    return paths


def _parse(raw: object) -> list[Finding]:
    if not isinstance(raw, list):
        raise ValueError("errors must be an array")
    return [Finding(Problem(e["problem"]), parse_box_argument(e["box"]), str(e.get("note", ""))) for e in raw]


def verify_case(
    client: Sender,
    case: Case,
    work: Path,
    effort: Effort,
    rules_file: Path = RULES_FILE,
    seed: int = 0,
    max_steps: int = 10,
) -> Verdict:
    """Показывает разметку модели и собирает замечания.

    Args:
        client: Клиент Messages API.
        case: Случай.
        work: Папка картинок.
        effort: Рассуждения.
        rules_file: Правила, по которым сделана разметка.
        seed: Номер повтора.
        max_steps: Предел ходов.

    Returns:
        Замечания; ``valid=False``, если модель так и не вызвала ``report``.
    """
    pictures = [image_block(p) for p in case_pictures(case, work)]
    numbers = list(range(1, len(case.regions) + 1))
    intro = text_block("Picture 1 is the whole frame with the zones; then an enlarged crop of each zone, in order.")
    messages: list[dict[str, Any]] = [{"role": "user", "content": [intro, *pictures]}]
    base = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": render("verifier_system", rules=rules_file.read_text(encoding="utf-8")),
        "tools": [VIEW_TOOL, _REPORT],
        **thinking_fields(effort),
    }
    verdict = Verdict()
    page = work / "frame" / f"page{case.frame.suffix.lower()}"
    while verdict.steps < max_steps and not verdict.valid:
        reply = client.send({**base, "messages": messages}, f"verify_{effort}", seed)
        verdict.steps += 1
        verdict.usd_peak += reply.usage.usd_peak
        if reply.stop_reason == "max_tokens":
            break
        messages.append({"role": "assistant", "content": reply.content})
        results: list[dict[str, Any]] = []
        for number, call in enumerate(reply.tool_calls):
            try:
                if call["name"] == "report":
                    verdict.findings = _parse(call["input"]["errors"])
                    verdict.valid = True
                    content = [text_block("ok")]
                else:
                    image, view = window(page, parse_box_argument(call["input"]["box"]), SEND_SIDE)
                    drawn = with_grid(draw_regions(image, view, case.regions, numbers), view)
                    content = [image_block(save_jpeg(drawn, work / f"view_{verdict.steps}_{number}.jpg"))]
            except (KeyError, TypeError, ValueError) as exc:
                content = [text_block(f"error: {exc!r}")]
            results.append({"type": "tool_result", "tool_use_id": call["id"], "content": content})
        messages.append({"role": "user", "content": results or [text_block("Call report with the list of errors.")]})
    return verdict
