"""Разметка одного кадра циклом с инструментами: сетка → вырезы → полигоны → оверлей → правка.

Повторяет порядок работы субагента ``bx-marker``, но у модели только четыре узких инструмента: ни shell, ни файлов.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Final, Protocol

from pydantic import ValidationError
from research.deepseek_exclusions.messages import (
    MODEL,
    Effort,
    Reply,
    image_block,
    text_block,
    thinking_fields,
)
from research.deepseek_exclusions.prompts import render

from ocr_utils_2.baseline_exclusions.frames import display_size
from ocr_utils_2.baseline_exclusions.model import AGENT_DIGITS, Region, RegionKind, RegionsError
from ocr_utils_2.baseline_exclusions.overlay import draw_regions, frame_overlay
from ocr_utils_2.baseline_exclusions.render import WHOLE, grid_picture, save_jpeg, window, with_grid
from ocr_utils_2.baseline_exclusions.ring import RING_WIDTH, ring_halves

Box = tuple[float, float, float, float]

RULES_FILE: Final = Path(__file__).resolve().parents[2] / ".agents/skills/baseline-exclusions/references/cases.md"
QUARTERS: Final[tuple[Box, ...]] = ((0, 0, 0.55, 0.55), (0.45, 0, 1, 0.55), (0, 0.45, 0.55, 1), (0.45, 0.45, 1, 1))
# Энкодер ужимает картинку до ~1300×1300 px, поэтому крупнее отправлять незачем.
SEND_SIDE: Final = 1400
ZONE_SIDE: Final = 640
MAX_TOKENS: Final = 24_000
# За сколько ходов до предела просить модель закончить.
HURRY_STEPS: Final = 4
KINDS: Final = [k.value for k in RegionKind if k is not RegionKind.LOGO]


class Sender(Protocol):
    """То, что умеет отправлять запрос (``MessagesClient`` или подделка в тестах)."""

    def send(self, payload: dict[str, Any], tag: str, seed: int = 0) -> Reply: ...


@dataclass(frozen=True)
class Variant:
    """Настройки прогона.

    Attributes:
        name: Имя варианта в отчёте.
        effort: Рассуждения модели.
        tools: ``False`` — одиночный запрос без вырезов и проверки оверлеем (базовый вариант).
        quarters: Сразу показать четыре увеличенные четверти кадра.
        max_steps: Предел ходов модели.
        max_submits: Предел отправок разметки.
    """

    name: str
    effort: Effort
    tools: bool = True
    quarters: bool = False
    max_steps: int = 16
    max_submits: int = 3


@dataclass
class Outcome:
    """Разметка кадра и её цена.

    Attributes:
        regions: Последняя принятая разметка.
        valid: Модель прислала хотя бы одну разметку, прошедшую проверку.
        steps: Сделано ходов.
        images: Отправлено картинок.
        usd_peak: Цена по пиковому тарифу.
        stop: Чем закончилось: ``finish``, ``steps``, ``max_tokens``, ``silent``.
        log: Вызовы инструментов и ответы, для разбора ошибок.
    """

    regions: list[Region] = field(default_factory=list)
    valid: bool = False
    steps: int = 0
    images: int = 0
    usd_peak: float = 0.0
    stop: str = "steps"
    log: list[dict[str, Any]] = field(default_factory=list)


POINTS_SCHEMA: Final = {
    "type": "array",
    "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
    "description": "Contour vertices [x, y] in fractions of the whole frame.",
}
VIEW_TOOL: Final[dict[str, Any]] = {
    "name": "view",
    "description": "Zoomed crop of the frame with a labelled grid (labels are fractions of the whole frame).",
    "input_schema": {
        "type": "object",
        "properties": {
            "box": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "[x0, y0, x1, y1] in fractions of the whole frame.",
            }
        },
        "required": ["box"],
    },
}
_RING: Final = {
    "name": "ring",
    "description": "Two half-ring polygons around a circle line given by points ON it; the text inside stays free.",
    "input_schema": {
        "type": "object",
        "properties": {
            "points": POINTS_SCHEMA,
            "width": {"type": "number", "description": f"Ring width, fraction of frame width, default {RING_WIDTH}."},
        },
        "required": ["points"],
    },
}
_SUBMIT: Final = {
    "name": "submit",
    "description": "Submit the complete list of zones of the frame. Replaces the previous submission.",
    "input_schema": {
        "type": "object",
        "properties": {
            "regions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": KINDS},
                        "points": POINTS_SCHEMA,
                        "comment": {"type": "string"},
                    },
                    "required": ["kind", "points", "comment"],
                },
            }
        },
        "required": ["regions"],
    },
}
_FINISH: Final = {
    "name": "finish",
    "description": "The last submission is final.",
    "input_schema": {"type": "object", "properties": {}},
}


def anonymous(frame: Path, work: Path) -> Path:
    """Ссылка ``work/frame/page.<ext>`` на кадр: имена папок и файлов печатаются в шапках картинок и наружу не идут."""
    link = work / "frame" / f"page{frame.suffix.lower()}"
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        link.unlink()
    link.symlink_to(frame.resolve())
    return link


def parse_regions(raw: object) -> tuple[list[Region], list[str]]:
    """Проверяет зоны из ``submit``.

    Args:
        raw: Значение ``regions`` как пришло от модели (иногда — строка с JSON).

    Returns:
        Зоны и список ошибок с номерами зон; при ошибках зоны неполные.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            return [], [f"regions is not valid JSON: {exc}"]
    if not isinstance(raw, list):
        return [], ["regions must be an array"]
    regions: list[Region] = []
    errors: list[str] = []
    for number, item in enumerate(raw, 1):
        try:
            region = Region.model_validate(item)
        except ValidationError as exc:
            errors.append(f"zone {number}: " + "; ".join(str(e["msg"]) for e in exc.errors()))
            continue
        if region.kind is RegionKind.LOGO:
            errors.append(f"zone {number}: small logos are not marked")
            continue
        points = [(round(x, AGENT_DIGITS), round(y, AGENT_DIGITS)) for x, y in region.points]
        regions.append(Region(kind=region.kind, points=points, comment=region.comment))
    return regions, errors


def widen_circle(points: Sequence[tuple[float, float]], size: tuple[int, int], by: float) -> list[tuple[float, float]]:
    """Отодвигает точки круга от центра на ``by`` ширины кадра: из точек на самой линии — внешний контур кольца."""
    width, height = size
    cx = sum(x for x, _ in points) / len(points)
    cy = sum(y for _, y in points) / len(points)
    result = []
    for x, y in points:
        dx, dy = (x - cx) * width, (y - cy) * height
        scale = 1 + by * width / max(1.0, math.hypot(dx, dy))
        result.append((cx + (x - cx) * scale, cy + (y - cy) * scale))
    return result


class _Session:
    """Инструменты одного кадра: рисуют картинки в свою папку и помнят последнюю разметку."""

    def __init__(self, frame: Path, work: Path, variant: Variant) -> None:
        self.page = anonymous(frame, work)
        self.work = work
        self.variant = variant
        self.submits = 0
        self.images = 0
        self.finished = False
        self.regions: list[Region] | None = None

    def picture(self, path: Path) -> dict[str, Any]:
        self.images += 1
        return image_block(path)

    def grid(self, box: Box) -> dict[str, Any]:
        return self.picture(grid_picture(self.page, box, self.work / f"view_{self.images:02d}.jpg", SEND_SIDE))

    def run(self, name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
        """Выполняет вызов; ошибка аргументов — текстом модели, а не исключением."""
        try:
            if name == "view":
                return [self.grid(parse_box_argument(args["box"]))]
            if name == "ring":
                return [text_block(self._ring(args))]
            if name == "submit":
                return self._submit(args.get("regions"))
            if name == "finish":
                return self._finish()
        except (KeyError, TypeError, ValueError) as exc:
            return [text_block(f"error: {exc!r}")]
        return [text_block(f"error: unknown tool {name}")]

    def _ring(self, args: dict[str, Any]) -> str:
        outer = [(float(x), float(y)) for x, y in args["points"]]
        width = float(args.get("width") or RING_WIDTH)
        size = display_size(self.page)
        halves = ring_halves(widen_circle(outer, size, width / 2), size, width)
        return json.dumps([[[round(x, AGENT_DIGITS), round(y, AGENT_DIGITS)] for x, y in half] for half in halves])

    def _finish(self) -> list[dict[str, Any]]:
        if self.regions is None:
            return [text_block("error: nothing has been submitted yet; call submit first")]
        self.finished = True
        return [text_block("ok")]

    def _submit(self, raw: object) -> list[dict[str, Any]]:
        if self.submits >= self.variant.max_submits:
            return [text_block("error: submission limit reached, call finish")]
        regions, errors = parse_regions(raw)
        if errors:
            return [text_block("rejected, fix and submit the full list again:\n" + "\n".join(errors))]
        self.submits += 1
        self.regions = regions
        if not self.variant.tools:
            self.finished = True
            return [text_block("ok")]
        left = self.variant.max_submits - self.submits
        note = f"accepted: {len(regions)} zones; submissions left: {left}. Check the pictures."
        return [text_block(note), *self.overlays(regions)]

    def overlays(self, regions: Sequence[Region]) -> list[dict[str, Any]]:
        """Оверлей кадра и вырез каждой зоны со всеми соседними зонами."""
        stem = f"submit{self.submits}"
        numbers = list(range(1, len(regions) + 1))
        whole = frame_overlay(self.page, regions, self.work / f"{stem}.jpg", crops=False)[0]
        blocks = [self.picture(whole)]
        for number, region in enumerate(regions, 1):
            image, view = window(self.page, around(region), ZONE_SIDE)
            drawn = with_grid(draw_regions(image, view, regions, numbers), view)
            blocks.append(text_block(f"zone {number}: {region.comment}"))
            blocks.append(self.picture(save_jpeg(drawn, self.work / f"{stem}_z{number:02d}.jpg")))
        return blocks


def parse_box_argument(raw: Sequence[float]) -> Box:
    """Рамка из аргумента модели, обрезанная по кадру.

    Raises:
        RegionsError: Рамка пустая.
    """
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in raw)
    if x1 - x0 < 0.01 or y1 - y0 < 0.01:
        raise RegionsError("box is empty: need x0 < x1 and y0 < y1, fractions of the whole frame")
    return x0, y0, x1, y1


def around(region: Region) -> Box:
    """Окно вокруг зоны с запасом, чтобы были видны соседи."""
    xs, ys = [p[0] for p in region.points], [p[1] for p in region.points]
    pad = max(0.02, 0.25 * max(max(xs) - min(xs), max(ys) - min(ys)))
    return max(0.0, min(xs) - pad), max(0.0, min(ys) - pad), min(1.0, max(xs) + pad), min(1.0, max(ys) + pad)


def mark_frame(
    client: Sender, frame: Path, work: Path, variant: Variant, seed: int = 0, rules_file: Path = RULES_FILE
) -> Outcome:
    """Размечает кадр.

    Args:
        client: Клиент Messages API.
        frame: Кадр.
        work: Папка картинок этого кадра.
        variant: Настройки.
        seed: Номер повтора.
        rules_file: Правила; у набора своя копия — та версия, по которой делали эталон.

    Returns:
        Разметка и расход. Сбой модели — не исключение, а ``valid=False``.
    """
    session = _Session(frame, work, variant)
    parts = QUARTERS if variant.quarters else ()
    pictures = [session.grid(box) for box in (WHOLE, *parts)]
    system = render(
        "marker_system",
        tools_enabled=variant.tools,
        max_submits=variant.max_submits,
        rules=rules_file.read_text(encoding="utf-8"),
    )
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [text_block(render("marker_user", parts=len(parts))), *pictures]}
    ]
    tools = [VIEW_TOOL, _RING, _SUBMIT, _FINISH] if variant.tools else [_SUBMIT]
    base = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": system,
        "tools": tools,
        **thinking_fields(variant.effort),
    }
    outcome = Outcome()
    nudged = False
    while outcome.steps < variant.max_steps and not session.finished:
        reply = client.send({**base, "messages": messages}, variant.name, seed)
        outcome.steps += 1
        outcome.usd_peak += reply.usage.usd_peak
        calls = reply.tool_calls
        outcome.log.append({"text": reply.text, "calls": [{"name": c["name"], "input": c["input"]} for c in calls]})
        if reply.stop_reason == "max_tokens":
            outcome.stop = "max_tokens"
            break
        messages.append({"role": "assistant", "content": reply.content})
        if calls:
            results = [
                {"type": "tool_result", "tool_use_id": c["id"], "content": session.run(c["name"], c["input"])}
                for c in calls
            ]
            left = variant.max_steps - outcome.steps
            if left <= HURRY_STEPS:
                results.append(text_block(f"Turns left: {left}. Submit the full list now, then finish."))
            messages.append({"role": "user", "content": results})
        elif session.regions is not None or nudged:
            outcome.stop = "finish" if session.regions is not None else "silent"
            break
        else:
            nudged = True
            messages.append({"role": "user", "content": [text_block("Call submit with the full list of zones.")]})
    if session.finished:
        outcome.stop = "finish"
    outcome.valid = session.regions is not None
    outcome.regions = session.regions or []
    outcome.images = session.images
    return outcome
