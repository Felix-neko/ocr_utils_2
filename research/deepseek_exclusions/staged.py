"""Разметка в два шага: список объектов по кадру, затем короткий отдельный диалог на каждый объект.

Свободный цикл (``agent.mark_frame``) блуждал до предела ходов и тащил за собой всю историю картинок. Здесь у каждого
объекта свой вырез и не больше нескольких ходов.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from research.deepseek_exclusions.agent import (
    KINDS,
    MAX_TOKENS,
    POINTS_SCHEMA,
    QUARTERS,
    SEND_SIDE,
    VIEW_TOOL,
    Box,
    Outcome,
    Sender,
    anonymous,
    parse_box_argument,
    parse_regions,
)
from research.deepseek_exclusions.messages import MODEL, Effort, image_block, text_block, thinking_fields
from research.deepseek_exclusions.prompts import render

from ocr_utils_2.baseline_exclusions.frames import display_size
from ocr_utils_2.baseline_exclusions.model import Region
from ocr_utils_2.baseline_exclusions.overlay import draw_regions
from ocr_utils_2.baseline_exclusions.render import WHOLE, grid_picture, save_jpeg, window, with_grid
from ocr_utils_2.baseline_exclusions.ring import RING_WIDTH, ring_halves

_FIND_STEPS: Final = 5
_OUTLINE_STEPS: Final = 7
_MIN_CROP: Final = 0.10
_BOX_SCHEMA: Final = VIEW_TOOL["input_schema"]["properties"]["box"]

_LIST: Final = {
    "name": "list_objects",
    "description": "The complete list of objects of the frame.",
    "input_schema": {
        "type": "object",
        "properties": {
            "objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": KINDS},
                        "box": _BOX_SCHEMA,
                        "comment": {"type": "string", "description": "What it is and where, short, in Russian."},
                        "ring": {"type": "boolean", "description": "A circle with level text inside."},
                    },
                    "required": ["kind", "box", "comment"],
                },
            }
        },
        "required": ["objects"],
    },
}
_OUTLINE: Final = {
    "name": "outline",
    "description": "Draw the polygon of the object and get the crop back with it.",
    "input_schema": {
        "type": "object",
        "properties": {"points": POINTS_SCHEMA, "ring": {"type": "boolean"}},
        "required": ["points"],
    },
}
_ACCEPT: Final = {
    "name": "accept",
    "description": "The last polygon is right.",
    "input_schema": {"type": "object", "properties": {}},
}
_REJECT: Final = {
    "name": "reject",
    "description": "The object must not be marked.",
    "input_schema": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]},
}

Content = list[dict[str, Any]]
Handler = Callable[[str, dict[str, Any]], Content]


@dataclass(frozen=True)
class Found:
    """Объект из списка первого шага."""

    kind: str
    box: Box
    comment: str
    ring: bool


def crop_around(box: Box) -> Box:
    """Окно вокруг объекта: запас 35 % его размера, но не уже ``_MIN_CROP`` кадра."""
    x0, y0, x1, y1 = box
    half_w = max(_MIN_CROP, (x1 - x0) * 1.7) / 2
    half_h = max(_MIN_CROP, (y1 - y0) * 1.7) / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return max(0.0, cx - half_w), max(0.0, cy - half_h), min(1.0, cx + half_w), min(1.0, cy + half_h)


def _dialog(
    client: Sender,
    base: dict[str, Any],
    first: Content,
    handle: Handler,
    done: Callable[[], bool],
    max_steps: int,
    outcome: Outcome,
    tag: str,
    seed: int,
) -> None:
    """Ведёт диалог, пока ``done()`` не станет истинным или не кончатся ходы; расход складывает в ``outcome``."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": first}]
    for step in range(max_steps):
        reply = client.send({**base, "messages": messages}, tag, seed)
        outcome.steps += 1
        outcome.usd_peak += reply.usage.usd_peak
        outcome.log.append({"text": reply.text, "calls": [[c["name"], c["input"]] for c in reply.tool_calls]})
        if reply.stop_reason == "max_tokens":
            return
        messages.append({"role": "assistant", "content": reply.content})
        results: Content = []
        for call in reply.tool_calls:
            try:
                content = handle(call["name"], call["input"])
            except (KeyError, TypeError, ValueError) as exc:
                content = [text_block(f"error: {exc}")]
            results.append({"type": "tool_result", "tool_use_id": call["id"], "content": content})
        if done():
            return
        left = max_steps - step - 1
        results.append(text_block(f"Turns left: {left}." + (" Finish now." if left <= 1 else "")))
        messages.append({"role": "user", "content": results})


def find_objects(
    client: Sender, page: Path, work: Path, effort: Effort, seed: int, rules: str
) -> tuple[list[Found] | None, Outcome]:
    """Первый шаг: список объектов кадра; ``None``, если модель его не прислала."""
    outcome = Outcome()
    found: list[list[Found]] = []

    def picture(box: Box) -> dict[str, Any]:
        outcome.images += 1
        return image_block(grid_picture(page, box, work / f"find_{outcome.images:02d}.jpg", SEND_SIDE))

    def handle(name: str, args: dict[str, Any]) -> Content:
        if name == "view":
            return [picture(parse_box_argument(args["box"]))]
        items = [
            Found(str(o["kind"]), parse_box_argument(o["box"]), str(o["comment"]), bool(o.get("ring")))
            for o in args["objects"]
        ]
        found.append(items)
        return [text_block("ok")]

    intro = text_block("Picture 1 is the whole frame, pictures 2-5 are its enlarged overlapping quarters.")
    base = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": render("finder_system", rules=rules),
        "tools": [VIEW_TOOL, _LIST],
        **thinking_fields(effort),
    }
    first = [intro, *[picture(box) for box in (WHOLE, *QUARTERS)]]
    _dialog(client, base, first, handle, lambda: bool(found), _FIND_STEPS, outcome, f"find_{effort}", seed)
    return (found[-1] if found else None), outcome


def outline_object(
    client: Sender, page: Path, work: Path, item: Found, effort: Effort, seed: int, max_outlines: int = 3
) -> tuple[list[Region], Outcome]:
    """Второй шаг: полигон одного объекта (два у кольца, ноль, если модель отказалась от объекта)."""
    outcome = Outcome()
    work.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"regions": [], "done": False, "tries": 0, "crop": crop_around(item.box)}

    def show(regions: list[Region]) -> dict[str, Any]:
        outcome.images += 1
        image, view = window(page, state["crop"], SEND_SIDE)
        drawn = draw_regions(image, view, regions, range(1, len(regions) + 1)) if regions else image
        return image_block(save_jpeg(with_grid(drawn, view), work / f"{outcome.images:02d}.jpg"))

    def outline(args: dict[str, Any]) -> Content:
        if state["tries"] >= max_outlines:
            return [text_block("error: no attempts left, call accept or reject")]
        points = [(float(x), float(y)) for x, y in args["points"]]
        contours = [points]
        if args.get("ring", item.ring):
            contours = list(ring_halves(points, display_size(page), RING_WIDTH))
        raw = [{"kind": item.kind, "points": c, "comment": item.comment} for c in contours]
        regions, errors = parse_regions(raw)
        if errors:
            return [text_block("error: " + "; ".join(errors))]
        state["tries"] += 1
        state["regions"] = regions
        return [text_block(f"Attempts left: {max_outlines - state['tries']}. Check the contour."), show(regions)]

    def handle(name: str, args: dict[str, Any]) -> Content:
        if name == "view":
            state["crop"] = parse_box_argument(args["box"])
            return [show(state["regions"])]
        if name == "outline":
            return outline(args)
        if name == "reject":
            state["regions"] = []
        elif not state["regions"]:
            return [text_block("error: call outline first")]
        state["done"] = True
        return [text_block("ok")]

    box = ", ".join(f"{v:.3f}" for v in item.box)
    circle = " It is a circle with level text inside: use ring." if item.ring else ""
    first = [text_block(f"Object: {item.comment} ({item.kind}). Approximate box: [{box}].{circle}"), show([])]
    base = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": render("outliner_system", max_outlines=max_outlines),
        "tools": [VIEW_TOOL, _OUTLINE, _ACCEPT, _REJECT],
        **thinking_fields(effort),
    }
    _dialog(client, base, first, handle, lambda: state["done"], _OUTLINE_STEPS, outcome, f"outline_{effort}", seed)
    return state["regions"], outcome


def mark_staged(
    client: Sender, frame: Path, work: Path, find_effort: Effort, outline_effort: Effort, seed: int, rules_file: Path
) -> Outcome:
    """Размечает кадр в два шага.

    Args:
        client: Клиент Messages API.
        frame: Кадр.
        work: Папка картинок.
        find_effort: Рассуждения при поиске объектов.
        outline_effort: Рассуждения при обводке.
        seed: Номер повтора.
        rules_file: Правила набора.

    Returns:
        Разметка и общий расход; ``valid=False``, если список объектов не получен.
    """
    page = anonymous(frame, work)
    found, total = find_objects(client, page, work, find_effort, seed, rules_file.read_text(encoding="utf-8"))
    if found is None:
        total.stop = "no_list"
        return total
    with ThreadPoolExecutor(4) as pool:
        parts = list(
            pool.map(
                lambda n: outline_object(client, page, work / f"obj_{n:02d}", found[n], outline_effort, seed),
                range(len(found)),
            )
        )
    for regions, outcome in parts:
        total.regions += regions
        total.steps += outcome.steps
        total.images += outcome.images
        total.usd_peak += outcome.usd_peak
        total.log += outcome.log
    total.valid = True
    total.stop = "finish"
    return total
