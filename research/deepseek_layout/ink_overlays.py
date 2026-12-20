# ruff: noqa: RUF001
# Заголовки и легенды отладочных оверлеев намеренно на русском языке (навык draw-overlay).
"""Оверлеи эксперимента 7: решения по строкам, запретная зона и пары «было | стало»."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from research.deepseek_layout.ink_lines import BoolArray, InkPage
from research.deepseek_layout.overlay_frame import LegendEntry, SampleStyle, framed, side_by_side

# Палитра навыка draw-overlay, BGR.
COLOUR_SUPPORT = (40, 170, 40)
COLOUR_VETO = (0, 0, 220)
COLOUR_VERTICAL = (220, 90, 20)
COLOUR_PICTURE = (170, 170, 170)
COLOUR_QUAD = (0, 190, 230)
COLOUR_MISSED = (200, 60, 200)
STATUS_COLOURS = {
    "support": COLOUR_SUPPORT,
    "veto": COLOUR_VETO,
    "vertical": COLOUR_VERTICAL,
    "picture": COLOUR_PICTURE,
    "unsure": COLOUR_PICTURE,
}
ZONE_ALPHA = 0.22
LINE_ALPHA = 0.85

LEGEND_NEW = (
    LegendEntry("запретная зона: отсюда опоры не берём", COLOUR_VETO, ZONE_ALPHA, SampleStyle.BOX),
    LegendEntry("строка снята с опор", COLOUR_VETO, LINE_ALPHA),
    LegendEntry("строка — опора", COLOUR_SUPPORT, LINE_ALPHA),
    LegendEntry("вертикальный текст (опора только для вертикалей)", COLOUR_VERTICAL, LINE_ALPHA),
    LegendEntry("не опора: рисунок, не текст или сомнительный наклон", COLOUR_PICTURE, LINE_ALPHA),
)
LEGEND_MISSED = LegendEntry("краска надписи вне зоны (пропуск)", COLOUR_MISSED, 1.0, SampleStyle.BOX)
LEGEND_OLD = (
    LegendEntry("quad модели (Exp 6)", COLOUR_QUAD, ZONE_ALPHA, SampleStyle.BOX),
    LEGEND_MISSED,
)


def _canvas(image: Image.Image, page: InkPage) -> np.ndarray[Any, Any]:
    resized = image.convert("RGB").resize(page.size, Image.Resampling.LANCZOS)
    return np.asarray(cv2.cvtColor(np.asarray(resized), cv2.COLOR_RGB2BGR))


def _finish(canvas: np.ndarray[Any, Any], box: tuple[int, int, int, int] | None, height: int) -> Image.Image:
    if box is not None:
        x0, y0, x1, y1 = box
        canvas = canvas[y0:y1, x0:x1]
    picture = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    return picture.resize((max(1, round(picture.width * height / picture.height)), height), Image.Resampling.BICUBIC)


def _blend(canvas: np.ndarray[Any, Any], zone: BoolArray, colour: tuple[int, int, int]) -> None:
    canvas[zone] = (ZONE_ALPHA * np.array(colour) + (1.0 - ZONE_ALPHA) * canvas[zone]).astype(np.uint8)


def draw_zone(
    image: Image.Image,
    page: InkPage,
    zone: BoolArray,
    colour: tuple[int, int, int],
    phrases: Sequence[BoolArray] = (),
    statuses: Mapping[int, str] | None = None,
    *,
    box: tuple[int, int, int, int] | None = None,
    height: int = 1400,
) -> Image.Image:
    """Зона полупрозрачно, контуры строк по статусу и пропущенная краска эталона сплошным цветом.

    ``box`` — вырезка в пикселях рабочей копии, ``height`` — высота итоговой картинки.
    """
    canvas = _canvas(image, page)
    _blend(canvas, zone, colour)
    outlines, _ = cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, outlines, -1, colour, 1, cv2.LINE_AA)
    if statuses is not None:
        layer = canvas.copy()
        # Запреты рисуем последними, чтобы их не закрыли соседние строки.
        order = {"picture": 0, "unsure": 1, "support": 2, "vertical": 3, "veto": 4}
        for line in sorted(page.lines, key=lambda item: order[statuses[item.index]]):
            points = np.round(line.polygon).astype(np.int32)
            cv2.polylines(layer, [points], True, STATUS_COLOURS[statuses[line.index]], 2, cv2.LINE_AA)
        canvas = cv2.addWeighted(layer, LINE_ALPHA, canvas, 1.0 - LINE_ALPHA, 0.0)
    for phrase in phrases:
        canvas[phrase & ~zone] = COLOUR_MISSED
    return _finish(canvas, box, height)


def page_overlays(item_id: str, number: int, out_dir: Path) -> dict[str, int]:
    """Оверлей кадра и, если есть эталон, пара «было | стало». Решения берутся из сохранённого прогона ``marks``.

    Возвращает счётчики строк: всего (без рисунков и вертикалей), снято с опор и задето зоной.
    """
    # Импорт здесь: ink_marks_exp сам вызывает этот модуль.
    from research.deepseek_layout.ink_marks_exp import (
        GT_INK_FILE,
        OUT_ROOT,
        gt_phrases,
        load_frame,
        read_json,
        regions_zone,
    )
    from research.deepseek_layout.ink_metrics import ink_coverage, lines_cut
    from research.deepseek_layout.support_veto import LineClass, build_veto

    frame = load_frame(item_id)
    page = frame.page
    record = read_json(out_dir / "marks" / f"{item_id}.r1.json")
    answers = {line["index"]: LineClass(line["answer"]) for line in record["lines"] if line["answer"]}
    veto = build_veto(page, record["regions"], answers)
    statuses = {index: decision.status.value for index, decision in veto.decisions.items()}
    phrases = gt_phrases(item_id) if item_id in read_json(GT_INK_FILE) else []

    new = draw_zone(frame.image, page, veto.mask, COLOUR_VETO, phrases, statuses, height=1500)
    counts = {status: sum(value == status for value in statuses.values()) for status in STATUS_COLOURS}
    title = f"{item_id} — a5_ink_marks: опор {counts['support']}, снято {counts['veto']}"
    legend = (*LEGEND_NEW, LEGEND_MISSED) if phrases else LEGEND_NEW
    target = out_dir / "overlays"
    target.mkdir(parents=True, exist_ok=True)
    framed(new, [title], legend).save(target / f"{number:02d}_{item_id}.jpg", quality=88)

    if phrases:
        saved = read_json(OUT_ROOT / "exp6_dpi_algos" / "results_a4_zoom_refine_dpi150.json")
        old_zone = regions_zone(item_id, next(r for r in saved if r["id"] == item_id)["regions"])
        old = draw_zone(frame.image, page, old_zone, COLOUR_QUAD, phrases, height=1500)
        before, after = (float(np.mean(ink_coverage(phrases, zone))) for zone in (old_zone, veto.mask))
        header = [f"{item_id}: было (a4, зум 150 DPI) — накрыто {before:.0%} | стало (a5_ink_marks) — {after:.0%}"]
        pair = side_by_side([old, new], header=header, legend=(LEGEND_OLD[0], *LEGEND_NEW, LEGEND_MISSED))
        pair.save(target / f"{number:02d}_{item_id}_было_стало.jpg", quality=88)

    cut, total = lines_cut(page, veto.mask, np.zeros_like(veto.mask))
    return {"lines": total, "cut": cut, "veto": counts["veto"]}


def run_overlays(ids: Sequence[str], out_dir: Path, jobs: int) -> dict[str, dict[str, int]]:
    """Оверлеи кадров в несколько процессов."""
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(page_overlays, ids, range(1, len(ids) + 1), [out_dir] * len(ids)))
    return dict(zip(ids, results, strict=True))
