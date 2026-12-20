"""Абляция зум-уточнения Exp 6 (``a4``): сколько краски возвращает каждое изменение по отдельности.

Первый шаг у всех вариантов общий и взят из сохранённых результатов Exp 6 (``a2_grid_quad`` при 150 DPI), поэтому
разница между строками таблицы — только второй шаг.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import statistics
from typing import Any

from research.deepseek_layout.bbox_precision_exp import _cluster_boxes_for_zoom
from research.deepseek_layout.cache import RequestCache
from research.deepseek_layout.client import DeepSeekClient
from research.deepseek_layout.ink_marks_exp import (
    GT_INK_FILE,
    HAZARD_TYPES,
    OUT_ROOT,
    ask_model,
    format_row,
    load_frame,
    read_json,
    regions_zone,
    score_zone,
    total_row,
    write_json,
)
from research.deepseek_layout.prompts import (
    baseline_refine_system_prompt,
    zoom_refine_pixel_grid_system_prompt,
    zoom_refine_system_prompt,
)
from research.deepseek_layout.schema import ParseError, _extract_json_object, parse_layout_response
from research.deepseek_layout.tiling import (
    TileBox,
    encode_tile_isotropic,
    project_box_to_page,
    project_quad_to_page,
)

Regions = list[dict[str, Any]]


@dataclass(frozen=True)
class ZoomVariant:
    """Одно изменение второго шага против ``a4_zoom_refine``."""

    name: str
    union_seed: bool = False  # закрыть и рамки первого шага, а не только ответ зума
    per_phrase: bool = False  # своя вырезка на каждую рамку, до 300 DPI
    native_scale: bool = False  # 0..1000 без сетки вместо пикселей с сеткой
    baseline: bool = False  # концы базовой линии и высота вместо quad
    effort: str | None = None  # рассуждения с этой силой


VARIANTS = (
    ZoomVariant("a4_как_было"),
    ZoomVariant("a4_+_рамки_шага_1", union_seed=True),
    ZoomVariant("a4_+_вырезка_на_фразу", per_phrase=True),
    ZoomVariant("a4_+_шкала_0..1000", native_scale=True),
    ZoomVariant("a4_+_рассуждения_low", effort="low"),
    ZoomVariant("фраза_+_базовая_линия", per_phrase=True, native_scale=True, baseline=True),
    # Базовая линия вместе с рассуждениями не прогонялась: по цене рассуждений это ещё ~$0.9 при бюджете $5.
)


def baseline_to_quad(row: Mapping[str, Any], width: int, height: int) -> list[list[int]]:
    """Концы базовой линии и высота строки → четырёхугольник в 0..1000.

    Полоса берётся с припуском: 1.25 высоты вверх (надстрочные) и 0.35 вниз (подстрочные элементы).
    """
    try:
        x0, y0 = (float(v) for v in row["start"])
        x1, y1 = (float(v) for v in row["end"])
        tall = float(row["height"]) * height / 1000.0
    except (KeyError, TypeError, ValueError) as error:
        raise ParseError(f"строка без start/end/height: {row}") from error
    ax, ay, bx, by = x0 * width / 1000.0, y0 * height / 1000.0, x1 * width / 1000.0, y1 * height / 1000.0
    length = math.hypot(bx - ax, by - ay)
    if length < 1.0:
        raise ParseError(f"нулевая базовая линия: {row}")
    ux, uy = (bx - ax) / length, (by - ay) / length
    up = (uy, -ux)
    corners = [
        (ax + up[0] * tall * 1.25, ay + up[1] * tall * 1.25),
        (bx + up[0] * tall * 1.25, by + up[1] * tall * 1.25),
        (bx - up[0] * tall * 0.35, by - up[1] * tall * 0.35),
        (ax - up[0] * tall * 0.35, ay - up[1] * tall * 0.35),
    ]
    return [[round(x * 1000.0 / width), round(y * 1000.0 / height)] for x, y in corners]


def _parse_baselines(text: str, width: int, height: int) -> Regions:
    data, _ = _extract_json_object(text)
    rows = data.get("lines")
    if not isinstance(rows, list):
        raise ParseError("в JSON отсутствует поле 'lines'")
    quads = [baseline_to_quad(row, width, height) for row in rows]
    return [
        {
            "type": "word_art",
            "quad": quad,
            "bbox": [
                min(p[0] for p in quad),
                min(p[1] for p in quad),
                max(p[0] for p in quad),
                max(p[1] for p in quad),
            ],
        }
        for quad in quads
    ]


def zoom_page(
    item_id: str, variant: ZoomVariant, seeds: Regions, repeat: int, client: DeepSeekClient, cache: RequestCache
) -> tuple[Regions, float, int]:
    """Второй шаг на одном кадре: области, цена и число неразобранных ответов."""
    frame = load_frame(item_id)
    image = frame.image
    boxes = [r["bbox"] for r in seeds]
    if variant.per_phrase:
        # Припуск 60 % размера рамки: первый шаг недобирает концы наклонных слов.
        zones = []
        for x0, y0, x1, y1 in boxes:
            dx, dy = max(30, round(0.6 * (x1 - x0))), max(30, round(0.6 * (y1 - y0)))
            zones.append([max(0, x0 - dx), max(0, y0 - dy), min(1000, x1 + dx), min(1000, y1 + dy)])
    else:
        zones = _cluster_boxes_for_zoom(boxes, pad=80)
    target_dpi = 300.0 if variant.per_phrase else 240.0
    src_dpi = frame.page.dpi / frame.page.scale
    found: Regions = []
    cost, failed = 0.0, 0
    for index, (x0, y0, x1, y1) in enumerate(zones):
        left, top = round(x0 * image.width / 1000), round(y0 * image.height / 1000)
        right = max(left + 40, round(x1 * image.width / 1000))
        bottom = max(top + 40, round(y1 * image.height / 1000))
        crop = image.crop((left, top, right, bottom))
        box = TileBox(index=index, col=0, row=index, left=left, top=top, right=right, bottom=bottom)
        scale = min(1.0, target_dpi / src_dpi, math.sqrt(1_640_000 / (crop.width * crop.height)), 1600 / max(crop.size))
        tile = encode_tile_isotropic(crop, box, scale=scale, quality=88, with_pixel_grid=not variant.native_scale)
        if variant.baseline:
            system = baseline_refine_system_prompt()
        elif variant.native_scale:
            system = zoom_refine_system_prompt().replace(
                "A labeled 0..1000 coordinate grid is drawn directly on this zoomed crop.",
                "Coordinates are integers 0..1000 relative to the crop width and height.",
            )
        else:
            system = zoom_refine_pixel_grid_system_prompt(tile_width=tile.width, tile_height=tile.height)
        coord = (1000, 1000) if variant.native_scale else (tile.width, tile.height)

        def parse(
            text: str, size: tuple[int, int] = coord, sent: tuple[int, int] = (tile.width, tile.height)
        ) -> Regions:
            if variant.baseline:
                return _parse_baselines(text, *sent)
            parsed = parse_layout_response(text, coord_width=size[0], coord_height=size[1])
            return [r.to_dict() for r in parsed.regions]

        regions, price = ask_model(
            client,
            cache,
            item_id=item_id,
            tag=f"exp7_zoom_{VARIANTS.index(variant)}.r{repeat}.z{index}",
            system=system,
            user="Locate every slanted, curved, vertical, or logo text line in this crop. Return JSON only.",
            tiles=[tile],
            parse=parse,
            max_tokens=12_000 if variant.effort else 4096,
            effort=variant.effort,
        )
        cost += price
        if regions is None:
            failed += 1
            continue
        for region in regions:
            if region["type"] not in HAZARD_TYPES:
                continue
            placed = {
                **region,
                "bbox": list(project_box_to_page(tuple(region["bbox"]), box, image.width, image.height)),
            }
            if region.get("quad"):
                placed["quad"] = project_quad_to_page(region["quad"], box, image.width, image.height)
            found.append(placed)
    return found, cost, failed


def run_ablation(out_dir: Path, repeats: int, jobs: int, client: DeepSeekClient, cache: RequestCache) -> None:
    """Все варианты на 8 кадрах эталона: мера по ``quad``, то есть по той геометрии, которую рисовал Exp 6."""
    ids: Sequence[str] = list(read_json(GT_INK_FILE))
    stage1 = {r["id"]: r for r in read_json(OUT_ROOT / "exp6_dpi_algos" / "results_a2_grid_quad_dpi150.json")}
    seeds = {i: [r for r in stage1[i]["regions"] if r["type"] in HAZARD_TYPES] for i in ids}
    for item_id in ids:
        load_frame(item_id)
    table: dict[str, Any] = {}
    for variant in VARIANTS:
        rows: list[dict[str, float]] = []
        costs: list[float] = []
        failures = 0
        mts01: list[list[float]] = []
        for repeat in range(1, repeats + 1):
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                runs = list(pool.map(lambda i, v=variant, r=repeat: zoom_page(i, v, seeds[i], r, client, cache), ids))
            scores = []
            for item_id, (found, cost, failed) in zip(ids, runs, strict=True):
                zone = regions_zone(item_id, found)
                if variant.union_seed:
                    zone = zone | regions_zone(item_id, seeds[item_id], use_quad=False)
                scores.append(score_zone(item_id, zone))
                costs.append(cost)
                failures += failed
            mts01.append(scores[ids.index("mts_01_img0970_R")]["coverage"])
            rows.append(total_row(scores))
        table[variant.name] = {
            "rows": rows,
            "zoom_cost_per_page": statistics.mean(costs),
            "failed": failures,
            "mts_01": mts01,
        }
        print(format_row(variant.name, rows, statistics.mean(costs)), f"| сбоев {failures} | mts_01 {mts01[0]}")
    write_json(out_dir / "zoom_ablation.json", table)
