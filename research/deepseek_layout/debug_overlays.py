# ruff: noqa: RUF001
# Подписи, заголовки и легенды оверлеев намеренно на русском языке с типографикой «×», «°» (навык draw-overlay).
"""Генератор подробных отладочных оверлеев по навыку ``draw-overlay``.

Особенности (строго по ``.agents/skills/draw-overlay/SKILL.md``):
- единая палитра проекта (BGR → RGB), главная сущность насыщеннее справочной;
- белая шапка сверху (ID, источник/выпуск, примечание, режим, счётчики, метрики) и обязательная
  белая многоколоночная легенда снизу — **строго в полях картинки**, никогда не поверх скана;
- все образцы в легенде пересчитаны через :func:`overlay_frame.on_paper` с тем же ``alpha``, что
  и полупрозрачные заливки/линии на странице — буквы под разметкой остаются читаемыми;
- чёткие опорные грани ``crisp_edges`` у фото и графики рисуются жирной зелёной сплошной линией,
  а нечёткие / обтравленные грани — пунктиром;
- пары «было | стало» и вырезки спорных мест с увеличением 3×–4× (``BICUBIC``).

Работает полностью локально по сохранённым JSON и дисковому кэшу (0 запросов в API).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from research.deepseek_layout.bbox_precision_exp import (
    _parse_quad,
    _project_quad,
    draw_coordinate_grid,
    prepare_tiles_with_grid,
)
from research.deepseek_layout.cache import RequestCache, request_key
from research.deepseek_layout.overlay_frame import (
    LegendEntry,
    SampleStyle,
    bgr_to_rgb,
    draw_dashed_rect,
    draw_dashed_segment,
    draw_label_badge,
    framed,
    side_by_side,
)
from research.deepseek_layout.prompts import layout_prompts
from research.deepseek_layout.runner import build_payload
from research.deepseek_layout.schema import _extract_json_object, parse_layout_response
from research.deepseek_layout.tiling import load_image, merge_tile_regions, project_box_to_page

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
MANIFEST_FILE = DATASET_DIR / "manifest.json"
GT_WA8_FILE = DATASET_DIR / "gt_wordart_8.json"
DEFAULT_OUT_ROOT = Path("/mnt/hotstore/scan_processing/deepseek_layout")

# Палитра проекта (BGR — точно как в .agents/skills/draw-overlay/SKILL.md).
COLOUR_TEXT_BLOCK = (40, 170, 40)  # зелёный (ось строки / честный текстовый блок)
COLOUR_PHOTO = (220, 90, 20)  # синий (граница блока / фото)
COLOUR_LINE_ART = (200, 60, 200)  # фиолетовый (крупная огибающая / line art)
COLOUR_CHART = (0, 165, 255)  # оранжевый (график / диаграмма)
COLOUR_TABLE = (140, 140, 0)  # бирюзовый (таблица)
COLOUR_WORD_ART = (0, 0, 220)  # красный (отвергнуто / опасный Word Art)
COLOUR_NON_ORTHO = (180, 105, 255)  # розовый (кривые и диагональные линии)
COLOUR_CRISP_EDGE = (0, 150, 0)  # насыщённый зелёный (принято / чёткая опорная грань)
COLOUR_QUAD = (0, 190, 230)  # золотистый (повёрнутый 4-угольник quad)
COLOUR_GT = (0, 150, 0)  # зелёный пунктир (эталонная область GT)

# Прозрачность заливок (одинаковая на странице и в легенде через on_paper!).
ALPHA_FILL_TEXT = 0.12
ALPHA_FILL_OBJ = 0.18
ALPHA_FILL_HAZARD = 0.24
ALPHA_FILL_QUAD = 0.22
ALPHA_LINE_CRISP = 0.88
ALPHA_LINE_QUAD = 0.92

TYPE_STYLE: dict[str, tuple[tuple[int, int, int], float, str]] = {
    "text_block": (COLOUR_TEXT_BLOCK, ALPHA_FILL_TEXT, "текст"),
    "photo": (COLOUR_PHOTO, ALPHA_FILL_OBJ, "фото"),
    "line_art": (COLOUR_LINE_ART, ALPHA_FILL_OBJ, "графика"),
    "chart": (COLOUR_CHART, ALPHA_FILL_OBJ, "график"),
    "table": (COLOUR_TABLE, ALPHA_FILL_OBJ, "таблица"),
    "word_art": (COLOUR_WORD_ART, ALPHA_FILL_HAZARD, "Word Art"),
    "non_orthogonal_line": (COLOUR_NON_ORTHO, ALPHA_FILL_HAZARD, "кривая линия"),
}

SUBTYPE_RU: dict[str, str] = {
    "slanted": "наклон",
    "curved": "кривая",
    "logo": "лого",
    "vertical": "верт. 90°",
    "diagonal": "диагональ",
    "wavy": "волна",
    "cutout": "обтравка",
    "halftone": "растр",
    "emblem": "эмблема",
    "cartoon": "рисунок",
    "headline": "заголовок",
    "heading": "рубрика",
    "subheading": "подзаг.",
    "column": "колонка",
    "body": "абзац",
    "caption": "подпись",
    "address": "адрес",
    "footer": "подвал",
    "specification": "табл. хар-к",
    "curved_border": "фиг. рамка",
    "decorative_rule": "декор. линия",
    "finger": "палец",
}

EDGE_RU: dict[str, str] = {"top": "В", "right": "П", "bottom": "Н", "left": "Л"}

LAYOUT_KIND_RU: dict[str, str] = {
    "mts_page": "МТС (одиночная полоса)",
    "mts_spread": "МТС (разворот)",
    "eg_page": "ЭГ (одиночная полоса)",
    "eg_spread": "ЭГ (разворот)",
}


def _short_source(source: str) -> str:
    """Короткий путь источника для шапки (год/номер/файл)."""
    parts = Path(source).parts
    if len(parts) >= 3:
        return "/".join(parts[-3:])
    return Path(source).name


def _rgba(bgr: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    r, g, b = bgr_to_rgb(bgr)
    return (r, g, b, max(0, min(255, round(alpha * 255))))


def _to_px_box(bbox: list[int] | tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x0 = round(bbox[0] * w / 1000.0)
    y0 = round(bbox[1] * h / 1000.0)
    x1 = round(bbox[2] * w / 1000.0)
    y1 = round(bbox[3] * h / 1000.0)
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def _to_px_quad(quad: list[list[int]], w: int, h: int) -> list[tuple[int, int]]:
    return [(round(p[0] * w / 1000.0), round(p[1] * h / 1000.0)) for p in quad]


def _resize_to_height(img: Image.Image, target_h: int) -> Image.Image:
    if img.height <= target_h:
        return img.copy()
    scale = target_h / img.height
    return img.resize((max(1, round(img.width * scale)), target_h), Image.Resampling.LANCZOS)


def _format_region_label(reg: dict[str, Any]) -> str:
    rtype = str(reg.get("type", ""))
    _, _, ru_type = TYPE_STYLE.get(rtype, (COLOUR_TEXT_BLOCK, ALPHA_FILL_TEXT, rtype))
    sub = str(reg.get("subtype") or "").strip().lower()
    sub_ru = SUBTYPE_RU.get(sub, "")
    parts = [ru_type]
    if sub_ru:
        parts.append(f"({sub_ru})")
    if rtype in ("photo", "line_art"):
        crisp = [EDGE_RU[e] for e in ("top", "right", "bottom", "left") if e in (reg.get("crisp_edges") or [])]
        parts.append(f"[опоры: {''.join(crisp)}]" if crisp else "[без опор]")
    return " ".join(parts)


def full_page_legend() -> list[LegendEntry]:
    """Полная легенда разбора структуры страницы (с точными ``alpha`` через ``on_paper``)."""
    return [
        LegendEntry("текстовый блок (можно брать в опоры)", COLOUR_TEXT_BLOCK, ALPHA_FILL_TEXT, SampleStyle.BOX),
        LegendEntry("фотография (сплошные стороны = чёткие)", COLOUR_PHOTO, ALPHA_FILL_OBJ, SampleStyle.BOX),
        LegendEntry("графика / line art", COLOUR_LINE_ART, ALPHA_FILL_OBJ, SampleStyle.BOX),
        LegendEntry("график / диаграмма", COLOUR_CHART, ALPHA_FILL_OBJ, SampleStyle.BOX),
        LegendEntry("таблица", COLOUR_TABLE, ALPHA_FILL_OBJ, SampleStyle.BOX),
        LegendEntry("Word Art — НЕ использовать как опору!", COLOUR_WORD_ART, ALPHA_FILL_HAZARD, SampleStyle.BOX),
        LegendEntry("кривая / диагональная линия — НЕ опора", COLOUR_NON_ORTHO, ALPHA_FILL_HAZARD, SampleStyle.BOX),
        LegendEntry(
            "чёткая опорная грань фото/графики (crisp_edges)",
            COLOUR_CRISP_EDGE,
            ALPHA_LINE_CRISP,
            SampleStyle.THICK_LINE,
        ),
        LegendEntry("нечёткая / обтравленная грань (не опора)", COLOUR_PHOTO, 0.90, SampleStyle.DASHED),
    ]


def wordart_compare_legend(*, include_gt: bool = True, include_grid_note: bool = False) -> list[LegendEntry]:
    """Легенда для сравнения точности локализации ``word_art`` и ``quad``."""
    entries: list[LegendEntry] = []
    if include_gt:
        entries.append(LegendEntry("эталон (GT) — целевая область", COLOUR_GT, 1.0, SampleStyle.DASHED))
    entries.extend(
        [
            LegendEntry(
                "осевой bbox модели (word_art / кривая линия)",
                COLOUR_WORD_ART,
                ALPHA_FILL_HAZARD,
                SampleStyle.BOX,
            ),
            LegendEntry(
                "повёрнутый 4-угольник quad (точное облегание)",
                COLOUR_QUAD,
                ALPHA_FILL_QUAD,
                SampleStyle.BOX,
                outline_alpha=ALPHA_LINE_QUAD,
            ),
            LegendEntry("контур quad (наклонные границы фразы)", COLOUR_QUAD, ALPHA_LINE_QUAD, SampleStyle.THICK_LINE),
        ]
    )
    if include_grid_note:
        entries.append(
            LegendEntry("координатная сетка 0..1000 (шаг 100)", (210, 90, 30), 0.70, SampleStyle.LINE),
        )
    return entries


def draw_full_regions_on_canvas(
    image: Image.Image,
    regions: list[dict[str, Any]],
    *,
    show_labels: bool = True,
    font_size: int = 13,
) -> Image.Image:
    """Нарисовать полный разбор регионов на холсте с полупрозрачными заливками и чёткими гранями."""
    base = image.convert("RGBA")
    w, h = base.size
    fill_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    line_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dfill = ImageDraw.Draw(fill_layer, "RGBA")
    dline = ImageDraw.Draw(line_layer, "RGBA")

    # Порядок отрисовки: сначала текстовые блоки (фон), потом объекты, сверху — опасные зоны.
    order = {
        "text_block": 0,
        "table": 1,
        "chart": 2,
        "photo": 3,
        "line_art": 4,
        "non_orthogonal_line": 5,
        "word_art": 6,
    }
    ordered = sorted(regions, key=lambda r: order.get(str(r.get("type", "")), 9))

    for reg in ordered:
        rtype = str(reg.get("type", ""))
        bbox = reg.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        colour, fill_alpha, _ = TYPE_STYLE.get(rtype, (COLOUR_TEXT_BLOCK, ALPHA_FILL_TEXT, rtype))
        x0, y0, x1, y1 = _to_px_box(bbox, w, h)

        # Полупрозрачная заливка (буквы под ней читаются).
        dfill.rectangle((x0, y0, x1, y1), fill=_rgba(colour, fill_alpha))

        if rtype in ("photo", "line_art"):
            crisp_set = set(reg.get("crisp_edges") or [])
            sides = {
                "top": ((x0, y0), (x1, y0)),
                "right": ((x1, y0), (x1, y1)),
                "bottom": ((x1, y1), (x0, y1)),
                "left": ((x0, y1), (x0, y0)),
            }
            for side_name, (p0, p1) in sides.items():
                if side_name in crisp_set:
                    dline.line([p0, p1], fill=_rgba(COLOUR_CRISP_EDGE, ALPHA_LINE_CRISP), width=5)
                else:
                    draw_dashed_segment(
                        dline,
                        p0,
                        p1,
                        fill=_rgba(colour, 0.90),
                        width=3,
                        dash_on=9.0,
                        dash_off=6.0,
                    )
        else:
            line_w = 3 if rtype in ("word_art", "non_orthogonal_line") else 2
            line_a = 0.92 if rtype in ("word_art", "non_orthogonal_line") else 0.72
            dline.rectangle((x0, y0, x1, y1), outline=_rgba(colour, line_a), width=line_w)

        quad = reg.get("quad")
        if quad and len(quad) >= 3:
            pts = _to_px_quad(quad, w, h)
            dfill.polygon(pts, fill=_rgba(COLOUR_QUAD, ALPHA_FILL_QUAD))
            dline.polygon(pts, outline=_rgba(COLOUR_QUAD, ALPHA_LINE_QUAD), width=4)

    composed = Image.alpha_composite(Image.alpha_composite(base, fill_layer), line_layer)

    if show_labels:
        for reg in ordered:
            bbox = reg.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            rtype = str(reg.get("type", ""))
            colour, _, _ = TYPE_STYLE.get(rtype, (COLOUR_TEXT_BLOCK, ALPHA_FILL_TEXT, rtype))
            x0, y0, _, _ = _to_px_box(bbox, w, h)
            draw_label_badge(
                composed,
                x0 + 3,
                y0 + 3,
                _format_region_label(reg),
                accent_bgr=colour,
                font_size=font_size,
            )

    return composed.convert("RGB")


def draw_wordart_panel(
    image: Image.Image,
    gt_boxes: list[dict[str, Any]] | list[list[int]],
    pred_regions: list[dict[str, Any]],
    *,
    show_snippets: bool = True,
    font_size: int = 13,
) -> Image.Image:
    """Нарисовать сравнение ``word_art``: эталон GT (зелёный пунктир) + bbox (красный) + quad (золотой)."""
    base = image.convert("RGBA")
    w, h = base.size
    fill_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    line_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dfill = ImageDraw.Draw(fill_layer, "RGBA")
    dline = ImageDraw.Draw(line_layer, "RGBA")

    wa_regs = [r for r in pred_regions if r.get("type") in ("word_art", "non_orthogonal_line")]
    for reg in wa_regs:
        bbox = reg.get("bbox")
        if bbox and len(bbox) == 4:
            x0, y0, x1, y1 = _to_px_box(bbox, w, h)
            dfill.rectangle((x0, y0, x1, y1), fill=_rgba(COLOUR_WORD_ART, ALPHA_FILL_HAZARD))
            dline.rectangle((x0, y0, x1, y1), outline=_rgba(COLOUR_WORD_ART, 0.90), width=3)
        quad = reg.get("quad")
        if quad and len(quad) >= 3:
            pts = _to_px_quad(quad, w, h)
            dfill.polygon(pts, fill=_rgba(COLOUR_QUAD, ALPHA_FILL_QUAD))
            dline.polygon(pts, outline=_rgba(COLOUR_QUAD, ALPHA_LINE_QUAD), width=4)

    for g in gt_boxes:
        if isinstance(g, dict) and g.get("quad") and len(g["quad"]) >= 3:
            gpts = _to_px_quad(g["quad"], w, h)
            for idx in range(len(gpts)):
                draw_dashed_segment(
                    dline,
                    gpts[idx],
                    gpts[(idx + 1) % len(gpts)],
                    fill=_rgba(COLOUR_GT, 0.98),
                    width=3,
                    dash_on=10.0,
                    dash_off=6.0,
                )
        else:
            gb = g["bbox"] if isinstance(g, dict) else g
            gx0, gy0, gx1, gy1 = _to_px_box(gb, w, h)
            draw_dashed_rect(
                dline,
                (gx0, gy0, gx1, gy1),
                fill=_rgba(COLOUR_GT, 0.98),
                width=3,
                dash_on=10.0,
                dash_off=6.0,
            )

    composed = Image.alpha_composite(Image.alpha_composite(base, fill_layer), line_layer)
    if show_snippets:
        for reg in wa_regs:
            bbox = reg.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x0, y0, _, _ = _to_px_box(bbox, w, h)
            sub = SUBTYPE_RU.get(str(reg.get("subtype") or "").lower(), "")
            snippet = str(reg.get("text_snippet") or "").strip()[:22]
            lbl = "quad" if reg.get("quad") else "bbox"
            if sub:
                lbl = f"{lbl}: {sub}"
            if snippet:
                lbl = f"{lbl} «{snippet}»"
            accent = COLOUR_QUAD if reg.get("quad") else COLOUR_WORD_ART
            draw_label_badge(composed, x0 + 2, y0 + 2, lbl, accent_bgr=accent, font_size=font_size)

    return composed.convert("RGB")


def draw_cropped_zoom(
    image: Image.Image,
    norm_crop: tuple[int, int, int, int],
    *,
    regions: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]] | list[list[int]] = (),
    mode: str = "wordart",
    target_width: int = 760,
    show_labels: bool = True,
    font_size: int = 14,
) -> Image.Image:
    """Вырезать спорное место (``BICUBIC``) и нарисовать разметку уже в координатах вырезки.

    В отличие от кропа готового оверлея, векторные линии, пунктир и русские подписи рисуются
    после увеличения — без замыливания и с гарантированно читаемым кеглем шрифта.
    """
    w, h = image.size
    cx0, cy0, cx1, cy1 = norm_crop
    px0 = max(0, round(cx0 * w / 1000.0))
    py0 = max(0, round(cy0 * h / 1000.0))
    px1 = min(w, max(px0 + 10, round(cx1 * w / 1000.0)))
    py1 = min(h, max(py0 + 10, round(cy1 * h / 1000.0)))
    crop = image.crop((px0, py0, px1, py1))
    scale = target_width / max(1, crop.width)
    zoomed = crop.resize((target_width, max(1, round(crop.height * scale))), Image.Resampling.BICUBIC)

    # Пересчитываем нормализованные 0..1000 координаты страницы в 0..1000 координаты вырезки.
    dx = max(1e-6, cx1 - cx0)
    dy = max(1e-6, cy1 - cy0)

    def _remap_pt(x: float, y: float) -> list[int]:
        return [round((x - cx0) * 1000.0 / dx), round((y - cy0) * 1000.0 / dy)]

    def _remap_box(b: Sequence[int]) -> list[int] | None:
        if b[2] <= cx0 or b[0] >= cx1 or b[3] <= cy0 or b[1] >= cy1:
            return None
        return [
            round((b[0] - cx0) * 1000.0 / dx),
            round((b[1] - cy0) * 1000.0 / dy),
            round((b[2] - cx0) * 1000.0 / dx),
            round((b[3] - cy0) * 1000.0 / dy),
        ]

    local_regs: list[dict[str, Any]] = []
    for reg in regions:
        bbox = reg.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        rb = _remap_box(bbox)
        if rb is None:
            continue
        rec = {**reg, "bbox": rb}
        if reg.get("quad") and len(reg["quad"]) >= 3:
            rec["quad"] = [_remap_pt(p[0], p[1]) for p in reg["quad"]]
        local_regs.append(rec)

    local_gt: list[dict[str, Any]] = []
    for g in gt_boxes:
        gb = g["bbox"] if isinstance(g, dict) else g
        rb = _remap_box(gb)
        if rb is None:
            continue
        if isinstance(g, dict) and g.get("quad") and len(g["quad"]) >= 3:
            local_gt.append({"bbox": rb, "quad": [_remap_pt(p[0], p[1]) for p in g["quad"]]})
        else:
            local_gt.append({"bbox": rb})

    if mode == "full":
        return draw_full_regions_on_canvas(zoomed, local_regs, show_labels=show_labels, font_size=font_size)
    return draw_wordart_panel(zoomed, local_gt, local_regs, show_snippets=show_labels, font_size=font_size)


def _load_d6_from_cache(
    items: list[dict[str, Any]],
    cache: RequestCache,
) -> dict[str, list[dict[str, Any]]]:
    """Восстановить предсказания ``d6_1x2_grid_quad`` строго из локального кэша (0 API-вызовов)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        item_id = it["id"]
        img = load_image(DATASET_DIR / it["image"])
        c_n, r_n = (2, 1) if it["layout_kind"].endswith("spread") else (1, 2)
        tiles = prepare_tiles_with_grid(img, c_n, r_n, max_model_tile=1600, with_grid=True)
        projected: list[dict[str, Any]] = []
        for t in tiles:
            sys_p, usr_p = layout_prompts(
                publication=it["publication"],
                layout_kind=it["layout_kind"],
                ntiles=1,
                ncols=1,
                nrows=1,
                multi_tile_coord_mode="single",
            )
            sys_p += (
                "\nIMPORTANT: A labeled 0..1000 coordinate grid is drawn directly on the image "
                "(blue lines every 100 units, red line at 500, numeric labels along all 4 edges). "
                "READ EXACT COORDINATES FROM THIS VISIBLE GRID so NO letters of slanted/curved word_art "
                "stick outside the box!\n"
            )
            sys_p += (
                'For every `word_art` and `non_orthogonal_line` region, ALSO include `"quad": '
                "[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]` (4 clockwise corner coordinates tightly hugging "
                "the rotated/curved lettering) and make sure `bbox` encloses all 4 corners of `quad`.\n"
            )
            cached = None
            for use_json in (True, False):
                mode_tag = f"exp4c_d6_1x2_grid_quad.t{t.box.index}.{'json' if use_json else 'none'}"
                payload = build_payload(
                    model="deepseek-flash",
                    system=sys_p,
                    user=usr_p,
                    tiles=[t],
                    thinking=False,
                    max_tokens=4096,
                    use_json_object=use_json,
                )
                key = request_key(payload)
                entry = cache.entry_dir(item_id, mode_tag, key)
                cached = cache.lookup(entry)
                if cached is not None:
                    break
            if cached is None:
                continue
            text = cached.response.text
            parsed = parse_layout_response(text)
            raw_data, _ = _extract_json_object(text)
            raw_items = [x for x in (raw_data.get("regions") or []) if isinstance(x, dict)]
            for r_obj, r_raw in zip(parsed.regions, raw_items, strict=False):
                rd = r_obj.to_dict()
                if rd["type"] in ("word_art", "non_orthogonal_line"):
                    q = _parse_quad(r_raw.get("quad"))
                    if q is not None:
                        rd["quad"] = _project_quad(q, t.box, img.width, img.height)
                        xs = [p[0] for p in q]
                        ys = [p[1] for p in q]
                        rd["bbox"] = list(
                            project_box_to_page((min(xs), min(ys), max(xs), max(ys)), t.box, img.width, img.height)
                        )
                    else:
                        rd["bbox"] = list(project_box_to_page(r_obj.bbox, t.box, img.width, img.height))
                else:
                    rd["bbox"] = list(project_box_to_page(r_obj.bbox, t.box, img.width, img.height))
                projected.append(rd)
        out[item_id] = merge_tile_regions(projected, iou_threshold=0.40)
    return out


def generate_full_50_overlays(
    manifest: dict[str, dict[str, Any]],
    exp3_results: list[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Сгенерировать подробные отладочные оверлеи (~1500 px по высоте, с шапкой и легендой) для всех 50 кадров."""
    out_dir.mkdir(parents=True, exist_ok=True)
    legend = full_page_legend()
    saved: list[Path] = []
    for idx, rec in enumerate(exp3_results, start=1):
        item_id = rec["id"]
        meta = manifest[item_id]
        img = load_image(DATASET_DIR / meta["image"])
        # Сначала приводим скан к ~1500 px по высоте, затем рисуем разметку и подписи в читаемом кегле!
        img_disp = _resize_to_height(img, target_h=1500)
        canvas = draw_full_regions_on_canvas(img_disp, rec.get("regions") or [], show_labels=True, font_size=14)

        counts = Counter(str(r.get("type", "")) for r in (rec.get("regions") or []))
        grid = rec.get("grid") or [1, 1]
        kind_ru = LAYOUT_KIND_RU.get(meta["layout_kind"], meta["layout_kind"])
        summary_parts = [
            f"текст={counts.get('text_block', 0)}",
            f"фото={counts.get('photo', 0)}",
            f"графика={counts.get('line_art', 0)}",
            f"табл={counts.get('table', 0)}",
            f"граф={counts.get('chart', 0)}",
            f"WordArt={counts.get('word_art', 0)}",
            f"крив.лин={counts.get('non_orthogonal_line', 0)}",
        ]
        header = [
            f"{idx:02d}. {item_id} — {kind_ru} | {_short_source(meta['source'])}",
            f"Сюжет: {meta['notes']}",
            (
                f"Режим: v2 adaptive per-tile ({grid[0]}×{grid[1]}, 1600 px RGB) | "
                f"регионов: {len(rec.get('regions') or [])} ({', '.join(summary_parts)}) | "
                f"цена: ${rec.get('cost_usd_peak', 0.0):.5f}"
            ),
        ]
        pic = framed(canvas, header=header, legend=legend, legend_title="Легенда разбора структуры:")
        dest = out_dir / f"{idx:02d}_{item_id}_полный.jpg"
        pic.save(dest, format="JPEG", quality=90)
        saved.append(dest)
    return saved


def generate_wordart_before_after(
    manifest: dict[str, dict[str, Any]],
    gt_by_id: dict[str, dict[str, Any]],
    exp4_preds: dict[str, dict[str, list[dict[str, Any]]]],
    exp4_summary: dict[str, Any],
    d6_preds: dict[str, list[dict[str, Any]]],
    exp4c_summary: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Сгенерировать пары «было | стало» и увеличенные вырезки по всем спорным кадрам."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    d6_sum = exp4c_summary["density"]["d6_1x2_grid_quad"]

    def _panel_for(
        img: Image.Image,
        gt: list[dict[str, Any]] | list[list[int]],
        preds: list[dict[str, Any]],
        panel_title: list[str],
        *,
        target_h: int = 1280,
    ) -> Image.Image:
        img_disp = _resize_to_height(img, target_h=target_h)
        canvas = draw_wordart_panel(img_disp, gt, preds, show_snippets=True, font_size=13)
        return framed(canvas, header=panel_title, legend=(), header_size=17)

    # 1. Главный спорный пример — mts_01_img0970_R (4 панели в ряд + 3x вырезка левой колонки «О'КЕЙ»).
    mts01_id = "mts_01_img0970_R"
    mts01_img = load_image(DATASET_DIR / manifest[mts01_id]["image"])
    mts01_gt = gt_by_id[mts01_id]["word_art"]

    variants_mts01 = [
        ("v0_baseline", "Было: база 1×1 без сетки", exp4_preds["v0_baseline"][mts01_id], exp4_summary["v0_baseline"]),
        (
            "d6_1x2_grid_quad",
            "Стало: 1×2 (нахлёст 12%) + сетка + quad",
            d6_preds[mts01_id],
            d6_sum,
        ),
        (
            "v6b_zoom_refine_clean",
            "Стало: зум-уточнение (v6b) + сетка + quad",
            exp4_preds["v6b_zoom_refine_clean"][mts01_id],
            exp4_summary["v6b_zoom_refine_clean"],
        ),
        (
            "v5_polygon_quad_grid",
            "Выделенный проход word_art + quad",
            exp4_preds["v5_polygon_quad_grid"][mts01_id],
            exp4_summary["v5_polygon_quad_grid"],
        ),
    ]
    panels_01 = []
    zoom_top_panels = []
    zoom_bot_panels = []
    for _, title, regs, summ in variants_mts01:
        pi = summ["per_item"][mts01_id]
        subtitle = f"mIoU={pi['mean_iou']:.3f} | покр.={pi['mean_cov']:.0%} | ${summ['cost_per_page_usd']:.5f}/стр"
        panels_01.append(_panel_for(mts01_img, mts01_gt, regs, [title, subtitle], target_h=1260))

        # Вырезки с 3× увеличением: линии и контуры рисуются прямо в координатах вырезки (без замыливания).
        z_top = draw_cropped_zoom(
            mts01_img, (10, 175, 420, 620), regions=regs, gt_boxes=mts01_gt, target_width=620, show_labels=False
        )
        z_bot = draw_cropped_zoom(
            mts01_img, (10, 560, 420, 955), regions=regs, gt_boxes=mts01_gt, target_width=620, show_labels=False
        )
        zoom_top_panels.append(framed(z_top, header=[title, subtitle], legend=(), header_size=16))
        zoom_bot_panels.append(framed(z_bot, header=[title, subtitle], legend=(), header_size=16))

    p1 = out_dir / "01_mts_01_img0970_R_было_стало_4_варианта.jpg"
    side_by_side(
        panels_01,
        header=[
            "01. mts_01_img0970_R — устранение дрейфа bbox на наклонных фразах «О'КЕЙ» (было → стало)",
            "Источник: МТС 1990/02 IMG_0970.jpg | 5 наклонных фраз ~40° в левой колонке",
        ],
        legend=wordart_compare_legend(include_gt=True),
        legend_title="Легенда сравнения (образцы на белом соответствуют прозрачности на скане):",
    ).save(p1, format="JPEG", quality=92)
    saved.append(p1)

    p2_top = out_dir / "02a_mts_01_вырезка_3x_ОКЕЙ_верх.jpg"
    side_by_side(
        zoom_top_panels,
        header=[
            "02а. mts_01_img0970_R — увеличенная вырезка (верхние 3 фразы «О'КЕЙ»: y=175..620, x=10..420)",
            "Видно, как база обрезает «О'КЕЙ» и правые концы слов, а сетка + quad облегает каждую фразу по наклону",
        ],
        legend=wordart_compare_legend(include_gt=True),
        legend_title="Легенда вырезки:",
    ).save(p2_top, format="JPEG", quality=92)
    saved.append(p2_top)

    p2_bot = out_dir / "02b_mts_01_вырезка_3x_ОКЕЙ_низ.jpg"
    side_by_side(
        zoom_bot_panels,
        header=[
            "02б. mts_01_img0970_R — увеличенная вырезка (нижние 3 фразы «О'КЕЙ»: y=560..955, x=10..420)",
            "Сравнение точности захвата «приобретает» / «выполняет» без заезда на правую прямую колонку",
        ],
        legend=wordart_compare_legend(include_gt=True),
        legend_title="Легенда вырезки:",
    ).save(p2_bot, format="JPEG", quality=92)
    saved.append(p2_bot)

    # 2. Второй ключевой пример пользователя — mts_11_img0620_R («КОММЕРЧЕСКАЯ ИНФОРМАЦИЯ», наклон 5–6°).
    mts11_id = "mts_11_img0620_R"
    mts11_img = load_image(DATASET_DIR / manifest[mts11_id]["image"])
    exp3_all = {
        r["id"]: r
        for r in json.loads(
            (DEFAULT_OUT_ROOT / "exp3_full_v2_adaptive_1600_rgb_clean" / "results.json").read_text(encoding="utf-8")
        )
    }
    mts11_before_ov = draw_full_regions_on_canvas(
        _resize_to_height(mts11_img, 1180), exp3_all[mts11_id]["regions"], show_labels=True, font_size=14
    )
    mts11_before_panel = framed(
        mts11_before_ov,
        header=[
            "Было: кадр боком (и даже зум 2×2 с синей сеткой)",
            "Модель видит word_art:vertical (оценка угла 1–1.5° — слепа к 5–6° боком)",
        ],
        legend=(),
        header_size=17,
    )

    rot_img = mts11_img.rotate(-90, expand=True)
    rot_with_grid_disp = draw_coordinate_grid(_resize_to_height(rot_img, 1180), step=100)
    rot_with_grid_full = draw_coordinate_grid(rot_img.copy(), step=100)
    rot_raw = exp4c_summary["mts11"]["rot90_think_False"]["text"]
    rot_data, _ = _extract_json_object(rot_raw)
    rot_regs: list[dict[str, Any]] = []
    for r in rot_data.get("regions") or []:
        q = _parse_quad(r.get("quad"))
        if q:
            xs = [pt[0] for pt in q]
            ys = [pt[1] for pt in q]
            rot_regs.append(
                {
                    "type": "word_art",
                    "subtype": "slanted",
                    "bbox": [min(xs), min(ys), max(xs), max(ys)],
                    "quad": q,
                    "text_snippet": r.get("text_snippet", ""),
                }
            )
    mts11_after_disp = draw_wordart_panel(rot_with_grid_disp, [], rot_regs, show_snippets=True, font_size=15)
    mts11_after_panel = framed(
        mts11_after_disp,
        header=[
            "Стало: разворот 90° в горизонталь + сетка + quad (thinking=False, $0.00059)",
            (
                f"Мгновенно: is_slanted={rot_data.get('is_slanted')}, "
                f"угол={rot_data.get('estimated_angle_deg')}° — 2 точных параллелограмма!"
            ),
        ],
        legend=(),
        header_size=17,
    )
    mts11_legend = [
        LegendEntry("таблица (повёрнута на 90°, слева)", COLOUR_TABLE, ALPHA_FILL_OBJ, SampleStyle.BOX),
        *wordart_compare_legend(include_gt=False, include_grid_note=True),
    ]
    p3 = out_dir / "03_mts_11_img0620_R_наклон_было_стало.jpg"
    side_by_side(
        [mts11_before_panel, mts11_after_panel],
        header=[
            "03. mts_11_img0620_R — почему «КОММЕРЧЕСКАЯ ИНФОРМАЦИЯ» считалась vertical и как это чинится",
            "Источник: МТС 1991/01 IMG_0620.jpg | Разворот региона на 90° устраняет слепоту модели к наклону 5–6°",
        ],
        legend=mts11_legend,
        legend_title="Легенда (на правой панели показана координатная сетка 0..1000, по которой модель сверяла угол):",
    ).save(p3, format="JPEG", quality=92)
    saved.append(p3)

    # Увеличенная вырезка именно серой плашки «КОММЕРЧЕСКАЯ ИНФОРМАЦИЯ» на фоне синих линий y=600, 700, 800!
    mts11_zoom = draw_cropped_zoom(
        rot_with_grid_full,
        (60, 520, 960, 870),
        regions=rot_regs,
        mode="wordart",
        target_width=1700,
        show_labels=True,
        font_size=16,
    )
    p4 = out_dir / "04_mts_11_img0620_R_вырезка_3x_наклон_5deg.jpg"
    framed(
        mts11_zoom,
        header=[
            "04. mts_11_img0620_R — увеличенная вырезка плашки «КОММЕРЧЕСКАЯ ИНФОРМАЦИЯ» после разворота на 90°",
            (
                "Сравните линию букв с горизонтальной синей линией сетки y=600 и y=700: "
                "наклон ~5° очевиден, жёлтые quad точно идут по нему"
            ),
        ],
        legend=wordart_compare_legend(include_gt=False, include_grid_note=True),
        legend_title="Легенда увеличенной вырезки:",
    ).save(p4, format="JPEG", quality=92)
    saved.append(p4)

    # 3. Остальные 7 сложных кадров gt_wordart_8: «Было (v0) | Стало (v1b 1×1) | Стало (d6 1×2 нахлёст 12%)» + вырезки.
    other_specs: list[tuple[str, str, tuple[int, int, int, int] | None, str]] = [
        ("mts_03_img0965_S", "05", (20, 800, 960, 995), "волнистые ленты «Маркетинг» внизу разворота"),
        ("mts_04_img1099_R", "07", None, "волнистая лента внизу полосы"),
        ("mts_06_img1101_R", "08", (20, 50, 480, 460), "диагональная надпись «ВТОРМА» и штамп"),
        ("mts_09_img0537_L", "10", None, "наклонный заголовок «НЕВОЛЬНИЧИЙ РЫНОК»"),
        ("mts_10_img0547_L", "11", None, "наклонный заголовок «ЕСЛИ СБЫТ НЕ ГАРАНТИРОВАН»"),
        ("mts_14_img0556_L", "12", (15, 220, 960, 820), "веер лучей «НИИМС» (наклонные vs 1 горизонтальный)"),
        ("eg_01_1990_0008", "14", (40, 15, 960, 310), "шапка и наклонный заголовок ЭГ DSCF0008"),
    ]
    for item_id, num_prefix, zoom_box, desc in other_specs:
        img = load_image(DATASET_DIR / manifest[item_id]["image"])
        gt = gt_by_id[item_id]["word_art"]
        triples = [
            ("Было: v0 (1×1 без сетки)", exp4_preds["v0_baseline"][item_id], exp4_summary["v0_baseline"]),
            (
                "Стало: v1b (1×1 сетка + quad)",
                exp4_preds["v1b_full_grid_quad"][item_id],
                exp4_summary["v1b_full_grid_quad"],
            ),
            ("Стало: d6 (1×2 нахлёст 12% + quad)", d6_preds[item_id], d6_sum),
        ]
        panels = []
        z_panels = []
        for title, regs, summ in triples:
            pi = summ["per_item"][item_id]
            sub = f"mIoU={pi['mean_iou']:.3f} | покр.={pi['mean_cov']:.0%} | FP={pi['max_fp']:.0%}"
            panels.append(_panel_for(img, gt, regs, [title, sub], target_h=1200))
            if zoom_box is not None:
                zc = draw_cropped_zoom(img, zoom_box, regions=regs, gt_boxes=gt, target_width=640, show_labels=False)
                z_panels.append(framed(zc, header=[title, sub], legend=(), header_size=16))

        dest = out_dir / f"{num_prefix}_{item_id}_было_стало.jpg"
        side_by_side(
            panels,
            header=[
                f"{num_prefix}. {item_id} — сравнение «было | стало» ({desc})",
                f"Источник: {_short_source(manifest[item_id]['source'])} | Сюжет: {manifest[item_id]['notes']}",
            ],
            legend=wordart_compare_legend(include_gt=True),
            legend_title="Легенда сравнения:",
        ).save(dest, format="JPEG", quality=91)
        saved.append(dest)

        if zoom_box is not None and z_panels:
            znum = f"{int(num_prefix) + 1:02d}"
            zdest = out_dir / f"{znum}_{item_id}_вырезка_3x.jpg"
            side_by_side(
                z_panels,
                header=[
                    f"{znum}. {item_id} — увеличенная вырезка спорной зоны ({desc})",
                    f"Координаты вырезки: x={zoom_box[0]}..{zoom_box[2]}, y={zoom_box[1]}..{zoom_box[3]}",
                ],
                legend=wordart_compare_legend(include_gt=True),
                legend_title="Легенда вырезки:",
            ).save(zdest, format="JPEG", quality=91)
            saved.append(zdest)

    return saved


def generate_support_edge_zooms(
    manifest: dict[str, dict[str, Any]],
    exp3_by_id: dict[str, dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Сгенерировать отладочные пары «страница | увеличенная вырезка» для ключевых опорных граней."""
    out_dir.mkdir(parents=True, exist_ok=True)
    legend = full_page_legend()
    cases = [
        (
            "01_mts_13_img0878_R_обтравка_без_опор.jpg",
            "mts_13_img0878_R",
            (20, 235, 910, 475),
            "обтравленное фото автокрана без прямых границ (пунктир = НЕ брать в опоры)",
        ),
        (
            "02_mts_05_img1101_L_фото_четкие_грани.jpg",
            "mts_05_img1101_L",
            (30, 635, 980, 995),
            "прямоугольное фото с 4 чёткими гранями [В П Н Л] (жирные зелёные линии = опоры)",
        ),
        (
            "03_mts_12_img0677_R_S_кривая.jpg",
            "mts_12_img0677_R",
            (20, 40, 980, 960),
            "S-кривая и диагональные линии (неортогональные, непригодны для опор)",
        ),
        (
            "04_eg_07_1990_0177_коллаж_частичные_грани.jpg",
            "eg_07_1990_0177",
            (10, 265, 990, 630),
            "газетная полоса с фото и частичными чёткими гранями",
        ),
    ]
    saved: list[Path] = []
    for fname, item_id, crop_box, title_note in cases:
        meta = manifest[item_id]
        rec = exp3_by_id[item_id]
        img = load_image(DATASET_DIR / meta["image"])
        regs = rec.get("regions") or []
        left_ov = draw_full_regions_on_canvas(_resize_to_height(img, 1260), regs, show_labels=True, font_size=14)
        left_panel = framed(
            left_ov,
            header=["Страница целиком", f"{item_id} | {_short_source(meta['source'])}"],
            legend=(),
            header_size=17,
        )
        right_crop = draw_cropped_zoom(
            img, crop_box, regions=regs, mode="full", target_width=1100, show_labels=True, font_size=16
        )
        right_panel = framed(
            _resize_to_height(right_crop, 1260),
            header=[
                "Увеличенная вырезка ключевой области",
                f"x={crop_box[0]}..{crop_box[2]}, y={crop_box[1]}..{crop_box[3]}",
            ],
            legend=(),
            header_size=17,
        )
        dest = out_dir / fname
        side_by_side(
            [left_panel, right_panel],
            header=[
                f"{item_id} — проверка опорных граней (crisp_edges) и опасных линий",
                title_note,
            ],
            legend=legend,
            legend_title="Легенда разбора структуры:",
        ).save(dest, format="JPEG", quality=92)
        saved.append(dest)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Генерация подробных отладочных оверлеев по навыку draw-overlay")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    out_root: Path = args.out_root
    debug_root = out_root / "debug_overlays"
    debug_root.mkdir(parents=True, exist_ok=True)

    manifest_list = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    manifest = {it["id"]: it for it in manifest_list}
    gt_by_id = json.loads(GT_WA8_FILE.read_text(encoding="utf-8"))
    wa8_items = [manifest[item_id] for item_id in gt_by_id]

    exp3_results = json.loads(
        (out_root / "exp3_full_v2_adaptive_1600_rgb_clean" / "results.json").read_text(encoding="utf-8")
    )
    exp3_by_id = {r["id"]: r for r in exp3_results}
    exp4_preds = json.loads((out_root / "exp4_bbox_precision" / "predictions.json").read_text(encoding="utf-8"))
    exp4_summary = json.loads((out_root / "exp4_bbox_precision" / "summary.json").read_text(encoding="utf-8"))
    exp4c_summary = json.loads((out_root / "exp4c_tile_density" / "summary.json").read_text(encoding="utf-8"))

    cache = RequestCache(out_root / "cache")
    d6_preds = _load_d6_from_cache(wa8_items, cache)

    full_paths = generate_full_50_overlays(manifest, exp3_results, debug_root / "01_полный_разбор_50")
    wa_paths = generate_wordart_before_after(
        manifest,
        gt_by_id,
        exp4_preds,
        exp4_summary,
        d6_preds,
        exp4c_summary,
        debug_root / "02_было_стало_word_art",
    )
    edge_paths = generate_support_edge_zooms(manifest, exp3_by_id, debug_root / "03_примеры_опор_и_вырезки")

    print(
        f"Generated debug overlays in {debug_root}:\n"
        f"  01_полный_разбор_50: {len(full_paths)} files\n"
        f"  02_было_стало_word_art: {len(wa_paths)} files\n"
        f"  03_примеры_опор_и_вырезки: {len(edge_paths)} files"
    )


if __name__ == "__main__":
    main()
