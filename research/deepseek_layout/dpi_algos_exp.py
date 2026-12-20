# ruff: noqa: RUF001
# Заголовки и легенды отладочных оверлеев намеренно на русском языке (навык draw-overlay).
"""Эксперимент 6: сравнение 4 алгоритмов локализации × 3 значения target_dpi (125 / 150 / 175)
на динамическом DPI-тайлинге переменного размера с квадратной пиксельной сеткой 100 px.

Сравниваемые алгоритмы (на 17 кадрах: 12 из gt_pilot + 8 из gt_wordart_8 с 27 quad-эталонами):
1. ``a1_plain`` — DPI-тайлинг переменного размера, БЕЗ сетки, полный промпт v2, только bbox.
2. ``a2_grid_quad`` — DPI-тайлинг + квадратная сетка 100 px + полный промпт v3 с наклонным quad.
3. ``a3_wordart_quad_only`` — DPI-тайлинг + сетка 100 px + выделенный полигональный промпт только для word_art.
4. ``a4_zoom_refine`` — 2-шаговый Coarse-to-Fine Zoom: шаг 1 = ``a2_grid_quad``, шаг 2 = вырезка кластеров
   ``word_art`` из исходного скана в повышенном DPI (~240 DPI, <=1.64 МП) + сетка 100 px + zoom_refine промпт.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from research.deepseek_layout.bbox_precision_exp import (
    DATASET_DIR,
    DEFAULT_OUT_ROOT,
    GT_WA8_FILE,
    MANIFEST_FILE,
    _cluster_boxes_for_zoom,
    eval_wordart_precision,
)
from research.deepseek_layout.cache import CacheVerdict, RequestCache, request_key
from research.deepseek_layout.client import DEFAULT_MODEL, BudgetGuard, DeepSeekClient, DeepSeekError, load_api_key
from research.deepseek_layout.debug_overlays import (
    draw_cropped_zoom,
    draw_full_regions_on_canvas,
    draw_wordart_panel,
    full_page_legend,
    wordart_compare_legend,
)
from research.deepseek_layout.evaluate import evaluate_predictions
from research.deepseek_layout.overlay_frame import (
    LegendEntry,
    SampleStyle,
    bgr_to_rgb,
    draw_dashed_rect,
    framed,
    side_by_side,
)
from research.deepseek_layout.prompts import (
    polygon_pixel_grid_system_prompt,
    zoom_refine_pixel_grid_system_prompt,
)
from research.deepseek_layout.runner import RunConfig, build_payload, run_batch
from research.deepseek_layout.schema import ParseError, evaluate_verdict, parse_layout_response
from research.deepseek_layout.tiling import (
    DEFAULT_MAX_MODEL_PIXELS,
    PAPER_SIZES_MM,
    DpiTilingPolicy,
    PreparedTile,
    TileBox,
    encode_tile_isotropic,
    load_image,
    merge_tile_regions,
    prepare_tiles_by_dpi,
    project_box_to_page,
    project_quad_to_page,
    resolve_src_dpi,
    tag_cut_sides,
)

GT_PILOT_FILE = DATASET_DIR / "gt_pilot.json"
DPIS = (125, 150, 175)
ZOOM_TARGET_DPI = 240.0

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _call_pixel_cached(
    client: DeepSeekClient,
    cache: RequestCache,
    *,
    item_id: str,
    tag: str,
    system: str,
    user: str,
    tile: PreparedTile,
) -> tuple[list[dict[str, Any]], float, float, bool]:
    """Запрос одного тайла с пиксельной сеткой (кэш + откат json_object -> none)."""
    last_cost = 0.0
    last_lat = 0.0
    for use_json in (True, False):
        mode_tag = f"{tag}.{'json' if use_json else 'none'}"
        payload = build_payload(
            model=DEFAULT_MODEL,
            system=system,
            user=user,
            tiles=[tile],
            thinking=False,
            max_tokens=4096,
            use_json_object=use_json,
        )
        entry = cache.entry_dir(item_id, mode_tag, request_key(payload))
        cached = cache.lookup(entry)
        if cached is not None:
            resp = cached.response
            verdict = evaluate_verdict(resp, use_json)
        else:
            try:
                resp = client.chat(payload, budget_tag=f"{item_id}:{mode_tag}")
            except DeepSeekError as err:
                cache.record_error(entry, str(err), err.body)
                raise
            verdict = evaluate_verdict(resp, use_json)
            cache.store(entry, {"item_id": item_id, "tag": mode_tag}, payload, resp, verdict)
        last_cost += resp.cost_usd_peak
        last_lat += resp.latency_s
        if verdict is not CacheVerdict.OK:
            continue
        try:
            parsed = parse_layout_response(
                resp.text,
                expect_regions=True,
                expect_ocr=False,
                coord_width=tile.width,
                coord_height=tile.height,
            )
            regs = [r.to_dict() for r in parsed.regions]
            return regs, last_cost, last_lat, True
        except ParseError as err:
            logger.warning("%s %s parse error: %s", item_id, mode_tag, err)
            continue
    return [], last_cost, last_lat, False


def _run_wordart_quad_only(
    items: list[dict[str, Any]],
    tdpi: int,
    client: DeepSeekClient,
    cache: RequestCache,
    jobs: int,
) -> list[dict[str, Any]]:
    """Алгоритм a3_wordart_quad_only: выделенный полигональный проход на DPI-тайлах с сеткой 100 px."""
    policy = DpiTilingPolicy(target_dpi=float(tdpi), max_model_side=1600, overlap_mm=18.0, min_tail_px=420)

    def _one(it: dict[str, Any]) -> dict[str, Any]:
        item_id = it["id"]
        img = load_image(DATASET_DIR / it["image"])
        kind = str(it.get("layout_kind") or "")
        raw_dpi = it.get("dpi")
        src_dpi_arg = float(raw_dpi) if isinstance(raw_dpi, (int, float)) and raw_dpi >= 72 else None
        page_mm = PAPER_SIZES_MM.get(kind) if src_dpi_arg is None else None
        tiles, plan = prepare_tiles_by_dpi(
            img,
            src_dpi=src_dpi_arg,
            page_size_mm=page_mm,
            policy=policy,
            with_pixel_grid=True,
            grid_step_px=100,
        )
        projected: list[dict[str, Any]] = []
        cost = 0.0
        lat = 0.0
        all_ok = True
        for t in tiles:
            sys_p = polygon_pixel_grid_system_prompt(tile_width=t.width, tile_height=t.height)
            usr_p = (
                f"Trace exact rotated 4-corner `quad` polygons and `bbox` in integer PIXELS "
                f"(x in 0..{t.width}, y in 0..{t.height}) for every `word_art` and `non_orthogonal_line` "
                f"on this {it['publication']} tile using the visible 100 px grid. Return JSON only."
            )
            regs, c, l_s, ok = _call_pixel_cached(
                client,
                cache,
                item_id=item_id,
                tag=f"exp6_a3_dpi{tdpi}.t{t.box.index}",
                system=sys_p,
                user=usr_p,
                tile=t,
            )
            cost += c
            lat += l_s
            all_ok = all_ok and ok
            for r in regs:
                if r["type"] not in ("word_art", "non_orthogonal_line"):
                    continue
                lb = (r["bbox"][0], r["bbox"][1], r["bbox"][2], r["bbox"][3])
                r2 = {**r, "bbox": list(project_box_to_page(lb, t.box, img.width, img.height))}
                if r.get("quad"):
                    r2["quad"] = project_quad_to_page(r["quad"], t.box, img.width, img.height)
                projected.append(tag_cut_sides(r2, lb, t.box, img.width, img.height))

        merged = merge_tile_regions(projected, iou_threshold=0.35)
        return {
            "id": item_id,
            "config": f"a3_wordart_quad_only_dpi{tdpi}",
            "ok": all_ok,
            "grid": [plan.ncols, plan.nrows],
            "ntiles": len(tiles),
            "sent_px": [[t.width, t.height] for t in tiles],
            "tile_src_boxes": [[t.box.left, t.box.top, t.box.right, t.box.bottom] for t in tiles],
            "src_dpi": round(plan.src_dpi, 1),
            "effective_dpi": round(plan.effective_dpi, 1),
            "cost_usd_peak": round(cost, 6),
            "latency_s": round(lat, 3),
            "regions": merged,
        }

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(_one, items))


def _run_zoom_refine(
    items: list[dict[str, Any]],
    tdpi: int,
    stage1_by_id: dict[str, dict[str, Any]],
    client: DeepSeekClient,
    cache: RequestCache,
    jobs: int,
) -> list[dict[str, Any]]:
    """Алгоритм a4_zoom_refine: шаг 1 = a2_grid_quad, шаг 2 = зум кластеров word_art с сеткой 100 px."""

    def _one(it: dict[str, Any]) -> dict[str, Any]:
        item_id = it["id"]
        s1 = stage1_by_id[item_id]
        img = load_image(DATASET_DIR / it["image"])
        kind = str(it.get("layout_kind") or "")
        raw_dpi = it.get("dpi")
        src_dpi_arg = float(raw_dpi) if isinstance(raw_dpi, (int, float)) and raw_dpi >= 72 else None
        page_mm = PAPER_SIZES_MM.get(kind) if src_dpi_arg is None else None
        src_dpi = resolve_src_dpi(img, src_dpi=src_dpi_arg, page_size_mm=page_mm)

        keep_other = [r for r in s1["regions"] if r["type"] not in ("word_art", "non_orthogonal_line")]
        seed_wa = [r for r in s1["regions"] if r["type"] in ("word_art", "non_orthogonal_line")]
        clusters = _cluster_boxes_for_zoom([r["bbox"] for r in seed_wa], pad=80)

        refined_wa: list[dict[str, Any]] = []
        zoom_cost = 0.0
        zoom_lat = 0.0
        zoom_tiles_px: list[list[int]] = []
        all_ok = bool(s1["ok"])

        for idx, (x0, y0, x1, y1) in enumerate(clusters):
            px0 = max(0, round(x0 * img.width / 1000.0))
            py0 = max(0, round(y0 * img.height / 1000.0))
            px1 = min(img.width, max(px0 + 40, round(x1 * img.width / 1000.0)))
            py1 = min(img.height, max(py0 + 40, round(y1 * img.height / 1000.0)))
            crop = img.crop((px0, py0, px1, py1))
            tbox = TileBox(index=idx, col=0, row=idx, left=px0, top=py0, right=px1, bottom=py1)

            # Целевой зум-DPI (~240 DPI, но не выше исходного DPI и строго в бюджете <=1.64 МП / <=1600 px).
            dpi_scale = min(1.0, max(ZOOM_TARGET_DPI, tdpi * 1.6) / src_dpi)
            area_scale = math.sqrt(DEFAULT_MAX_MODEL_PIXELS / max(1, crop.width * crop.height))
            side_scale = 1600.0 / max(1, crop.width, crop.height)
            eff_scale = min(1.0, dpi_scale, area_scale, side_scale)

            tile = encode_tile_isotropic(
                crop,
                tbox,
                scale=eff_scale,
                quality=88,
                grayscale=False,
                with_pixel_grid=True,
                grid_step_px=100,
            )
            zoom_tiles_px.append([tile.width, tile.height])
            sys_p = zoom_refine_pixel_grid_system_prompt(tile_width=tile.width, tile_height=tile.height)
            usr_p = (
                f"Locate every genuine slanted/curved/vertical/logo `word_art` and printed `non_orthogonal_line` "
                f"in this zoomed crop ({tile.width}x{tile.height} px) using the 100 px pixel grid. "
                f"Output rotated `quad` and `bbox` in integer PIXELS. Return JSON only."
            )
            regs, c, l_s, ok = _call_pixel_cached(
                client,
                cache,
                item_id=item_id,
                tag=f"exp6_a4_zoom_dpi{tdpi}.z{idx}",
                system=sys_p,
                user=usr_p,
                tile=tile,
            )
            zoom_cost += c
            zoom_lat += l_s
            all_ok = all_ok and ok
            for r in regs:
                if r["type"] not in ("word_art", "non_orthogonal_line"):
                    continue
                lb = (r["bbox"][0], r["bbox"][1], r["bbox"][2], r["bbox"][3])
                r2 = {**r, "bbox": list(project_box_to_page(lb, tbox, img.width, img.height))}
                if r.get("quad"):
                    r2["quad"] = project_quad_to_page(r["quad"], tbox, img.width, img.height)
                refined_wa.append(r2)

        merged_wa = merge_tile_regions(refined_wa, iou_threshold=0.45) if refined_wa else []
        return {
            "id": item_id,
            "config": f"a4_zoom_refine_dpi{tdpi}",
            "ok": all_ok,
            "grid": s1["grid"],
            "ntiles": s1["ntiles"] + len(clusters),
            "n_zoom_crops": len(clusters),
            "sent_px": s1["sent_px"],
            "zoom_sent_px": zoom_tiles_px,
            "tile_src_boxes": s1.get("tile_src_boxes", []),
            "src_dpi": s1.get("src_dpi"),
            "effective_dpi": s1.get("effective_dpi"),
            "cost_usd_peak": round(s1["cost_usd_peak"] + zoom_cost, 6),
            "latency_s": round(s1["latency_s"] + zoom_lat, 3),
            "regions": [*keep_other, *merged_wa],
        }

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(_one, items))


def _draw_tile_boxes(canvas: Image.Image, tile_src_boxes: list[list[int]], src_w: int, src_h: int) -> Image.Image:
    base = canvas.convert("RGBA")
    w, h = base.size
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    col_tile = bgr_to_rgb((200, 140, 60))
    for b in tile_src_boxes:
        x0 = round(b[0] * w / src_w)
        y0 = round(b[1] * h / src_h)
        x1 = round(b[2] * w / src_w)
        y1 = round(b[3] * h / src_h)
        draw_dashed_rect(draw, (x0, y0, x1, y1), fill=(*col_tile, 225), width=3, dash_on=12.0, dash_off=6.0)
    return Image.alpha_composite(base, ov).convert("RGB")


def render_overlays(
    manifest: dict[str, dict[str, Any]],
    gt_wa8: dict[str, dict[str, Any]],
    all_runs: dict[str, dict[str, dict[str, Any]]],
    summary_rows: dict[str, dict[str, Any]],
    out_dir: Path,
) -> None:
    """Нарисовать подробные отладочные оверлеи сравнения 4 алгоритмов × 3 DPI (навык draw-overlay)."""
    ov_dir = out_dir / "overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)
    tile_leg = LegendEntry("границы неравных DPI-тайлов (нахлёст 18 мм)", (200, 140, 60), 0.90, SampleStyle.DASHED)

    algo_labels = [
        ("a1_plain", "1. Plain (без сетки, bbox)"),
        ("a2_grid_quad", "2. Сетка 100 px + quad"),
        ("a3_wordart_quad_only", "3. Отд. word_art + quad"),
        ("a4_zoom_refine", "4. Зум-уточнение (2 шага)"),
    ]

    # 1. mts_01_img0970_R: все 4 алгоритма при 125 DPI и при 150 DPI + 3x вырезка!
    for tdpi, num in ((125, "01"), (150, "02")):
        item_id = "mts_01_img0970_R"
        img = load_image(DATASET_DIR / manifest[item_id]["image"])
        gt = gt_wa8[item_id]["word_art"]
        panels = []
        zoom_panels = []
        for akey, alabel in algo_labels:
            rkey = f"{akey}_dpi{tdpi}"
            rec = all_runs[rkey][item_id]
            pi = summary_rows[rkey]["wa8_eval"]["per_item"][item_id]
            sub = (
                f"mIoU={pi['mean_iou']:.3f} | покр.={pi['mean_cov']:.0%} | "
                f"FP={pi['max_fp']:.0%} | ${rec['cost_usd_peak']:.5f}"
            )
            sc = 1180 / img.height
            disp = img.resize((round(img.width * sc), 1180), Image.Resampling.LANCZOS)
            cv = draw_wordart_panel(disp, gt, rec["regions"], show_snippets=False)
            cv = _draw_tile_boxes(cv, rec.get("tile_src_boxes") or [], img.width, img.height)
            panels.append(framed(cv, header=[alabel, sub], legend=(), header_size=16))

            if tdpi == 125:
                zc = draw_cropped_zoom(
                    img, (10, 175, 420, 620), regions=rec["regions"], gt_boxes=gt, target_width=620, show_labels=False
                )
                zoom_panels.append(framed(zc, header=[alabel, sub], legend=(), header_size=16))

        side_by_side(
            panels,
            header=[
                f"{num}. mts_01_img0970_R — сравнение 4 алгоритмов на DPI-тайлинге (target_dpi = {tdpi} DPI)",
                "Квадратная сетка 100 px + наклонный quad + динамический размер тайлов без искажения пропорций",
            ],
            legend=[*wordart_compare_legend(include_gt=True), tile_leg],
            legend_title="Легенда сравнения 4 алгоритмов:",
        ).save(ov_dir / f"{num}_mts_01_4_алгоритма_dpi{tdpi}.jpg", format="JPEG", quality=92)

        if zoom_panels:
            side_by_side(
                zoom_panels,
                header=[
                    "01б. mts_01_img0970_R — вырезка 3× (верхние 3 фразы «О'КЕЙ») для 4 алгоритмов при 125 DPI",
                    "Сравнение точности наклонного quad после усиления промпта и зум-уточнения",
                ],
                legend=wordart_compare_legend(include_gt=True),
                legend_title="Легенда вырезки:",
            ).save(ov_dir / "01b_mts_01_вырезка_3x_4_алгоритма_dpi125.jpg", format="JPEG", quality=92)

    # 2. a4_zoom_refine на mts_01 при 125 | 150 | 175 DPI
    item_id = "mts_01_img0970_R"
    img = load_image(DATASET_DIR / manifest[item_id]["image"])
    gt = gt_wa8[item_id]["word_art"]
    z_dpi_panels = []
    for tdpi in DPIS:
        rkey = f"a4_zoom_refine_dpi{tdpi}"
        rec = all_runs[rkey][item_id]
        pi = summary_rows[rkey]["wa8_eval"]["per_item"][item_id]
        sc = 1180 / img.height
        disp = img.resize((round(img.width * sc), 1180), Image.Resampling.LANCZOS)
        cv = draw_wordart_panel(disp, gt, rec["regions"], show_snippets=False)
        z_dpi_panels.append(
            framed(
                cv,
                header=[
                    (
                        f"a4_zoom_refine | шаг 1 = {tdpi} DPI "
                        f"({rec['grid'][0]}×{rec['grid'][1]}) + {rec['n_zoom_crops']} зум-кроп"
                    ),
                    (
                        f"mIoU={pi['mean_iou']:.3f} | покр.={pi['mean_cov']:.0%} | "
                        f"FP={pi['max_fp']:.0%} | ${rec['cost_usd_peak']:.5f}"
                    ),
                ],
                legend=(),
                header_size=16,
            )
        )
    side_by_side(
        z_dpi_panels,
        header=["03. mts_01_img0970_R — a4_zoom_refine при target_dpi = 125 | 150 | 175 DPI"],
        legend=wordart_compare_legend(include_gt=True),
        legend_title="Легенда:",
    ).save(ov_dir / "03_mts_01_zoom_refine_125_150_175.jpg", format="JPEG", quality=92)

    # 3. eg_01_1990_0008 (A3 газета) и mts_14_img0556_L (веер НИИМС) — все 4 алгоритма при 125 DPI!
    for num, item_id, zoom_box, title in (
        ("04", "eg_01_1990_0008", None, "газетная полоса A3 (DSCF0008.RAF, 6 наклонных элементов)"),
        ("05", "mts_14_img0556_L", (15, 220, 960, 820), "веер лучей «НИИМС» (8 наклонных + 1 горизонтальный)"),
    ):
        img = load_image(DATASET_DIR / manifest[item_id]["image"])
        gt = gt_wa8[item_id]["word_art"]
        panels = []
        for akey, alabel in algo_labels:
            rkey = f"{akey}_dpi125"
            rec = all_runs[rkey][item_id]
            pi = summary_rows[rkey]["wa8_eval"]["per_item"][item_id]
            sub = (
                f"mIoU={pi['mean_iou']:.3f} | покр.={pi['mean_cov']:.0%} | "
                f"FP={pi['max_fp']:.0%} | ${rec['cost_usd_peak']:.5f}"
            )
            if zoom_box is not None:
                cv = draw_cropped_zoom(
                    img, zoom_box, regions=rec["regions"], gt_boxes=gt, target_width=640, show_labels=False
                )
            else:
                sc = 1180 / img.height
                disp = img.resize((round(img.width * sc), 1180), Image.Resampling.LANCZOS)
                cv = draw_wordart_panel(disp, gt, rec["regions"], show_snippets=False)
                cv = _draw_tile_boxes(cv, rec.get("tile_src_boxes") or [], img.width, img.height)
            panels.append(framed(cv, header=[alabel, sub], legend=(), header_size=16))
        side_by_side(
            panels,
            header=[f"{num}. {item_id} — сравнение 4 алгоритмов при 125 DPI ({title})"],
            legend=[*wordart_compare_legend(include_gt=True), tile_leg],
            legend_title="Легенда сравнения:",
        ).save(ov_dir / f"{num}_{item_id}_4_алгоритма_dpi125.jpg", format="JPEG", quality=92)

    # 4. eg_16_1985_0154 (разворот 2×A3): a1_plain vs a2_grid_quad при 125 DPI и 150 DPI
    item_id = "eg_16_1985_0154"
    img = load_image(DATASET_DIR / manifest[item_id]["image"])
    spread_panels = []
    for rkey, lbl in (
        ("a1_plain_dpi125", "Plain 125 DPI (без сетки)"),
        ("a2_grid_quad_dpi125", "Сетка 100 px + quad, 125 DPI"),
        ("a1_plain_dpi150", "Plain 150 DPI (без сетки)"),
        ("a2_grid_quad_dpi150", "Сетка 100 px + quad, 150 DPI"),
    ):
        rec = all_runs[rkey][item_id]
        sc = 980 / img.height
        disp = img.resize((round(img.width * sc), 980), Image.Resampling.LANCZOS)
        cv = draw_full_regions_on_canvas(disp, rec["regions"], show_labels=True, font_size=12)
        cv = _draw_tile_boxes(cv, rec.get("tile_src_boxes") or [], img.width, img.height)
        spread_panels.append(
            framed(
                cv,
                header=[
                    f"{lbl} | {rec['grid'][0]}×{rec['grid'][1]}={rec['ntiles']} тайлов | ${rec['cost_usd_peak']:.5f}",
                    f"регионов: {len(rec['regions'])} | ok={rec['ok']}",
                ],
                legend=(),
                header_size=16,
            )
        )
    side_by_side(
        spread_panels[:2],
        header=["06a. eg_16_1985_0154 (разворот 2×A3) — Plain vs Сетка 100 px + quad при 125 DPI"],
        legend=[*full_page_legend(), tile_leg],
        legend_title="Легенда разбора структуры:",
    ).save(ov_dir / "06a_eg_16_plain_vs_grid_dpi125.jpg", format="JPEG", quality=91)
    side_by_side(
        spread_panels[2:],
        header=["06b. eg_16_1985_0154 (разворот 2×A3) — Plain vs Сетка 100 px + quad при 150 DPI"],
        legend=[*full_page_legend(), tile_leg],
        legend_title="Легенда разбора структуры:",
    ).save(ov_dir / "06b_eg_16_plain_vs_grid_dpi150.jpg", format="JPEG", quality=91)


def main() -> None:
    parser = argparse.ArgumentParser(description="Эксперимент 6: 4 алгоритма × 3 DPI на динамическом DPI-тайлинге")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-budget", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = args.out_root / "exp6_dpi_algos"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_list = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    manifest = {it["id"]: it for it in manifest_list}
    gt_pilot = json.loads(GT_PILOT_FILE.read_text(encoding="utf-8"))
    gt_wa8 = json.loads(GT_WA8_FILE.read_text(encoding="utf-8"))

    selected_ids = list(dict.fromkeys([*gt_pilot.keys(), *gt_wa8.keys()]))
    items = [manifest[item_id] for item_id in selected_ids]
    print(f"=== Эксперимент 6: 4 алгоритма × 3 DPI (125/150/175) на {len(items)} кадрах ===")

    budget = BudgetGuard(args.out_root / "spend.jsonl", max_usd=args.max_budget)
    cache = RequestCache(args.out_root / "cache")

    all_runs: dict[str, dict[str, dict[str, Any]]] = {}
    summary_rows: dict[str, dict[str, Any]] = {}

    def _record(rkey: str, tdpi: int, algo: str, results: list[dict[str, Any]], *, has_full_classes: bool) -> None:
        by_id = {r["id"]: r for r in results}
        all_runs[rkey] = by_id
        ev_wa = eval_wordart_precision({k: by_id[k]["regions"] for k in gt_wa8}, gt_wa8)
        ev_pilot = (
            evaluate_predictions({k: by_id[k]["regions"] for k in gt_pilot}, gt_pilot) if has_full_classes else None
        )
        ok_n = sum(1 for r in results if r["ok"])
        avg_cost = sum(r["cost_usd_peak"] for r in results) / len(results)
        avg_tiles = sum(r["ntiles"] for r in results) / len(results)
        avg_lat = sum(r["latency_s"] for r in results) / len(results)

        row: dict[str, Any] = {
            "algo": algo,
            "target_dpi": tdpi,
            "ok": f"{ok_n}/{len(results)}",
            "avg_tiles": round(avg_tiles, 2),
            "avg_cost_usd": round(avg_cost, 5),
            "avg_latency_s": round(avg_lat, 2),
            "wa8_eval": ev_wa,
            "pilot_eval": ev_pilot,
        }
        summary_rows[rkey] = row
        (out_dir / f"results_{rkey}.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        p_str = (
            (
                f"pilot: haz={ev_pilot['hazard_recall']:.1%} "
                f"crisp={ev_pilot['crisp_binary_correct']}/{ev_pilot['crisp_binary_total']}"
                f"(F1={ev_pilot['crisp_edge_f1']:.2f}) fp={ev_pilot['text_fp_block_rate']:.1%}"
            )
            if ev_pilot is not None
            else "pilot: word_art_only"
        )
        print(
            f"  {rkey:28s} | ok={ok_n:2d}/{len(results)} | t={avg_tiles:4.2f} | "
            f"wa27: mIoU={ev_wa['mean_iou']:.3f} IoU50={ev_wa['recall_iou50']:.1%} "
            f"cov={ev_wa['mean_cov']:.1%} fp={ev_wa['mean_fp_area']:.1%} "
            f"mts01={ev_wa['mts01_mean_iou']:.3f}({ev_wa['mts01_mean_cov']:.0%}) | "
            f"{p_str} | ${avg_cost:.5f}/p"
        )

    with DeepSeekClient(load_api_key(), budget=budget) as client:
        for tdpi in DPIS:
            print(f"\n--- target_dpi = {tdpi} DPI ---")
            # 1. a1_plain (DPI-auto, без сетки, только bbox)
            cfg_plain = RunConfig(
                name=f"exp6_a1_plain_dpi{tdpi}",
                mode="layout",
                tiling_strategy="dpi_auto",
                target_dpi=float(tdpi),
                max_model_tile=1600,
                overlap_mm=18.0,
                min_tail_px=420,
                with_pixel_grid=False,
                with_quad=False,
            )
            res_a1 = run_batch(items, DATASET_DIR, cfg_plain, client, cache, jobs=args.jobs)
            _record(f"a1_plain_dpi{tdpi}", tdpi, "a1_plain", res_a1, has_full_classes=True)

            # 2. a2_grid_quad (DPI-auto, квадратная сетка 100 px + наклонный quad)
            cfg_grid = RunConfig(
                name=f"exp6_a2_grid_quad_dpi{tdpi}",
                mode="layout",
                tiling_strategy="dpi_auto",
                target_dpi=float(tdpi),
                max_model_tile=1600,
                overlap_mm=18.0,
                min_tail_px=420,
                with_pixel_grid=True,
                grid_step_px=100,
                with_quad=True,
            )
            res_a2 = run_batch(items, DATASET_DIR, cfg_grid, client, cache, jobs=args.jobs)
            _record(f"a2_grid_quad_dpi{tdpi}", tdpi, "a2_grid_quad", res_a2, has_full_classes=True)

            # 3. a3_wordart_quad_only (DPI-auto, сетка 100 px, выделенный проход только word_art)
            res_a3 = _run_wordart_quad_only(items, tdpi, client, cache, jobs=args.jobs)
            _record(f"a3_wordart_quad_only_dpi{tdpi}", tdpi, "a3_wordart_quad_only", res_a3, has_full_classes=False)

            # 4. a4_zoom_refine (шаг 1 = a2_grid_quad, шаг 2 = зум-уточнение кластеров в ~240 DPI + сетка 100 px)
            res_a4 = _run_zoom_refine(items, tdpi, all_runs[f"a2_grid_quad_dpi{tdpi}"], client, cache, jobs=args.jobs)
            _record(f"a4_zoom_refine_dpi{tdpi}", tdpi, "a4_zoom_refine", res_a4, has_full_classes=True)

    summary = {
        "selected_ids": selected_ids,
        "dpis": list(DPIS),
        "rows": summary_rows,
        "spent_usd_total": round(budget.spent_usd, 5),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_overlays(manifest, gt_wa8, all_runs, summary_rows, out_dir)
    print(f"\nГотово! Результаты и оверлеи в {out_dir} | Общий расход стенда: ${budget.spent_usd:.4f}")


if __name__ == "__main__":
    main()
