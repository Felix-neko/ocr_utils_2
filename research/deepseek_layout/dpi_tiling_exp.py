# ruff: noqa: RUF001
# Заголовки и легенды отладочных оверлеев намеренно на русском языке (навык draw-overlay).
"""Эксперимент 5: проверка неквадратных/хвостовых тайлов, сетки 100 px и калибровка target_dpi (125 / 150 / 175).

Запускает:
1. Короткий probe (6 вызовов, ~$0.003) на неквадратных и уменьшенных хвостовых тайлах — замер
   точной формулы визуальных токенов DeepSeek V4.1 Flash.
2. Калибровку ``target_dpi ∈ {125, 150, 175}`` в режиме ``dpi_auto`` с квадратной пиксельной
   сеткой каждые 100 px и ``quad`` на объединении ``gt_pilot`` (12 кадров) и ``gt_wordart_8``
   (8 кадров, 27 полигональных эталонов).
3. Отрисовку подробных отладочных оверлеев по навыку ``draw-overlay`` с показом границ
   неравных тайлов и сравнением ``125 | 150 | 175 DPI``.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from research.deepseek_layout.bbox_precision_exp import (
    DATASET_DIR,
    DEFAULT_OUT_ROOT,
    GT_WA8_FILE,
    MANIFEST_FILE,
    eval_wordart_precision,
)
from research.deepseek_layout.cache import RequestCache
from research.deepseek_layout.client import DEFAULT_MODEL, BudgetGuard, DeepSeekClient, load_api_key
from research.deepseek_layout.debug_overlays import (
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
from research.deepseek_layout.runner import RunConfig, build_payload, run_batch
from research.deepseek_layout.tiling import (
    DpiTilingPolicy,
    PreparedTile,
    TileBox,
    draw_pixel_grid,
    load_image,
    prepare_tiles_by_dpi,
)

GT_PILOT_FILE = DATASET_DIR / "gt_pilot.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_aspect_token_probe(client: DeepSeekClient, out_dir: Path) -> list[dict[str, Any]]:
    """Probe 6 неквадратных и хвостовых размеров тайлов: точный расход визуальных токенов."""
    img = load_image(DATASET_DIR / "images" / "eg_01_1990_0008.jpg")
    shapes = [
        ("square_1280x1280", 1280, 1280),
        ("mild_1420x1150", 1420, 1150),
        ("wide_1750x920", 1750, 920),
        ("tail_horiz_1600x500", 1600, 500),
        ("tail_vert_650x1280", 650, 1280),
        ("tail_small_1000x400", 1000, 400),
    ]
    rows: list[dict[str, Any]] = []
    print("\n=== Probe 5a: визуальные токены на неквадратных и хвостовых тайлах ===")
    for name, tw, th in shapes:
        # Вырезаем кроп с тем же соотношением сторон (без искажения пропорций!) и приводим к (tw, th).
        src_ar = tw / th
        if img.width / img.height >= src_ar:
            ch = img.height
            cw = round(ch * src_ar)
        else:
            cw = img.width
            ch = round(cw / src_ar)
        crop = img.crop((0, 0, cw, ch)).resize((tw, th), Image.Resampling.LANCZOS)
        grid_crop = draw_pixel_grid(crop, step_px=100)
        if name == "mild_1420x1150":
            grid_crop.save(out_dir / "sample_tile_100px_grid.jpg", format="JPEG", quality=90)
        buf = io.BytesIO()
        grid_crop.save(buf, format="JPEG", quality=85, optimize=True)
        tile = PreparedTile(
            data=buf.getvalue(),
            width=tw,
            height=th,
            box=TileBox(0, 0, 0, 0, 0, cw, ch),
            grayscale=False,
        )
        payload = build_payload(
            model=DEFAULT_MODEL,
            system='Reply with JSON: {"ok": true, "w": int, "h": int}.',
            user=f"Image is {tw}x{th} px with a 100 px grid. Reply with JSON.",
            tiles=[tile],
            thinking=False,
            max_tokens=48,
            use_json_object=True,
        )
        resp = client.chat(payload, budget_tag=f"exp5_probe:{name}")
        mpix = (tw * th) / 1_000_000.0
        vis_est = max(0, resp.prompt_tokens - 52)
        rec = {
            "name": name,
            "sent_px": [tw, th],
            "mpix": round(mpix, 3),
            "aspect": round(tw / th, 2),
            "jpeg_kb": round(len(tile.data) / 1024.0, 1),
            "prompt_tokens": resp.prompt_tokens,
            "est_vis_tokens": vis_est,
            "px_per_vis_tok": round((tw * th) / max(1, vis_est), 1),
            "cost_usd_peak": round(resp.cost_usd_peak, 6),
            "latency_s": round(resp.latency_s, 2),
        }
        rows.append(rec)
        print(
            f"  {name:22s} | {tw:4d}x{th:<4d} ({mpix:.2f}MP, ar={tw / th:.2f}) | "
            f"in={resp.prompt_tokens:4d} tok (~{vis_est:4d} vis, {rec['px_per_vis_tok']:.0f} px/tok) | "
            f"{rec['jpeg_kb']:5.1f}KB | ${rec['cost_usd_peak']:.6f}"
        )
    return rows


def _draw_tile_boxes_overlay(
    canvas: Image.Image, tile_src_boxes: list[list[int]], src_w: int, src_h: int
) -> Image.Image:
    """Нанести границы неравных тайлов сине-серым пунктиром поверх холста."""
    base = canvas.convert("RGBA")
    w, h = base.size
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    col_tile = bgr_to_rgb((200, 140, 60))  # вспомогательный (навык draw-overlay)
    for b in tile_src_boxes:
        x0 = round(b[0] * w / src_w)
        y0 = round(b[1] * h / src_h)
        x1 = round(b[2] * w / src_w)
        y1 = round(b[3] * h / src_h)
        draw_dashed_rect(draw, (x0, y0, x1, y1), fill=(*col_tile, 235), width=3, dash_on=12.0, dash_off=6.0)
    return Image.alpha_composite(base, ov).convert("RGB")


def render_dpi_comparisons(
    manifest: dict[str, dict[str, Any]],
    gt_wa8: dict[str, dict[str, Any]],
    runs_by_dpi: dict[int, dict[str, dict[str, Any]]],
    wa_eval_by_dpi: dict[int, dict[str, Any]],
    out_dir: Path,
) -> None:
    """Нарисовать подробные сравнения 125 | 150 | 175 DPI с границами неравных тайлов и легендой."""
    ov_dir = out_dir / "overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)

    # 1. 4 ключевых представителя разных форматов: mts_page, mts_spread, eg_page (A3), eg_spread (2xA3).
    showcase = [
        ("01_mts_01_img0970_R_dpi_сравнение.jpg", "mts_01_img0970_R", "wordart"),
        ("02_mts_03_img0965_S_dpi_сравнение.jpg", "mts_03_img0965_S", "wordart"),
        ("03_eg_01_1990_0008_dpi_сравнение.jpg", "eg_01_1990_0008", "wordart"),
        ("04_eg_16_1985_0154_dpi_сравнение.jpg", "eg_16_1985_0154", "full"),
    ]
    tile_legend_entry = LegendEntry(
        "границы неравных тайлов с нахлёстом 18 мм",
        (200, 140, 60),
        0.90,
        SampleStyle.DASHED,
    )

    for fname, item_id, mode in showcase:
        meta = manifest[item_id]
        img = load_image(DATASET_DIR / meta["image"])
        panels: list[Image.Image] = []
        for tdpi in (125, 150, 175):
            rec = runs_by_dpi[tdpi][item_id]
            target_h = 1160
            sc = target_h / img.height
            img_disp = img.resize((round(img.width * sc), target_h), Image.Resampling.LANCZOS)
            if mode == "wordart" and item_id in gt_wa8:
                cv = draw_wordart_panel(img_disp, gt_wa8[item_id]["word_art"], rec["regions"], show_snippets=False)
                pi = wa_eval_by_dpi[tdpi]["per_item"][item_id]
                metric_line = f"mIoU={pi['mean_iou']:.3f} | покр.={pi['mean_cov']:.0%} | FP={pi['max_fp']:.0%}"
            else:
                cv = draw_full_regions_on_canvas(img_disp, rec["regions"], show_labels=True, font_size=13)
                metric_line = f"регионов: {len(rec['regions'])} | ok={rec['ok']}"

            cv = _draw_tile_boxes_overlay(cv, rec.get("tile_src_boxes") or [], img.width, img.height)
            tiles_str = ", ".join(f"{w}×{h}" for w, h in rec["sent_px"])
            if len(tiles_str) > 54:
                tiles_str = f"{rec['ntiles']} тайлов ({rec['grid'][0]}×{rec['grid'][1]}): {tiles_str[:42]}..."
            header = [
                (
                    f"target={tdpi} DPI (факт={rec.get('effective_dpi')} DPI) | "
                    f"{rec['grid'][0]}×{rec['grid'][1]}={rec['ntiles']} тайл(а/ов) | ${rec['cost_usd_peak']:.5f}"
                ),
                f"{metric_line} | {tiles_str}",
            ]
            panels.append(framed(cv, header=header, legend=(), header_size=16))

        legend = (
            [*wordart_compare_legend(include_gt=True), tile_legend_entry]
            if mode == "wordart"
            else [*full_page_legend(), tile_legend_entry]
        )
        src_dpi_val = runs_by_dpi[150][item_id].get("src_dpi")
        side_by_side(
            panels,
            header=[
                (
                    f"{item_id} ({meta['layout_kind']}, {img.width}×{img.height} px, "
                    f"src≈{src_dpi_val} DPI) — сравнение target_dpi: 125 | 150 | 175"
                ),
                f"Сюжет: {meta['notes']} | Квадратная пиксельная сетка каждые 100 px + quad (без искажения пропорций)",
            ],
            legend=legend,
            legend_title="Легенда сравнения DPI-тайлинга:",
        ).save(ov_dir / fname, format="JPEG", quality=91)

    # 2. Сохраняем пример реально отправленного тайла mts_01 с сеткой 100 px (что видит модель).
    mts01_img = load_image(DATASET_DIR / manifest["mts_01_img0970_R"]["image"])
    tiles_150, plan_150 = prepare_tiles_by_dpi(
        mts01_img,
        src_dpi=float(manifest["mts_01_img0970_R"]["dpi"]),
        policy=DpiTilingPolicy(target_dpi=150.0),
        with_pixel_grid=True,
    )
    sample_im = Image.open(io.BytesIO(tiles_150[0].data)).convert("RGB")
    framed(
        sample_im,
        header=[
            (
                f"Что именно видит модель: mts_01_img0970_R при 150 DPI "
                f"({sample_im.width}×{sample_im.height} px, scale={plan_150.scale:.3f})"
            ),
            "Квадратная пиксельная сетка каждые 100 px (красные линии — каждые 500 px), пропорции 1:1",
        ],
        legend=[
            LegendEntry(
                "синие линии каждые 100 px (точные квадраты 100×100 px)", (220, 110, 30), 0.75, SampleStyle.LINE
            ),
            LegendEntry("красные линии каждые 500 px", (40, 40, 220), 0.85, SampleStyle.THICK_LINE),
        ],
        legend_title="Легенда пиксельной сетки:",
    ).save(ov_dir / "00_пример_тайла_с_сеткой_100px.jpg", format="JPEG", quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Эксперимент 5: DPI-тайлинг переменного размера и сетка 100 px")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-budget", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = args.out_root / "exp5_dpi_tiling"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_list = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    manifest = {it["id"]: it for it in manifest_list}
    gt_pilot = json.loads(GT_PILOT_FILE.read_text(encoding="utf-8"))
    gt_wa8 = json.loads(GT_WA8_FILE.read_text(encoding="utf-8"))

    # Объединение пилота (12 кадров) и gt_wordart_8 (8 кадров) без дублей.
    selected_ids = list(dict.fromkeys([*gt_pilot.keys(), *gt_wa8.keys()]))
    items = [manifest[item_id] for item_id in selected_ids]
    print(f"Выборка калибровки DPI: {len(items)} уникальных кадров (12 пилот + 8 word_art)")

    budget = BudgetGuard(args.out_root / "spend.jsonl", max_usd=args.max_budget)
    cache = RequestCache(args.out_root / "cache")

    summary: dict[str, Any] = {"selected_ids": selected_ids}
    runs_by_dpi: dict[int, dict[str, dict[str, Any]]] = {}
    wa_eval_by_dpi: dict[int, dict[str, Any]] = {}

    with DeepSeekClient(load_api_key(), budget=budget) as client:
        summary["aspect_probe"] = run_aspect_token_probe(client, out_dir)

        print("\n=== Калибровка target_dpi (125 / 150 / 175 DPI, сетка 100 px + quad, нахлёст 18 мм) ===")
        dpi_summary: dict[str, Any] = {}
        for tdpi in (125, 150, 175):
            cfg = RunConfig(
                name=f"exp5_dpi{tdpi}_pxgrid_quad",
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
            results = run_batch(items, DATASET_DIR, cfg, client, cache, jobs=args.jobs)
            by_id = {r["id"]: r for r in results}
            runs_by_dpi[tdpi] = by_id

            preds_pilot = {k: by_id[k]["regions"] for k in gt_pilot}
            ev_pilot = evaluate_predictions(preds_pilot, gt_pilot)
            preds_wa8 = {k: by_id[k]["regions"] for k in gt_wa8}
            ev_wa8 = eval_wordart_precision(preds_wa8, gt_wa8)
            wa_eval_by_dpi[tdpi] = ev_wa8

            ok_n = sum(1 for r in results if r["ok"])
            avg_cost = sum(r["cost_usd_peak"] for r in results) / len(results)
            avg_tiles = sum(r["ntiles"] for r in results) / len(results)
            avg_lat = sum(r["latency_s"] for r in results) / len(results)

            by_kind: dict[str, dict[str, Any]] = {}
            for k in ("mts_page", "mts_spread", "eg_page", "eg_spread"):
                sub = [r for r in results if manifest[r["id"]]["layout_kind"] == k]
                if not sub:
                    continue
                by_kind[k] = {
                    "n": len(sub),
                    "avg_tiles": round(sum(r["ntiles"] for r in sub) / len(sub), 2),
                    "avg_cost_usd": round(sum(r["cost_usd_peak"] for r in sub) / len(sub), 5),
                    "sample_sent_px": sub[0]["sent_px"],
                    "eff_dpi": sub[0].get("effective_dpi"),
                }

            dpi_summary[f"dpi_{tdpi}"] = {
                "target_dpi": tdpi,
                "ok": f"{ok_n}/{len(results)}",
                "avg_tiles": round(avg_tiles, 2),
                "avg_cost_usd": round(avg_cost, 5),
                "avg_latency_s": round(avg_lat, 2),
                "pilot_eval": ev_pilot,
                "wa8_eval": ev_wa8,
                "by_layout_kind": by_kind,
            }
            print(
                f"  DPI={tdpi:3d} | ok={ok_n:2d}/{len(results)} | tiles={avg_tiles:.2f} | "
                f"pilot: haz={ev_pilot['hazard_recall']:.1%} obj50={ev_pilot['objects_recall_iou50']:.1%} "
                f"crisp={ev_pilot['crisp_binary_correct']}/{ev_pilot['crisp_binary_total']} "
                f"fp={ev_pilot['text_fp_block_rate']:.1%} | "
                f"wa27: mIoU={ev_wa8['mean_iou']:.3f} IoU50={ev_wa8['recall_iou50']:.1%} "
                f"cov={ev_wa8['mean_cov']:.1%} mts01={ev_wa8['mts01_mean_iou']:.3f} | "
                f"${avg_cost:.5f}/p"
            )
            (out_dir / f"results_dpi_{tdpi}.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        summary["dpi_calibration"] = dpi_summary
        summary["spent_usd_total"] = round(budget.spent_usd, 5)

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_dpi_comparisons(manifest, gt_wa8, runs_by_dpi, wa_eval_by_dpi, out_dir)
    print(f"\nГотово! Результаты и оверлеи в {out_dir} | Общий расход стенда: ${budget.spent_usd:.4f}")


if __name__ == "__main__":
    main()
