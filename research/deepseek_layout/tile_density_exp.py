"""Эксперимент 4c: влияние числа тайлов (1x1 -> 1x2 -> 2x2 -> 2x3) при фиксированных 1600 px на тайл
на точность bbox наклонного word_art, плюс проверка ~6° наклона на mts_11_img0620_R.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image
from research.deepseek_layout.bbox_precision_exp import (
    DATASET_DIR,
    DEFAULT_OUT_ROOT,
    GT_WA8_FILE,
    MANIFEST_FILE,
    _call_cached,
    _parse_quad,
    _project_quad,
    draw_coordinate_grid,
    eval_wordart_precision,
    prepare_tiles_with_grid,
    render_wordart_comparison,
)
from research.deepseek_layout.cache import RequestCache
from research.deepseek_layout.client import BudgetGuard, DeepSeekClient, load_api_key
from research.deepseek_layout.prompts import layout_prompts
from research.deepseek_layout.runner import build_payload
from research.deepseek_layout.schema import ParseError, _extract_json_object, parse_layout_response
from research.deepseek_layout.tiling import TileBox, encode_tile, load_image, merge_tile_regions, project_box_to_page
from research.deepseek_layout.visualize import save_overlay_sheet

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _run_grid_density(
    vname: str,
    items: list[dict[str, Any]],
    *,
    ncols: int,
    nrows: int,
    with_grid: bool,
    with_quad: bool,
    client: DeepSeekClient,
    cache: RequestCache,
) -> tuple[dict[str, list[dict[str, Any]]], float, float]:
    def _one(it: dict[str, Any]) -> tuple[str, list[dict[str, Any]], float, float]:
        item_id = it["id"]
        img = load_image(DATASET_DIR / it["image"])
        # Для разворотов меняем ncols/nrows симметрично, чтобы не делать узкие полоски.
        c_n, r_n = (nrows, ncols) if it["layout_kind"].endswith("spread") and nrows > ncols else (ncols, nrows)
        tiles = prepare_tiles_with_grid(img, c_n, r_n, max_model_tile=1600, with_grid=with_grid)

        projected: list[dict[str, Any]] = []
        cost = 0.0
        lat = 0.0
        for t in tiles:
            sys_p, usr_p = layout_prompts(
                publication=it["publication"],
                layout_kind=it["layout_kind"],
                ntiles=1,
                ncols=1,
                nrows=1,
                multi_tile_coord_mode="single",
            )
            if with_grid:
                sys_p += (
                    "\nIMPORTANT: A labeled 0..1000 coordinate grid is drawn directly on the image "
                    "(blue lines every 100 units, red line at 500, numeric labels along all 4 edges). "
                    "READ EXACT COORDINATES FROM THIS VISIBLE GRID so NO letters of slanted/curved word_art "
                    "stick outside the box!\n"
                )
            if with_quad:
                sys_p += (
                    'For every `word_art` and `non_orthogonal_line` region, ALSO include `"quad": '
                    "[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]` (4 clockwise corner coordinates tightly hugging "
                    "the rotated/curved lettering) and make sure `bbox` encloses all 4 corners of `quad`.\n"
                )
            text, c, l_s = _call_cached(
                client,
                cache,
                item_id=item_id,
                tag=f"exp4c_{vname}.t{t.box.index}",
                system=sys_p,
                user=usr_p,
                tiles=[t],
            )
            cost += c
            lat += l_s
            try:
                parsed = parse_layout_response(text)
                raw_data, _ = _extract_json_object(text)
                raw_items = [x for x in (raw_data.get("regions") or []) if isinstance(x, dict)]
                regs: list[dict[str, Any]] = []
                for r_obj, r_raw in zip(parsed.regions, raw_items, strict=False):
                    rd = r_obj.to_dict()
                    if with_quad and rd["type"] in ("word_art", "non_orthogonal_line"):
                        q = _parse_quad(r_raw.get("quad"))
                        if q is not None:
                            rd["quad"] = q
                            xs = [p[0] for p in q]
                            ys = [p[1] for p in q]
                            if max(xs) - min(xs) >= 2 and max(ys) - min(ys) >= 2:
                                rd["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
                    regs.append(rd)
            except ParseError as err:
                logger.warning("%s %s parse error: %s", vname, item_id, err)
                regs = []

            for r in regs:
                if len(tiles) == 1:
                    projected.append(r)
                else:
                    lb = (r["bbox"][0], r["bbox"][1], r["bbox"][2], r["bbox"][3])
                    gb = project_box_to_page(lb, t.box, img.width, img.height)
                    r2 = {**r, "bbox": list(gb)}
                    if r.get("quad"):
                        r2["quad"] = _project_quad(r["quad"], t.box, img.width, img.height)
                    projected.append(r2)

        merged = merge_tile_regions(projected) if len(tiles) > 1 else projected
        return item_id, merged, cost, lat

    with ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(_one, items))

    preds = {rid: regs for rid, regs, _, _ in res}
    total_cost = sum(c for _, _, c, _ in res)
    avg_lat = sum(l_s for _, _, _, l_s in res) / len(res)
    return preds, total_cost, avg_lat


def _probe_mts11(client: DeepSeekClient, out_dir: Path) -> dict[str, Any]:
    """Проверить mts_11_img0620_R: разная нарезка (1x1, 2x2, 2x3) + поворот 90° CW (thinking False/True)."""
    img_path = DATASET_DIR / "images" / "mts_11_img0620_R.jpg"
    img = load_image(img_path)
    results: dict[str, Any] = {}

    # 1) Поворот на 90° CW — надпись становится горизонтальной (легче оценить ~6° наклон)
    rot = img.transpose(Image.Transpose.ROTATE_270)
    scale = 1600 / max(rot.size)
    rot_small = rot.resize((round(rot.width * scale), round(rot.height * scale)), Image.Resampling.LANCZOS)
    rot_grid = draw_coordinate_grid(rot_small, step=100)
    rot_tile = encode_tile(
        rot_grid, TileBox(0, 0, 0, 0, 0, rot.width, rot.height), max_model_tile=1600, quality=85, grayscale=False
    )

    sys_rot = (
        "You are a precision geometric layout inspector. A labeled 0..1000 coordinate grid (horizontal blue lines "
        "every 100 units, red at 500) is drawn directly on the image.\n"
        "Look at the large white outline text «КОММЕРЧЕСКАЯ ИНФОРМАЦИЯ» inside the gray rectangle.\n"
        "Compare the y-coordinate of its LEFTMOST letter against the y-coordinate of its RIGHTMOST letter "
        "using the horizontal blue grid lines! Is its baseline horizontal (0-2 deg) "
        "or deliberately slanted (>= 4 deg)?\n"
        "Trace a tight 4-corner polygon `quad: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]` around EACH word and return JSON:\n"
        '{"is_slanted": true|false, "estimated_angle_deg": number, "regions": '
        '[{"type": "word_art", "subtype": "slanted|horizontal", "quad": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], '
        '"bbox": [x0,y0,x1,y1], "text_snippet": "..."}]}'
    )
    rot_path = out_dir / "mts11_rot90.jpg"
    rot.save(rot_path, format="JPEG", quality=90)
    for think in (False, True):
        payload = build_payload(
            model="deepseek-flash",
            system=sys_rot,
            user=(
                "Check whether «КОММЕРЧЕСКАЯ» and «ИНФОРМАЦИЯ» are horizontal or slanted "
                "relative to the blue grid lines. Return JSON only."
            ),
            tiles=[rot_tile],
            thinking=think,
            max_tokens=2048 if think else 512,
            use_json_object=True,
        )
        resp = client.chat(payload, budget_tag=f"exp4c:mts11_rot90_think_{think}")
        results[f"rot90_think_{think}"] = {
            "text": resp.text,
            "reasoning_tokens": resp.reasoning_tokens,
            "cost_peak": round(resp.cost_usd_peak, 6),
        }
        print(f"\n[mts11 rot90 thinking={think}] {resp.text}")
        try:
            data, _ = _extract_json_object(resp.text)
            regs = []
            for r in data.get("regions") or []:
                q = _parse_quad(r.get("quad"))
                if q:
                    xs, ys = [p[0] for p in q], [p[1] for p in q]
                    regs.append({"type": "word_art", "bbox": [min(xs), min(ys), max(xs), max(ys)], "quad": q})
            ov = render_wordart_comparison(
                rot_path, [], regs, f"mts_11 rot90 | think={think} | {data.get('estimated_angle_deg')}deg"
            )
            ov.save(out_dir / f"mts11_rot90_think_{think}.jpg", format="JPEG", quality=90)
        except Exception as exc:
            logger.warning("mts11 rot90 parse err: %s", exc)

    # 2) Без поворота, но при нарезке 2x2 на правой половине (максимальный масштаб 1600px на 1/4 страницы)
    # Проверяем именно правые тайлы, где стоит «КОММЕРЧЕСКАЯ ИНФОРМАЦИЯ».
    boxes = [b for b in prepare_tiles_with_grid(img, 2, 2, max_model_tile=1600, with_grid=True) if b.box.col == 1]
    sys_vert = (
        "You are a precision geometric inspector. A labeled 0..1000 coordinate grid "
        "(blue vertical lines every 100 units) "
        "is drawn on this zoomed tile. Inspect the large white outline letters («КОММЕРЧЕСКАЯ» / «ИНФОРМАЦИЯ»). "
        "Compare the x-coordinate of the bottom letters vs top letters against the blue vertical grid lines. "
        "Are the letters strictly vertical (0-2 deg) or slanted (>= 4 deg off vertical)? "
        'Return JSON: {"is_slanted_off_vertical": true|false, "estimated_angle_deg": number, "notes": "..."}'
    )
    for t in boxes:
        payload = build_payload(
            model="deepseek-flash",
            system=sys_vert,
            user=(
                "Check whether the white outline letters tilt away from the vertical blue grid lines. Return JSON only."
            ),
            tiles=[t],
            thinking=False,
            max_tokens=300,
            use_json_object=True,
        )
        resp = client.chat(payload, budget_tag=f"exp4c:mts11_2x2_t{t.box.index}")
        results[f"orig_2x2_t{t.box.index}"] = resp.text
        print(f"[mts11 2x2 tile {t.box.index}] {resp.text}")

    return results


def main() -> None:
    out_dir = DEFAULT_OUT_ROOT / "exp4c_tile_density"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {it["id"]: it for it in json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))}
    gt_by_id: dict[str, dict[str, Any]] = json.loads(GT_WA8_FILE.read_text(encoding="utf-8"))
    items = [manifest[item_id] for item_id in gt_by_id]

    budget = BudgetGuard(DEFAULT_OUT_ROOT / "spend.jsonl", max_usd=5.0)
    cache = RequestCache(DEFAULT_OUT_ROOT / "cache")

    specs = [
        ("d1_1x1_plain", 1, 1, False, False),
        ("d2_1x2_plain", 1, 2, False, False),
        ("d3_2x2_plain", 2, 2, False, False),
        ("d4_2x3_plain", 2, 3, False, False),
        ("d5_1x1_grid_quad", 1, 1, True, True),
        ("d6_1x2_grid_quad", 1, 2, True, True),
        ("d7_2x2_grid_quad", 2, 2, True, True),
        ("d8_2x3_grid_quad", 2, 3, True, True),
    ]

    summary: dict[str, Any] = {}
    all_preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    with DeepSeekClient(load_api_key(), budget=budget) as client:
        for vname, nc, nr, wg, wq in specs:
            preds, cost, lat = _run_grid_density(
                vname, items, ncols=nc, nrows=nr, with_grid=wg, with_quad=wq, client=client, cache=cache
            )
            all_preds[vname] = preds
            ev = eval_wordart_precision(preds, gt_by_id)
            ev["cost_per_page_usd"] = round(cost / len(items), 5)
            ev["avg_latency_s"] = round(lat, 2)
            summary[vname] = ev
            print(
                f"  {vname:20s} | mIoU={ev['mean_iou']:.3f} | IoU>=0.5={ev['recall_iou50']:.1%} | "
                f"IoU>=0.7={ev['recall_iou70']:.1%} | cov>=0.8={ev['recall_cov80']:.1%} (avg={ev['mean_cov']:.1%}) | "
                f"FP={ev['mean_fp_area']:.1%} | mts01={ev['mts01_mean_iou']:.3f} ({ev['mts01_ious']}) | "
                f"${ev['cost_per_page_usd']:.5f}/p"
            )

        mts11_res = _probe_mts11(client, out_dir)

    (out_dir / "summary.json").write_text(
        json.dumps(
            {"density": summary, "mts11": mts11_res, "spent_usd": round(budget.spent_usd, 5)},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Сравнительный лист всех 8 плотностей на mts_01_img0970_R!
    mts01_path = DATASET_DIR / manifest["mts_01_img0970_R"]["image"]
    mts01_gt = gt_by_id["mts_01_img0970_R"]["word_art"]
    panels = [
        render_wordart_comparison(
            mts01_path,
            mts01_gt,
            all_preds[vname]["mts_01_img0970_R"],
            (
                f"{vname} | mIoU={summary[vname]['mts01_mean_iou']:.2f} "
                f"cov={summary[vname]['mts01_mean_cov']:.0%} ${summary[vname]['cost_per_page_usd']:.4f}"
            ),
            max_long_side=1050,
        )
        for vname, *_ in specs
    ]
    save_overlay_sheet(panels, out_dir / "compare_mts01_tile_density.jpg", cols=4, cell_w=640, cell_h=920)
    print(f"\nDone! Sheet: {out_dir / 'compare_mts01_tile_density.jpg'} | Spend: ${budget.spent_usd:.4f}")


if __name__ == "__main__":
    main()
