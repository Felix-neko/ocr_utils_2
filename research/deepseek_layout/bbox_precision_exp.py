"""Эксперимент 4: повышение точности локализации наклонного/кривого word_art (8 методов).

Сравниваем на 8 сложных кадрах (включая ``mts_01_img0970_R`` с 5 наклонными «О'КЕЙ»):
- ``v0_baseline``: текущая база (adaptive_pertile v2, без сетки);
- ``v1_grid_1x1``: координатная сетка 0..1000 (линейка) поверх картинки ($0 доплаты API);
- ``v2_pertile_1x2``: более мелкий тайлинг (1x2 на полосах, 2x2 на разворотах) без сетки;
- ``v3_pertile_grid``: 1x2 / 2x2 тайлинг + координатная сетка на каждом тайле;
- ``v4_wordart_only_grid``: сфокусированный промпт только на word_art/кривые линии + сетка;
- ``v5_polygon_quad_grid``: запрос 4-угольников (quad) вокруг наклонного текста + сетка;
- ``v6_coarse_to_fine_zoom``: двухшаговое уточнение — вырезка кластера с запасом + сетка + уточнение quad/bbox;
- ``v7_cv_ink_snap``: CV-подтяжка границ VLM-боксов по связным компонентам краски (поверх v1 и v6).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps
from research.deepseek_layout.cache import CacheVerdict, RequestCache, request_key
from research.deepseek_layout.client import DEFAULT_MODEL, BudgetGuard, DeepSeekClient, DeepSeekError, load_api_key
from research.deepseek_layout.prompts import (
    layout_prompts,
    polygon_grid_system_prompt,
    wordart_grid_system_prompt,
    zoom_refine_system_prompt,
)
from research.deepseek_layout.runner import build_payload
from research.deepseek_layout.schema import (
    ParseError,
    _extract_json_object,
    _parse_bbox,
    evaluate_verdict,
    parse_layout_response,
)
from research.deepseek_layout.tiling import (
    PreparedTile,
    TileBox,
    encode_tile,
    load_image,
    make_grid,
    merge_tile_regions,
    project_box_to_page,
)

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
MANIFEST_FILE = DATASET_DIR / "manifest.json"
GT_WA8_FILE = DATASET_DIR / "gt_wordart_8.json"
DEFAULT_OUT_ROOT = Path("/mnt/hotstore/scan_processing/deepseek_layout")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def draw_coordinate_grid(image: Image.Image, step: int = 100) -> Image.Image:
    """Нарисовать полупрозрачную координатную сетку 0..1000 и подписи прямо поверх картинки.

    Координаты 0..1000 остаются строго привязаны к исходной картинке (без добавления полей!).
    """
    base = image.convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_sz = max(14, round(min(w, h) * 0.018))
    font = _font(font_sz)

    for tick in range(step, 1000, step):
        gx = round(w * tick / 1000.0)
        gy = round(h * tick / 1000.0)
        is_mid = tick == 500
        line_color = (220, 40, 40, 125) if is_mid else (0, 120, 215, 95)
        lw = 2 if is_mid else 1
        draw.line([(gx, 0), (gx, h)], fill=line_color, width=lw)
        draw.line([(0, gy), (w, gy)], fill=line_color, width=lw)

        # Компактные подписи вдоль всех 4 краёв — легко читать без перекрытия центра.
        lbl = str(tick)
        for tx, ty in ((gx + 3, 3), (gx + 3, h - font_sz - 6)):
            tb = draw.textbbox((tx, ty), lbl, font=font)
            draw.rectangle([tb[0] - 2, tb[1] - 1, tb[2] + 2, tb[3] + 1], fill=(255, 255, 255, 200))
            draw.text((tx, ty), lbl, fill=(190, 0, 0, 240), font=font)
        for tx, ty in ((3, gy + 2), (w - font_sz * 2 - 8, gy + 2)):
            tb = draw.textbbox((tx, ty), lbl, font=font)
            draw.rectangle([tb[0] - 2, tb[1] - 1, tb[2] + 2, tb[3] + 1], fill=(255, 255, 255, 200))
            draw.text((tx, ty), lbl, fill=(190, 0, 0, 240), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def prepare_tiles_with_grid(
    image: Image.Image,
    ncols: int,
    nrows: int,
    max_model_tile: int = 1600,
    with_grid: bool = False,
    overlap: float = 0.12,
) -> list[PreparedTile]:
    """Нарезать на тайлы с нахлёстом и (опционально) нанести координатную сетку 0..1000."""
    boxes = make_grid(image.width, image.height, ncols=ncols, nrows=nrows, overlap=overlap)
    out: list[PreparedTile] = []
    for box in boxes:
        crop = image if len(boxes) == 1 else image.crop((box.left, box.top, box.right, box.bottom))
        # Уменьшаем сначала до max_model_tile, затем рисуем сетку, чтобы шрифт линейки был идеально чётким!
        scale = max_model_tile / max(crop.size)
        if scale < 1.0:
            crop = crop.resize(
                (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS
            )
        if with_grid:
            crop = draw_coordinate_grid(crop, step=100)
        out.append(encode_tile(crop, box, max_model_tile=max_model_tile, quality=85, grayscale=False))
    return out


WORDART_GRID_SYSTEM = wordart_grid_system_prompt()
POLYGON_GRID_SYSTEM = polygon_grid_system_prompt()
ZOOM_REFINE_SYSTEM = zoom_refine_system_prompt()


def _parse_quad(raw_quad: Any) -> list[list[int]] | None:
    if not isinstance(raw_quad, list) or len(raw_quad) < 3:
        return None
    pts: list[list[int]] = []
    for p in raw_quad:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            return None
        try:
            x = max(0, min(1000, round(float(p[0]))))
            y = max(0, min(1000, round(float(p[1]))))
        except (TypeError, ValueError):
            return None
        pts.append([x, y])
    return pts


def _parse_wordart_json(text: str, prefer_quad_bbox: bool = False) -> list[dict[str, Any]]:
    data, _ = _extract_json_object(text)
    out: list[dict[str, Any]] = []
    for item in data.get("regions") or []:
        if not isinstance(item, dict):
            continue
        r_type = str(item.get("type") or "").strip().lower()
        if r_type not in ("word_art", "non_orthogonal_line"):
            continue
        quad = _parse_quad(item.get("quad"))
        bbox = _parse_bbox(item.get("bbox"))
        if quad is not None and (prefer_quad_bbox or bbox is None):
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            if max(xs) - min(xs) >= 2 and max(ys) - min(ys) >= 2:
                bbox = [min(xs), min(ys), max(xs), max(ys)]
        if bbox is None:
            continue
        rec: dict[str, Any] = {
            "type": r_type,
            "subtype": str(item.get("subtype") or "").strip().lower(),
            "bbox": bbox,
            "usable_as_support": False,
            "crisp_edges": [],
            "text_snippet": str(item.get("text_snippet") or "").strip()[:100],
        }
        if quad is not None:
            rec["quad"] = quad
        out.append(rec)
    return out


def _call_cached(
    client: DeepSeekClient,
    cache: RequestCache,
    *,
    item_id: str,
    tag: str,
    system: str,
    user: str,
    tiles: list[PreparedTile],
    model: str = DEFAULT_MODEL,
) -> tuple[str, float, float]:
    """Вернуть (text, cost_peak, latency_s)."""
    for use_json in (True, False):
        mode_tag = f"{tag}.{'json' if use_json else 'none'}"
        payload = build_payload(
            model=model,
            system=system,
            user=user,
            tiles=tiles,
            thinking=False,
            max_tokens=4096,
            use_json_object=use_json,
        )
        key = request_key(payload)
        entry = cache.entry_dir(item_id, mode_tag, key)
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
        if verdict is CacheVerdict.OK:
            return resp.text, resp.cost_usd_peak, resp.latency_s
    return resp.text, resp.cost_usd_peak, resp.latency_s


def _project_quad(quad: list[list[int]], tile_box: TileBox, page_w: int, page_h: int) -> list[list[int]]:
    pts: list[list[int]] = []
    for lx, ly in quad:
        px = tile_box.left + (lx / 1000.0) * tile_box.width
        py = tile_box.top + (ly / 1000.0) * tile_box.height
        gx = max(0, min(1000, round(px * 1000.0 / page_w)))
        gy = max(0, min(1000, round(py * 1000.0 / page_h)))
        pts.append([gx, gy])
    return pts


def _cluster_boxes_for_zoom(boxes: list[list[int]], pad: int = 75) -> list[list[int]]:
    """Сгруппировать близкие грубые word_art боксы в 1-3 зоны зума с щедрым запасом."""
    if not boxes:
        return []
    expanded = [[max(0, b[0] - pad), max(0, b[1] - pad), min(1000, b[2] + pad), min(1000, b[3] + pad)] for b in boxes]
    # Объединяем пересекающиеся расширенные зоны (но не сливаем в гигантский бокс > 65% площади страницы).
    clusters: list[list[int]] = []
    for box in expanded:
        merged = False
        for i, c in enumerate(clusters):
            ix0, iy0 = max(c[0], box[0]), max(c[1], box[1])
            ix1, iy1 = min(c[2], box[2]), min(c[3], box[3])
            if ix1 > ix0 and iy1 > iy0:
                cand = [min(c[0], box[0]), min(c[1], box[1]), max(c[2], box[2]), max(c[3], box[3])]
                area = (cand[2] - cand[0]) * (cand[3] - cand[1]) / 1_000_000.0
                if area <= 0.65:
                    clusters[i] = cand
                    merged = True
                    break
        if not merged:
            clusters.append(box)
    # Убедимся, что зона зума не слишком мелкая (минимум 250x200 в сетке 0..1000).
    normalized: list[list[int]] = []
    for x0, y0, x1, y1 in clusters:
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        w = max(260, x1 - x0)
        h = max(220, y1 - y0)
        nx0 = max(0, cx - w // 2)
        ny0 = max(0, cy - h // 2)
        nx1 = min(1000, nx0 + w)
        ny1 = min(1000, ny0 + h)
        nx0 = max(0, nx1 - w)
        ny0 = max(0, ny1 - h)
        normalized.append([nx0, ny0, nx1, ny1])
    return normalized


def cv_ink_snap(
    image: Image.Image,
    regions: list[dict[str, Any]],
    *,
    search_pad: int = 35,
    max_grow: int = 55,
) -> list[dict[str, Any]]:
    """Чисто PIL-овая CV-подтяжка границ word_art к связным компонентам краски без перескока на текст.

    Работает на уменьшенной рабочей сетке 500px по длинной стороне (быстро, без numpy/cv2):
    находит связные компоненты тёмных пикселей в окрестности бокса, оставляет те, что пересекают
    ядро бокса или лежат близко по диагонали, и подтягивает края бокса к реальным чернилам.
    """
    scale = 500.0 / max(image.size)
    gw = max(1, round(image.width * scale))
    gh = max(1, round(image.height * scale))
    gray = ImageOps.grayscale(image.resize((gw, gh), Image.Resampling.BILINEAR))
    pix = gray.load()
    assert pix is not None

    # Адаптивный порог бумаги по 80-му перцентилю яркости (простая гистограмма).
    hist = gray.histogram()
    total_px = gw * gh
    acc = 0
    paper_val = 220
    for val, cnt in enumerate(hist):
        acc += cnt
        if acc >= total_px * 0.75:
            paper_val = val
            break
    ink_thresh = max(80, paper_val - 38)

    snapped: list[dict[str, Any]] = []
    for reg in regions:
        bx0, by0, bx1, by1 = reg["bbox"]
        # Переводим бокс и окно поиска в рабочую сетку gw x gh.
        sx0 = max(0, round((bx0 - search_pad) * gw / 1000.0))
        sy0 = max(0, round((by0 - search_pad) * gh / 1000.0))
        sx1 = min(gw - 1, round((bx1 + search_pad) * gw / 1000.0))
        sy1 = min(gh - 1, round((by1 + search_pad) * gh / 1000.0))

        cx0 = round(bx0 * gw / 1000.0)
        cy0 = round(by0 * gh / 1000.0)
        cx1 = round(bx1 * gw / 1000.0)
        cy1 = round(by1 * gh / 1000.0)

        # Лёгкая дилатация 3x3 (радиус 1 px ≈ 2/1000) внутри окна поиска для склейки букв внутри слова.
        ink = set()
        for y in range(sy0, sy1 + 1):
            for x in range(sx0, sx1 + 1):
                if pix[x, y] < ink_thresh:
                    ink.add((x, y))

        # Связные компоненты (8-связность, шаг <=2 px: склеивает буквы слова, не перескакивая на колонку).
        visited: set[tuple[int, int]] = set()
        kept_pts: list[tuple[int, int]] = []
        for pt in ink:
            if pt in visited:
                continue
            comp: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([pt])
            visited.add(pt)
            touches_core = False
            while q:
                x, y = q.popleft()
                comp.append((x, y))
                if cx0 <= x <= cx1 and cy0 <= y <= cy1:
                    touches_core = True
                for dy in (-2, -1, 0, 1, 2):
                    for dx in (-2, -1, 0, 1, 2):
                        if dx == 0 and dy == 0:
                            continue
                        nb = (x + dx, y + dy)
                        if nb in ink and nb not in visited:
                            visited.add(nb)
                            q.append(nb)
            if touches_core and len(comp) >= 4:
                kept_pts.extend(comp)

        if not kept_pts:
            snapped.append(reg)
            continue

        nx0 = round(min(p[0] for p in kept_pts) * 1000.0 / gw)
        ny0 = round(min(p[1] for p in kept_pts) * 1000.0 / gh)
        nx1 = round(max(p[0] for p in kept_pts) * 1000.0 / gw)
        ny1 = round(max(p[1] for p in kept_pts) * 1000.0 / gh)

        # Ограничиваем расширение max_grow и не позволяем боксу сжаться меньше 60% исходного размера.
        fx0 = max(0, max(bx0 - max_grow, min(nx0 - 4, bx0 + round((bx1 - bx0) * 0.2))))
        fy0 = max(0, max(by0 - max_grow, min(ny0 - 4, by0 + round((by1 - by0) * 0.2))))
        fx1 = min(1000, min(bx1 + max_grow, max(nx1 + 4, bx1 - round((bx1 - bx0) * 0.2))))
        fy1 = min(1000, min(by1 + max_grow, max(ny1 + 4, by1 - round((by1 - by0) * 0.2))))

        snapped.append({**reg, "bbox": [fx0, fy0, fx1, fy1]})
    return snapped


MASK_SIZE = 500


def _rasterize_region_mask(reg: dict[str, Any], size: int = MASK_SIZE) -> Image.Image:
    """Растеризовать 4-угольник ``quad`` (если есть) или ``bbox`` в бинарную маску ``size x size``."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    scale = size / 1000.0
    quad = reg.get("quad")
    if quad and len(quad) >= 3:
        pts = [(round(p[0] * scale), round(p[1] * scale)) for p in quad]
        draw.polygon(pts, fill=255)
        return mask
    bbox = reg.get("bbox")
    if bbox and len(bbox) == 4:
        x0 = round(bbox[0] * scale)
        y0 = round(bbox[1] * scale)
        x1 = round(bbox[2] * scale)
        y1 = round(bbox[3] * scale)
        draw.rectangle([x0, y0, max(x0, x1), max(y0, y1)], fill=255)
    return mask


def _mask_area(mask: Image.Image) -> int:
    return int(mask.histogram()[255])


def _mask_iou(a: Image.Image, b: Image.Image) -> float:
    inter = _mask_area(ImageChops.darker(a, b))
    if inter <= 0:
        return 0.0
    union = _mask_area(ImageChops.lighter(a, b))
    return inter / union if union > 0 else 0.0


def _mask_coverage(target: Image.Image, cover: Image.Image) -> float:
    area = _mask_area(target)
    if area <= 0:
        return 0.0
    return _mask_area(ImageChops.darker(target, cover)) / area


def eval_wordart_precision(
    preds_by_id: dict[str, list[dict[str, Any]]],
    gt_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Полигональная оценка локализации ``word_art`` (``quad`` при наличии, иначе ``bbox``).

    Считает честный полигональный IoU@0.5 / IoU@0.7, mean/min IoU, покрытие площади эталона
    (cov@0.8) и долю ложного заползания (FP) на зоны честного прямого текста.
    """
    gt_total = 0
    tp50 = 0
    tp70 = 0
    cov80 = 0
    ious: list[float] = []
    covs: list[float] = []
    fp_areas: list[float] = []
    per_item: dict[str, Any] = {}

    for item_id, gt_entry in gt_by_id.items():
        preds = [r for r in (preds_by_id.get(item_id) or []) if r.get("type") in ("word_art", "non_orthogonal_line")]
        pred_masks = [_rasterize_region_mask(r) for r in preds]
        all_pred_union = Image.new("L", (MASK_SIZE, MASK_SIZE), 0)
        for pm in pred_masks:
            all_pred_union = ImageChops.lighter(all_pred_union, pm)

        item_ious: list[float] = []
        item_covs: list[float] = []

        for g in gt_entry["word_art"]:
            gt_total += 1
            gm = _rasterize_region_mask(g)
            best_iou = max((_mask_iou(gm, pm) for pm in pred_masks), default=0.0)
            cov = _mask_coverage(gm, all_pred_union)
            # Если модель покрыла один эталон несколькими смежными полигонами, считаем union IoU.
            touching = [pm for pm in pred_masks if _mask_iou(gm, pm) > 0.05 or _mask_coverage(pm, gm) > 0.40]
            if len(touching) > 1:
                u_mask = Image.new("L", (MASK_SIZE, MASK_SIZE), 0)
                for pm in touching:
                    u_mask = ImageChops.lighter(u_mask, pm)
                best_iou = max(best_iou, _mask_iou(gm, u_mask))

            ious.append(best_iou)
            covs.append(cov)
            item_ious.append(round(best_iou, 3))
            item_covs.append(round(cov, 3))
            if best_iou >= 0.50:
                tp50 += 1
            if best_iou >= 0.70:
                tp70 += 1
            if cov >= 0.80:
                cov80 += 1

        item_fps: list[float] = []
        for h in gt_entry["honest_text"]:
            hm = _rasterize_region_mask(h)
            fp = _mask_coverage(hm, all_pred_union)
            fp_areas.append(fp)
            item_fps.append(round(fp, 3))

        per_item[item_id] = {
            "n_pred": len(preds),
            "ious": item_ious,
            "covs": item_covs,
            "mean_iou": round(sum(item_ious) / len(item_ious), 3) if item_ious else 0.0,
            "mean_cov": round(sum(item_covs) / len(item_covs), 3) if item_covs else 0.0,
            "max_fp": max(item_fps, default=0.0),
        }

    return {
        "gt_total": gt_total,
        "recall_iou50": round(tp50 / gt_total, 4) if gt_total else 0.0,
        "recall_iou70": round(tp70 / gt_total, 4) if gt_total else 0.0,
        "recall_cov80": round(cov80 / gt_total, 4) if gt_total else 0.0,
        "mean_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
        "min_iou": round(min(ious), 4) if ious else 0.0,
        "mean_cov": round(sum(covs) / len(covs), 4) if covs else 0.0,
        "mean_fp_area": round(sum(fp_areas) / len(fp_areas), 4) if fp_areas else 0.0,
        "mts01_mean_iou": per_item["mts_01_img0970_R"]["mean_iou"],
        "mts01_mean_cov": per_item["mts_01_img0970_R"]["mean_cov"],
        "mts01_ious": per_item["mts_01_img0970_R"]["ious"],
        "per_item": per_item,
    }


def render_wordart_comparison(
    image_path: Path,
    gt_boxes: list[dict[str, Any]],
    pred_regions: list[dict[str, Any]],
    title: str,
    max_long_side: int = 1100,
) -> Image.Image:
    """Нарисовать GT (зелёный пунктир) и предсказания (красный bbox + жёлтый quad если есть)."""
    img = load_image(image_path)
    scale = min(1.0, max_long_side / max(img.size))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    w, h = img.size
    header_h = 38
    base = Image.new("RGBA", (w, h + header_h), (28, 28, 34, 255))
    base.paste(img.convert("RGBA"), (0, header_h))
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    draw.text((8, 9), title, fill=(255, 255, 255, 255), font=_font(16))

    # GT — ярко-зелёные рамки
    for g in gt_boxes:
        x0, y0, x1, y1 = g["bbox"]
        draw.rectangle(
            [
                round(x0 * w / 1000),
                header_h + round(y0 * h / 1000),
                round(x1 * w / 1000),
                header_h + round(y1 * h / 1000),
            ],
            outline=(0, 200, 70, 230),
            width=3,
        )

    # Предсказания — красные bbox + оранжевые/жёлтые полигоны quad
    for r in pred_regions:
        if r.get("type") not in ("word_art", "non_orthogonal_line"):
            continue
        x0, y0, x1, y1 = r["bbox"]
        px0, py0 = round(x0 * w / 1000), header_h + round(y0 * h / 1000)
        px1, py1 = round(x1 * w / 1000), header_h + round(y1 * h / 1000)
        draw.rectangle([px0, py0, px1, py1], fill=(235, 30, 45, 45), outline=(235, 30, 45, 255), width=3)
        if r.get("quad"):
            poly = [(round(p[0] * w / 1000), header_h + round(p[1] * h / 1000)) for p in r["quad"]]
            draw.polygon(poly, fill=(255, 190, 0, 45), outline=(255, 160, 0, 255), width=3)

    return Image.alpha_composite(base, ov).convert("RGB")


def _grid_for(kind: str, dense: bool) -> tuple[int, int]:
    if not dense:
        if kind == "mts_page":
            return (1, 1)
        if kind == "mts_spread":
            return (2, 1)
        if kind == "eg_page":
            return (1, 2)
        return (2, 2)
    if kind == "mts_page":
        return (1, 2)
    return (2, 2)


def run_experiment(out_root: Path, jobs: int = 4, max_budget: float = 5.0) -> None:
    out_dir = out_root / "exp4_bbox_precision"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {it["id"]: it for it in json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))}
    gt_by_id: dict[str, dict[str, Any]] = json.loads(GT_WA8_FILE.read_text(encoding="utf-8"))
    items = [manifest[item_id] for item_id in gt_by_id]

    api_key = load_api_key()
    budget = BudgetGuard(out_root / "spend.jsonl", max_usd=max_budget)
    cache = RequestCache(out_root / "cache")

    # Загружаем v0_baseline прямо из результатов полного прогона (0 новых API-вызовов!).
    full_res_path = out_root / "exp3_full_v2_adaptive_1600_rgb_clean" / "results.json"
    full_by_id = {r["id"]: r for r in json.loads(full_res_path.read_text(encoding="utf-8"))}

    variant_preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    variant_costs: dict[str, float] = {}
    variant_lats: dict[str, float] = {}

    variant_preds["v0_baseline"] = {it["id"]: full_by_id[it["id"]]["regions"] for it in items}
    variant_costs["v0_baseline"] = sum(full_by_id[it["id"]]["cost_usd_peak"] for it in items)
    variant_lats["v0_baseline"] = sum(full_by_id[it["id"]]["latency_s"] for it in items) / len(items)

    def _run_layout_variant(
        vname: str,
        *,
        dense: bool,
        with_grid: bool,
        prompt_kind: str,  # "full" | "wordart_only" | "polygon"
        client: DeepSeekClient,
    ) -> None:
        def _one(it: dict[str, Any]) -> tuple[str, list[dict[str, Any]], float, float]:
            item_id = it["id"]
            img = load_image(DATASET_DIR / it["image"])
            ncols, nrows = _grid_for(it["layout_kind"], dense=dense)
            tiles = prepare_tiles_with_grid(img, ncols, nrows, max_model_tile=1600, with_grid=with_grid)

            projected: list[dict[str, Any]] = []
            cost = 0.0
            lat = 0.0
            for t in tiles:
                if prompt_kind == "full" or prompt_kind == "full_quad":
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
                    if prompt_kind == "full_quad":
                        sys_p += (
                            'For every `word_art` and `non_orthogonal_line` region, ALSO include `"quad": '
                            "[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]` (4 clockwise corner coordinates tightly hugging "
                            "the rotated/curved lettering) and make sure `bbox` encloses all 4 corners of `quad`.\n"
                        )
                elif prompt_kind == "wordart_only":
                    sys_p = WORDART_GRID_SYSTEM
                    usr_p = (
                        f"Find all `word_art` and `non_orthogonal_line` regions on this {it['publication']} image. "
                        "Use the visible 0..1000 coordinate grid to make every bounding box exact. Return JSON only."
                    )
                else:
                    sys_p = POLYGON_GRID_SYSTEM
                    usr_p = (
                        f"Trace exact 4-corner `quad` polygons and enclosing `bbox` for every `word_art` and "
                        f"`non_orthogonal_line` on this {it['publication']} image using the visible 0..1000 grid. "
                        "Return JSON only."
                    )

                text, c, l_s = _call_cached(
                    client,
                    cache,
                    item_id=item_id,
                    tag=f"exp4_{vname}.t{t.box.index}",
                    system=sys_p,
                    user=usr_p,
                    tiles=[t],
                )
                cost += c
                lat += l_s
                try:
                    if prompt_kind == "full":
                        parsed = parse_layout_response(text)
                        regs = [r.to_dict() for r in parsed.regions]
                    elif prompt_kind == "full_quad":
                        parsed = parse_layout_response(text)
                        raw_data, _ = _extract_json_object(text)
                        raw_items = [x for x in (raw_data.get("regions") or []) if isinstance(x, dict)]
                        regs = []
                        for r_obj, r_raw in zip(parsed.regions, raw_items, strict=False):
                            rd = r_obj.to_dict()
                            q = _parse_quad(r_raw.get("quad"))
                            if q is not None and rd["type"] in ("word_art", "non_orthogonal_line"):
                                rd["quad"] = q
                                xs = [p[0] for p in q]
                                ys = [p[1] for p in q]
                                if max(xs) - min(xs) >= 2 and max(ys) - min(ys) >= 2:
                                    rd["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
                            regs.append(rd)
                    else:
                        regs = _parse_wordart_json(text, prefer_quad_bbox=(prompt_kind == "polygon"))
                except ParseError as err:
                    logger.warning("%s %s parse error: %s", vname, item_id, err)
                    regs = []

                for r in regs:
                    if len(tiles) == 1:
                        projected.append(r)
                    else:
                        lb = tuple(r["bbox"])
                        gb = project_box_to_page(lb, t.box, img.width, img.height)
                        r2 = {**r, "bbox": list(gb)}
                        if r.get("quad"):
                            r2["quad"] = _project_quad(r["quad"], t.box, img.width, img.height)
                        projected.append(r2)

            merged = merge_tile_regions(projected) if len(tiles) > 1 else projected
            # Сохраняем quad при одиночном тайле (или переносим из projected для 1x1).
            return item_id, merged, cost, lat

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            res = list(pool.map(_one, items))

        variant_preds[vname] = {rid: regs for rid, regs, _, _ in res}
        variant_costs[vname] = sum(c for _, _, c, _ in res)
        variant_lats[vname] = sum(l_s for _, _, _, l_s in res) / len(res)

    def _run_zoom_refine(vname: str, seed_variant: str, client: DeepSeekClient) -> None:
        """Двухшаговый Coarse-to-Fine Zoom: берём грубые word_art боксы, вырезаем с запасом + сетка и уточняем!"""

        def _one(it: dict[str, Any]) -> tuple[str, list[dict[str, Any]], float, float]:
            item_id = it["id"]
            img = load_image(DATASET_DIR / it["image"])
            seed_regs = [
                r for r in variant_preds[seed_variant][item_id] if r.get("type") in ("word_art", "non_orthogonal_line")
            ]
            clusters = _cluster_boxes_for_zoom([r["bbox"] for r in seed_regs], pad=85)
            refined: list[dict[str, Any]] = []
            cost = 0.0
            lat = 0.0

            for idx, (x0, y0, x1, y1) in enumerate(clusters):
                px0 = max(0, round(img.width * x0 / 1000.0))
                py0 = max(0, round(img.height * y0 / 1000.0))
                px1 = min(img.width, round(img.width * x1 / 1000.0))
                py1 = min(img.height, round(img.height * y1 / 1000.0))
                tbox = TileBox(index=idx, col=0, row=idx, left=px0, top=py0, right=px1, bottom=py1)
                crop = img.crop((px0, py0, px1, py1))
                scale = min(1.0, 1400.0 / max(crop.size))
                if scale < 1.0:
                    crop = crop.resize(
                        (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                        Image.Resampling.LANCZOS,
                    )
                crop_grid = draw_coordinate_grid(crop, step=100)
                tile = encode_tile(crop_grid, tbox, max_model_tile=1400, quality=88, grayscale=False)

                text, c, l_s = _call_cached(
                    client,
                    cache,
                    item_id=item_id,
                    tag=f"exp4_{vname}.z{idx}",
                    system=ZOOM_REFINE_SYSTEM,
                    user=(
                        "Locate every slanted, curved, vertical, or logo `word_art` and printed "
                        "`non_orthogonal_line` in this zoomed crop using the 0..1000 grid. Return JSON only."
                    ),
                    tiles=[tile],
                )
                cost += c
                lat += l_s
                try:
                    regs = _parse_wordart_json(text, prefer_quad_bbox=True)
                except ParseError:
                    regs = []
                for r in regs:
                    lb = tuple(r["bbox"])
                    gb = project_box_to_page(lb, tbox, img.width, img.height)
                    r2 = {**r, "bbox": list(gb)}
                    if r.get("quad"):
                        r2["quad"] = _project_quad(r["quad"], tbox, img.width, img.height)
                    refined.append(r2)

            return item_id, refined, cost, lat

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            res = list(pool.map(_one, items))

        variant_preds[vname] = {rid: regs for rid, regs, _, _ in res}
        # Включаем стоимость и время первого прохода + зума!
        variant_costs[vname] = variant_costs[seed_variant] + sum(c for _, _, c, _ in res)
        variant_lats[vname] = variant_lats[seed_variant] + sum(l_s for _, _, _, l_s in res) / len(res)

    with DeepSeekClient(api_key=api_key, budget=budget) as client:
        _run_layout_variant("v1_grid_1x1", dense=False, with_grid=True, prompt_kind="full", client=client)
        _run_layout_variant("v1b_full_grid_quad", dense=False, with_grid=True, prompt_kind="full_quad", client=client)
        _run_layout_variant("v2_pertile_1x2", dense=True, with_grid=False, prompt_kind="full", client=client)
        _run_layout_variant("v3_pertile_grid", dense=True, with_grid=True, prompt_kind="full", client=client)
        _run_layout_variant(
            "v4_wordart_only_grid", dense=False, with_grid=True, prompt_kind="wordart_only", client=client
        )
        _run_layout_variant("v5_polygon_quad_grid", dense=False, with_grid=True, prompt_kind="polygon", client=client)
        _run_zoom_refine("v6b_zoom_refine_clean", seed_variant="v1_grid_1x1", client=client)

    # Вариант 7: CV-подтяжка чернил поверх v1_grid_1x1 ($0 API!)
    for src in ("v1_grid_1x1",):
        vname = f"v7_snap_{src}"
        snapped_map: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            img = load_image(DATASET_DIR / it["image"])
            wa = [r for r in variant_preds[src][it["id"]] if r.get("type") in ("word_art", "non_orthogonal_line")]
            snapped_map[it["id"]] = cv_ink_snap(img, wa)
        variant_preds[vname] = snapped_map
        variant_costs[vname] = variant_costs[src]
        variant_lats[vname] = variant_lats[src]

    # Сводка и визуальное сравнение!
    summary: dict[str, Any] = {}
    print("\n=== Сводка Эксперимента 4 (8 кадров, 16 GT word_art / non_orthogonal_line) ===")
    for vname, preds in variant_preds.items():
        ev = eval_wordart_precision(preds, gt_by_id)
        ev["cost_total_usd"] = round(variant_costs[vname], 5)
        ev["cost_per_page_usd"] = round(variant_costs[vname] / len(items), 5)
        ev["avg_latency_s"] = round(variant_lats[vname], 2)
        summary[vname] = ev
        print(
            f"  {vname:28s} | mIoU={ev['mean_iou']:.3f} | IoU>=0.5={ev['recall_iou50']:.1%} | "
            f"IoU>=0.7={ev['recall_iou70']:.1%} | cov>=0.8={ev['recall_cov80']:.1%} (avg={ev['mean_cov']:.1%}) | "
            f"FP={ev['mean_fp_area']:.1%} | mts01={ev['mts01_mean_iou']:.3f} ({ev['mts01_ious']}) | "
            f"${ev['cost_per_page_usd']:.5f}/p"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "predictions.json").write_text(
        json.dumps(variant_preds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Лист 1: Сравнение всех 8 вариантов бок о бок на mts_01_img0970_R!
    mts01_path = DATASET_DIR / manifest["mts_01_img0970_R"]["image"]
    mts01_gt = gt_by_id["mts_01_img0970_R"]["word_art"]
    mts01_panels = [
        render_wordart_comparison(
            mts01_path,
            mts01_gt,
            variant_preds[vname]["mts_01_img0970_R"],
            f"{vname} | mIoU={summary[vname]['mts01_mean_iou']:.2f} cov={summary[vname]['mts01_mean_cov']:.0%}",
            max_long_side=1050,
        )
        for vname in (
            "v0_baseline",
            "v1_grid_1x1",
            "v1b_full_grid_quad",
            "v2_pertile_1x2",
            "v3_pertile_grid",
            "v4_wordart_only_grid",
            "v5_polygon_quad_grid",
            "v6b_zoom_refine_clean",
        )
    ]
    from research.deepseek_layout.visualize import save_overlay_sheet

    save_overlay_sheet(mts01_panels, out_dir / "compare_mts01_all_variants.jpg", cols=4, cell_w=640, cell_h=920)

    # Отдельно сохраняем оверлеи v1b_full_grid_quad и v6b_zoom_refine_clean на всех 8 кадрах
    for vname in ("v1b_full_grid_quad", "v6b_zoom_refine_clean"):
        panels = [
            render_wordart_comparison(
                DATASET_DIR / it["image"],
                gt_by_id[it["id"]]["word_art"],
                variant_preds[vname][it["id"]],
                f"{it['id']} | {vname} | mIoU={summary[vname]['per_item'][it['id']]['mean_iou']:.2f}",
                max_long_side=1050,
            )
            for it in items
        ]
        save_overlay_sheet(panels, out_dir / f"all8_{vname}.jpg", cols=4, cell_w=680, cell_h=880)
    best_v = max(summary.keys(), key=lambda k: (summary[k]["mean_iou"], summary[k]["recall_cov80"]))
    print(f"\nBest variant: {best_v}. Sheets saved to {out_dir}. Spend: ${budget.spent_usd:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Эксперимент 4: точность bbox для word_art")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-budget", type=float, default=5.0)
    args = parser.parse_args()
    run_experiment(args.out_root, jobs=args.jobs, max_budget=args.max_budget)


if __name__ == "__main__":
    main()
