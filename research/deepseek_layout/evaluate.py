"""Количественная оценка разбора структуры по эталону gt_pilot.json и сверка дрейфа OCR."""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import re
from typing import Any

from research.deepseek_layout.tiling import box_iou

HAZARD_TYPES = frozenset({"word_art", "non_orthogonal_line"})
OBJECT_TYPES = ("photo", "line_art", "chart", "table")


def _raster_coverage(
    target_box: tuple[int, int, int, int], pred_boxes: list[tuple[int, int, int, int]], step: int = 5
) -> float:
    """Доля площади ``target_box``, покрытая объединением ``pred_boxes`` (на сетке 0..1000 с шагом ``step``)."""
    tx0, ty0, tx1, ty1 = target_box
    if tx1 <= tx0 or ty1 <= ty0:
        return 0.0
    xs = range(tx0 + step // 2, tx1, step)
    ys = range(ty0 + step // 2, ty1, step)
    total = len(xs) * len(ys)
    if total == 0:
        return 0.0
    covered = 0
    for y in ys:
        for x in xs:
            for px0, py0, px1, py1 in pred_boxes:
                if px0 <= x <= px1 and py0 <= y <= py1:
                    covered += 1
                    break
    return covered / total


def evaluate_predictions(
    predictions_by_id: dict[str, list[dict[str, Any]]],
    gt_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Посчитать метрики разбора структуры на пилотном эталоне.

    Учитывает специфику задачи 2-го этапа распрямления:
    - Для ``word_art`` и ``non_orthogonal_line`` (HAZARD) считаем покрытие каждого GT-объекта объединением
      предсказанных hazard-боксов (порог ≥ 0.45) + отдельно неперекрытие с честными ``text_block`` (FP-площадь).
    - Для ``photo`` / ``line_art`` / ``chart`` / ``table`` считаем Recall@IoU>=0.5, Recall@cov>=0.5 и ``crisp_edges``.
    """
    hazard_total = 0
    hazard_found = 0
    hazard_missed: list[str] = []

    text_blocks_total = 0
    text_blocks_fp_flagged = 0  # честных text_block, перекрытых hazard > 15% площади
    text_fp_area_ratios: list[float] = []

    obj_stats: dict[str, dict[str, float]] = {
        cls: {"gt": 0, "pred": 0, "tp_iou50": 0, "tp_cov50": 0, "iou_sum": 0.0} for cls in OBJECT_TYPES
    }
    crisp_binary_total = 0
    crisp_binary_correct = 0
    crisp_edge_tp = 0
    crisp_edge_fp = 0
    crisp_edge_fn = 0

    per_image: dict[str, dict[str, Any]] = {}

    for item_id, gt_entry in gt_by_id.items():
        gt_regs = gt_entry.get("regions") or []
        preds = predictions_by_id.get(item_id) or []

        pred_hazards = [tuple(r["bbox"]) for r in preds if r.get("type") in HAZARD_TYPES]
        img_haz_total = 0
        img_haz_found = 0
        img_missed: list[str] = []

        for g in gt_regs:
            g_type = g["type"]
            g_box = tuple(g["bbox"])
            if g_type in HAZARD_TYPES:
                hazard_total += 1
                img_haz_total += 1
                cov = _raster_coverage(g_box, pred_hazards)
                best_iou = max((box_iou(g_box, pb) for pb in pred_hazards), default=0.0)
                if cov >= 0.45 or best_iou >= 0.30:
                    hazard_found += 1
                    img_haz_found += 1
                else:
                    msg = f"{item_id}: {g_type} ({g.get('label', '')}) cov={cov:.2f} iou={best_iou:.2f}"
                    hazard_missed.append(msg)
                    img_missed.append(msg)
            elif g_type == "text_block":
                text_blocks_total += 1
                fp_cov = _raster_coverage(g_box, pred_hazards)
                text_fp_area_ratios.append(fp_cov)
                if fp_cov > 0.15:
                    text_blocks_fp_flagged += 1
            elif g_type in OBJECT_TYPES:
                st = obj_stats[g_type]
                st["gt"] += 1
                # Для photo/line_art/chart допускаем мягкий кросс-матч только внутри своего класса,
                # для таблицы — объединение нескольких sub-tables (как на eg_12).
                same_preds = [r for r in preds if r.get("type") == g_type]
                same_boxes = [tuple(r["bbox"]) for r in same_preds]
                best_pred: dict[str, Any] | None = None
                best_iou = 0.0
                for pr in same_preds:
                    iou = box_iou(g_box, tuple(pr["bbox"]))
                    if iou > best_iou:
                        best_iou = iou
                        best_pred = pr
                cov = _raster_coverage(g_box, same_boxes)
                if best_iou >= 0.50:
                    st["tp_iou50"] += 1
                if best_iou >= 0.50 or cov >= 0.55:
                    st["tp_cov50"] += 1
                st["iou_sum"] += best_iou

                if g_type == "photo" and "crisp_edges" in g and best_pred is not None:
                    gt_edges = set(g.get("crisp_edges") or [])
                    pr_edges = set(best_pred.get("crisp_edges") or [])
                    crisp_binary_total += 1
                    if bool(gt_edges) == bool(pr_edges):
                        crisp_binary_correct += 1
                    crisp_edge_tp += len(gt_edges & pr_edges)
                    crisp_edge_fp += len(pr_edges - gt_edges)
                    crisp_edge_fn += len(gt_edges - pr_edges)

        for cls in OBJECT_TYPES:
            obj_stats[cls]["pred"] += sum(1 for r in preds if r.get("type") == cls)

        per_image[item_id] = {
            "n_pred": len(preds),
            "hazard_found": img_haz_found,
            "hazard_total": img_haz_total,
            "missed": img_missed,
        }

    obj_gt_sum = sum(st["gt"] for st in obj_stats.values())
    obj_tp_iou50 = sum(st["tp_iou50"] for st in obj_stats.values())
    obj_tp_cov50 = sum(st["tp_cov50"] for st in obj_stats.values())
    obj_mean_iou = sum(st["iou_sum"] for st in obj_stats.values()) / obj_gt_sum if obj_gt_sum else 0.0

    edge_prec = crisp_edge_tp / (crisp_edge_tp + crisp_edge_fp) if (crisp_edge_tp + crisp_edge_fp) else 0.0
    edge_rec = crisp_edge_tp / (crisp_edge_tp + crisp_edge_fn) if (crisp_edge_tp + crisp_edge_fn) else 0.0
    edge_f1 = (2 * edge_prec * edge_rec / (edge_prec + edge_rec)) if (edge_prec + edge_rec) else 0.0

    by_class: dict[str, dict[str, Any]] = {}
    for cls, st in obj_stats.items():
        gt_n = int(st["gt"])
        by_class[cls] = {
            "gt": gt_n,
            "pred": int(st["pred"]),
            "recall_iou50": round(st["tp_iou50"] / gt_n, 3) if gt_n else None,
            "recall_cov50": round(st["tp_cov50"] / gt_n, 3) if gt_n else None,
            "mean_iou": round(st["iou_sum"] / gt_n, 3) if gt_n else None,
        }

    return {
        "hazard_recall": round(hazard_found / hazard_total, 4) if hazard_total else 1.0,
        "hazard_found": hazard_found,
        "hazard_total": hazard_total,
        "hazard_missed": hazard_missed,
        "text_fp_block_rate": round(text_blocks_fp_flagged / text_blocks_total, 4) if text_blocks_total else 0.0,
        "text_fp_blocks": text_blocks_fp_flagged,
        "text_blocks_total": text_blocks_total,
        "text_fp_mean_area": round(sum(text_fp_area_ratios) / len(text_fp_area_ratios), 4)
        if text_fp_area_ratios
        else 0.0,
        "objects_recall_iou50": round(obj_tp_iou50 / obj_gt_sum, 4) if obj_gt_sum else 1.0,
        "objects_recall_cov50": round(obj_tp_cov50 / obj_gt_sum, 4) if obj_gt_sum else 1.0,
        "objects_mean_iou": round(obj_mean_iou, 4),
        "objects_by_class": by_class,
        "crisp_binary_acc": round(crisp_binary_correct / crisp_binary_total, 4) if crisp_binary_total else None,
        "crisp_binary_correct": crisp_binary_correct,
        "crisp_binary_total": crisp_binary_total,
        "crisp_edge_f1": round(edge_f1, 4),
        "per_image": per_image,
    }


_WORD_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)  # noqa: RUF001


def _normalize_ocr_text(text: str) -> str:
    # Убираем служебную разметку, оставляем чистые слова в нижнем регистре для сравнения дрейфа OCR.
    clean = re.sub(r"<[^>]+>", " ", text)
    clean = re.sub(r"[#*`_~|]", " ", clean)
    return " ".join(_WORD_RE.findall(clean.lower()))


def ocr_text_agreement(reference_md: str, candidate_md: str) -> dict[str, float]:
    """Сравнить два OCR-ответа: символьная близость (1 - drift) и пересечение троек слов."""
    a = _normalize_ocr_text(reference_md)
    b = _normalize_ocr_text(candidate_md)
    if not a and not b:
        return {"char_similarity": 1.0, "drift": 0.0, "trigram_jaccard": 1.0, "len_ratio": 1.0}
    sim = SequenceMatcher(None, a, b, autojunk=False).ratio()
    words_a = a.split()
    words_b = b.split()
    tri_a = {tuple(words_a[i : i + 3]) for i in range(max(0, len(words_a) - 2))}
    tri_b = {tuple(words_b[i : i + 3]) for i in range(max(0, len(words_b) - 2))}
    jacc = len(tri_a & tri_b) / len(tri_a | tri_b) if (tri_a or tri_b) else sim
    len_ratio = len(b) / len(a) if a else 0.0
    return {
        "char_similarity": round(sim, 4),
        "drift": round(1.0 - sim, 4),
        "trigram_jaccard": round(jacc, 4),
        "len_ratio": round(len_ratio, 4),
    }


def summarize_class_counts(predictions_by_id: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for regs in predictions_by_id.values():
        for reg in regs:
            counts[str(reg.get("type"))] += 1
    return dict(sorted(counts.items()))
