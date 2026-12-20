"""CLI исследовательского стенда research/deepseek_layout.

Команды:
- ``probe``       — Эксперимент 0: GET /models, баланс, замер токенов/цены/байтов/латентности.
- ``tiling-exp``  — Эксперимент 1 на 12 пилотных кадрах (тайлинг, разрешение, цвет vs ч/б, thinking).
- ``mode-exp``    — Эксперимент 2 на 12 пилотных кадрах (Separate Layout vs Combined OCR+Layout vs OCR-only).
- ``run-full``    — Эксперимент 3: прогон выбранной конфигурации на всех 50 кадрах + оверлеи и сводные листы.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image
from research.deepseek_layout.cache import RequestCache
from research.deepseek_layout.client import DEFAULT_MODEL, BudgetGuard, DeepSeekClient, DeepSeekError, load_api_key
from research.deepseek_layout.evaluate import evaluate_predictions, ocr_text_agreement, summarize_class_counts
from research.deepseek_layout.runner import RunConfig, build_payload, run_batch
from research.deepseek_layout.tiling import (
    DEFAULT_LAYOUT_TARGET_DPI,
    DEFAULT_MAX_DOWNSCALE,
    DEFAULT_MAX_MODEL_TILE,
    DEFAULT_MIN_TAIL_PX,
    DEFAULT_OVERLAP_MM,
    TILE_OVERLAP,
    load_image,
    prepare_tiles,
)
from research.deepseek_layout.visualize import render_overlay, save_overlay_sheet

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
MANIFEST_FILE = DATASET_DIR / "manifest.json"
GT_PILOT_FILE = DATASET_DIR / "gt_pilot.json"
DEFAULT_OUT_ROOT = Path("/mnt/hotstore/scan_processing/deepseek_layout")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _load_manifest(pilot_only: bool = False) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    if pilot_only:
        return [it for it in items if it.get("pilot")]
    return items


def _make_client_and_cache(out_root: Path, max_budget: float) -> tuple[DeepSeekClient, RequestCache, BudgetGuard]:
    api_key = load_api_key()
    budget = BudgetGuard(out_root / "spend.jsonl", max_usd=max_budget)
    client = DeepSeekClient(api_key=api_key, budget=budget)
    cache = RequestCache(out_root / "cache")
    return client, cache, budget


def cmd_probe(args: argparse.Namespace) -> None:
    """Эксперимент 0: модели API, баланс, замер визуальных токенов vs разрешение и RGB vs ч/б."""
    out_root: Path = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    client, _cache, budget = _make_client_and_cache(out_root, args.max_budget)

    report: dict[str, Any] = {}
    with client:
        models = client.list_models()
        model_ids = [m.get("id") for m in models]
        report["models"] = model_ids
        print("Доступные модели API:", model_ids)

        try:
            bal = client.user_balance()
            report["balance"] = bal
            print("Баланс:", json.dumps(bal, ensure_ascii=False))
        except DeepSeekError as err:
            report["balance_error"] = str(err)
            print("Баланс недоступен:", err)

        model_name = args.model
        items = _load_manifest(pilot_only=True)
        # Берём 2 показательных кадра: цветной журнальный (mts_05_img1101_L) и газетный (eg_01_1990_0008).
        probe_ids = ["mts_05_img1101_L", "eg_01_1990_0008"]
        probe_items = [it for it in items if it["id"] in probe_ids]

        rows: list[dict[str, Any]] = []
        resolutions = [1024, 1280, 1600, 2048, 2200]
        for it in probe_items:
            img = load_image(DATASET_DIR / it["image"])
            for res in resolutions:
                for gray in (False, True):
                    tiles = prepare_tiles(img, ncols=1, nrows=1, max_model_tile=res, quality=85, grayscale=gray)
                    payload = build_payload(
                        model=model_name,
                        system='Reply with a compact JSON object: {"ok": true, "has_photo": boolean}.',
                        user="Check if this page contains a photograph. Return JSON only.",
                        tiles=tiles,
                        thinking=False,
                        max_tokens=64,
                        use_json_object=True,
                    )
                    resp = client.chat(payload, budget_tag=f"probe:{it['id']}:{res}:{'gray' if gray else 'rgb'}")
                    rec = {
                        "id": it["id"],
                        "max_side": res,
                        "sent_px": [tiles[0].width, tiles[0].height],
                        "mode": "gray" if gray else "rgb",
                        "jpeg_kb": round(len(tiles[0].data) / 1024.0, 1),
                        "prompt_tokens": resp.prompt_tokens,
                        "cache_hit_tokens": resp.prompt_cache_hit_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "cost_usd_peak": round(resp.cost_usd_peak, 6),
                        "latency_s": round(resp.latency_s, 3),
                        "model_returned": resp.model,
                        "text": resp.text.strip(),
                    }
                    rows.append(rec)
                    print(
                        f"  {rec['id']} | {res:4d}px ({rec['sent_px'][0]}x{rec['sent_px'][1]}) | "
                        f"{rec['mode']:4s} | {rec['jpeg_kb']:6.1f} KB | "
                        f"in={rec['prompt_tokens']:5d} tok | ${rec['cost_usd_peak']:.6f} | {rec['latency_s']:.2f}s"
                    )

        # Отдельный smoke-тест thinking=True на 1 кадре
        img0 = load_image(DATASET_DIR / probe_items[0]["image"])
        t0 = prepare_tiles(img0, ncols=1, nrows=1, max_model_tile=1280, quality=85, grayscale=False)
        payload_think = build_payload(
            model=model_name,
            system='Reply with JSON: {"ok": true, "has_photo": boolean}.',
            user="Does this page have a photograph? Return JSON only.",
            tiles=t0,
            thinking=True,
            max_tokens=1024,
            use_json_object=True,
        )
        resp_think = client.chat(payload_think, budget_tag="probe:thinking_check")
        report["thinking_check"] = {
            "prompt_tokens": resp_think.prompt_tokens,
            "completion_tokens": resp_think.completion_tokens,
            "reasoning_tokens": resp_think.reasoning_tokens,
            "cost_usd_peak": round(resp_think.cost_usd_peak, 6),
            "latency_s": round(resp_think.latency_s, 3),
            "finish_reason": resp_think.finish_reason,
            "text": resp_think.text.strip()[:200],
            "reasoning_preview": resp_think.reasoning_text.strip()[:200],
        }
        print("Thinking check:", json.dumps(report["thinking_check"], ensure_ascii=False))

    report["resolution_color_probe"] = rows
    report["total_spent_usd_peak"] = round(budget.spent_usd, 6)
    out_file = out_root / "exp0_probe.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Сохранено: {out_file} (расход стенда: ${budget.spent_usd:.4f})")


def _summarize_run(results: list[dict[str, Any]], gt_by_id: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
    n = len(results)
    ok = sum(1 for r in results if r["ok"])
    preds_by_id = {r["id"]: r["regions"] for r in results}
    summary: dict[str, Any] = {
        "n": n,
        "ok": ok,
        "valid_rate": round(ok / n, 4) if n else 0.0,
        "total_calls": sum(r["n_calls"] for r in results),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in results),
        "total_cache_hit_tokens": sum(r["prompt_cache_hit_tokens"] for r in results),
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in results),
        "total_cost_usd_peak": round(sum(r["cost_usd_peak"] for r in results), 6),
        "avg_cost_per_page_peak": round(sum(r["cost_usd_peak"] for r in results) / n, 6) if n else 0.0,
        "avg_latency_s": round(sum(r["latency_s"] for r in results) / n, 3) if n else 0.0,
        "avg_jpeg_kb": round(sum(r["jpeg_bytes"] for r in results) / (1024.0 * n), 1) if n else 0.0,
        "class_counts": summarize_class_counts(preds_by_id),
    }
    if gt_by_id:
        summary["eval"] = evaluate_predictions(preds_by_id, gt_by_id)
    return summary


def cmd_tiling_exp(args: argparse.Namespace) -> None:
    """Эксперимент 1 на 12 пилотных кадрах: тайлинг, разрешение, цвет vs ч/б, thinking."""
    out_root: Path = args.out_root
    out_dir = out_root / "exp1_tiling"
    out_dir.mkdir(parents=True, exist_ok=True)

    items = _load_manifest(pilot_only=True)
    gt_by_id = json.loads(GT_PILOT_FILE.read_text(encoding="utf-8"))
    client, cache, budget = _make_client_and_cache(out_root, args.max_budget)

    configs: list[RunConfig] = [
        RunConfig(
            "t1_1x1_1280_rgb", "layout", "1x1", max_model_tile=1280, grayscale=False, thinking=False, model=args.model
        ),
        RunConfig(
            "t1_1x1_1600_rgb", "layout", "1x1", max_model_tile=1600, grayscale=False, thinking=False, model=args.model
        ),
        RunConfig(
            "t1_1x1_2200_rgb", "layout", "1x1", max_model_tile=2200, grayscale=False, thinking=False, model=args.model
        ),
        RunConfig(
            "t1_1x1_1600_gray", "layout", "1x1", max_model_tile=1600, grayscale=True, thinking=False, model=args.model
        ),
        RunConfig(
            "t1_1x1_1600_rgb_think",
            "layout",
            "1x1",
            max_model_tile=1600,
            grayscale=False,
            thinking=True,
            max_tokens=8192,
            model=args.model,
        ),
        RunConfig(
            "t2_pertile_1600_rgb",
            "layout",
            "per_tile",
            max_model_tile=1600,
            grayscale=False,
            thinking=False,
            model=args.model,
        ),
        RunConfig(
            "t3_multitile_global_1600",
            "layout",
            "multi_tile_global",
            max_model_tile=1600,
            grayscale=False,
            thinking=False,
            model=args.model,
        ),
        RunConfig(
            "t3_multitile_indexed_1600",
            "layout",
            "multi_tile_indexed",
            max_model_tile=1600,
            grayscale=False,
            thinking=False,
            model=args.model,
        ),
    ]
    if args.only:
        allowed = set(args.only.split(","))
        configs = [c for c in configs if c.name in allowed]

    all_summaries: dict[str, Any] = {}
    with client:
        for cfg in configs:
            print(f"\n=== Запуск {cfg.name} ({len(items)} кадров) ===")
            results = run_batch(items, DATASET_DIR, cfg, client, cache, jobs=args.jobs)
            (out_dir / f"{cfg.name}.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            summary = _summarize_run(results, gt_by_id)
            all_summaries[cfg.name] = summary
            ev = summary["eval"]
            print(
                f"  ok={summary['ok']}/{summary['n']} | "
                f"hazard={ev['hazard_found']}/{ev['hazard_total']} ({ev['hazard_recall']:.1%}) | "
                f"textFP={ev['text_fp_blocks']}/{ev['text_blocks_total']} (area={ev['text_fp_mean_area']:.1%}) | "
                f"objIoU50={ev['objects_recall_iou50']:.1%} objCov50={ev['objects_recall_cov50']:.1%} "
                f"mIoU={ev['objects_mean_iou']:.3f} | "
                f"crisp={ev['crisp_binary_correct']}/{ev['crisp_binary_total']} (F1={ev['crisp_edge_f1']:.2f}) | "
                f"$/page={summary['avg_cost_per_page_peak']:.5f} | "
                f"lat={summary['avg_latency_s']:.1f}s | kb={summary['avg_jpeg_kb']:.0f}"
            )
            if ev["hazard_missed"]:
                print("  missed hazards:", ev["hazard_missed"])

            # Оверлеи для визуальной сверки
            panels = [
                render_overlay(DATASET_DIR / it["image"], res["regions"], title=f"{it['id']} | {cfg.name}")
                for it, res in zip(items, results, strict=True)
            ]
            save_overlay_sheet(panels[:6], out_dir / f"{cfg.name}_sheet1.jpg", cols=3, cell_w=720, cell_h=780)
            save_overlay_sheet(panels[6:], out_dir / f"{cfg.name}_sheet2.jpg", cols=3, cell_w=720, cell_h=780)

    (out_dir / "summary.json").write_text(
        json.dumps(
            {"summaries": all_summaries, "spent_usd_peak": round(budget.spent_usd, 6)}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nГотово (Эксперимент 1). Расход стенда: ${budget.spent_usd:.4f}")  # noqa: RUF001


def cmd_mode_exp(args: argparse.Namespace) -> None:
    """Эксперимент 2 на 12 пилотных кадрах: Separate Layout vs Combined OCR+Layout vs OCR-only."""
    out_root: Path = args.out_root
    out_dir = out_root / "exp2_modes"
    out_dir.mkdir(parents=True, exist_ok=True)

    items = _load_manifest(pilot_only=True)
    gt_by_id = json.loads(GT_PILOT_FILE.read_text(encoding="utf-8"))
    client, cache, budget = _make_client_and_cache(out_root, args.max_budget)

    tile_size = args.tile_size
    configs: list[RunConfig] = [
        # Контрольный чистый OCR (на OCR-тайлинге 1x2 / 2x2)
        RunConfig(
            "m0_ocr_only",
            "ocr_only",
            "multi_tile_global",
            max_model_tile=tile_size,
            grayscale=False,
            thinking=False,
            max_tokens=10000,
            model=args.model,
        ),
        # Отдельный разбор структуры v2: 1x1
        RunConfig(
            "m1a_layout_v2_1x1",
            "layout",
            "1x1",
            max_model_tile=tile_size,
            grayscale=False,
            thinking=False,
            max_tokens=4096,
            model=args.model,
        ),
        # Отдельный разбор структуры v2: адаптивный per-tile (mts_page 1x1, mts_spread 2x1, eg_page 1x2, eg_spread 2x2)
        RunConfig(
            "m1b_layout_v2_adaptive",
            "layout",
            "adaptive_pertile",
            max_model_tile=tile_size,
            grayscale=False,
            thinking=False,
            max_tokens=4096,
            model=args.model,
        ),
        # Отдельный разбор структуры v2: плотный per-tile (1x2 / 2x2)
        RunConfig(
            "m1c_layout_v2_pertile",
            "layout",
            "per_tile",
            max_model_tile=tile_size,
            grayscale=False,
            thinking=False,
            max_tokens=4096,
            model=args.model,
        ),
        # Совмещённый OCR+Layout на 1x1 (regions сначала)
        RunConfig(
            "m2_combined_1x1_reg_first",
            "combined",
            "1x1",
            max_model_tile=tile_size,
            grayscale=False,
            thinking=False,
            max_tokens=12000,
            regions_first=True,
            model=args.model,
        ),
        # Совмещённый OCR+Layout на 1x1 (regions после текста)
        RunConfig(
            "m3_combined_1x1_reg_last",
            "combined",
            "1x1",
            max_model_tile=tile_size,
            grayscale=False,
            thinking=False,
            max_tokens=12000,
            regions_first=False,
            model=args.model,
        ),
        # Совмещённый OCR+Layout на OCR-тайлинге (multi_tile_indexed, regions сначала)
        RunConfig(
            "m4_combined_tiles_indexed",
            "combined",
            "multi_tile_indexed",
            max_model_tile=tile_size,
            grayscale=False,
            thinking=False,
            max_tokens=12000,
            regions_first=True,
            model=args.model,
        ),
    ]
    if args.only:
        allowed = set(args.only.split(","))
        configs = [c for c in configs if c.name in allowed]

    runs: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    with client:
        for cfg in configs:
            print(f"\n=== Запуск {cfg.name} ({len(items)} кадров) ===")
            results = run_batch(items, DATASET_DIR, cfg, client, cache, jobs=args.jobs)
            runs[cfg.name] = results
            (out_dir / f"{cfg.name}.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            summary = _summarize_run(results, gt_by_id if cfg.mode != "ocr_only" else None)
            summaries[cfg.name] = summary
            if "eval" in summary:
                ev = summary["eval"]
                print(
                    f"  ok={summary['ok']}/{summary['n']} | "
                    f"hazard={ev['hazard_found']}/{ev['hazard_total']} ({ev['hazard_recall']:.1%}) | "
                    f"objIoU50={ev['objects_recall_iou50']:.1%} mIoU={ev['objects_mean_iou']:.3f} | "
                    f"crisp={ev['crisp_binary_correct']}/{ev['crisp_binary_total']} | "
                    f"$/page={summary['avg_cost_per_page_peak']:.5f} | lat={summary['avg_latency_s']:.1f}s"
                )
            else:
                print(
                    f"  ok={summary['ok']}/{summary['n']} | "
                    f"$/page={summary['avg_cost_per_page_peak']:.5f} | lat={summary['avg_latency_s']:.1f}s"
                )

    # Сохраняем оверлеи всех конфигураций с regions
    for name, results in runs.items():
        if name == "m0_ocr_only":
            continue
        panels = [
            render_overlay(DATASET_DIR / it["image"], res["regions"], title=f"{it['id']} | {name}")
            for it, res in zip(items, results, strict=True)
        ]
        save_overlay_sheet(panels[:6], out_dir / f"{name}_sheet1.jpg", cols=3, cell_w=720, cell_h=780)
        save_overlay_sheet(panels[6:], out_dir / f"{name}_sheet2.jpg", cols=3, cell_w=720, cell_h=780)

    # Сравнение дрейфа OCR против m0_ocr_only
    if "m0_ocr_only" in runs:
        ref_by_id = {r["id"]: (r.get("content_markdown") or "") for r in runs["m0_ocr_only"] if r["ok"]}
        for name, results in runs.items():
            if name == "m0_ocr_only" or name.startswith("m1"):
                continue
            drifts: list[dict[str, Any]] = []
            for r in results:
                if r["id"] in ref_by_id and r["ok"] and r.get("content_markdown"):
                    ag = ocr_text_agreement(ref_by_id[r["id"]], r["content_markdown"])
                    drifts.append({"id": r["id"], **ag})
            if drifts:
                mean_drift = sum(d["drift"] for d in drifts) / len(drifts)
                mean_jacc = sum(d["trigram_jaccard"] for d in drifts) / len(drifts)
                summaries[name]["ocr_vs_ref"] = {
                    "n_compared": len(drifts),
                    "mean_drift": round(mean_drift, 4),
                    "mean_trigram_jaccard": round(mean_jacc, 4),
                    "per_page": drifts,
                }
                print(
                    f"  OCR drift [{name} vs m0_ocr_only]: drift={mean_drift:.2%}, "
                    f"trigram_jaccard={mean_jacc:.3f} (n={len(drifts)})"
                )

    (out_dir / "summary.json").write_text(
        json.dumps({"summaries": summaries, "spent_usd_peak": round(budget.spent_usd, 6)}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"\nГотово (Эксперимент 2). Расход стенда: ${budget.spent_usd:.4f}")  # noqa: RUF001


def cmd_run_full(args: argparse.Namespace) -> None:
    """Эксперимент 3: прогон выбранной конфигурации на всех 50 кадрах + оверлеи."""
    out_root: Path = args.out_root
    out_dir = out_root / f"exp3_full_{args.run_name}"
    overlays_dir = out_dir / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    items = _load_manifest(pilot_only=False)
    gt_by_id = json.loads(GT_PILOT_FILE.read_text(encoding="utf-8"))
    client, cache, budget = _make_client_and_cache(out_root, args.max_budget)

    cfg = RunConfig(
        name=args.run_name,
        mode="layout",
        tiling_strategy=args.tiling,
        max_model_tile=args.tile_size,
        max_downscale=args.max_downscale,
        max_src_tile_px=args.max_src_tile_px,
        overlap=args.overlap,
        target_dpi=args.target_dpi,
        overlap_mm=args.overlap_mm,
        min_tail_px=args.min_tail_px,
        with_pixel_grid=args.pixel_grid,
        with_quad=args.quad,
        grayscale=args.grayscale,
        thinking=args.thinking,
        max_tokens=8192 if args.thinking else 4096,
        model=args.model,
    )

    with client:
        results = run_batch(items, DATASET_DIR, cfg, client, cache, jobs=args.jobs)

    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Метрики общие + на пилотном GT + разбивка по layout_kind
    summary = _summarize_run(results, gt_by_id)
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for it, res in zip(items, results, strict=True):
        by_kind.setdefault(it["layout_kind"], []).append(res)
    summary["by_layout_kind"] = {k: _summarize_run(v, None) for k, v in by_kind.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Сохраняем оверлеи всех 50 кадров и сводные контактные листы (по 6 кадров на лист)
    panels: list[Image.Image] = []
    for it, res in zip(items, results, strict=True):
        ov = render_overlay(
            DATASET_DIR / it["image"],
            res["regions"],
            title=f"{it['id']} [{it['layout_kind']}] ({len(res['regions'])} reg)",
            max_long_side=1200,
        )
        ov.save(overlays_dir / f"{it['id']}.jpg", format="JPEG", quality=86)
        panels.append(ov)

    for idx in range(0, len(panels), 6):
        save_overlay_sheet(
            panels[idx : idx + 6],
            out_dir / f"sheet_{idx // 6 + 1:02d}.jpg",
            cols=3,
            cell_w=740,
            cell_h=780,
        )

    ev = summary["eval"]
    print(
        f"Полный прогон {cfg.name} (50 кадров): ok={summary['ok']}/{summary['n']} | "
        f"pilot hazard={ev['hazard_found']}/{ev['hazard_total']} ({ev['hazard_recall']:.1%}) | "
        f"objIoU50={ev['objects_recall_iou50']:.1%} | crisp={ev['crisp_binary_correct']}/{ev['crisp_binary_total']} | "
        f"total_cost=${summary['total_cost_usd_peak']:.4f} | расход стенда=${budget.spent_usd:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Стенд research/deepseek_layout")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-budget", type=float, default=5.0)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe", help="Эксперимент 0: API, модели, разрешение, цвет vs grayscale")
    p1 = sub.add_parser("tiling-exp", help="Эксперимент 1: тайлинг, разрешение, цвет vs grayscale, thinking")
    p1.add_argument("--jobs", type=int, default=4)
    p1.add_argument("--only", default="", help="Через запятую имена конфигураций для выборочного запуска")

    p2 = sub.add_parser("mode-exp", help="Эксперимент 2: Separate vs Combined OCR+Layout vs OCR-only")
    p2.add_argument("--jobs", type=int, default=4)
    p2.add_argument("--tile-size", type=int, default=1600)
    p2.add_argument("--only", default="")

    p3 = sub.add_parser("run-full", help="Эксперимент 3: прогон на всех 50 кадрах")
    p3.add_argument("--run-name", required=True)
    p3.add_argument(
        "--tiling",
        choices=("1x1", "per_tile", "dpi_auto", "adaptive_pertile", "multi_tile_global", "multi_tile_indexed"),
        default="dpi_auto",
    )
    p3.add_argument("--tile-size", type=int, default=DEFAULT_MAX_MODEL_TILE)
    p3.add_argument("--target-dpi", type=float, default=DEFAULT_LAYOUT_TARGET_DPI)
    p3.add_argument("--overlap-mm", type=float, default=DEFAULT_OVERLAP_MM)
    p3.add_argument("--min-tail-px", type=int, default=DEFAULT_MIN_TAIL_PX)
    p3.add_argument("--pixel-grid", action="store_true")
    p3.add_argument("--quad", action="store_true")
    p3.add_argument("--max-downscale", type=float, default=DEFAULT_MAX_DOWNSCALE)
    p3.add_argument("--max-src-tile-px", type=int, default=None)
    p3.add_argument("--overlap", type=float, default=TILE_OVERLAP)
    p3.add_argument("--grayscale", action="store_true")
    p3.add_argument("--thinking", action="store_true")
    p3.add_argument("--jobs", type=int, default=4)

    args = parser.parse_args()
    if args.cmd == "probe":
        cmd_probe(args)
    elif args.cmd == "tiling-exp":
        cmd_tiling_exp(args)
    elif args.cmd == "mode-exp":
        cmd_mode_exp(args)
    elif args.cmd == "run-full":
        cmd_run_full(args)


if __name__ == "__main__":
    main()
