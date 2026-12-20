"""Эксперимент 7: геометрия от краски, класс от модели; мера по краске и честные повторы.

Подкоманды:

- ``gt``       — построить ``dataset/gt_wordart_ink.json`` по контурам ``gt_wordart_8.json`` и листы для просмотра;
- ``rescore``  — пересчитать Exp 4–6 мерой по краске (без запросов к API);
- ``ablation`` — вклад каждой причины недобора в зум-уточнении (по одному изменению к ``a4``);
- ``heldout``  — сравнение со старым детектором на отложенных страницах старого стенда;
- ``ocr``      — структура и OCR порознь и вместе, один тайл — один запрос;
- ``overlays`` — оверлеи по сохранённому прогону ``marks`` и доля снятых строк;
- ``marks``    — новый алгоритм ``a5_ink_marks`` на выбранных кадрах.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
import json
import logging
from pathlib import Path
import statistics
from typing import Any

import numpy as np
from PIL import Image
from research.deepseek_layout.cache import CacheVerdict, RequestCache, request_key
from research.deepseek_layout.client import DEFAULT_MODEL, BudgetGuard, DeepSeekClient, DeepSeekError, load_api_key
from research.deepseek_layout.ink_lines import BoolArray, InkPage, analyse_page
from research.deepseek_layout.ink_metrics import ink_coverage, lines_cut, pack_mask, phrase_ink, rasterize, unpack_mask
from research.deepseek_layout.marks import marked_crops, parse_marks
from research.deepseek_layout.prompts import marks_classify_system_prompt
from research.deepseek_layout.runner import RunConfig, build_payload, run_batch
from research.deepseek_layout.schema import ParseError, evaluate_verdict
from research.deepseek_layout.support_audit import SupportAudit, audit_supports, format_audit
from research.deepseek_layout.support_veto import LineClass, LineStatus, VetoResult, build_veto, lines_to_ask
from research.deepseek_layout.tiling import PAPER_SIZES_MM, PreparedTile, load_image, resolve_src_dpi

DATASET_DIR = Path(__file__).parent / "dataset"
OUT_ROOT = Path("/mnt/hotstore/scan_processing/deepseek_layout")
GT_INK_FILE = DATASET_DIR / "gt_wordart_ink.json"
MAX_BUDGET_USD = 5.0
COARSE_DPI = 175
HAZARD_TYPES = ("word_art", "non_orthogonal_line")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    """Кадр датасета: паспорт, картинка и разбор краски."""

    item: dict[str, Any]
    image: Image.Image
    page: InkPage


def read_json(path: Path) -> Any:
    """Прочитать JSON в UTF-8."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any, *, indent: int | None = 2) -> None:
    """Записать JSON в UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


@lru_cache(maxsize=1)
def manifest() -> dict[str, dict[str, Any]]:
    """Паспорта кадров по идентификатору."""
    return {item["id"]: item for item in read_json(DATASET_DIR / "manifest.json")}


@lru_cache(maxsize=64)
def load_frame(item_id: str) -> Frame:
    """Загрузить кадр датасета и разобрать краску."""
    return analyse_item(manifest()[item_id])


def analyse_item(item: dict[str, Any]) -> Frame:
    """Загрузить картинку по паспорту и разобрать краску (абсолютный ``image`` берётся как есть)."""
    image = load_image(DATASET_DIR / item["image"])
    raw = item.get("dpi")
    known = float(raw) if isinstance(raw, (int, float)) and raw >= 72 else None
    size_mm = None if known else PAPER_SIZES_MM[str(item["layout_kind"])]
    return Frame(item, image, analyse_page(image, resolve_src_dpi(image, src_dpi=known, page_size_mm=size_mm)))


def gt_phrases(item_id: str) -> list[BoolArray]:
    """Маски краски эталонных надписей кадра."""
    entry = read_json(GT_INK_FILE)[item_id]
    page = load_frame(item_id).page
    width, height = entry["size"]
    if (width, height) != page.size:
        raise ValueError(f"{item_id}: эталон снят на {width}x{height}, рабочая копия {page.size} — перестройте `gt`")
    return [unpack_mask(phrase["ink"], (height, width)) for phrase in entry["phrases"]]


def cmd_gt(out_dir: Path) -> None:
    """Построить эталон по краске и листы: краска каждой надписи своим цветом поверх скана."""
    contours = read_json(DATASET_DIR / "gt_wordart_8.json")
    palette = [
        (220, 0, 0),
        (0, 90, 220),
        (0, 140, 0),
        (200, 0, 200),
        (230, 120, 0),
        (0, 150, 150),
        (120, 60, 0),
        (90, 90, 200),
    ]
    result: dict[str, Any] = {}
    for item_id, entry in contours.items():
        frame = load_frame(item_id)
        masks = [phrase_ink(frame.page, phrase, entry["honest_text"]) for phrase in entry["word_art"]]
        result[item_id] = {
            "size": list(frame.page.size),
            "phrases": [
                {
                    "label": phrase["label"],
                    "subtype": phrase["subtype"],
                    "ink_px": int(mask.sum()),
                    "ink": pack_mask(mask),
                }
                for phrase, mask in zip(entry["word_art"], masks, strict=True)
            ],
        }
        sheet = np.array(frame.image.resize(frame.page.size, Image.Resampling.LANCZOS))
        sheet = (0.45 * sheet + 0.55 * 255).astype(np.uint8)
        for number, mask in enumerate(masks):
            sheet[mask] = palette[number % len(palette)]
        (out_dir / "gt_ink").mkdir(parents=True, exist_ok=True)
        Image.fromarray(sheet).save(out_dir / "gt_ink" / f"{item_id}.jpg", quality=88)
    write_json(GT_INK_FILE, result, indent=1)
    print(f"{GT_INK_FILE}: {sum(len(v['phrases']) for v in result.values())} надписей; листы в {out_dir / 'gt_ink'}")


def score_zone(item_id: str, zone: BoolArray) -> dict[str, Any]:
    """Меры одной запретной зоны: покрытие краски по фразам и снятые честные строки."""
    page = load_frame(item_id).page
    phrases = gt_phrases(item_id)
    hazard = np.logical_or.reduce(phrases)
    cut, total = lines_cut(page, zone, np.asarray(hazard, dtype=np.bool_))
    return {"coverage": [round(v, 3) for v in ink_coverage(phrases, zone)], "cut": cut, "lines": total}


def total_row(scores: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Свести кадры: среднее и худшее покрытие, доля фраз ≥ 0.9, доля снятых честных строк."""
    coverage = [value for score in scores for value in score["coverage"]]
    return {
        "cov_mean": sum(coverage) / len(coverage),
        "cov_min": min(coverage),
        "cov90": sum(value >= 0.9 for value in coverage) / len(coverage),
        "cut_rate": sum(s["cut"] for s in scores) / max(1, sum(s["lines"] for s in scores)),
    }


def format_row(name: str, rows: Sequence[Mapping[str, float]], cost: float | None = None) -> str:
    """Строка таблицы: среднее и разброс по повторам."""

    def cell(key: str) -> str:
        values = [row[key] for row in rows]
        spread = f"±{(max(values) - min(values)) / 2:.1%}" if len(values) > 1 else ""
        return f"{statistics.mean(values):6.1%}{spread}"

    money = f" | ${cost:.5f}/стр" if cost is not None else ""
    return (
        f"{name:34s} | краска {cell('cov_mean')} | худшая {cell('cov_min')} | фраз ≥90% {cell('cov90')} "
        f"| честных снято {cell('cut_rate')}{money}"
    )


def regions_zone(item_id: str, regions: Sequence[Mapping[str, Any]], *, use_quad: bool = True) -> BoolArray:
    """Зона из сырых ответов модели, как её понимали Exp 4–6."""
    chosen = [r for r in regions if r["type"] in HAZARD_TYPES]
    return rasterize(chosen, load_frame(item_id).page.size, use_quad=use_quad)


def cmd_rescore(out_dir: Path) -> None:
    """Пересчитать Exp 6 мерой по краске: отдельно ``quad`` и отдельно ``bbox``."""
    ids = list(read_json(GT_INK_FILE))
    table: dict[str, Any] = {}
    for algo in ("a1_plain", "a2_grid_quad", "a3_wordart_quad_only", "a4_zoom_refine"):
        for dpi in (125, 150, 175):
            records = {r["id"]: r for r in read_json(OUT_ROOT / "exp6_dpi_algos" / f"results_{algo}_dpi{dpi}.json")}
            for use_quad in (True, False):
                if algo == "a1_plain" and use_quad:
                    continue
                name = f"{algo}_dpi{dpi}_{'quad' if use_quad else 'bbox'}"
                row = total_row([score_zone(i, regions_zone(i, records[i]["regions"], use_quad=use_quad)) for i in ids])
                table[name] = row
                print(format_row(name, [row]))
    write_json(out_dir / "rescore_exp6.json", table)


def ask_model(
    client: DeepSeekClient,
    cache: RequestCache,
    *,
    item_id: str,
    tag: str,
    system: str,
    user: str,
    tiles: list[PreparedTile],
    parse: Callable[[str], Any],
    max_tokens: int = 4096,
    effort: str | None = None,
) -> tuple[Any, float]:
    """Запрос с кэшем: разобранный ответ (``None``, если обе попытки не разобрались) и цена.

    ``effort`` включает рассуждения с заданной силой. Номер повтора кладётся в ``tag``: папка кэша зависит от него.
    """
    cost = 0.0
    for use_json in (True, False):
        payload = build_payload(
            model=DEFAULT_MODEL,
            system=system,
            user=user,
            tiles=tiles,
            thinking=effort is not None,
            max_tokens=max_tokens,
            use_json_object=use_json,
        )
        if effort is not None:
            payload["reasoning_effort"] = effort
        mode = f"{tag}.{'json' if use_json else 'none'}"
        entry = cache.entry_dir(item_id, mode, request_key(payload))
        cached = cache.lookup(entry)
        if cached is not None:
            response = cached.response
        else:
            try:
                response = client.chat(payload, budget_tag=f"{item_id}:{mode}")
            except DeepSeekError as error:
                cache.record_error(entry, str(error), error.body)
                raise
            cache.store(
                entry, {"item_id": item_id, "tag": mode}, payload, response, evaluate_verdict(response, use_json)
            )
        cost += response.cost_usd_peak
        if evaluate_verdict(response, use_json) is not CacheVerdict.OK:
            continue
        try:
            return parse(response.text), cost
        except ParseError as error:
            logger.warning("%s %s: %s", item_id, mode, error)
    return None, cost


def coarse_regions(
    items: Sequence[dict[str, Any]],
    repeat: int,
    client: DeepSeekClient,
    cache: RequestCache,
    jobs: int,
    dpi: int = COARSE_DPI,
) -> dict[str, dict[str, Any]]:
    """Грубый проход: страница по DPI-тайлам без сетки, только ``bbox`` в 0..1000."""
    config = RunConfig(
        name=f"exp7_coarse_dpi{dpi}.r{repeat}",
        mode="layout",
        tiling_strategy="dpi_auto",
        target_dpi=float(dpi),
    )
    return {r["id"]: r for r in run_batch(list(items), DATASET_DIR, config, client, cache, jobs=jobs)}


@dataclass(frozen=True)
class MarksRun:
    """Итог ``a5_ink_marks`` на кадре."""

    item_id: str
    regions: list[dict[str, Any]]
    answers: dict[int, LineClass]
    asked: int
    veto: VetoResult
    cost: float
    failed: int


def run_marks(
    frame: Frame,
    item_id: str,
    coarse: Mapping[str, Any],
    repeat: int,
    client: DeepSeekClient,
    cache: RequestCache,
) -> MarksRun:
    """Спросить классы пронумерованных строк и собрать запретную зону."""
    regions = list(coarse["regions"])
    asked = lines_to_ask(frame.page, regions)
    answers: dict[int, LineClass] = {}
    cost, failed = float(coarse["cost_usd_peak"]), 0
    for crop in marked_crops(frame.image, frame.page, asked):
        result, price = ask_model(
            client,
            cache,
            item_id=item_id,
            tag=f"exp7_marks.r{repeat}.c{crop.tile.box.index}",
            system=marks_classify_system_prompt(
                line_count=len(crop.numbers), publication=str(frame.item.get("publication") or "")
            ),
            user=f"Classify all {len(crop.numbers)} numbered lines. Return JSON only.",
            tiles=[crop.tile],
            parse=partial(parse_marks, crop=crop),
        )
        cost += price
        if result is None:
            failed += 1
        else:
            answers.update(result)
    return MarksRun(item_id, regions, answers, len(asked), build_veto(frame.page, regions, answers), cost, failed)


def cmd_marks(
    out_dir: Path,
    ids: Sequence[str],
    repeats: int,
    jobs: int,
    client: DeepSeekClient,
    cache: RequestCache,
    dpi: int = COARSE_DPI,
) -> None:
    """Прогнать ``a5_ink_marks`` и сохранить решения по строкам; ``dpi`` — плотность грубого прохода."""
    scored = set(read_json(GT_INK_FILE))
    suffix = "" if dpi == COARSE_DPI else f"_dpi{dpi}"
    rows: list[dict[str, float]] = []
    coarse_rows: list[dict[str, float]] = []
    costs: list[float] = []
    for repeat in range(1, repeats + 1):
        coarse = coarse_regions([manifest()[i] for i in ids], repeat, client, cache, jobs, dpi)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            runs = list(
                pool.map(lambda i, c=coarse, r=repeat: run_marks(load_frame(i), i, c[i], r, client, cache), ids)
            )
        scores = []
        audits: dict[str, SupportAudit] = {}
        for run in runs:
            audit = audit_supports(load_frame(run.item_id).page, run.veto.decisions, run.regions)
            audits[run.item_id] = audit
            counts = {s.value: sum(d.status is s for d in run.veto.decisions.values()) for s in LineStatus}
            score = score_zone(run.item_id, run.veto.mask) if run.item_id in scored else None
            if score:
                scores.append(score)
            costs.append(run.cost)
            print(f"  r{repeat} {run.item_id:20s} спрошено {run.asked:3d} сбоев {run.failed} {counts} {score or ''}")
            write_json(
                out_dir / f"marks{suffix}" / f"{run.item_id}.r{repeat}.json",
                {
                    "regions": run.regions,
                    "cost_usd_peak": run.cost,
                    "failed": run.failed,
                    "lines": [
                        {
                            "index": line.index,
                            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in line.polygon],
                            "angle": round(line.angle_deg, 1),
                            "slant": round(run.veto.decisions[line.index].slant, 1),
                            "status": run.veto.decisions[line.index].status.value,
                            "reason": run.veto.decisions[line.index].reason,
                            "answer": run.answers[line.index].value if line.index in run.answers else None,
                        }
                        for line in load_frame(run.item_id).page.lines
                    ],
                    "score": score,
                    "audit": asdict(audit),
                },
                indent=None,
            )
        for name, prefix in (("МТС", "mts"), ("ЭГ", "eg")):  # noqa: RUF001 — кириллица намеренно
            chosen = [audit for item_id, audit in audits.items() if item_id.startswith(prefix)]
            if chosen:
                print(f"  r{repeat} {name}: {format_audit(chosen)}")
        if scores:
            rows.append(total_row(scores))
            coarse_rows.append(
                total_row(
                    [score_zone(r.item_id, regions_zone(r.item_id, r.regions)) for r in runs if r.item_id in scored]
                )
            )
    if rows:
        grids = {run.item_id: coarse[run.item_id]["grid"] for run in runs}
        print(format_row(f"a5_ink_marks dpi{dpi}", rows, statistics.mean(costs)))
        print(format_row(f"  только грубый проход dpi{dpi}", coarse_rows), grids)
        summary = {"rows": rows, "coarse_rows": coarse_rows, "cost_per_page": statistics.mean(costs), "grids": grids}
        write_json(out_dir / f"marks_summary{suffix}.json", summary)


def main() -> None:
    """Точка входа."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("gt", "rescore", "ablation", "marks", "heldout", "ocr", "overlays"))
    parser.add_argument("--ids", default="gt8", help="gt8, all или список идентификаторов через запятую")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=COARSE_DPI)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    out_dir = OUT_ROOT / "exp7_ink_marks"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "gt":
        cmd_gt(out_dir)
        return
    if args.command == "rescore":
        cmd_rescore(out_dir)
        return
    groups = {"gt8": list(read_json(GT_INK_FILE)), "all": list(manifest())}
    ids = groups.get(args.ids) or [i.strip() for i in args.ids.split(",")]
    if args.command == "overlays":
        from research.deepseek_layout.ink_overlays import run_overlays

        counts = run_overlays(ids, out_dir, args.jobs)
        write_json(out_dir / "lines_cut.json", counts)
        controls = [i for i in ids if "clean_control" in manifest()[i]["tags"]]
        for name, chosen in (("все кадры", ids), ("чистые контроли", controls)):
            cut, total = (sum(counts[i][key] for i in chosen) for key in ("cut", "lines"))
            print(f"{name}: строк {total}, задето зоной {cut} ({cut / max(1, total):.2%})")
        print({i: (counts[i]["cut"], counts[i]["lines"]) for i in controls})
        return
    budget = BudgetGuard(OUT_ROOT / "spend.jsonl", max_usd=MAX_BUDGET_USD)
    before = budget.spent_usd
    with DeepSeekClient(load_api_key(), budget=budget) as client:
        cache = RequestCache(OUT_ROOT / "cache")
        if args.command == "ablation":
            # Импорт здесь: абляция сама опирается на общие функции этого модуля.
            from research.deepseek_layout.zoom_ablation import run_ablation

            run_ablation(out_dir, args.repeats, args.jobs, client, cache)
        elif args.command == "heldout":
            from research.deepseek_layout.heldout import run_heldout

            run_heldout(out_dir, args.repeats, args.jobs, client, cache)
        elif args.command == "ocr":
            from research.deepseek_layout.ocr_combo import run_ocr

            run_ocr(out_dir, args.repeats, args.jobs, client, cache)
        else:
            cmd_marks(out_dir, ids, args.repeats, args.jobs, client, cache, args.dpi)
    print(f"потрачено за прогон ${budget.spent_usd - before:.4f}, всего ${budget.spent_usd:.4f} из ${MAX_BUDGET_USD}")


if __name__ == "__main__":
    main()
