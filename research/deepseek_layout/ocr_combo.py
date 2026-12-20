"""Совмещать ли разбор структуры с OCR: три режима на одинаковых тайлах, один тайл — один запрос.

Прошлое сравнение было нечестным: OCR шёл на целом кадре, совмещённый режим — на всех тайлах в одном запросе, а эталоном
текста служил ответ самой модели. Здесь тайлы, плотность и формат ответа одинаковы, а эталон — шесть фрагментов,
вычитанных по картинке (``dataset/ocr_fragments.json``).
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import statistics
from typing import Any
import unicodedata

from research.deepseek_layout.cache import RequestCache
from research.deepseek_layout.client import DeepSeekClient
from research.deepseek_layout.ink_marks_exp import (
    COARSE_DPI,
    DATASET_DIR,
    GT_INK_FILE,
    HAZARD_TYPES,
    ask_model,
    load_frame,
    manifest,
    read_json,
    regions_zone,
    score_zone,
    write_json,
)
from research.deepseek_layout.prompts import combined_prompts, layout_prompts, ocr_only_prompts
from research.deepseek_layout.schema import LayoutResult, parse_layout_response
from research.deepseek_layout.tiling import (
    DpiTilingPolicy,
    merge_tile_regions,
    prepare_tiles_by_dpi,
    project_box_to_page,
)

MODES = ("layout", "ocr_only", "combined")
MAX_TOKENS = 12_000
# «ё» и «е» в печати чередуются свободно, ошибкой чтения это не считаем.
YO = {0x0451: 0x0435, 0x0401: 0x0415}


def normalize_text(text: str) -> str:
    """Убрать разметку и различия набора, которые не являются ошибками чтения."""
    text = unicodedata.normalize("NFKC", text).replace("\u2044", "/").translate(YO)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[*_#`\\]", "", text)
    text = re.sub(r"[«»“”„\"]", '"', text)
    text = re.sub(r"\s*[\u2014\u2013-]\s*", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def fragment_errors(fragment: str, page: str) -> int:
    """Наименьшее число правок, за которое фрагмент получается из какой-либо подстроки страницы."""
    previous = [0] * (len(page) + 1)
    for row, letter in enumerate(fragment, start=1):
        current = [row]
        for column, other in enumerate(page, start=1):
            substitution = previous[column - 1] + (letter != other)
            current.append(min(substitution, previous[column] + 1, current[column - 1] + 1))
        previous = current
    return min(previous)


def run_mode(item_id: str, mode: str, repeat: int, client: DeepSeekClient, cache: RequestCache) -> dict[str, Any]:
    """Один кадр в одном режиме: текст, области, цена."""
    frame = load_frame(item_id)
    item, image = frame.item, frame.image
    tiles, plan = prepare_tiles_by_dpi(
        image, src_dpi=frame.page.dpi / frame.page.scale, policy=DpiTilingPolicy(target_dpi=float(COARSE_DPI))
    )
    publication, kind = str(item.get("publication") or ""), str(item["layout_kind"])
    if mode == "layout":
        system, user = layout_prompts(publication=publication, layout_kind=kind)
    elif mode == "combined":
        system, user = combined_prompts(publication=publication, layout_kind=kind)
    else:
        system, user = ocr_only_prompts(publication=publication)

    def parse(text: str) -> LayoutResult:
        return parse_layout_response(text, expect_regions=mode != "ocr_only", expect_ocr=mode != "layout")

    texts: list[str] = []
    regions: list[dict[str, Any]] = []
    cost, failed = 0.0, 0
    for tile in tiles:
        result, price = ask_model(
            client,
            cache,
            item_id=item_id,
            tag=f"exp7_{mode}.r{repeat}.t{tile.box.index}",
            system=system,
            user=user,
            tiles=[tile],
            parse=parse,
            max_tokens=MAX_TOKENS,
        )
        cost += price
        if result is None:
            failed += 1
            continue
        texts.append(result.content_markdown or "")
        for region in result.regions:
            placed = region.to_dict()
            x0, y0, x1, y1 = region.bbox
            placed["bbox"] = list(project_box_to_page((x0, y0, x1, y1), tile.box, image.width, image.height))
            regions.append(placed)
    return {
        "id": item_id,
        "mode": mode,
        "grid": [plan.ncols, plan.nrows],
        "cost": cost,
        "failed": failed,
        "text": "\n".join(texts),
        "regions": merge_tile_regions(regions),
    }


def _row(records: Sequence[dict[str, Any]], mode: str) -> dict[str, float]:
    fragments: dict[str, list[str]] = read_json(DATASET_DIR / "ocr_fragments.json")
    scored = set(read_json(GT_INK_FILE))
    row = {
        "cost": statistics.mean(r["cost"] for r in records),
        "failed": float(sum(r["failed"] for r in records)),
    }
    if mode != "layout":
        errors = letters = 0
        for record in records:
            page = normalize_text(record["text"])
            for fragment in fragments.get(record["id"], []):
                expected = normalize_text(fragment)
                errors += min(len(expected), fragment_errors(expected, page))
                letters += len(expected)
        row["cer"] = errors / letters
        row["letters"] = statistics.mean(len(normalize_text(r["text"])) for r in records)
    if mode != "ocr_only":
        scores = [score_zone(r["id"], regions_zone(r["id"], r["regions"])) for r in records if r["id"] in scored]
        coverage = [value for score in scores for value in score["coverage"]]
        row["coverage"] = statistics.mean(coverage)
        row["found"] = sum(value >= 0.5 for value in coverage) / len(coverage)
        row["regions"] = statistics.mean(len(r["regions"]) for r in records)
        row["hazards"] = statistics.mean(sum(x["type"] in HAZARD_TYPES for x in r["regions"]) for r in records)
    return row


def run_ocr(out_dir: Path, repeats: int, jobs: int, client: DeepSeekClient, cache: RequestCache) -> None:
    """Сравнить режимы на 12 пилотных кадрах."""
    ids = [i for i, item in manifest().items() if item.get("pilot")]
    for item_id in ids:
        load_frame(item_id)
    table: dict[str, list[dict[str, float]]] = {mode: [] for mode in MODES}
    for repeat in range(1, repeats + 1):
        pairs = [(i, mode) for mode in MODES for i in ids]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            records = list(pool.map(lambda p, r=repeat: run_mode(p[0], p[1], r, client, cache), pairs))
        write_json(out_dir / f"ocr_combo.r{repeat}.json", records)
        for mode in MODES:
            row = _row([r for r in records if r["mode"] == mode], mode)
            table[mode].append(row)
            print(f"r{repeat} {mode:9s}", {key: round(value, 4) for key, value in row.items()}, flush=True)
    write_json(out_dir / "ocr_combo_summary.json", table)
