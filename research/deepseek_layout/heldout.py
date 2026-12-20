"""Отложенная выборка: страницы старого стенда word art, которых нет в нашем датасете.

Правила ``a5_ink_marks`` настраивались на 50 своих кадрах, поэтому честную оценку дают только чужие страницы. Мера —
как в ``ocr_utils/research/word_art/evaluate.py: support_counts``: доля снятых опорных точек внутри эталонных надписей
(полнота) и вне их (цена). Соперник — ``deepseek-v41-flash_nf`` (тот же DeepSeek без рамок), его ответы уже сохранены.

Эталон старого стенда размечен агентом на глаз: числа годятся для сравнения методов, а не как абсолютная точность.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import statistics
from typing import Any

import cv2
import numpy as np
from research.deepseek_layout.cache import RequestCache
from research.deepseek_layout.client import DeepSeekClient
from research.deepseek_layout.ink_lines import BoolArray, FloatArray
from research.deepseek_layout.ink_marks_exp import (
    DATASET_DIR,
    analyse_item,
    coarse_regions,
    manifest,
    read_json,
    run_marks,
    write_json,
)

OLD_STAND = Path("/mnt/hotstore/scan_processing/word_art")
OLD_DETECTOR = "deepseek-v41-flash_nf"
PAGES_FILE = DATASET_DIR / "heldout_pages.json"
# Надписи старого эталона, которые пользователь велел считать обычными опорами. Сам старый стенд не меняем.
EXCEPTIONS_FILE = DATASET_DIR / "heldout_exceptions.json"
SEED = 20261220
POSITIVE_PAGES = 25
NEGATIVE_PAGES = 15
# Поле вокруг областей старого детектора, мм: ``RULE_ZONE_MARGIN_MM`` старого проекта.
OLD_MARGIN_MM = 1.0


def choose_pages() -> list[str]:
    """Случайные страницы старого стенда (по зерну), кадров которых нет в нашем датасете.

    Список фиксируется в файле до первого прогона и больше не меняется.
    """
    if PAGES_FILE.is_file():
        return [str(name) for name in read_json(PAGES_FILE)["pages"]]
    truth: dict[str, list[dict[str, Any]]] = read_json(OLD_STAND / "gt_pack6.json")
    seen = {"__".join(Path(item["source"]).with_suffix("").parts[-4:]) for item in manifest().values()}
    fresh = sorted(name for name in truth if name.rsplit("__", 1)[0] not in seen)
    with_art = [name for name in fresh if any(r["cls"] != "frame" for r in truth[name])]
    without = [name for name in fresh if not truth[name]]
    rng = random.Random(SEED)
    pages = sorted(rng.sample(with_art, POSITIVE_PAGES)) + sorted(rng.sample(without, NEGATIVE_PAGES))
    write_json(PAGES_FILE, {"seed": SEED, "positive": POSITIVE_PAGES, "negative": NEGATIVE_PAGES, "pages": pages})
    return pages


def apply_exceptions(
    truth: Mapping[str, list[dict[str, Any]]], exceptions: Mapping[str, Mapping[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Убрать из эталона надписи, признанные обычными опорами: их точки становятся честными.

    Raises:
        ValueError: надписи из исключения нет в эталоне этой страницы.
    """
    result = dict(truth)
    for name, entry in exceptions.items():
        plain = set(entry["plain_support"])
        missing = plain - {region["text"] for region in truth.get(name, [])}
        if missing:
            raise ValueError(f"{name}: в эталоне нет надписей {sorted(missing)}")
        result[name] = [region for region in truth[name] if region["text"] not in plain]
    return result


def page_item(name: str) -> dict[str, Any]:
    """Паспорт страницы старого стенда в формате нашего датасета."""
    key, part = name.rsplit("__", 1)
    folder = OLD_STAND / "base" / key
    page = next(p for p in read_json(folder / "meta.json")["pages"] if p["part"] == part)
    kind = "mts_spread" if part == "S" else "mts_page"
    # Короткий идентификатор: он становится именем папки кэша.
    return {"id": f"ho_{name}", "image": str(folder / f"{part}.jpg"), "dpi": page["dpi"], "layout_kind": kind}


def region_mask(regions: Sequence[Mapping[str, Any]], size: tuple[int, int], scale: float, margin: float) -> BoolArray:
    """Маска многоугольников старого стенда в рабочих пикселях с полем ``margin`` (рабочие px)."""
    mask = np.zeros((size[1], size[0]), np.uint8)
    for region in regions:
        points = np.round(np.asarray(region["polygon"], np.float64) * scale).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
    if margin >= 1.0 and regions:
        radius = round(margin)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        mask = np.asarray(cv2.dilate(mask, kernel), dtype=np.uint8)
    return np.asarray(mask > 0, dtype=np.bool_)


def inside(points: FloatArray, mask: BoolArray, scale: float) -> BoolArray:
    """Какие точки (px вырезки) попали в маску рабочей копии."""
    xs = np.clip(np.round(points[:, 0] * scale).astype(np.int64), 0, mask.shape[1] - 1)
    ys = np.clip(np.round(points[:, 1] * scale).astype(np.int64), 0, mask.shape[0] - 1)
    return np.asarray(mask[ys, xs], dtype=np.bool_)


def support_counts(
    supports: Mapping[str, FloatArray], words: BoolArray, frames: BoolArray, zone: BoolArray, scale: float
) -> dict[str, int]:
    """Счётчики опорных точек: внутри надписей, вне их и сколько из них снято (рамки нейтральны)."""
    counts = {"pos": 0, "pos_hit": 0, "neg": 0, "neg_hit": 0}
    for kind in ("line", "side"):
        points = supports[kind]
        if not len(points):
            continue
        positive = inside(points, words, scale)
        negative = ~positive & ~inside(points, frames, scale)
        hit = inside(points, zone, scale)
        counts["pos"] += int(positive.sum())
        counts["pos_hit"] += int((positive & hit).sum())
        counts["neg"] += int(negative.sum())
        counts["neg_hit"] += int((negative & hit).sum())
    return counts


def _summary(pages: Sequence[Mapping[str, Any]], who: str) -> dict[str, float]:
    total = {key: sum(page[who][key] for page in pages) for key in ("pos", "pos_hit", "neg", "neg_hit")}
    regions = [value for page in pages for value in page[f"{who}_regions"]]
    return {
        "recall": total["pos_hit"] / max(1, total["pos"]),
        "cost": total["neg_hit"] / max(1, total["neg"]),
        "neg_hit": float(total["neg_hit"]),
        "regions_found": sum(value >= 0.5 for value in regions) / max(1, len(regions)),
    }


def run_heldout(out_dir: Path, repeats: int, jobs: int, client: DeepSeekClient, cache: RequestCache) -> None:
    """Прогнать ``a5_ink_marks`` на отложенных страницах и сравнить со старым детектором на тех же страницах."""
    names = choose_pages()
    truth = apply_exceptions(read_json(OLD_STAND / "gt_pack6.json"), read_json(EXCEPTIONS_FILE))
    items = [page_item(name) for name in names]
    rows: dict[str, list[dict[str, float]]] = {"new": [], "old": []}
    costs: list[float] = []
    for repeat in range(1, repeats + 1):
        coarse = coarse_regions(items, repeat, client, cache, jobs)

        def one(
            pair: tuple[str, dict[str, Any]], found: dict[str, dict[str, Any]] = coarse, number: int = repeat
        ) -> dict[str, Any]:
            name, item = pair
            frame = analyse_item(item)
            run = run_marks(frame, item["id"], found[item["id"]], number, client, cache)
            key, part = name.rsplit("__", 1)
            with np.load(OLD_STAND / "base" / key / f"{part}_supports.npz") as data:
                supports = {kind: np.asarray(data[kind], np.float64).reshape(-1, 2) for kind in ("line", "side")}
            scale, size = frame.page.scale, frame.page.size
            words = [r for r in truth[name] if r["cls"] != "frame"]
            frames = region_mask([r for r in truth[name] if r["cls"] == "frame"], size, scale, 0.0)
            old_regions = json.loads((OLD_STAND / "det" / OLD_DETECTOR / f"{name}.json").read_text())["regions"]
            old_zone = region_mask(old_regions, size, scale, frame.page.px(OLD_MARGIN_MM))
            word_mask = region_mask(words, size, scale, 0.0)
            single = [region_mask([r], size, scale, 0.0) & frame.page.ink for r in words]
            return {
                "page": name,
                "cost": run.cost,
                "failed": run.failed,
                "new": support_counts(supports, word_mask, frames, run.veto.mask, scale),
                "old": support_counts(supports, word_mask, frames, old_zone, scale),
                "new_regions": [float(run.veto.mask[m].mean()) for m in single if m.any()],
                "old_regions": [float(old_zone[m].mean()) for m in single if m.any()],
                "texts": [r["text"] for r, m in zip(words, single, strict=True) if m.any()],
                "lines": [[d.status.value, round(d.slant, 1), d.reason] for d in run.veto.decisions.values()],
                "regions": run.regions,
                "answers": {str(index): answer.value for index, answer in run.answers.items()},
            }

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            pages = list(pool.map(one, zip(names, items, strict=True)))
        write_json(out_dir / f"heldout.r{repeat}.json", pages)
        costs.extend(page["cost"] for page in pages)
        for who, summaries in rows.items():
            summaries.append(_summary(pages, who))
        print(f"повтор {repeat}: сбоев {sum(page['failed'] for page in pages)}", flush=True)
    for who, summaries in rows.items():
        cells = []
        for key, title in (
            ("recall", "полнота опор"),
            ("cost", "честных снято"),
            ("regions_found", "надписей найдено"),
        ):
            values = [row[key] for row in summaries]
            cells.append(f"{title} {statistics.mean(values):.2%} (±{(max(values) - min(values)) / 2:.2%})")
        print(who, "|", " | ".join(cells), f"| точек {statistics.mean(r['neg_hit'] for r in summaries):.0f}")
    write_json(out_dir / "heldout_summary.json", {"rows": rows, "cost_per_page": statistics.mean(costs)})
    print(f"${statistics.mean(costs):.5f}/стр")
