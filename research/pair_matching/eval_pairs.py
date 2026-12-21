"""Меры сходства пары кадров одного разворота: гомография по каждой странице и покрытие сетки инлаерами.

Читает ``frames.csv`` и ``pairs.csv`` прогона ``spread_marks detect``, для каждой пары ``within`` считает меры
и пишет ``measures.csv``. Если передан эталон (``--truth``, таблицы решений со столбцом ``pair``), печатает
по каждой мере число ложных пар при пороге, который находит все истинные.

    uv run --extra review python research/pair_matching/eval_pairs.py \
        --run /mnt/hotstore/scan_processing/spread_marks/eko5_2026-12-20 \
        --truth '/mnt/hotstore/scan_processing/spread_marks/eko5_2026-12-20/parts/*.decisions.csv' \
        --out /mnt/hotstore/scan_processing/pair_matching/eko5_v1
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, fields
import glob
import multiprocessing as mp
from pathlib import Path
import time

import cv2
import numpy as np
from text_block import Box, on_paper, paper_mask, text_blocks

from ocr_utils_2._review import Array, init_worker
from ocr_utils_2.frame_flags.neighbors import RATIO, Features, frame_features, pair_score

# Порог MAGSAC++ на копии шириной 1400 px, пиксели (как RANSAC_PX базы).
MAGSAC_PX = 5.0
# Сетка покрытия страницы инлаерами: столбцов × строк на странице.
GRID = 8
# Меньше стольких совпадений на странице — гомографию не ищем.
MIN_PAGE_MATCHES = 8


@dataclass(frozen=True)
class PairMeasure:
    """Меры пары: база и гомографии по страницам кадра A (``l`` — левая, ``r`` — правая)."""

    key_a: str
    key_b: str
    share: float  # база: доля инлаеров одной гомографии
    matches: int
    inl_l: int
    inl_r: int
    cov_l: float  # доля ячеек сетки страницы с инлаером
    cov_r: float
    psh_l: float  # инлаеры страницы / точки AKAZE страницы в кадре A
    psh_r: float
    covt_l: float  # доля ячеек сетки блока текста страницы с инлаером
    covt_r: float
    covp_l: float  # доля ячеек сетки страницы с инлаером на бумаге (без ткани переплёта, пальцев, фона)
    covp_r: float
    seconds: float  # время новой меры на пару
    base_seconds: float  # время базы на пару


def _coverage(pts: Array, box: tuple[float, float, float, float]) -> float:
    """Доля ячеек сетки ``GRID × GRID`` прямоугольника ``box`` (px), где есть хотя бы одна точка."""
    x0, y0, x1, y1 = box
    inside = (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)
    pts = pts[inside]
    cols = np.clip(((pts[:, 0] - x0) / max(x1 - x0, 1.0) * GRID).astype(int), 0, GRID - 1)
    rows = np.clip(((pts[:, 1] - y0) / max(y1 - y0, 1.0) * GRID).astype(int), 0, GRID - 1)
    return len(set(zip(cols.tolist(), rows.tolist(), strict=True))) / GRID**2


def _page_measure(src: Array, dst: Array, x0: float, x1: float, height: int) -> tuple[int, float, Array]:
    """Гомография одной страницы MAGSAC++ и покрытие сетки её инлаерами."""
    inside = (src[:, 0] >= x0) & (src[:, 0] < x1)
    if int(inside.sum()) < MIN_PAGE_MATCHES:
        return 0, 0.0, inside & False
    homography, mask = cv2.findHomography(src[inside], dst[inside], cv2.USAC_MAGSAC, MAGSAC_PX)
    if homography is None or mask is None:
        return 0, 0.0, inside & False
    inl_page = mask.ravel().astype(bool)
    pts = src[inside][inl_page]
    cols = np.clip(((pts[:, 0] - x0) / max(x1 - x0, 1.0) * GRID).astype(int), 0, GRID - 1)
    rows = np.clip((pts[:, 1] / max(height, 1) * GRID).astype(int), 0, GRID - 1)
    cells = len(set(zip(cols.tolist(), rows.tolist(), strict=True)))
    inliers = np.zeros(len(src), bool)
    inliers[np.flatnonzero(inside)[inl_page]] = True
    return int(inl_page.sum()), cells / GRID**2, inliers


def measure(
    key_a: str,
    feat_a: Features,
    fold_a: float,
    boxes_a: tuple[Box, Box],
    paper_a: Array,
    key_b: str,
    feat_b: Features,
) -> PairMeasure:
    """Меры пары по AKAZE-точкам кадров, сгибу кадра A (доля ширины) и блокам текста его страниц."""
    start = time.perf_counter()
    base = pair_score(key_a, feat_a, key_b, feat_b)
    base_seconds = time.perf_counter() - start
    start = time.perf_counter()
    pts_a, desc_a, (width, height) = feat_a
    pts_b, desc_b, _ = feat_b
    empty = PairMeasure(key_a, key_b, base.share, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, base_seconds)
    if len(desc_a) < 2 or len(desc_b) < 2:
        return empty
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < MIN_PAGE_MATCHES:
        return empty
    src = pts_a[[m.queryIdx for m in good]]
    dst = pts_b[[m.trainIdx for m in good]]
    fold = fold_a * width
    inl_l, cov_l, mask_l = _page_measure(src, dst, 0.0, fold, height)
    inl_r, cov_r, mask_r = _page_measure(src, dst, fold, float(width), height)
    scale = (width, height, width, height)
    box_l = tuple(v * k for v, k in zip(boxes_a[0], scale, strict=True))
    box_r = tuple(v * k for v, k in zip(boxes_a[1], scale, strict=True))
    covt_l = _coverage(src[mask_l], box_l)  # type: ignore[arg-type]
    covt_r = _coverage(src[mask_r], box_r)  # type: ignore[arg-type]
    paper = on_paper(paper_a, src, width, height)
    _, covp_l, _ = _page_measure(src[paper], dst[paper], 0.0, fold, height)
    _, covp_r, _ = _page_measure(src[paper], dst[paper], fold, float(width), height)
    pages_l = max(int((pts_a[:, 0] < fold).sum()), 1)
    pages_r = max(int((pts_a[:, 0] >= fold).sum()), 1)
    seconds = time.perf_counter() - start
    return PairMeasure(
        key_a,
        key_b,
        base.share,
        len(good),
        inl_l,
        inl_r,
        cov_l,
        cov_r,
        inl_l / pages_l,
        inl_r / pages_r,
        covt_l,
        covt_r,
        covp_l,
        covp_r,
        seconds,
        base_seconds,
    )


def _features_task(args: tuple[str, float]) -> tuple[Features, tuple[Box, Box], Array]:
    # Кадр мог уехать в .removed после apply (у эталона ЭКО-5 — 23 граничных кадра и кадры с карточкой).
    path, fold = args
    frame = Path(path)
    if not frame.exists():
        frame = frame.parent / ".removed" / frame.name
    return frame_features(frame), text_blocks(frame, fold), paper_mask(frame)


def _measure_task(args: tuple[str, Features, float, tuple[Box, Box], Array, str, Features]) -> PairMeasure:
    return measure(*args)


def run(run_dir: Path, jobs: int) -> list[PairMeasure]:
    """Меры всех пар ``within`` прогона ``detect``."""
    with (run_dir / "frames.csv").open(encoding="utf-8", newline="") as fh:
        frames = {row["key"]: row for row in csv.DictReader(fh)}
    with (run_dir / "pairs.csv").open(encoding="utf-8", newline="") as fh:
        pairs = [row for row in csv.DictReader(fh) if row["kind"] == "within"]
    keys = sorted({k for p in pairs for k in (p["key_a"], p["key_b"])} & frames.keys())
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=init_worker) as pool:
        inputs = [(frames[k]["path"], float(frames[k]["fold_x"])) for k in keys]
        done = dict(zip(keys, pool.map(_features_task, inputs), strict=True))
        feats = {k: v[0] for k, v in done.items()}
        tasks = [
            (
                p["key_a"],
                feats[p["key_a"]],
                float(frames[p["key_a"]]["fold_x"]),
                done[p["key_a"]][1],
                done[p["key_a"]][2],
                p["key_b"],
                feats[p["key_b"]],
            )
            for p in pairs
            if p["key_a"] in feats and p["key_b"] in feats
        ]
        return list(pool.map(_measure_task, tasks, chunksize=8))


def load_truth(pattern: str, root_prefix: str) -> set[frozenset[str]]:
    """Истинные пары из таблиц решений: строка с ``pair`` связывает кадр с парным кадром той же папки."""
    truth = set()
    for name in glob.glob(pattern):
        with open(name, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if not row["pair"]:
                    continue
                key = row["path"].removeprefix(root_prefix)
                partner = key.rsplit("/", 1)[0] + "/" + row["pair"]
                truth.add(frozenset((key, partner)))
    return truth


def scores(rows: list[PairMeasure]) -> dict[str, Array]:
    """Варианты оценки пары: база, по лучшей странице и относительно других пар тех же кадров."""
    best_cov = np.array([max(r.cov_l, r.cov_r) for r in rows])
    best_inl = np.array([max(r.inl_l, r.inl_r) for r in rows], float)
    best_psh = np.array([max(r.psh_l, r.psh_r) for r in rows])
    best_covt = np.array([max(r.covt_l, r.covt_r) for r in rows])
    result = {"share": np.array([r.share for r in rows]), "cov": best_cov, "inl": best_inl, "psh": best_psh}
    result["covt"] = best_covt
    result["covp"] = np.array([max(r.covp_l, r.covp_r) for r in rows])
    for name in ("cov", "covt", "covp"):
        values = result[name]
        by_key: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            by_key[r.key_a].append(i)
            by_key[r.key_b].append(i)
        relative = np.zeros(len(rows))
        mutual = np.zeros(len(rows), bool)
        for i, r in enumerate(rows):
            others = [values[j] for k in (r.key_a, r.key_b) for j in by_key[k] if j != i]
            relative[i] = values[i] / max(max(others, default=0.0), 1e-6)
            mutual[i] = all(values[i] >= values[j] for k in (r.key_a, r.key_b) for j in by_key[k])
        result[f"{name}_rel"] = relative
        result[f"{name}_mutual"] = np.where(mutual, values, 0.0)
    return result


def report(rows: list[PairMeasure], truth: set[frozenset[str]]) -> list[tuple[str, int, int, float, float]]:
    """По каждой оценке: найдено истинных, ложных при пороге полноты 100 %, порог, запас."""
    is_true = np.array([frozenset((r.key_a, r.key_b)) in truth for r in rows])
    out = []
    for name, values in scores(rows).items():
        threshold = float(values[is_true].min())
        false_hits = int((values[~is_true] >= threshold).sum())
        worst_false = float(values[~is_true].max()) if (~is_true).any() else 0.0
        margin = threshold / worst_false if worst_false > 0 else float("inf")
        out.append((name, int(is_true.sum()), false_hits, threshold, margin))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Каталог spread_marks detect.")
    parser.add_argument("--out", type=Path, required=True, help="Куда писать measures.csv.")
    parser.add_argument("--truth", default="", help="Шаблон glob таблиц решений (столбец pair).")
    parser.add_argument("--root-prefix", default="/mnt/dump3/yandex_disk_linux_baby_zergling/Пробное/Отобранное/ЭКО/")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    rows = run(args.run, args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "measures.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[f.name for f in fields(PairMeasure)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    new_time = float(np.mean([r.seconds for r in rows]))
    base_time = float(np.mean([r.base_seconds for r in rows]))
    print(f"пар {len(rows)}; время на пару: новая мера {new_time:.3f} сек., база {base_time:.3f} сек.")
    if args.truth:
        truth = load_truth(args.truth, args.root_prefix)
        print(f"истинных пар в эталоне {len(truth)}")
        print(f"{'оценка':<12} найдено  ложных  порог     запас")
        for name, found, false_hits, threshold, margin in report(rows, truth):
            print(f"{name:<12} {found:>6} {false_hits:>7}  {threshold:<8.4f}  {margin:.2f}")


if __name__ == "__main__":
    main()
