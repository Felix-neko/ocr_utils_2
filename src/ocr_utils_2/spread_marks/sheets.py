"""Листы для отсмотра отметок: стыки выпусков, пары одного разворота, кандидаты «не резать».

Шапка и легенда — в полях листа, не поверх кадров (правила навыка ``draw-overlay``). Кадры соседних выпусков
обведены серым: их показывают для сравнения, решение по ним принимается в их собственной папке.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
import re

import cv2
import numpy as np

from ocr_utils_2._review import Array, init_worker
from ocr_utils_2.frame_flags.sheets import _put_text
from ocr_utils_2.spread_marks.detect import (
    PAIR_SHARE_MIN,
    FrameFeatures,
    PairRow,
    pair_selected,
    pair_thresholds,
    read_frames_csv,
    read_pairs_csv,
)

# Ширина миниатюры на листе стыков и сетке кандидатов, px; на листе пары — шире, чтобы видеть край листа.
THUMB_W = 520
PAIR_W = 1100
GAP = 10
LABEL_H = 70
LEGEND_H = 34
BG = (255, 255, 255)
TEXT = (20, 20, 20)
# Рамки (BGR): кадр этого выпуска, кадр соседнего выпуска, кандидат «не резать».
OWN = (0, 150, 0)
NEIGHBOR = (170, 170, 170)
NO_SPLIT = (140, 140, 0)
FRAME_BORDER = 6
GRID_COLUMNS = 3
# Сплошной отсмотр: сетка и ширина миниатюры.
ALL_COLUMNS, ALL_ROWS, ALL_THUMB_W = 4, 4, 640


@dataclass(frozen=True)
class Tile:
    """Миниатюра на листе: кадр, подписи и цвет рамки."""

    path: str
    lines: tuple[str, ...]
    border: tuple[int, int, int]


def _thumb(path: str, width: int) -> Array:
    """Кадр, уменьшенный до ширины ``width`` (EXIF-ориентация учитывается декодером)."""
    img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4)
    if img is None:
        img = np.full((int(width * 0.75), width, 3), 200, np.uint8)
        _put_text(img, (10, 10), "не читается", (0, 0, 220), 22)
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)


def _tile_image(tile: Tile, width: int) -> Array:
    """Миниатюра с рамкой и подписью под ней; пустой путь — пустое место сетки."""
    if not tile.path:
        return np.full((LABEL_H, width, 3), BG, np.uint8)
    img = _thumb(tile.path, width - 2 * FRAME_BORDER)
    framed = cv2.copyMakeBorder(img, *(FRAME_BORDER,) * 4, cv2.BORDER_CONSTANT, value=tile.border)
    label = np.full((LABEL_H, width, 3), BG, np.uint8)
    for i, line in enumerate(tile.lines[:3]):
        _put_text(label, (4, 2 + i * 22), line, TEXT, 17)
    return np.vstack([framed, label])


def _strip(lines: list[str], width: int, size: int = 22) -> Array:
    """Белая полоса с текстом (шапка листа): строка на ``size + 12`` px."""
    line_h = size + 12
    strip = np.full((12 + line_h * max(1, len(lines)), width, 3), BG, np.uint8)
    for i, line in enumerate(lines):
        _put_text(strip, (10, 6 + i * line_h), line, TEXT, size)
    return strip


def _legend(width: int) -> Array:
    """Легенда цветов рамок."""
    strip = np.full((LEGEND_H, width, 3), BG, np.uint8)
    x = 10
    for colour, text in ((OWN, "кадр этого выпуска"), (NEIGHBOR, "кадр соседнего выпуска"), (NO_SPLIT, "«не резать?»")):
        cv2.rectangle(strip, (x, 8), (x + 26, 26), colour, FRAME_BORDER // 2)
        _put_text(strip, (x + 34, 6), text, TEXT, 18)
        x += 40 + 11 * len(text) + 30
    return strip


def _grid(tiles: list[Tile], columns: int, width: int) -> Array:
    """Сетка миниатюр, строки выровнены по высоте белым полем."""
    rows = []
    for start in range(0, len(tiles), columns):
        images = [_tile_image(t, width) for t in tiles[start : start + columns]]
        height = max(i.shape[0] for i in images)
        padded = [np.vstack([i, np.full((height - i.shape[0], width, 3), BG, np.uint8)]) for i in images]
        while len(padded) < columns:
            padded.append(np.full((height, width, 3), BG, np.uint8))
        gap = np.full((height, GAP, 3), BG, np.uint8)
        row = padded[0]
        for p in padded[1:]:
            row = np.hstack([row, gap, p])
        rows.append(row)
        rows.append(np.full((GAP, row.shape[1], 3), BG, np.uint8))
    return np.vstack(rows)


def _compose(header: list[str], body: Array) -> Array:
    """Шапка сверху, легенда снизу, тело между ними."""
    width = body.shape[1]
    return np.vstack([_strip(header, width), body, _legend(width)])


def _save(image: Array, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"Ошибка записи {out}")
    return out


def _safe(text: str) -> str:
    """Имя файла из ключа выпуска: «1990/10 оплачено» → «1990_10_оплачено»."""
    return re.sub(r"[^\w.-]+", "_", text).strip("_")


def _feature_lines(m: FrameFeatures, kinds: str) -> tuple[str, ...]:
    return (
        f"{Path(m.path).name}  [{m.position + 1}/{m.count}]  {kinds}",
        f"фон {m.dark_l:.2f}|{m.dark_r:.2f}  краска {m.ink_l:.3f}|{m.ink_r:.3f}",
        f"насыщ. {m.sat_l:.2f}|{m.sat_r:.2f}  через сгиб {m.cross_rules}  столбцы при сгибе "
        f"{m.fold_cols_l:.1f}|{m.fold_cols_r:.1f}",
    )


def _own_tile(m: FrameFeatures, kinds: dict[str, str], seam_notes: dict[str, str]) -> Tile:
    """Миниатюра кадра этого выпуска с признаками (и заметкой о стыке вместо третьей строки)."""
    lines = _feature_lines(m, kinds.get(m.key, ""))
    if m.key in seam_notes:
        lines = (*lines[:2], seam_notes[m.key])
    return Tile(m.path, lines, OWN)


def _neighbor_tile(key: str, path: str) -> Tile:
    """Миниатюра кадра соседнего выпуска."""
    return Tile(path, (key, "соседний выпуск: только для сравнения"), NEIGHBOR)


@dataclass(frozen=True)
class SheetJob:
    """Задание на один лист."""

    out: str
    header: tuple[str, ...]
    tiles: tuple[Tile, ...]
    columns: int
    width: int


def _render(job: SheetJob) -> str:
    body = _grid(list(job.tiles), job.columns, job.width)
    return str(_save(_compose(list(job.header), body), Path(job.out)))


def _load_kinds(out_dir: Path) -> dict[str, str]:
    import csv

    path = out_dir / "candidates.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["key"]: row["kinds"] for row in csv.DictReader(fh)}


def all_frame_jobs(measures: list[FrameFeatures], kinds: dict[str, str], sheets: Path) -> list[SheetJob]:
    """Сплошной отсмотр: все кадры выпуска сеткой ``ALL_COLUMNS × ALL_ROWS`` по порядку съёмки.

    Нужен для разметки эталона и для паков, где отбор кандидатов ещё не проверен.
    """
    by_issue: dict[str, list[FrameFeatures]] = defaultdict(list)
    for m in measures:
        by_issue[m.issue].append(m)
    jobs = []
    per_sheet = ALL_COLUMNS * ALL_ROWS
    for issue, frames in by_issue.items():
        frames = sorted(frames, key=lambda m: m.position)
        for start in range(0, len(frames), per_sheet):
            chunk = frames[start : start + per_sheet]
            tiles = tuple(
                Tile(m.path, (f"{Path(m.path).name}  [{m.position + 1}/{m.count}]", kinds.get(m.key, "")), OWN)
                for m in chunk
            )
            header = (f"Выпуск {issue}: кадры {start + 1}…{start + len(chunk)} из {len(frames)}",)
            out = sheets / "all" / f"{_safe(issue)}__{start // per_sheet + 1:02d}.jpg"
            jobs.append(SheetJob(str(out), header, tiles, ALL_COLUMNS, ALL_THUMB_W))
    return jobs


def sheet_jobs(out_dir: Path, boundary_k: int, all_frames: bool = False) -> list[SheetJob]:
    """Задания на листы по результатам ``detect``.

    Args:
        out_dir: Каталог ``detect`` (``frames.csv``, ``pairs.csv``, ``candidates.csv``).
        boundary_k: Граничных кадров с каждого края.

    Returns:
        Задания: по листу на выпуск (стыки с соседями), по листу на похожую пару внутри выпуска,
        сетки кандидатов «не резать»; при ``all_frames`` — ещё сплошные сетки всех кадров.
    """
    measures = read_frames_csv(out_dir / "frames.csv")
    pairs = read_pairs_csv(out_dir / "pairs.csv")
    kinds = _load_kinds(out_dir)
    thresholds = pair_thresholds(measures, pairs)
    sheets = out_dir / "sheets"
    by_issue: dict[str, list[FrameFeatures]] = defaultdict(list)
    for m in measures:
        by_issue[m.issue].append(m)
    seam_by_key: dict[str, list[PairRow]] = defaultdict(list)
    for p in pairs:
        if p.kind == "across":
            seam_by_key[p.key_a].append(p)
            seam_by_key[p.key_b].append(p)
    jobs: list[SheetJob] = []
    for issue, frames in by_issue.items():
        frames = sorted(frames, key=lambda m: m.position)
        own_keys = {m.key for m in frames}
        head = frames[:boundary_k]
        tail = frames[-boundary_k:] if len(frames) > boundary_k else []
        # Соседние кадры — из пар стыка: последние кадры прошлого выпуска и первые следующего.
        prev = sorted({(p.key_a, p.path_a) for m in head for p in seam_by_key[m.key] if p.key_b == m.key})
        nxt = sorted({(p.key_b, p.path_b) for m in tail or head for p in seam_by_key[m.key] if p.key_a == m.key})
        best: dict[str, str] = {}
        for m in frames:
            similar = [p for p in seam_by_key[m.key] if p.share >= PAIR_SHARE_MIN]
            if similar:
                top_pair = max(similar, key=lambda p: p.share)
                other = top_pair.key_b if top_pair.key_a == m.key else top_pair.key_a
                best[m.key] = f"стык: похож на {other} (общих {top_pair.share:.2f})"

        top = [_neighbor_tile(k, p) for k, p in prev if k not in own_keys]
        top += [_own_tile(m, kinds, best) for m in head]
        bottom = [_own_tile(m, kinds, best) for m in tail]
        bottom += [_neighbor_tile(k, p) for k, p in nxt if k not in own_keys]
        columns = max(len(top), len(bottom), 1)
        tiles = top + [Tile("", (), BG)] * (columns - len(top)) + bottom if bottom else top
        header = (
            f"Выпуск {issue}: {len(frames)} кадров. Сверху — начало выпуска, снизу — конец.",
            "Обложки и форзацы подшивки, чужие обложки, карточки; серые — соседние выпуски.",
        )
        jobs.append(SheetJob(str(sheets / "boundary" / f"{_safe(issue)}.jpg"), header, tuple(tiles), columns, THUMB_W))
    for p in pairs:
        if p.kind != "within" or not pair_selected(p, thresholds):
            continue
        header = (
            f"{p.key_a} ↔ {Path(p.key_b).name}: общих {p.share:.2f}, слева {p.share_left:.2f}, "
            f"справа {p.share_right:.2f}",
            "Где поднята страница или карточка, какой кадр ничего не добавляет?",
        )
        pair_tiles = (Tile(p.path_a, (Path(p.path_a).name,), OWN), Tile(p.path_b, (Path(p.path_b).name,), OWN))
        name = f"{_safe(Path(p.key_a).parent.as_posix())}__{Path(p.key_a).stem}-{Path(p.key_b).stem}.jpg"
        jobs.append(SheetJob(str(sheets / "pairs" / name), header, pair_tiles, 2, PAIR_W))
    if all_frames:
        jobs.extend(all_frame_jobs(measures, kinds, sheets))
    no_split = [m for m in measures if "no_split" in kinds.get(m.key, "")]
    per_sheet = GRID_COLUMNS * 3
    for start in range(0, len(no_split), per_sheet):
        chunk = no_split[start : start + per_sheet]
        grid_tiles = tuple(Tile(m.path, _feature_lines(m, f"{m.issue}"), NO_SPLIT) for m in chunk)
        header = (
            f"Кандидаты «не резать»: № {start + 1}…{start + len(chunk)} из {len(no_split)}",
            "Таблица, схема или рисунок через сгиб — layout=whole; обычные полосы — без отметки.",
        )
        out = sheets / "no_split" / f"{start // per_sheet + 1:03d}.jpg"
        jobs.append(SheetJob(str(out), header, grid_tiles, GRID_COLUMNS, THUMB_W))
    return jobs


def build_sheets(out_dir: Path, boundary_k: int = 3, jobs: int = 4, all_frames: bool = False) -> list[Path]:
    """Рисует все листы отсмотра в ``<out_dir>/sheets``.

    Args:
        out_dir: Каталог ``detect``.
        boundary_k: Граничных кадров с каждого края.
        jobs: Процессов пула.
        all_frames: Добавить сплошные сетки всех кадров (``sheets/all``).

    Returns:
        Пути листов.
    """
    tasks = sheet_jobs(out_dir, boundary_k, all_frames)
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=init_worker) as pool:
        return [Path(p) for p in pool.map(_render, tasks)]
