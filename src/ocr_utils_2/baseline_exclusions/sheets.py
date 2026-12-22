"""Контактные листы для триажа: по 6 кадров выпуска на лист (3×2), крупный номер и имя над каждым.

Газетные полосы вертикальные и подробные: для них ``per_sheet`` 1–2, ячейка подгоняется под пропорции кадров.

Лист ≤ 1560 px по длинной стороне: столько модели и смотрят, больше — только лишние токены. Номер кадра на листе —
поле ``n`` в ``frames.csv``; по нему агент называет кадр.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ocr_utils_2._review import Array
from ocr_utils_2.baseline_exclusions.frames import FrameRecord
from ocr_utils_2.baseline_exclusions.render import BG, MAX_SIDE, TEXT, draw_texts, load_display, save_jpeg, strip

GRID_COLUMNS = 3
LANDSCAPE_ASPECT = 0.78
GAP = 8
LABEL_H = 36
BORDER = 3
BORDER_COLOUR = (120, 120, 120)


@dataclass(frozen=True)
class SheetJob:
    """Один лист: выпуск, номер листа, всего листов, кадры, файл."""

    issue: str
    index: int
    total: int
    frames: tuple[FrameRecord, ...]
    out: Path


def _reduce(record: FrameRecord, height: int) -> int:
    """Во сколько раз уменьшать при декодировании, чтобы миниатюра не вышла мельче ячейки."""
    for factor in (8, 4, 2):
        if record.height / factor >= height:
            return factor
    return 1


def _cell(job: SheetJob, per_sheet: int) -> tuple[int, int, int]:
    """Столбцов на листе, ширина и высота ячейки с подписью."""
    columns = min(per_sheet, GRID_COLUMNS)
    tile_w = (MAX_SIDE - GAP * (columns + 1)) // columns
    # Развороты — по пропорции 4:3 с запасом; вертикальные полосы — по самому высокому кадру листа.
    aspect = max([LANDSCAPE_ASPECT, *(r.height / r.width for r in job.frames if r.height > r.width)])
    rows = -(-per_sheet // columns)
    room = (MAX_SIDE - GAP * (rows + 1)) // rows - LABEL_H
    return columns, tile_w, min(round(tile_w * aspect), room) + LABEL_H


def _tile(record: FrameRecord, width: int, height: int) -> Array:
    """Миниатюра кадра с подписью ``№ n IMG_0001.jpg`` над ней, вписанная в ``width × height``."""
    try:
        image = load_display(Path(record.path), _reduce(record, height))
    except OSError:
        image = np.full((height, width, 3), 200, np.uint8)
    inner_w, inner_h = width - 2 * BORDER, height - LABEL_H - 2 * BORDER
    scale = min(inner_w / image.shape[1], inner_h / image.shape[0])
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    thumb = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    tile = np.full((height, width, 3), BG, np.uint8)
    top = LABEL_H + BORDER
    left = (width - size[0]) // 2
    tile[top - BORDER : top + size[1] + BORDER, left - BORDER : left + size[0] + BORDER] = BORDER_COLOUR
    tile[top : top + size[1], left : left + size[0]] = thumb
    return draw_texts(tile, [((left, 4), f"№ {record.n}   {Path(record.path).name}", TEXT, 24)])


def render_sheet(job: SheetJob, per_sheet: int) -> Path:
    """Рисует один контактный лист.

    Args:
        job: Лист.
        per_sheet: Кадров на лист (по нему считается число строк сетки).

    Returns:
        Путь записанного листа.
    """
    columns, tile_w, tile_h = _cell(job, per_sheet)
    rows = -(-per_sheet // columns)
    body = np.full((rows * tile_h + (rows + 1) * GAP, MAX_SIDE, 3), BG, np.uint8)
    for i, record in enumerate(job.frames):
        r, c = divmod(i, columns)
        y = GAP + r * (tile_h + GAP)
        x = GAP + c * (tile_w + GAP)
        body[y : y + tile_h, x : x + tile_w] = _tile(record, tile_w, tile_h)
    first, last = job.frames[0].n, job.frames[-1].n
    header = strip([f"{job.issue} — лист {job.index}/{job.total}, кадры № {first}…{last}"], MAX_SIDE, 24)
    return save_jpeg(np.vstack([header, body]), job.out, 85)


def sheet_jobs(records: list[FrameRecord], out_dir: Path) -> list[SheetJob]:
    """Раскладка описи по листам (поле ``sheet`` записей).

    Args:
        records: Опись (``build_inventory``).
        out_dir: Папка листов.

    Returns:
        Листы по выпускам.
    """
    grouped: dict[str, list[FrameRecord]] = {}
    for record in records:
        grouped.setdefault(record.sheet, []).append(record)
    per_issue: dict[str, list[str]] = {}
    for name, items in grouped.items():
        per_issue.setdefault(items[0].issue, []).append(name)
    jobs = []
    for issue, names in per_issue.items():
        for index, name in enumerate(names, 1):
            jobs.append(SheetJob(issue, index, len(names), tuple(grouped[name]), out_dir / name))
    return jobs


def build_sheets(records: list[FrameRecord], out_dir: Path, per_sheet: int, jobs: int = 4) -> list[Path]:
    """Рисует все контактные листы.

    Args:
        records: Опись.
        out_dir: Папка листов.
        per_sheet: Кадров на лист.
        jobs: Потоков.

    Returns:
        Пути листов.
    """
    work = sheet_jobs(records, out_dir)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return list(pool.map(lambda job: render_sheet(job, per_sheet), work))
