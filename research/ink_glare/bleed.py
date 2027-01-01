"""Отбор на отсмотр мест, где пробная zones5 усилила второй слой текста."""

from __future__ import annotations

from collections.abc import Iterable
import csv
from dataclasses import dataclass
import math
from pathlib import Path

from chopped_glyphs.common import write_png
import cv2
import numpy as np

from ink_glare.bleed_guard import EMPTY, PENDING, Box, intersects
from ink_glare.color_ink import version
from ink_glare.detect import Array
from ocr_utils_2._sidecar import file_sha256

FIELDS = (
    "path",
    "sha256",
    "mode",
    "side",
    "id",
    "status",
    "reason",
    "x",
    "y",
    "w",
    "h",
    "added",
    "match",
    "dx",
    "dy",
    "sheet",
)
Row = dict[str, str]


@dataclass(frozen=True)
class Hit:
    """Сдвиг от основной печати к потемневшим следам. match — доля совпадений."""

    box: Box
    reason: str
    added: int
    match: float
    dx: int
    dy: int


def _measure(before: Array, after: Array, box: Box) -> Hit | None:
    x, y, w, h = box
    a = cv2.cvtColor(before[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(after[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    if cv2.norm(a, b, cv2.NORM_INF) < 30:
        return None
    paper = float(np.percentile(a, 90))
    dark = a < 0.46 * paper
    # Заполнение полого штриха и обычное утолщение кромок не считаем вторым слоем.
    promoted = (a > 0.53 * paper) & (a < 0.94 * paper) & (b < 0.45 * paper) & (cv2.subtract(a, b) > 0.22 * paper)
    distance = cv2.distanceTransform((~dark).astype(np.uint8), cv2.DIST_L2, 5)
    extra = promoted & (distance >= 3.5)
    n = int(extra.sum())
    if n < 15:
        return None
    base = int(dark.sum())
    remote = int((extra & (distance >= 7)).sum())
    # Зеркальный оборот между строками может не иметь ни одной опоры на лицевой стороне.
    sparse = (b < 0.45 * paper).mean() < 0.14 and 2 * remote >= n
    little_ink = n > 9 * base and 3 * remote >= n
    if remote >= 18 and base < 0.023 * a.size and (sparse or little_ink):
        return Hit(box, "слабая строка", n, 0, 0, 0)
    # В соседней строке может просвечивать более плотная часть того же абзаца.
    near_faint = remote >= max(18, 0.3 * n) and 2 * n > base and n > 0.035 * a.size
    if base < 0.05 * a.size and not near_faint:
        return None
    # Ограничение для снимков с высотой строчной около 30–45 px.
    radius = 19
    padded = np.pad(dark.astype(np.uint8), radius)
    overlap = cv2.matchTemplate(padded, extra.astype(np.uint8), cv2.TM_CCORR)
    _, peak, _, (u, v) = cv2.minMaxLoc(overlap)
    dx, dy = radius - u, radius - v
    fraction = round(peak) / n
    if base >= 0.05 * a.size and fraction >= 0.58 and math.hypot(dx, dy) >= 7:
        matched = extra & (padded[v : v + h, u : u + w] != 0)
        # Одно небольшое пятно часто случайно совпадает с соседней буквой.
        span = sum(part.sum() >= 5 for part in np.array_split(matched, 6, axis=int(w >= h)))
        if span >= 2:
            reason = "дубль" if n >= 70 and span >= 3 else "соседний дубль"
            return Hit(box, reason, n, fraction, dx, dy)
    if remote >= 0.015 * a.size and base > 0.08 * a.size and 0.08 <= n / (n + base) < 0.36 and fraction < 0.5:
        return Hit(box, "посторонние штрихи", n, fraction, dx, dy)
    if near_faint and fraction < 0.5:
        return Hit(box, "соседняя строка", n, fraction, dx, dy)
    return None


def screen(before: Array, after: Array, boxes: Iterable[Box]) -> list[Hit]:
    """Проверить все рамки одной стороны независимо от разрывов, ранга и очереди."""
    return select([hit for box in dict.fromkeys(boxes) if (hit := _measure(before, after, box))])


def _nearby(box: Box, other: Box) -> bool:
    x, y, w, h = box
    left, top, width, height = other
    size = max(h, height)
    return max(left - x - w, x - left - width) < 3 * size and max(top - y - h, y - top - height) < 5 * size


def select(hits: list[Hit]) -> list[Hit]:
    """Слабый сигнал требует подтверждения в другом месте той же стороны."""
    repeats = [hit for hit in hits if hit.reason == "дубль"]
    faint = [hit.box for hit in hits if hit.reason == "слабая строка"]
    result = []
    for hit in hits:
        if hit.reason == "соседняя строка" and not any(_nearby(hit.box, box) for box in faint):
            continue
        if hit.reason == "соседний дубль" and not any(
            not intersects(hit.box, [other.box])
            and math.hypot(hit.dx - other.dx, hit.dy - other.dy) <= 4
            and math.dist(hit.box[:2], other.box[:2]) <= 35 * max(hit.box[3], other.box[3])
            for other in repeats
        ):
            continue
        result.append(hit)
    return result


def _pair(before: Array, after: Array, hit: Hit, index: int) -> Array:
    x, y, w, h = hit.box
    strip = np.full((116, 1280, 3), 242, np.uint8)
    cv2.putText(strip, str(index), (6, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 45, 24), 2, cv2.LINE_AA)
    for i, image in enumerate((before, after)):
        a, b = max(0, x - 45), max(0, y - 16)
        crop = image[b : y + h + 16, a : x + w + 45]
        scale = min(600 / crop.shape[1], 108 / crop.shape[0], 2.0)
        part = cv2.resize(
            crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        )
        left, top = 52 + 610 * i + (600 - part.shape[1]) // 2, (116 - part.shape[0]) // 2
        strip[top : top + part.shape[0], left : left + part.shape[1]] = part
        for edge in (x, x + w):
            col = left + round((edge - a) * scale)
            cv2.line(strip, (col, 2), (col, 9), (28, 96, 189), 2)
            cv2.line(strip, (col, 106), (col, 113), (28, 96, 189), 2)
    return strip


def report(
    out: Path, key: str, path: Path, side: str, before: Array, after: Array, boxes: Iterable[Box], color_ink: str | None
) -> list[Row]:
    """Сохранить пары для отсмотра и связать их с исходником, стороной и режимом."""
    common = dict(path=str(path), sha256=file_sha256(path), mode=version(color_ink), side=side)
    hits = screen(before, after, boxes)
    if not hits:
        return [dict(**common, status=EMPTY)]
    rows = []
    folder = out / "просвечивание"
    folder.mkdir(exist_ok=True)
    for start in range(0, len(hits), 10):
        sheet = folder / f"{key}_{side}_{start // 10 + 1:03}.png"
        parts = []
        for i, hit in enumerate(hits[start : start + 10], start + 1):
            parts.append(_pair(before, after, hit, i))
            x, y, w, h = hit.box
            rows.append(
                dict(
                    **common,
                    id=str(i),
                    status=PENDING,
                    reason=hit.reason,
                    x=str(x),
                    y=str(y),
                    w=str(w),
                    h=str(h),
                    added=str(hit.added),
                    match=f"{hit.match:.3f}",
                    dx=str(hit.dx),
                    dy=str(hit.dy),
                    sheet=str(sheet.relative_to(out)),
                )
            )
        write_png(sheet, np.vstack(parts))
    return rows


def write_table(table: Path, rows: Iterable[Row]) -> None:
    """Записать отдельную очередь, оставив исходные оценки H3 без изменений."""
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
