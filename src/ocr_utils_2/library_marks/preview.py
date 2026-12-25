"""Картинки для проверки помет: по каждой группе — «до», «маска», «после LaMa»; кадр целиком — с контурами.

LaMa запускается в чужом окружении с torch (``OCR_LAMA_PYTHON``, веса — ``OCR_LAMA_WEIGHTS``). Нет его — вырезы
рисуются без столбца «после».
"""

from __future__ import annotations

from collections.abc import Sequence
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from ocr_utils_2._review import Array
from ocr_utils_2.baseline_exclusions.frames import issue_key, issue_slug
from ocr_utils_2.baseline_exclusions.overlay import on_paper
from ocr_utils_2.baseline_exclusions.render import (
    BG,
    TEXT,
    View,
    draw_texts,
    load_display,
    save_jpeg,
    strip,
    text_width,
    with_grid,
)
from ocr_utils_2.library_marks import lama_fill
from ocr_utils_2.library_marks.masks import frame_mask
from ocr_utils_2.library_marks.model import Mark
from ocr_utils_2.library_marks.tables import FrameMarks

_OLD_PROJECT = Path.home() / "Projects" / "ocr_utils"
LAMA_PYTHON = Path(os.environ.get("OCR_LAMA_PYTHON", _OLD_PROJECT / ".venv/bin/python"))
LAMA_WEIGHTS = Path(os.environ.get("OCR_LAMA_WEIGHTS", _OLD_PROJECT / "finger_models/big-lama.pt"))

ERASE = (200, 60, 200)
MARK_LINE = (0, 0, 220)
KEEP_LINE = (60, 160, 0)
MASK_ALPHA = 0.45
WIDTH = 1560
# Кадров в одном запуске LaMa: загрузка сети дороже самой заливки, а кадр занимает в памяти около 70 МБ.
LAMA_BATCH = 8
# Поле вокруг группы помет в вырезе, доля ширины кадра.
CROP_PAD = 0.02
# Поле вокруг печатной строки, доля кадра, и предел её увеличения.
LINE_PAD = 0.012
LINE_SCALE = 3.0

Box = tuple[int, int, int, int]


def lama_available() -> bool:
    """Есть ли окружение с torch и веса LaMa."""
    return LAMA_PYTHON.is_file() and LAMA_WEIGHTS.is_file()


def run_lama(pairs: Sequence[tuple[Array, Array]]) -> list[Array]:
    """Закрашивает пары «кадр, маска» отдельным процессом; одновременно работает только один такой процесс.

    Raises:
        RuntimeError: Процесс LaMa завершился с ошибкой.
    """
    lock_path = Path(tempfile.gettempdir()) / f"ocr_utils_2_lama_{os.getuid()}.lock"
    with tempfile.TemporaryDirectory(prefix="library_marks_") as tmp:
        jobs = []
        for i, (image, mask) in enumerate(pairs):
            job = {name: f"{tmp}/{i}_{name}.npy" for name in ("image", "mask", "out")}
            np.save(job["image"], image)
            np.save(job["mask"], mask)
            jobs.append(job)
        jobs_json = Path(tmp) / "jobs.json"
        jobs_json.write_text(json.dumps(jobs), encoding="utf-8")
        with lock_path.open("w") as lock:
            # Субагенты работают параллельно, а видеопамять одна.
            fcntl.flock(lock, fcntl.LOCK_EX)
            command = [str(LAMA_PYTHON), "-W", "ignore", lama_fill.__file__, str(jobs_json), str(LAMA_WEIGHTS)]
            done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode:
            raise RuntimeError(f"LaMa не отработала: {done.stderr.strip()[-800:]}")
        return [np.load(job["out"]) for job in jobs]


def _bounds(mark: Mark) -> tuple[float, float, float, float]:
    xs = [p[0] for p in mark.points]
    ys = [p[1] for p in mark.points]
    return min(xs), min(ys), max(xs), max(ys)


def _box(mark: Mark, width: int, height: int) -> Box:
    x0, y0, x1, y1 = _bounds(mark)
    pad = CROP_PAD * width
    return (
        max(0, int(x0 * width - pad)),
        max(0, int(y0 * height - pad)),
        min(width, int(x1 * width + pad)),
        min(height, int(y1 * height + pad)),
    )


def group_boxes(boxes: Sequence[Box]) -> list[Box]:
    """Сливает пересекающиеся рамки, пока такие есть."""
    result: list[Box] = []
    for box in boxes:
        merged = box
        hit = True
        while hit:
            hit = False
            for other in result:
                if merged[0] < other[2] and other[0] < merged[2] and merged[1] < other[3] and other[1] < merged[3]:
                    result.remove(other)
                    merged = (
                        min(merged[0], other[0]),
                        min(merged[1], other[1]),
                        max(merged[2], other[2]),
                        max(merged[3], other[3]),
                    )
                    hit = True
                    break
        result.append(merged)
    return sorted(result, key=lambda b: (b[1], b[0]))


def _outlined(image: Array, view: View, frame: FrameMarks, thickness: int = 2) -> Array:
    """Контуры помет (красные, с номерами) и keep (зелёные) поверх окна."""
    out = image.copy()
    texts = []
    for marks, colour in ((frame.marks, MARK_LINE), (frame.keeps, KEEP_LINE)):
        for number, mark in enumerate(marks, 1):
            poly = np.round(np.array([view.to_canvas(x, y) for x, y in mark.points])).astype(np.int32)
            cv2.polylines(out, [poly], True, colour, thickness, cv2.LINE_AA)
            if mark.kind is None:
                continue
            x, y = int(poly[:, 0].min()), int(poly[:, 1].min()) - 24
            if not (-40 < x < out.shape[1] - 10 and -24 <= y < out.shape[0] - 24):
                continue
            x, y = max(0, x), max(0, y)
            cv2.rectangle(out, (x, y), (x + text_width(str(number), 18) + 8, y + 24), BG, -1)
            texts.append(((x + 4, y + 2), str(number), colour, 18))
    return draw_texts(out, texts)


def _legend(width: int) -> Array:
    items = [("закрас", ERASE, MASK_ALPHA), ("контур пометы", MARK_LINE, 1.0), ("keep: печать", KEEP_LINE, 1.0)]
    canvas = np.full((36, width, 3), BG, np.uint8)
    texts = []
    x = 10
    for label, colour, alpha in items:
        cv2.rectangle(canvas, (x, 8), (x + 28, 28), on_paper(colour, alpha), -1)
        texts.append(((x + 36, 8), label, TEXT, 17))
        x += 36 + text_width(label, 17) + 28
    return draw_texts(canvas, texts)


def _fit_width(image: Array, width: int) -> Array:
    if image.shape[1] >= width:
        return image[:, :width]
    side = np.full((image.shape[0], width - image.shape[1], 3), BG, np.uint8)
    return np.hstack([image, side])


def _group_sheet(image: Array, mask: Array, after: Array | None, box: Box, frame: FrameMarks) -> Array:
    """Одна группа помет: «до», «маска» с сеткой, «после». Широкие группы — столбиком, остальные — в ряд."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    shown = image.copy() if mask.any() else image
    shown[mask] = np.round(shown[mask] * (1 - MASK_ALPHA) + np.array(ERASE) * MASK_ALPHA).astype(np.uint8)
    layers = [("до", image), ("маска", shown)] + ([("после LaMa", after)] if after is not None else [])
    wide = (x1 - x0) > 1.6 * (y1 - y0)
    room = WIDTH - 70 if wide else (WIDTH - 70) // len(layers) - 10
    scale = min(room / (x1 - x0), 700 / (y1 - y0), 3.0)
    view = View((x0 / width, y0 / height, x1 / width, y1 / height), scale, (width, height))
    panels = []
    for title, layer in layers:
        part = layer[y0:y1, x0:x1]
        size = (max(1, round(part.shape[1] * scale)), max(1, round(part.shape[0] * scale)))
        part = cv2.resize(part, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        if title == "маска":
            part = with_grid(_outlined(part, view, frame), view)
        panels.append(
            np.vstack([strip([title], max(part.shape[1], 120), 16), _fit_width(part, max(part.shape[1], 120))])
        )
    if wide:
        return np.vstack([_fit_width(p, WIDTH) for p in panels])
    tall = max(p.shape[0] for p in panels)
    padded = [
        np.hstack(
            [
                np.vstack([p, np.full((tall - p.shape[0], p.shape[1], 3), BG, np.uint8)]),
                np.full((tall, 10, 3), 255, np.uint8),
            ]
        )
        for p in panels
    ]
    return _fit_width(np.hstack(padded), WIDTH)


def _line_boxes(frame: FrameMarks, width: int, height: int) -> list[Box]:
    """Окна печатных строк под пометами: по высоте — строка, по ширине — вся помета, чтобы видеть концы строк."""
    boxes = []
    for keep in frame.keeps:
        kx0, ky0, kx1, ky1 = _bounds(keep)
        for mark in frame.marks:
            mx0, my0, mx1, my1 = _bounds(mark)
            if kx0 < mx1 and mx0 < kx1 and ky0 < my1 and my0 < ky1:
                boxes.append(
                    (
                        max(0, int((mx0 - LINE_PAD) * width)),
                        max(0, int((max(ky0, my0) - LINE_PAD) * height)),
                        min(width, int((mx1 + LINE_PAD) * width)),
                        min(height, int((min(ky1, my1) + LINE_PAD) * height)),
                    )
                )
    return group_boxes(boxes)


def _lines_sheet(image: Array, after: Array, boxes: Sequence[Box]) -> list[Array]:
    """Строки под пометами крупно: слева «до», справа «после»."""
    if not boxes:
        return []
    half = WIDTH // 2 - 5
    rows = [strip(["Печатные строки под пометами крупно: слева до, справа после. Сверьте каждую букву."], WIDTH, 18)]
    for x0, y0, x1, y1 in boxes:
        scale = min(half / (x1 - x0), LINE_SCALE)
        size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
        pair = [
            _fit_width(cv2.resize(layer[y0:y1, x0:x1], size, interpolation=cv2.INTER_CUBIC), half)
            for layer in (image, after)
        ]
        gap = np.full((size[1], 10, 3), BG, np.uint8)
        rows += [np.hstack([pair[0], gap, pair[1]]), np.full((10, WIDTH, 3), BG, np.uint8)]
    return [_fit_width(row, WIDTH) for row in rows]


def _frame_picture(image: Array, frame: FrameMarks, title: str) -> Array:
    scale = (WIDTH - 60) / max(image.shape[:2])
    view = View((0.0, 0.0, 1.0, 1.0), scale, (image.shape[1], image.shape[0]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    body = with_grid(_outlined(small, view, frame), view)
    rows = [
        f"{i}. {m.kind.value if m.kind else ''} [{m.mode.value}]: {m.comment}" for i, m in enumerate(frame.marks, 1)
    ]
    return np.vstack([strip([title], body.shape[1]), body, strip(rows or ["помет нет"], body.shape[1], 17)])


def _idle_marks(frame: FrameMarks, mask: Array) -> list[str]:
    """Пометы, внутри которых маска пуста: контур мимо краски или нужен другой режим."""
    height, width = mask.shape
    texts = []
    for number, mark in enumerate(frame.marks, 1):
        canvas = np.zeros(mask.shape, np.uint8)
        points = np.array([(x * width, y * height) for x, y in mark.points])
        cv2.fillPoly(canvas, [np.round(points).astype(np.int32)], 1)
        if not (mask & (canvas > 0)).any():
            texts.append(f"в контуре {number} ничего не закрашивается ({mark.comment})")
    return texts


def preview_frames(frames: Sequence[FrameMarks], out_dir: Path, lama: bool = True, full: bool = False) -> list[str]:
    """Рисует проверочные картинки.

    Args:
        frames: Разметка кадров.
        out_dir: Каталог результатов: ``<выпуск>__<кадр>__marks.jpg`` (группы) и ``…__frame.jpg`` (целиком).
        lama: Показывать ли «после»; нужно окружение с torch.
        full: Сохранить закрашенный кадр целиком (``…__after.jpg``).

    Returns:
        Строки для вывода: пути и предупреждения.

    Raises:
        RuntimeError: LaMa запущена и завершилась с ошибкой.
    """
    lines: list[str] = []
    for start in range(0, len(frames), LAMA_BATCH):
        batch = []
        for frame in frames[start : start + LAMA_BATCH]:
            name = f"{issue_slug(issue_key(frame.path.parent))}__{frame.path.stem}"
            if not frame.marks:
                lines.append(f"{name}: помет нет")
                continue
            image = load_display(frame.path)
            mask = frame_mask(image, frame)
            lines += [f"ВНИМАНИЕ {name}: {text}" for text in _idle_marks(frame, mask)]
            batch.append((name, frame, image, mask))
        if not batch:
            continue
        painted = run_lama([(image, mask) for _, _, image, mask in batch]) if lama else [None] * len(batch)
        for (name, frame, image, mask), after in zip(batch, painted, strict=True):
            boxes = group_boxes([_box(m, image.shape[1], image.shape[0]) for m in frame.marks])
            sheets = [_group_sheet(image, mask, after, box, frame) for box in boxes]
            if after is not None:
                sheets += _lines_sheet(image, after, _line_boxes(frame, image.shape[1], image.shape[0]))
            header = strip([f"{frame.path.parent.name}/{frame.path.name} — помет: {len(frame.marks)}"], WIDTH)
            body = np.vstack([header, _legend(WIDTH), *sheets])
            lines.append(str(save_jpeg(body, out_dir / f"{name}__marks.jpg", 90)))
            lines.append(str(save_jpeg(_frame_picture(image, frame, name), out_dir / f"{name}__frame.jpg")))
            if full and after is not None:
                lines.append(str(save_jpeg(after, out_dir / f"{name}__after.jpg", 93)))
    return lines
