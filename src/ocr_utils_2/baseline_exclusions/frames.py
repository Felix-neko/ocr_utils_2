"""Опись кадров для разметки запретных зон: обход папок, ключ выпуска, хеш, отображаемый размер.

Скрытые папки (``.removed``, ``.replaced`` …) и скрытые файлы пропускаются: что там лежит, решено раньше.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass, fields
from io import BytesIO
from pathlib import Path
import re

from PIL import Image

from ocr_utils_2._sidecar import EXCLUSION_FRAME_SUFFIXES, file_sha256
from ocr_utils_2.baseline_exclusions.raf import embedded_jpeg, is_raf

# EXIF Orientation, при которых ширина и высота меняются местами.
_TRANSPOSED = {5, 6, 7, 8}
_EXIF_ORIENTATION = 0x0112


@dataclass(frozen=True)
class FrameRecord:
    """Кадр в описи.

    Attributes:
        issue: Ключ выпуска — две последние части пути папки (``1991/05``).
        n: Номер кадра в выпуске с 1 (он же подпись на контактном листе).
        sheet: Имя файла контактного листа.
        path: Абсолютный путь кадра.
        sha256: SHA-256 файла.
        size: Размер файла, байт.
        width: Ширина в отображаемой ориентации, px.
        height: Высота в отображаемой ориентации, px.
    """

    issue: str
    n: int
    sheet: str
    path: str
    sha256: str
    size: int
    width: int
    height: int


FRAME_COLUMNS = [f.name for f in fields(FrameRecord)]


def issue_key(folder: Path) -> str:
    """Ключ выпуска по папке кадра: две последние части пути (``1991/05``)."""
    return "/".join(folder.parts[-2:])


def issue_slug(key: str) -> str:
    """Ключ выпуска для имени файла: всё, кроме букв, цифр, точки и дефиса, — в ``_``."""
    return re.sub(r"[^\w.-]+", "_", key).strip("_")


def list_frames(roots: Iterable[Path]) -> list[Path]:
    """Кадры под корнями без скрытых папок и файлов, без повторов, по порядку путей.

    Args:
        roots: Папки выпусков, годов или журнала; можно и отдельные кадры.

    Returns:
        Абсолютные пути кадров.
    """
    found: set[Path] = set()
    for root in roots:
        root = root.resolve()
        if root.is_file():
            if root.suffix.lower() in EXCLUSION_FRAME_SUFFIXES:
                found.add(root)
            continue
        for path in root.rglob("*"):
            rel = path.relative_to(root).parts
            if any(part.startswith(".") for part in rel) or not path.is_file():
                continue
            if path.suffix.lower() in EXCLUSION_FRAME_SUFFIXES:
                found.add(path)
    return sorted(found)


def display_size(path: Path) -> tuple[int, int]:
    """Ширина и высота кадра в отображаемой ориентации (с учётом EXIF Orientation), без декодирования.

    У RAF — размер встроенного JPEG.

    Args:
        path: Путь кадра.

    Returns:
        ``(ширина, высота)``, px.
    """
    source = BytesIO(embedded_jpeg(path)) if is_raf(path) else path
    with Image.open(source) as img:
        width, height = img.size
        orientation = img.getexif().get(_EXIF_ORIENTATION, 1)
    return (height, width) if orientation in _TRANSPOSED else (width, height)


def describe(path: Path, issue: str, n: int, sheet: str) -> FrameRecord:
    """Запись описи для одного кадра (хеш и размер читаются с диска)."""
    width, height = display_size(path)
    return FrameRecord(issue, n, sheet, str(path), file_sha256(path), path.stat().st_size, width, height)


def build_inventory(roots: Iterable[Path], per_sheet: int, jobs: int = 4) -> list[FrameRecord]:
    """Опись кадров с раскладкой по контактным листам.

    Args:
        roots: Папки с кадрами.
        per_sheet: Кадров на лист.
        jobs: Потоков на хеширование.

    Returns:
        Записи по выпускам и номерам кадров.
    """
    by_issue: dict[str, list[Path]] = {}
    for path in list_frames(roots):
        by_issue.setdefault(issue_key(path.parent), []).append(path)
    tasks: list[tuple[Path, str, int, str]] = []
    for issue, paths in by_issue.items():
        for i, path in enumerate(paths):
            sheet = f"{issue_slug(issue)}__{i // per_sheet + 1:02d}.jpg"
            tasks.append((path, issue, i + 1, sheet))
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return list(pool.map(lambda t: describe(*t), tasks))


def write_frames_csv(records: list[FrameRecord], out_csv: Path) -> None:
    """Пишет опись в CSV (столбцы ``FRAME_COLUMNS``)."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FRAME_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def read_frames_csv(path: Path) -> list[FrameRecord]:
    """Читает опись из CSV."""
    with path.open(encoding="utf-8", newline="") as fh:
        return [
            FrameRecord(
                issue=row["issue"],
                n=int(row["n"]),
                sheet=row["sheet"],
                path=row["path"],
                sha256=row["sha256"],
                size=int(row["size"]),
                width=int(row["width"]),
                height=int(row["height"]),
            )
            for row in csv.DictReader(fh)
        ]
