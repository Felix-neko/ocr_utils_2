"""Опись сайдкаров библиотечных помет под корнями: ``ok`` / ``stale`` / ``invalid`` / ``orphan``."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ocr_utils_2._sidecar import EXCLUSION_FRAME_SUFFIXES, LIBRARY_MARKS_SUFFIX
from ocr_utils_2.library_marks.xmp import read_marks

ORPHAN = "orphan"


def frame_for(sidecar: Path) -> Path | None:
    """Кадр рядом с сайдкаром: по полному имени (``IMG_1.jpg…``) или по имени без расширения."""
    base = sidecar.name[: -len(LIBRARY_MARKS_SUFFIX)]
    for path in sorted(sidecar.parent.iterdir()):
        if path.suffix.lower() in EXCLUSION_FRAME_SUFFIXES and base in (path.name, path.stem):
            return path
    return None


def inventory(roots: Iterable[Path], verify_hash: bool = True) -> list[tuple[Path, str, int, str]]:
    """Строки ``(сайдкар, состояние, помет, ошибка)`` по всем корням; скрытые папки — только ``.removed``."""
    rows = []
    for root in roots:
        for sidecar in sorted(root.resolve().rglob(f"*{LIBRARY_MARKS_SUFFIX}")):
            hidden = [p for p in sidecar.relative_to(root.resolve()).parts if p.startswith(".")]
            if any(p != ".removed" for p in hidden):
                continue
            image = frame_for(sidecar)
            if image is None:
                rows.append((sidecar, ORPHAN, 0, "кадра рядом нет"))
                continue
            reading = read_marks(image, verify_hash)
            count = len(reading.record.marks) if reading.record else 0
            rows.append((sidecar, reading.state.value, count, reading.error))
    return rows
