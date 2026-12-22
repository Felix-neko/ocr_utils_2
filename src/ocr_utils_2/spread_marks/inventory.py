"""Опись отметок под корнем: какие кадры отмечены, какие отметки устарели, какие сайдкары остались без кадра.

Только чтение, без opencv.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path

from ocr_utils_2._sidecar import is_companion
from ocr_utils_2.spread_marks.apply import REMOVED_DIR
from ocr_utils_2.spread_marks.xmp import FRAME_SUFFIXES, MarkState, read_mark, sidecar_candidates

# Состояние сайдкара без кадра.
ORPHAN = "orphan"


@dataclass(frozen=True)
class InventoryRow:
    """Строка описи.

    Attributes:
        path: Кадр (или сайдкар — для ``orphan``).
        state: ``MarkState`` или ``orphan``.
        in_removed: Кадр лежит в ``.removed``.
        label: Короткое описание отметки (``ignore-left/other_issue_cover``, ``whole/...``, ``removed/...``).
        sidecar: Путь сайдкара.
        error: Текст ошибки разбора.
    """

    path: Path
    state: str
    in_removed: bool
    label: str = ""
    sidecar: str = ""
    error: str = ""


def _walk(root: Path) -> tuple[list[Path], list[Path]]:
    """Кадры и сайдкары под корнем. Из скрытых папок берётся только ``.removed``."""
    frames: list[Path] = []
    sidecars: list[Path] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).parts
        hidden = [part for part in rel[:-1] if part.startswith(".")]
        if any(part != REMOVED_DIR for part in hidden) or not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix in FRAME_SUFFIXES:
            frames.append(path)
        elif suffix == ".xmp" and not is_companion(path):  # спутники (запретные зоны) — не наши сайдкары
            sidecars.append(path)
    return frames, sidecars


def inventory(root: Path, verify_hash: bool = True, only_marked: bool = True) -> list[InventoryRow]:
    """Опись отметок под корнем.

    Args:
        root: Корень пака, папка года или выпуска.
        verify_hash: Сверять SHA-256 кадров с отметками (читает отмеченные кадры целиком).
        only_marked: Не включать кадры без отметки.

    Returns:
        Строки описи: кадры с отметками (и без, если ``only_marked=False``) и сайдкары без кадра.
    """
    frames, sidecars = _walk(root)
    rows: list[InventoryRow] = []
    used: set[Path] = set()
    for frame in frames:
        reading = read_mark(frame, verify_hash=verify_hash)
        if reading.sidecar is not None:
            used.add(reading.sidecar)
        if only_marked and reading.state == MarkState.MISSING:
            continue
        label = ""
        if reading.mark is not None:
            mark = reading.mark
            kind = "removed" if mark.removed else ("whole" if mark.layout.value == "whole" else f"ignore-{mark.ignore}")
            label = f"{kind}/{mark.reason.value if mark.reason else ''}"
        rows.append(
            InventoryRow(
                frame,
                reading.state.value,
                REMOVED_DIR in frame.parts,
                label,
                str(reading.sidecar or ""),
                reading.error,
            )
        )
    claimable = {candidate for frame in frames for candidate in sidecar_candidates(frame)}
    for sidecar in sidecars:
        if sidecar in used:
            continue
        if sidecar not in claimable:
            rows.append(InventoryRow(sidecar, ORPHAN, REMOVED_DIR in sidecar.parts, sidecar=str(sidecar)))
    return rows


def summary(rows: list[InventoryRow]) -> dict[str, int]:
    """Счёт строк описи по состоянию и по метке (только для ``ok``).

    Args:
        rows: Строки ``inventory``.

    Returns:
        Словарь ``{"state:ok": n, "label:ignore-left/lifted_page": n, ...}``.
    """
    counts: Counter[str] = Counter()
    for row in rows:
        counts[f"state:{row.state}"] += 1
        if row.state == MarkState.OK.value:
            counts[f"label:{row.label}"] += 1
    return dict(sorted(counts.items()))


def write_inventory(rows: list[InventoryRow], out_csv: Path) -> None:
    """Пишет опись в CSV.

    Args:
        rows: Строки описи.
        out_csv: Путь CSV.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "state", "in_removed", "label", "sidecar", "error"])
        for r in rows:
            writer.writerow([r.path, r.state, int(r.in_removed), r.label, r.sidecar, r.error])
