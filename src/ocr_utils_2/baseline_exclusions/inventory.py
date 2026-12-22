"""Опись сайдкаров запретных зон под корнями: ``ok`` / ``stale`` / ``invalid`` / ``orphan``.

Смотрятся и папки ``.removed``: перенесённый кадр едет туда вместе со своими зонами.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from ocr_utils_2._sidecar import EXCLUSION_FRAME_SUFFIXES, EXCLUSIONS_SUFFIX, FRAME_SUFFIXES, glob_escape
from ocr_utils_2.baseline_exclusions.xmp import read_exclusions

ORPHAN = "orphan"
_REMOVED = ".removed"


@dataclass(frozen=True)
class SidecarRow:
    """Строка описи: сайдкар, его кадр, состояние, число и виды зон."""

    sidecar: str
    image: str
    state: str
    regions: int
    kinds: str
    error: str


def frame_for(sidecar: Path) -> Path | None:
    """Кадр сайдкара: ``IMG_0001.jpg`` для ``IMG_0001.jpg…`` и ``IMG_0001.*`` для ``IMG_0001…``."""
    base = sidecar.name[: -len(EXCLUSIONS_SUFFIX)]
    direct = sidecar.with_name(base)
    if direct.suffix.lower() in EXCLUSION_FRAME_SUFFIXES and direct.is_file():
        return direct
    candidates = sorted(p for p in sidecar.parent.glob(f"{glob_escape(base)}.*") if p.stem == base)
    # Рядом с одноимённым JPEG зоны RAF лежат под полным именем, поэтому короткое имя — у JPEG.
    for suffixes in (FRAME_SUFFIXES, EXCLUSION_FRAME_SUFFIXES):
        for candidate in candidates:
            if candidate.suffix.lower() in suffixes:
                return candidate
    return None


def list_sidecars(roots: Iterable[Path]) -> list[Path]:
    """Сайдкары запретных зон под корнями (из скрытых папок — только ``.removed``)."""
    found: set[Path] = set()
    for root in roots:
        root = root.resolve()
        for path in root.rglob(f"*{EXCLUSIONS_SUFFIX}"):
            hidden = [p for p in path.relative_to(root).parts[:-1] if p.startswith(".")]
            if any(p != _REMOVED for p in hidden) or path.name.startswith("."):
                continue
            found.add(path)
    return sorted(found)


def inventory(roots: Iterable[Path], verify_hash: bool = True) -> list[SidecarRow]:
    """Опись сайдкаров запретных зон.

    Args:
        roots: Папки с кадрами.
        verify_hash: Сверять ли SHA-256 кадров.

    Returns:
        Строка на каждый сайдкар.
    """
    rows = []
    for sidecar in list_sidecars(roots):
        image = frame_for(sidecar)
        if image is None:
            rows.append(SidecarRow(str(sidecar), "", ORPHAN, 0, "", "кадра рядом нет"))
            continue
        reading = read_exclusions(image, verify_hash)
        record = reading.record
        regions = list(record.regions) if record else []
        kinds = ",".join(sorted({r.kind.value for r in regions}))
        rows.append(SidecarRow(str(sidecar), str(image), reading.state.value, len(regions), kinds, reading.error))
    return rows


def summary(rows: list[SidecarRow]) -> dict[str, int]:
    """Сколько сайдкаров в каждом состоянии и сколько зон всего."""
    counts: dict[str, int] = dict(Counter(row.state for row in rows))
    counts["regions"] = sum(row.regions for row in rows)
    return counts


def write_inventory(rows: list[SidecarRow], out_csv: Path) -> None:
    """Пишет опись в CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SidecarRow.__dataclass_fields__))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
