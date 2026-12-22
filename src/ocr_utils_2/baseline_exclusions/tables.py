"""Таблицы агентов: ``suspects.csv`` (триаж) и ``regions.csv`` (полигоны) — чтение и проверка.

Таблицы пишут субагенты, по одной на часть партии. Здесь они читаются вместе, строки проверяются моделями
``SuspectRow`` и ``RegionRow``, полигоны собираются по кадрам.
"""

from __future__ import annotations

from collections.abc import Iterable
import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.baseline_exclusions.model import (
    NONE_KIND,
    REGION_FIELDS,
    SUSPECT_FIELDS,
    Region,
    RegionKind,
    RegionRow,
    RegionsError,
    SuspectRow,
)


@dataclass
class FrameRegions:
    """Разметка одного кадра из таблиц.

    Attributes:
        path: Путь кадра.
        sha256: Хеш кадра, который видел агент.
        regions: Полигоны (пусто — кадр проверен, ничего нет).
        deciders: Кто размечал.
        decided_at: Когда размечали: время изменения самой поздней таблицы с этим кадром, ISO 8601.
    """

    path: Path
    sha256: str
    regions: list[Region] = field(default_factory=list)
    deciders: list[str] = field(default_factory=list)
    decided_at: str = ""


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'строка'}: {e['msg']}" for e in exc.errors())


def _rows(csv_path: Path, columns: list[str]) -> Iterable[tuple[int, dict[str, str]]]:
    """Строки CSV с номерами; лишние или недостающие столбцы — ошибка."""
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        if set(header) != set(columns):
            raise RegionsError(f"{csv_path}: столбцы {header}, нужны {columns}")
        yield from enumerate(reader, 2)


def load_regions(csv_paths: Iterable[Path]) -> dict[Path, FrameRegions]:
    """Читает и проверяет ``regions.csv`` (одну или несколько).

    Args:
        csv_paths: Таблицы субагентов.

    Returns:
        Разметка по кадрам в порядке появления.

    Raises:
        RegionsError: Список всех ошибок строк: схема, точки, разные хеши кадра, ``none`` вместе с полигонами.
    """
    frames: dict[Path, FrameRegions] = {}
    nothing: set[Path] = set()
    errors: list[str] = []
    # По возрастанию времени: у кадра из нескольких таблиц останется время последней.
    for csv_path in sorted(csv_paths, key=lambda p: p.stat().st_mtime):
        written = datetime.fromtimestamp(csv_path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
        for line, raw in _rows(csv_path, REGION_FIELDS):
            where = f"{csv_path.name}:{line}"
            try:
                row = RegionRow.model_validate(raw)
            except ValidationError as exc:
                errors.append(f"{where}: {_validation_message(exc)}")
                continue
            path = row.path.resolve()
            entry = frames.setdefault(path, FrameRegions(path, row.sha256))
            if entry.sha256 != row.sha256:
                errors.append(f"{where}: sha256 кадра {path.name} расходится между строками")
                continue
            entry.decided_at = written
            if row.decider and row.decider not in entry.deciders:
                entry.deciders.append(row.decider)
            if row.kind == NONE_KIND:
                nothing.add(path)
            else:
                entry.regions.append(row.region())
    for path in nothing:
        if frames[path].regions:
            errors.append(f"{path.name}: строка kind=none при полигонах того же кадра")
    if errors:
        raise RegionsError("Ошибки в regions.csv:\n" + "\n".join(errors))
    return frames


def forbid_logos(frames: Iterable[FrameRegions]) -> None:
    """Проверяет, что мелкие логотипы не размечены: по умолчанию их разметка выключена.

    Raises:
        RegionsError: Есть зоны вида ``logo``; в тексте — кадры.
    """
    names = [f.path.name for f in frames if any(r.kind == RegionKind.LOGO for r in f.regions)]
    if names:
        raise RegionsError(f"разметка логотипов выключена (включить: --logos), зоны logo на кадрах: {', '.join(names)}")


def load_suspects(csv_paths: Iterable[Path]) -> list[SuspectRow]:
    """Читает и проверяет ``suspects.csv``.

    Raises:
        RegionsError: Список ошибок строк и повторы кадров.
    """
    rows: list[SuspectRow] = []
    seen: set[Path] = set()
    errors: list[str] = []
    for csv_path in csv_paths:
        for line, raw in _rows(csv_path, SUSPECT_FIELDS):
            try:
                row = SuspectRow.model_validate(raw)
            except ValidationError as exc:
                errors.append(f"{csv_path.name}:{line}: {_validation_message(exc)}")
                continue
            if row.path.resolve() in seen:
                errors.append(f"{csv_path.name}:{line}: кадр {row.path.name} уже есть")
                continue
            seen.add(row.path.resolve())
            rows.append(row)
    if errors:
        raise RegionsError("Ошибки в suspects.csv:\n" + "\n".join(errors))
    return rows


def check_hashes(items: Iterable[tuple[Path, str]]) -> list[str]:
    """Сверяет кадры с хешами из таблиц.

    Args:
        items: ``(путь, sha256)``.

    Returns:
        Ошибки: кадра нет или хеш другой.
    """
    errors = []
    for path, sha256 in items:
        if not path.is_file():
            errors.append(f"{path}: кадра нет")
        elif file_sha256(path) != sha256:
            errors.append(f"{path}: хеш не тот, что видел агент")
    return errors
