"""Таблицы агентов ``marks.csv``: чтение и проверка, по одной таблице на часть партии."""

from __future__ import annotations

from collections.abc import Iterable
import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from ocr_utils_2.baseline_exclusions.model import RegionsError
from ocr_utils_2.library_marks.model import MARK_FIELDS, NONE_KIND, Mark, MarkRow


@dataclass
class FrameMarks:
    """Разметка одного кадра из таблиц.

    Attributes:
        path: Путь кадра.
        sha256: Хеш кадра, который видел агент.
        marks: Контуры помет (пусто — кадр проверен, помет нет).
        keeps: Контуры печати внутри помет.
        deciders: Кто размечал.
        decided_at: Время изменения самой поздней таблицы с этим кадром, ISO 8601.
    """

    path: Path
    sha256: str
    marks: list[Mark] = field(default_factory=list)
    keeps: list[Mark] = field(default_factory=list)
    deciders: list[str] = field(default_factory=list)
    decided_at: str = ""


def load_marks(csv_paths: Iterable[Path]) -> dict[Path, FrameMarks]:
    """Читает и проверяет одну или несколько ``marks.csv``.

    Returns:
        Разметка по кадрам.

    Raises:
        RegionsError: Список всех ошибок: столбцы, поля строк, разные хеши кадра, ``none`` или ``keep`` невпопад.
    """
    frames: dict[Path, FrameMarks] = {}
    nothing: set[Path] = set()
    errors: list[str] = []
    for csv_path in sorted(csv_paths, key=lambda p: p.stat().st_mtime):
        written = datetime.fromtimestamp(csv_path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
        with csv_path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if set(reader.fieldnames or []) != set(MARK_FIELDS):
                raise RegionsError(f"{csv_path}: столбцы {reader.fieldnames}, нужны {MARK_FIELDS}")
            rows = list(enumerate(reader, 2))
        for line, raw in rows:
            where = f"{csv_path.name}:{line}"
            try:
                row = MarkRow.model_validate(raw)
            except ValidationError as exc:
                errors.append(f"{where}: " + "; ".join(e["msg"] for e in exc.errors()))
                continue
            path = row.path.resolve()
            entry = frames.setdefault(path, FrameMarks(path, row.sha256))
            if entry.sha256 != row.sha256:
                errors.append(f"{where}: sha256 кадра {path.name} расходится между строками")
                continue
            entry.decided_at = written
            if row.decider and row.decider not in entry.deciders:
                entry.deciders.append(row.decider)
            if row.kind == NONE_KIND:
                nothing.add(path)
                continue
            mark = row.mark()
            (entry.keeps if mark.kind is None else entry.marks).append(mark)
    for path, entry in frames.items():
        if path in nothing and (entry.marks or entry.keeps):
            errors.append(f"{path.name}: строка kind=none при контурах того же кадра")
        elif entry.keeps and not entry.marks:
            errors.append(f"{path.name}: keep без единой пометы")
    if errors:
        raise RegionsError("Ошибки в marks.csv:\n" + "\n".join(errors))
    return frames
