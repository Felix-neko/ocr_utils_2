"""Запись запретных зон в сайдкары рядом с кадрами, журнал и откат.

Всё, что пишет в папки кадров, идёт только отсюда. Перед записью проверяется, что демон ``yandex-disk`` остановлен
(``spread_marks.apply.check_sync``), и сверяется SHA-256 кадра с тем, что видел агент. Каждое действие сразу
пишется строкой в журнал JSONL, по нему ``undo`` возвращает всё назад.

Разметка кадра заменяется целиком: полигоны из таблицы — новый сайдкар; строка ``kind=none`` — сайдкар удаляется.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.baseline_exclusions.frames import display_size
from ocr_utils_2.baseline_exclusions.model import SCHEMA_VERSION, ExclusionSidecar
from ocr_utils_2.baseline_exclusions.tables import FrameRegions
from ocr_utils_2.baseline_exclusions.xmp import find_sidecar, sidecar_path, write_exclusions
from ocr_utils_2.spread_marks.apply import ApplyError, Outcome, Report, check_sync, journal, sync_daemon_root


@dataclass(frozen=True)
class Provenance:
    """Происхождение разметки, общее для партии; пустые поля берутся из таблиц.

    Attributes:
        decider: Кто размечал; пусто — столбец ``decider``.
        decided_at: Когда размечали (ISO 8601); пусто — время таблицы.
        comment: Какие модели применялись; пусто — составляется из ``decider``.
    """

    decider: str = ""
    decided_at: str = ""
    comment: str = ""


def _check_stopped(paths: list[Path], sync_root: Callable[[], Path | None]) -> None:
    """``check_sync``, но молчание демона — понятный отказ: не знаем, остановлен ли он, — не пишем."""
    try:
        check_sync(paths, sync_root)
    except subprocess.TimeoutExpired as exc:
        raise ApplyError("yandex-disk status не ответил вовремя, запись не начата: остановите демон") from exc


def _record(frame: FrameRegions, sha256: str, origin: Provenance) -> ExclusionSidecar:
    decider = origin.decider or ", ".join(frame.deciders)
    width, height = display_size(frame.path)
    return ExclusionSidecar(
        schema_version=SCHEMA_VERSION,
        source_file=frame.path.name,
        source_sha256=sha256,
        source_size=frame.path.stat().st_size,
        image_width=width,
        image_height=height,
        decider=decider,
        decided_at=origin.decided_at or frame.decided_at,
        markup_comment=origin.comment or (f"Модели разметки: {decider}" if decider else ""),
        regions=frame.regions,
    )


def _apply_one(frame: FrameRegions, log: Path, origin: Provenance) -> Outcome:
    image = frame.path
    action = "write" if frame.regions else "clear"
    if not image.is_file():
        return Outcome(str(image), action, "skipped", "кадра нет")
    actual = file_sha256(image)
    if actual != frame.sha256:
        return Outcome(str(image), action, "skipped", "хеш кадра не тот, что видел агент")
    existing = find_sidecar(image)
    before = existing.read_text(encoding="utf-8") if existing else None
    if frame.regions:
        written = write_exclusions(image, _record(frame, actual, origin))
        journal(log, {"action": "write", "src": str(image), "sidecar": str(written), "before": before})
        return Outcome(str(image), action, "done", f"зон: {len(frame.regions)}", str(written))
    if existing is None:
        return Outcome(str(image), action, "skipped", "зон нет и сайдкара нет")
    existing.unlink()
    journal(log, {"action": "clear", "src": str(image), "sidecar": str(existing), "before": before})
    return Outcome(str(image), action, "done", "сайдкар удалён", str(existing))


def apply_regions(
    frames: Iterable[FrameRegions],
    log: Path,
    origin: Provenance = Provenance(),
    dry_run: bool = False,
    sync_root: Callable[[], Path | None] = sync_daemon_root,
) -> Report:
    """Записывает разметку кадров в сайдкары.

    Args:
        frames: Разметка по кадрам (``tables.load_regions``).
        log: Журнал JSONL для ``undo`` (дописывается).
        origin: Кто, когда и чем размечал; пустые поля — из таблиц.
        dry_run: Только показать, что будет сделано.
        sync_root: Корень синхронизации работающего демона или ``None`` (подменяется в тестах).

    Returns:
        Отчёт по каждому кадру.

    Raises:
        ApplyError: Демон синхронизации работает и кадры лежат под его корнем.
    """
    items = list(frames)
    report = Report()
    if dry_run:
        for frame in items:
            action = "write" if frame.regions else "clear"
            target = find_sidecar(frame.path) or sidecar_path(frame.path)
            detail = f"зон: {len(frame.regions)}" if frame.regions else "ничего не найдено"
            report.outcomes.append(Outcome(str(frame.path), action, "planned", detail, str(target)))
        return report
    _check_stopped([f.path for f in items], sync_root)
    log.parent.mkdir(parents=True, exist_ok=True)
    for frame in items:
        try:
            report.outcomes.append(_apply_one(frame, log, origin))
        except OSError as exc:
            report.outcomes.append(Outcome(str(frame.path), "write", "failed", str(exc)))
    return report


def undo(log: Path, sync_root: Callable[[], Path | None] = sync_daemon_root) -> Report:
    """Откатывает действия журнала в обратном порядке.

    Args:
        log: Журнал ``apply``.
        sync_root: Корень синхронизации работающего демона или ``None``.

    Returns:
        Отчёт по каждой строке журнала.

    Raises:
        ApplyError: Демон синхронизации работает и кадры лежат под его корнем.
    """
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    _check_stopped([Path(e["src"]) for e in entries], sync_root)
    report = Report()
    for entry in reversed(entries):
        sidecar = Path(entry["sidecar"])
        try:
            if entry["before"] is None:
                sidecar.unlink(missing_ok=True)
            else:
                sidecar.write_text(entry["before"], encoding="utf-8")
            report.outcomes.append(Outcome(entry["src"], f"undo-{entry['action']}", "done", dst=str(sidecar)))
        except OSError as exc:
            report.outcomes.append(Outcome(entry["src"], f"undo-{entry['action']}", "failed", str(exc)))
    return report
