"""Запись помет в сайдкары рядом с кадрами: проверка демона, хеша, журнал. Откат — ``baseline_exclusions.apply.undo``.

Разметка кадра заменяется целиком; строка ``kind=none`` удаляет прежний сайдкар.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.baseline_exclusions.apply import Provenance, check_stopped, undo
from ocr_utils_2.baseline_exclusions.render import load_display
from ocr_utils_2.library_marks.masks import frame_mask
from ocr_utils_2.library_marks.model import MarksSidecar
from ocr_utils_2.library_marks.refine import mask_pieces
from ocr_utils_2.library_marks.tables import FrameMarks
from ocr_utils_2.library_marks.xmp import find_sidecar, sidecar_path, write_marks
from ocr_utils_2.spread_marks.apply import Outcome, Report, journal, sync_daemon_root

__all__ = ["Provenance", "apply_marks", "build_record", "undo"]


# Происхождение целиком из таблиц.
NO_ORIGIN = Provenance()


def build_record(frame: FrameMarks, sha256: str, origin: Provenance) -> MarksSidecar:
    """Сайдкар кадра: считает точную маску и переводит её в куски.

    Raises:
        ValueError: Внутри контуров не нашлось краски — закрашивать нечего.
    """
    image = load_display(frame.path)
    pieces = mask_pieces(frame_mask(image, frame))
    if not pieces:
        raise ValueError("маска пустая: в контурах не нашлось краски (попробуйте mode=faint или solid)")
    decider = origin.decider or ", ".join(frame.deciders)
    return MarksSidecar(
        source_file=frame.path.name,
        source_sha256=sha256,
        source_size=frame.path.stat().st_size,
        image_width=image.shape[1],
        image_height=image.shape[0],
        decider=decider,
        decided_at=origin.decided_at or frame.decided_at,
        markup_comment=origin.comment or (f"Модели разметки: {decider}" if decider else ""),
        marks=frame.marks,
        keeps=frame.keeps,
        pieces=pieces,
    )


def _apply_one(frame: FrameMarks, log: Path, origin: Provenance) -> Outcome:
    image = frame.path
    action = "write" if frame.marks else "clear"
    if not image.is_file():
        return Outcome(str(image), action, "skipped", "кадра нет")
    actual = file_sha256(image)
    if actual != frame.sha256:
        return Outcome(str(image), action, "skipped", "хеш кадра не тот, что видел агент")
    existing = find_sidecar(image)
    before = existing.read_text(encoding="utf-8") if existing else None
    if frame.marks:
        record = build_record(frame, actual, origin)
        # Журнал пишется до файла: оборванная запись тоже откатывается.
        target = existing or sidecar_path(image)
        journal(log, {"action": "write", "src": str(image), "sidecar": str(target), "before": before})
        write_marks(image, record)
        return Outcome(str(image), action, "done", f"помет: {len(frame.marks)}", str(target))
    if existing is None:
        return Outcome(str(image), action, "skipped", "помет нет и сайдкара нет")
    journal(log, {"action": "clear", "src": str(image), "sidecar": str(existing), "before": before})
    existing.unlink()
    return Outcome(str(image), action, "done", "сайдкар удалён", str(existing))


def apply_marks(
    frames: Iterable[FrameMarks],
    log: Path,
    origin: Provenance = NO_ORIGIN,
    dry_run: bool = False,
    sync_root: Callable[[], Path | None] = sync_daemon_root,
) -> Report:
    """Записывает разметку кадров в ``*.library_marks.xmp``.

    Args:
        frames: Разметка (``tables.load_marks``).
        log: Журнал JSONL для ``undo`` (дописывается).
        origin: Кто, когда и чем размечал; пустые поля — из таблиц.
        dry_run: Только показать план.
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
            action = "write" if frame.marks else "clear"
            target = find_sidecar(frame.path) or sidecar_path(frame.path)
            report.outcomes.append(
                Outcome(str(frame.path), action, "planned", f"помет: {len(frame.marks)}", str(target))
            )
        return report
    check_stopped([f.path for f in items], sync_root)
    log.parent.mkdir(parents=True, exist_ok=True)
    for frame in items:
        try:
            report.outcomes.append(_apply_one(frame, log, origin))
        except (OSError, ValueError) as exc:
            report.outcomes.append(Outcome(str(frame.path), "write", "failed", str(exc)))
    return report
