"""Применение решений по кадрам: перенос в ``.removed``, запись и снятие отметок, журнал для отката.

Всё, что пишет в папки кадров, идёт только отсюда. Перед записью:
- проверяется, что демон ``yandex-disk`` остановлен (запись при работающей синхронизации теряла исходники);
- сверяется SHA-256 кадра с тем, что видел отсмотр: заменённый после отсмотра кадр не трогается.
Каждое действие сразу пишется строкой в журнал JSONL, по нему ``undo`` возвращает всё назад.
Строки ``decisions.csv`` проверяет модель ``DecisionRow`` (``marks.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from pydantic import ValidationError

from ocr_utils_2._sidecar import COMPANION_SUFFIXES, companion_candidates, companion_target, own_companions
from ocr_utils_2.spread_marks.marks import Action, DecisionRow, SpreadMark, file_sha256
from ocr_utils_2.spread_marks.xmp import (
    MarkState,
    SidecarStyle,
    basename_is_ambiguous,
    clear_mark,
    read_mark,
    sidecar_candidates,
    sidecar_path,
    write_mark,
)

REMOVED_DIR = ".removed"
# Постфикс одноимённого файла в .removed: IMG_0263__2.jpg. Не «(1)»: такие имена считаются конфликтными копиями.
POSTFIX = "__{n}"


class ApplyError(RuntimeError):
    """Решения нельзя применить."""


@dataclass(frozen=True)
class Decision:
    """Строка ``decisions.csv``.

    Attributes:
        path: Абсолютный путь кадра.
        sha256: SHA-256 кадра на момент отсмотра.
        action: Действие.
        mark: Отметка для ``mark`` и ``remove`` (для ``clear`` — ``None``).
    """

    path: Path
    sha256: str
    action: Action
    mark: SpreadMark | None


@dataclass
class Outcome:
    """Итог применения одного решения."""

    path: str
    action: str
    status: str  # done | skipped | failed | planned
    detail: str = ""
    dst: str = ""


@dataclass
class Report:
    """Итог применения всех решений."""

    outcomes: list[Outcome] = field(default_factory=list)

    def count(self, status: str) -> int:
        """Сколько решений с таким статусом."""
        return sum(o.status == status for o in self.outcomes)


# Подписи столбцов в сообщениях об ошибках.
_COLUMN_LABELS = {
    "path": "путь кадра",
    "sha256": "SHA-256 кадра на момент отсмотра",
    "action": "действие (remove | mark | clear)",
    "layout": "layout (split | whole)",
    "ignore": "ignore (none | left | right)",
    "reason": "код причины",
}


def _validation_message(exc: ValidationError) -> str:
    """Короткий текст ошибок pydantic: «столбец: сообщение; ...»."""
    parts = []
    for error in exc.errors():
        column = ".".join(str(part) for part in error["loc"])
        where = _COLUMN_LABELS.get(column, column) or "строка"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)


def parse_decision(row: dict[str, str], decider: str = "", decided_at: str = "") -> Decision:
    """Решение из строки CSV (проверка — модель ``DecisionRow``).

    Args:
        row: Строка ``decisions.csv`` (поля ``DECISION_FIELDS``; пустые допустимы, где не нужны).
        decider: Кто решил, если в строке пусто.
        decided_at: Время решения, если в строке нет своего.

    Returns:
        ``Decision``.

    Raises:
        ApplyError: Неизвестное действие, не абсолютный путь, нет хеша, лишний столбец или противоречивая отметка.
    """
    name = Path(row.get("path") or "?").name
    try:
        parsed = DecisionRow.model_validate(row)
    except ValidationError as exc:
        raise ApplyError(f"{name}: {_validation_message(exc)}") from exc
    return Decision(parsed.path, parsed.sha256, parsed.action, parsed.to_mark(decider, decided_at))


def load_decisions(csv_path: Path, decider: str = "") -> list[Decision]:
    """Читает и проверяет ``decisions.csv`` целиком до первой записи.

    Args:
        csv_path: Таблица решений.
        decider: Кто решил, если в строке пусто.

    Returns:
        Решения в порядке файла.

    Raises:
        ApplyError: Ошибки строк (все сразу) или повтор кадра.
    """
    decided_at = datetime.now().astimezone().isoformat(timespec="seconds")
    decisions: list[Decision] = []
    errors: list[str] = []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for number, row in enumerate(csv.DictReader(fh), start=2):
            try:
                decisions.append(parse_decision(row, decider, decided_at))
            except ApplyError as exc:
                errors.append(f"строка {number}: {exc}")
    by_path = {d.path: d.mark for d in decisions}
    seen: set[Path] = set()
    for decision in decisions:
        if decision.path in seen:
            errors.append(f"{decision.path}: кадр встречается дважды")
        seen.add(decision.path)
        mark = decision.mark
        if mark is not None and mark.join_pair:
            partner = by_path.get(decision.path.with_name(mark.pair))
            if not mark.joins_with(decision.path.name, partner):
                errors.append(f"{decision.path}: для join_pair нужна ответная строка для другой стороны ({mark.pair})")
    if errors:
        raise ApplyError("Ошибки в решениях:\n" + "\n".join(errors))
    return decisions


# Строка ``yandex-disk status`` с корнем синхронизации.
_SYNC_DIR_RE = re.compile(r"Path to Yandex\.Disk directory:\s*'([^']+)'")


def sync_daemon_root() -> Path | None:
    """Корень синхронизации работающего демона ``yandex-disk`` или ``None``, если демон не работает.

    Работающий демон печатает строку ``Synchronization core status: ...`` (и при ошибке синхронизации тоже)
    и путь к папке Я.Диска. Если путь не удалось разобрать, возвращается ``/``: под запрет попадает всё.
    Без установленного ``yandex-disk`` синхронизации нет — ``None``.
    """
    exe = shutil.which("yandex-disk")
    if exe is None:
        return None
    result = subprocess.run([exe, "status"], capture_output=True, text=True, check=False, timeout=60)
    text = result.stdout + result.stderr
    if "core status" not in text:
        return None
    found = _SYNC_DIR_RE.search(text)
    return Path(found.group(1)) if found else Path("/")


def check_sync(paths: Iterable[Path], sync_root: Callable[[], Path | None]) -> None:
    """Отказ, если демон работает и хоть один путь лежит под его корнем синхронизации."""
    root = sync_root()
    if root is None:
        return
    root = root.resolve()
    inside = [p for p in paths if p.resolve().is_relative_to(root)]
    if inside:
        raise ApplyError(
            f"yandex-disk запущен и синхронизирует {root} ({len(inside)} путей, например {inside[0]}): "
            "сначала `yandex-disk stop` и проверка `yandex-disk status`"
        )


def removed_target(image: Path) -> Path:
    """Свободный путь в ``.removed`` папки выпуска: ``IMG_0263.jpg``, затем ``IMG_0263__2.jpg``, ``__3``…

    Свободным путь считается, если нет ни файла, ни его сайдкаров обоих видов, ни сайдкаров-спутников
    (``*.baseline_exclusions.xmp``).

    Args:
        image: Кадр в папке выпуска.

    Returns:
        Путь назначения (папка может ещё не существовать).
    """
    folder = image.parent / REMOVED_DIR
    n = 1
    while True:
        stem = image.stem if n == 1 else image.stem + POSTFIX.format(n=n)
        target = folder / f"{stem}{image.suffix}"
        companions = [p for suffix in COMPANION_SUFFIXES for p in companion_candidates(target, suffix)]
        if not target.exists() and not any(p.exists() for p in [*sidecar_candidates(target), *companions]):
            return target
        n += 1


def journal(log: Path, entry: dict[str, object]) -> None:
    """Дописывает строку журнала и сбрасывает её на диск: обрыв не потеряет уже сделанное."""
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _own_sidecar(image: Path) -> Path | None:
    """Сайдкар, который относится к кадру, если он есть."""
    reading = read_mark(image, verify_hash=False)
    sidecar = reading.sidecar
    # «IMG_0001.xmp» без нашей отметки рядом с IMG_0001.tif может быть сайдкаром соседа: его не трогаем.
    if (
        sidecar is not None
        and reading.state == MarkState.FOREIGN
        and sidecar.name != image.name + ".xmp"
        and basename_is_ambiguous(image)
    ):
        return None
    return sidecar


def _apply_one(decision: Decision, style: SidecarStyle, log: Path, by_path: dict[Path, Decision]) -> Outcome:
    """Выполняет одно решение и пишет его в журнал."""
    image = decision.path
    outcome = Outcome(str(image), decision.action.value, "done")
    if not image.is_file():
        return Outcome(str(image), decision.action.value, "skipped", "кадра нет")
    actual = file_sha256(image)
    if actual != decision.sha256:
        return Outcome(str(image), decision.action.value, "skipped", "хеш кадра не тот, что при отсмотре")
    if decision.mark is not None and decision.mark.join_pair:
        # При пересъёмке одной стороны нельзя обновлять только вторую половину пары.
        other = image.with_name(decision.mark.pair)
        partner = by_path.get(other)
        if partner is None or not decision.mark.joins_with(image.name, partner.mark):
            return Outcome(str(image), decision.action.value, "skipped", f"нет ответной отметки для {other.name}")
        if not other.is_file() or file_sha256(other) != partner.sha256:
            return Outcome(
                str(image), decision.action.value, "skipped", f"парный кадр изменился или отсутствует: {other.name}"
            )
    sidecar = _own_sidecar(image)
    before = sidecar.read_bytes().decode("utf-8") if sidecar else None
    if decision.action == Action.REMOVE:
        assert decision.mark is not None
        target = removed_target(image)
        target.parent.mkdir(exist_ok=True)
        companions = [(c, companion_target(c, image, target)) for c in own_companions(image)]
        image.rename(target)
        # Спутники (запретные зоны) едут вместе с кадром: иначе в папке выпуска останется сирота.
        for src, dst in companions:
            src.rename(dst)
        moved_sidecar = None
        if sidecar is not None:
            moved_sidecar = sidecar_path(target, style)
            sidecar.rename(moved_sidecar)
        written = write_mark(target, decision.mark, style, actual)
        journal(
            log,
            {
                "action": "remove",
                "src": str(image),
                "dst": str(target),
                "sidecar_src": str(sidecar) if sidecar else None,
                "sidecar_dst": str(written),
                "sidecar_before": before,
                "companions": [[str(src), str(dst)] for src, dst in companions],
                "sha256": actual,
            },
        )
        outcome.dst = str(target)
    elif decision.action == Action.MARK:
        assert decision.mark is not None
        written = write_mark(image, decision.mark, style, actual)
        journal(log, {"action": "mark", "src": str(image), "sidecar_dst": str(written), "sidecar_before": before})
        outcome.dst = str(written)
    else:
        cleared = clear_mark(image)
        if cleared is None:
            return Outcome(str(image), decision.action.value, "skipped", "своей отметки нет")
        journal(log, {"action": "clear", "src": str(image), "sidecar_dst": str(cleared), "sidecar_before": before})
        outcome.dst = str(cleared)
    return outcome


def apply_decisions(
    decisions: Iterable[Decision],
    log: Path,
    style: SidecarStyle = SidecarStyle.BASENAME,
    dry_run: bool = False,
    sync_root: Callable[[], Path | None] = sync_daemon_root,
) -> Report:
    """Применяет решения по кадрам.

    Args:
        decisions: Решения (из ``load_decisions``).
        log: Журнал JSONL для ``undo`` (дописывается).
        style: Имя новых сайдкаров.
        dry_run: Только показать, что будет сделано.
        sync_root: Корень синхронизации работающего демона или ``None`` (подменяется в тестах).

    Returns:
        Отчёт по каждому решению.

    Raises:
        ApplyError: Демон синхронизации работает и кадры лежат под его корнем.
    """
    report = Report()
    items = list(decisions)
    if dry_run:
        for d in items:
            dst = str(removed_target(d.path)) if d.action == Action.REMOVE and d.path.is_file() else ""
            report.outcomes.append(Outcome(str(d.path), d.action.value, "planned", dst=dst))
        return report
    check_sync([d.path for d in items], sync_root)
    log.parent.mkdir(parents=True, exist_ok=True)
    by_path = {d.path: d for d in items}
    for decision in items:
        try:
            report.outcomes.append(_apply_one(decision, style, log, by_path))
        except OSError as exc:
            report.outcomes.append(Outcome(str(decision.path), decision.action.value, "failed", str(exc)))
    return report


def _restore_sidecar(path: Path, before: str | None) -> None:
    """Возвращает сайдкар к прежнему содержимому или удаляет созданный."""
    if before is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(before, encoding="utf-8")


def undo(log: Path, sync_root: Callable[[], Path | None] = sync_daemon_root) -> Report:
    """Откатывает действия журнала в обратном порядке.

    Args:
        log: Журнал ``apply``.
        sync_root: Корень синхронизации работающего демона или ``None``.

    Returns:
        Отчёт по каждой строке журнала.

    Raises:
        ApplyError: Демон синхронизации работает и файлы журнала лежат под его корнем.
    """
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    check_sync([Path(e["src"]) for e in entries], sync_root)
    report = Report()
    for entry in reversed(entries):
        src = Path(entry["src"])
        try:
            if entry["action"] == "remove":
                dst = Path(entry["dst"])
                if src.exists():
                    report.outcomes.append(Outcome(str(src), "undo-remove", "skipped", "на старом месте уже есть файл"))
                    continue
                dst.rename(src)
                sidecar_dst = Path(entry["sidecar_dst"])
                if entry["sidecar_src"]:
                    sidecar_dst.rename(entry["sidecar_src"])
                    _restore_sidecar(Path(entry["sidecar_src"]), entry["sidecar_before"])
                else:
                    sidecar_dst.unlink(missing_ok=True)
                for companion_src, companion_dst in entry.get("companions", []):
                    Path(companion_dst).rename(companion_src)
                _remove_empty_removed(dst.parent)
            else:
                _restore_sidecar(Path(entry["sidecar_dst"]), entry["sidecar_before"])
            report.outcomes.append(Outcome(str(src), f"undo-{entry['action']}", "done"))
        except OSError as exc:
            report.outcomes.append(Outcome(str(src), f"undo-{entry['action']}", "failed", str(exc)))
    return report


def _remove_empty_removed(folder: Path) -> None:
    """Удаляет опустевшую ``.removed``, созданную переносом."""
    if folder.name == REMOVED_DIR and folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()


def write_report(report: Report, out_csv: Path) -> None:
    """Пишет отчёт применения в CSV.

    Args:
        report: Отчёт.
        out_csv: Путь CSV.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "action", "status", "detail", "dst"])
        writer.writeheader()
        for outcome in report.outcomes:
            writer.writerow(asdict(outcome))
