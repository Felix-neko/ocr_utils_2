"""Командная строка библиотечных помет: sheets, check, preview, schema, apply, undo, status."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import click

from ocr_utils_2._review import output_path
from ocr_utils_2.baseline_exclusions.model import RegionsError
from ocr_utils_2.library_marks.tables import FrameMarks, load_marks

_DIR = click.Path(file_okay=False, path_type=Path)
_EXISTING = click.Path(exists=True, path_type=Path)
_EXISTING_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
_OUT_FILE = click.Path(dir_okay=False, path_type=Path)
_MARKS = click.option("--marks", "tables", required=True, multiple=True, type=_EXISTING_FILE, help="marks.csv.")


def _load(tables: tuple[Path, ...]) -> dict[Path, FrameMarks]:
    try:
        return load_marks(tables)
    except RegionsError as exc:
        raise click.ClickException(str(exc)) from exc


@click.group()
def main() -> None:
    """Библиотечные штампы и надписи: листы, контуры, маска под закрас LaMa, сайдкары *.library_marks.xmp."""


@main.command("sheets")
@click.option("--root", "roots", required=True, multiple=True, type=_EXISTING, help="Папка кадров; можно несколько.")
@click.option("--out", "out_dir", required=True, type=_DIR, callback=output_path, help="Каталог вне Я.Диска.")
@click.option("--head", type=click.IntRange(0), default=6, show_default=True, help="Сколько первых кадров выпуска.")
@click.option("--tail", type=click.IntRange(0), default=4, show_default=True, help="Сколько последних кадров выпуска.")
@click.option("--at", multiple=True, type=click.IntRange(1), help="Ещё кадр по номеру в выпуске; можно несколько.")
@click.option("--all", "whole", is_flag=True, help="Весь выпуск: разведка середины.")
@click.option("--per-sheet", type=click.IntRange(1, 12), default=4, show_default=True, help="Кадров на лист.")
@click.option("--jobs", type=click.IntRange(min=1), default=8, show_default=True, help="Потоков.")
def sheets_cmd(
    roots: tuple[Path, ...],
    out_dir: Path,
    head: int,
    tail: int,
    at: tuple[int, ...],
    whole: bool,
    per_sheet: int,
    jobs: int,
) -> None:
    """Контактные листы начала и конца выпусков (<out>/sheets) и опись этих кадров (<out>/frames.csv)."""
    from ocr_utils_2.baseline_exclusions.frames import build_inventory, write_frames_csv
    from ocr_utils_2.baseline_exclusions.sheets import build_sheets
    from ocr_utils_2.library_marks.pick import pick_inventory

    if whole:
        records = build_inventory(roots, per_sheet, jobs)
    else:
        records = pick_inventory(roots, head, tail, at, per_sheet, jobs)
    write_frames_csv(records, out_dir / "frames.csv")
    written = build_sheets(records, out_dir / "sheets", per_sheet, jobs)
    issues = len({r.issue for r in records})
    click.echo(f"выпусков {issues}, кадров {len(records)}, листов {len(written)} → {out_dir / 'sheets'}")


@main.command("check")
@_MARKS
@click.option("--no-hash", is_flag=True, help="Без сверки SHA-256 кадров.")
def check_cmd(tables: tuple[Path, ...], no_hash: bool) -> None:
    """Проверка таблиц: схема строк, контуры, наличие и хеши кадров."""
    from ocr_utils_2.baseline_exclusions.tables import check_hashes

    frames = _load(tables)
    errors = [] if no_hash else check_hashes([(f.path, f.sha256) for f in frames.values()])
    if errors:
        raise click.ClickException("\n".join(errors))
    marks = sum(len(f.marks) for f in frames.values())
    keeps = sum(len(f.keeps) for f in frames.values())
    click.echo(f"ok: кадров {len(frames)}, помет {marks}, keep {keeps}")


@main.command("preview")
@_MARKS
@click.option("--out", "out_dir", required=True, type=_DIR, callback=output_path, help="Каталог картинок.")
@click.option("--only", multiple=True, help="Только кадр по имени (IMG_0250); можно несколько.")
@click.option("--no-lama", is_flag=True, help="Без столбца «после».")
@click.option("--full", is_flag=True, help="Сохранить и закрашенный кадр целиком.")
def preview_cmd(tables: tuple[Path, ...], out_dir: Path, only: tuple[str, ...], no_lama: bool, full: bool) -> None:
    """Вырезы «до / маска / после LaMa» по каждой помете и кадр целиком с контурами."""
    from ocr_utils_2.library_marks.preview import lama_available, preview_frames

    frames = list(_load(tables).values())
    if only:
        frames = [f for f in frames if f.path.name in only or f.path.stem in only]
        missing = set(only) - {f.path.name for f in frames} - {f.path.stem for f in frames}
        if missing:
            raise click.ClickException(f"нет разметки для кадров: {', '.join(sorted(missing))}")
    lama = not no_lama and lama_available()
    if not lama and not no_lama:
        click.echo("LaMa недоступна (OCR_LAMA_PYTHON, OCR_LAMA_WEIGHTS): столбца «после» не будет", err=True)
    try:
        lines = preview_frames(frames, out_dir, lama, full)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("\n".join(lines))


@main.command("schema")
def schema_cmd() -> None:
    """JSON Schema строк marks.csv и сайдкара, виды помет и режимы."""
    from ocr_utils_2.library_marks.model import schema

    click.echo(json.dumps(schema(), ensure_ascii=False, indent=2))


@main.command("apply")
@_MARKS
@click.option("--log", required=True, type=_OUT_FILE, callback=output_path, help="Журнал для undo.")
@click.option("--decided-at", type=click.DateTime(["%Y-%m-%d"]), help="Дата разметки (по умолчанию — дата таблицы).")
@click.option("--comment", default="", help="Какие модели применялись (по умолчанию — из столбца decider).")
@click.option("--dry-run", is_flag=True, help="Только показать план.")
def apply_cmd(tables: tuple[Path, ...], log: Path, decided_at: datetime | None, comment: str, dry_run: bool) -> None:
    """Запись *.library_marks.xmp рядом с кадрами (проверяет, что yandex-disk остановлен, и хеш кадра)."""
    from ocr_utils_2.baseline_exclusions.model import reject_session_id
    from ocr_utils_2.library_marks.apply import Provenance, apply_marks
    from ocr_utils_2.spread_marks.apply import ApplyError, write_report

    frames = _load(tables)
    try:
        origin = Provenance("", f"{decided_at:%Y-%m-%d}" if decided_at else "", reject_session_id(comment))
        report = apply_marks(frames.values(), log, origin, dry_run)
    except (ApplyError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    report_path = log.with_suffix(".plan.csv" if dry_run else ".report.csv")
    write_report(report, report_path)
    for outcome in report.outcomes:
        if outcome.status not in ("done", "planned"):
            click.echo(f"{outcome.status}: {outcome.path}: {outcome.detail}")
    counts = {s: report.count(s) for s in ("planned", "done", "skipped", "failed")}
    click.echo(f"{counts} → {report_path}")
    if counts["failed"]:
        raise SystemExit(1)


@main.command("undo")
@click.option("--log", required=True, type=_EXISTING_FILE, help="Журнал apply.")
def undo_cmd(log: Path) -> None:
    """Откатывает запись сайдкаров по журналу (проверяет, что yandex-disk остановлен)."""
    from ocr_utils_2.library_marks.apply import undo
    from ocr_utils_2.spread_marks.apply import ApplyError

    try:
        report = undo(log)
    except ApplyError as exc:
        raise click.ClickException(str(exc)) from exc
    for outcome in report.outcomes:
        if outcome.status != "done":
            click.echo(f"{outcome.status}: {outcome.path}: {outcome.detail}")
    click.echo(f"откачено {report.count('done')} из {len(report.outcomes)}")
    if report.count("failed"):
        raise SystemExit(1)


@main.command("status")
@click.option("--root", "roots", required=True, multiple=True, type=_EXISTING, help="Папка кадров.")
@click.option("--no-hash", is_flag=True, help="Без сверки SHA-256 кадров.")
def status_cmd(roots: tuple[Path, ...], no_hash: bool) -> None:
    """Опись сайдкаров: ok / stale / invalid / orphan."""
    from ocr_utils_2.library_marks.inventory import inventory

    rows = inventory(roots, verify_hash=not no_hash)
    for sidecar, state, _, error in rows:
        if state != "ok":
            click.echo(f"{state}: {sidecar} {error}")
    click.echo(f"{dict(Counter(r[1] for r in rows))}, помет {sum(r[2] for r in rows)}")
