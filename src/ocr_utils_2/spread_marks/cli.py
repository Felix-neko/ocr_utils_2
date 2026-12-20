"""Командная строка отметок разворотов: detect, sheets, check, apply, undo, status, schema."""

from __future__ import annotations

from pathlib import Path

import click

from ocr_utils_2.spread_marks.apply import ApplyError, apply_decisions, load_decisions, undo, write_report
from ocr_utils_2.spread_marks.inventory import inventory, summary, write_inventory
from ocr_utils_2.spread_marks.xmp import SidecarStyle

_DIR = click.Path(file_okay=False, path_type=Path)
_EXISTING_DIR = click.Path(exists=True, file_okay=False, path_type=Path)
_EXISTING_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group()
def main() -> None:
    """Отметки разворотов: лишние кадры в .removed, игнор страницы, «не резать»."""


@main.command("detect")
@click.option("--root", required=True, type=_EXISTING_DIR, help="Корень пака, год или выпуск (только чтение).")
@click.option("--out", "out_dir", required=True, type=_DIR, help="Каталог результатов вне исходников.")
@click.option("--context-root", type=_EXISTING_DIR, help="Где искать соседние выпуски, если --root — один выпуск.")
@click.option("--only", multiple=True, help="Префикс ключа выпуска (1990/10); можно несколько.")
@click.option("--boundary-k", type=click.IntRange(min=1), default=3, show_default=True, help="Граничных кадров.")
@click.option("--jobs", type=click.IntRange(min=1), default=4, show_default=True, help="Процессов пула.")
def detect_cmd(
    root: Path, out_dir: Path, context_root: Path | None, only: tuple[str, ...], boundary_k: int, jobs: int
) -> None:
    """Признаки кадров, похожие пары и кандидаты на отсмотр (frames/pairs/candidates.csv)."""
    from ocr_utils_2.spread_marks.detect import candidates, detect, write_outputs

    measures, pairs = detect(root, jobs, boundary_k, only, context_root)
    found = candidates(measures, pairs, boundary_k)
    paths = write_outputs(measures, pairs, found, out_dir)
    click.echo(f"кадров {len(measures)}, пар {len(pairs)}, кандидатов {len(found)} → {paths['candidates']}")


@main.command("sheets")
@click.option(
    "--out", "out_dir", required=True, type=_EXISTING_DIR, help="Каталог результатов detect, где лежит frames.csv."
)
@click.option("--boundary-k", type=click.IntRange(min=1), default=3, show_default=True, help="Граничных кадров.")
@click.option("--jobs", type=click.IntRange(min=1), default=4, show_default=True, help="Процессов пула.")
@click.option("--all", "all_frames", is_flag=True, help="Ещё сплошные сетки всех кадров (sheets/all).")
def sheets_cmd(out_dir: Path, boundary_k: int, jobs: int, all_frames: bool) -> None:
    """Листы для отсмотра: стыки выпусков, пары, кандидаты «не резать» (в <out>/sheets)."""
    from ocr_utils_2.spread_marks.sheets import build_sheets

    written = build_sheets(out_dir, boundary_k, jobs, all_frames)
    click.echo(f"листов {len(written)} → {out_dir / 'sheets'}")


@main.command("apply")
@click.option("--decisions", required=True, type=_EXISTING_FILE, help="decisions.csv после отсмотра.")
@click.option("--log", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Журнал для undo.")
@click.option("--decider", default="", help="Кто решал, если в строке пусто (модель агента или user).")
@click.option(
    "--sidecar-style",
    type=click.Choice([s.value for s in SidecarStyle]),
    default=SidecarStyle.BASENAME.value,
    show_default=True,
    help="Имя нового сайдкара: IMG_0001.xmp или IMG_0001.jpg.xmp.",
)
@click.option("--dry-run", is_flag=True, help="Только показать план.")
def apply_cmd(decisions: Path, log: Path, decider: str, sidecar_style: str, dry_run: bool) -> None:
    """Перенос в .removed и запись отметок (проверяет, что yandex-disk остановлен, и хеш каждого кадра)."""
    try:
        items = load_decisions(decisions, decider)
        report = apply_decisions(items, log, SidecarStyle(sidecar_style), dry_run)
    except ApplyError as exc:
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
    """Откатывает действия журнала (проверяет, что yandex-disk остановлен)."""
    try:
        report = undo(log)
    except ApplyError as exc:
        raise click.ClickException(str(exc)) from exc
    write_report(report, log.with_suffix(".undo.csv"))
    for outcome in report.outcomes:
        if outcome.status != "done":
            click.echo(f"{outcome.status}: {outcome.path}: {outcome.detail}")
    click.echo(f"откачено {report.count('done')} из {len(report.outcomes)}")


@main.command("status")
@click.option("--root", required=True, type=_EXISTING_DIR, help="Корень пака, год или выпуск (только чтение).")
@click.option("--out", "out_csv", type=click.Path(dir_okay=False, path_type=Path), help="CSV описи.")
@click.option("--no-hash", is_flag=True, help="Без сверки SHA-256: быстро, но замена кадров не видна.")
def status_cmd(root: Path, out_csv: Path | None, no_hash: bool) -> None:
    """Опись отметок: ok / stale / invalid / foreign / orphan и счёт по видам."""
    rows = inventory(root, verify_hash=not no_hash)
    for key, value in summary(rows).items():
        click.echo(f"{key}\t{value}")
    for row in rows:
        if row.state not in ("ok",):
            click.echo(f"{row.state}\t{row.path}\t{row.error}")
    if out_csv is not None:
        write_inventory(rows, out_csv)
        click.echo(f"→ {out_csv}")


@main.command("schema")
@click.option("--out", "out_json", type=click.Path(dir_okay=False, path_type=Path), help="Записать в файл.")
def schema_cmd(out_json: Path | None) -> None:
    """Формальное описание формата: JSON Schema строки decisions.csv и полей сайдкара, словарь тегов."""
    import json

    from ocr_utils_2.spread_marks.marks import schema_document

    text = json.dumps(schema_document(), ensure_ascii=False, indent=2)
    if out_json is None:
        click.echo(text)
    else:
        out_json.write_text(text + "\n", encoding="utf-8")
        click.echo(f"схема → {out_json}")


@main.command("check")
@click.option("--decisions", required=True, type=_EXISTING_FILE, help="decisions.csv (или часть субагента).")
@click.option("--hash/--no-hash", "verify_hash", default=True, show_default=True, help="Сверять SHA-256 кадров.")
def check_cmd(decisions: Path, verify_hash: bool) -> None:
    """Проверка таблицы решений по схеме DecisionRow без записи; с --hash — ещё наличие кадров и их хеш."""
    from ocr_utils_2.spread_marks.marks import file_sha256

    try:
        rows = load_decisions(decisions)
    except ApplyError as exc:
        raise click.ClickException(str(exc)) from exc
    problems = []
    if verify_hash:
        for row in rows:
            if not row.path.is_file():
                problems.append(f"{row.path}: кадра нет")
            elif file_sha256(row.path) != row.sha256:
                problems.append(f"{row.path}: хеш не совпадает")
    if problems:
        raise click.ClickException("\n".join(problems))
    click.echo(f"решений {len(rows)}: схема в порядке" + (", кадры и хеши совпадают" if verify_hash else ""))
