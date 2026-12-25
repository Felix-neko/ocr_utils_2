"""Командная строка запретных зон: sheets, grid, ring, overlay, compare, check, schema, apply, undo, status,
quota.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path

import click

from ocr_utils_2.baseline_exclusions.model import Region, RegionsError
from ocr_utils_2.baseline_exclusions.ring import RING_WIDTH, ring_halves

_DIR = click.Path(file_okay=False, path_type=Path)
_EXISTING_DIR = click.Path(exists=True, file_okay=False, path_type=Path)
_EXISTING_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
_EXISTING = click.Path(exists=True, path_type=Path)
_OUT_FILE = click.Path(dir_okay=False, path_type=Path)
_LOGOS = click.option("--logos", is_flag=True, help="Разрешить зоны logo (мелкие логотипы); по умолчанию это ошибка.")


@click.group()
def main() -> None:
    """Запретные зоны для опорных линий: триаж по листам, полигоны, сайдкары *.baseline_exclusions.xmp."""


@main.command("sheets")
@click.option("--root", "roots", required=True, multiple=True, type=_EXISTING, help="Папка кадров; можно несколько.")
@click.option("--out", "out_dir", required=True, type=_DIR, help="Каталог результатов вне исходников и Я.Диска.")
@click.option("--per-sheet", type=click.IntRange(1, 12), default=6, show_default=True, help="Кадров на лист.")
@click.option("--jobs", type=click.IntRange(min=1), default=8, show_default=True, help="Потоков.")
def sheets_cmd(roots: tuple[Path, ...], out_dir: Path, per_sheet: int, jobs: int) -> None:
    """Опись кадров (<out>/frames.csv) и контактные листы для триажа (<out>/sheets)."""
    from ocr_utils_2.baseline_exclusions.frames import build_inventory, write_frames_csv
    from ocr_utils_2.baseline_exclusions.sheets import build_sheets

    records = build_inventory(roots, per_sheet, jobs)
    write_frames_csv(records, out_dir / "frames.csv")
    written = build_sheets(records, out_dir / "sheets", per_sheet, jobs)
    issues = len({r.issue for r in records})
    click.echo(f"выпусков {issues}, кадров {len(records)}, листов {len(written)} → {out_dir / 'sheets'}")


@main.command("grid")
@click.argument("frame", type=_EXISTING_FILE)
@click.option("--out", required=True, type=_OUT_FILE, help="Куда записать JPEG сетки.")
@click.option("--box", default="", help="Вырез x0,y0,x1,y1 в долях кадра (0.000…1.000); без него — кадр целиком.")
@click.option("--max-side", type=click.IntRange(400, 2400), default=1560, show_default=True, help="Длинная сторона.")
def grid_cmd(frame: Path, out: Path, box: str, max_side: int) -> None:
    """Кадр или вырез с подписанной сеткой в долях кадра — по ней ставятся точки полигонов."""
    from ocr_utils_2.baseline_exclusions.render import grid_picture, parse_box

    try:
        window = parse_box(box) if box else None
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--box") from exc
    click.echo(grid_picture(frame, window, out, max_side))


@main.command("ring")
@click.argument("frame", type=_EXISTING_FILE)
@click.option("--points", required=True, help="Внешний контур круга: x,y x,y ... в долях кадра.")
@click.option("--width", type=float, default=RING_WIDTH, show_default=True, help="Ширина кольца, доля ширины кадра.")
def ring_cmd(frame: Path, points: str, width: float) -> None:
    """Две половины кольца по контуру круга: круг закрыт, текст внутри остаётся опорой."""
    from ocr_utils_2.baseline_exclusions.frames import display_size
    from ocr_utils_2.baseline_exclusions.model import AGENT_DIGITS, format_points, parse_points

    try:
        halves = ring_halves(parse_points(points), display_size(frame), width)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    for half in halves:
        click.echo(format_points(half, digits=AGENT_DIGITS))


@main.command("overlay")
@click.option("--regions", "regions_csv", multiple=True, type=_EXISTING_FILE, help="regions.csv; можно несколько.")
@click.option("--root", "roots", multiple=True, type=_EXISTING, help="Папка, где уже записаны сайдкары.")
@click.option("--out", "out_dir", required=True, type=_DIR, help="Каталог оверлеев.")
@click.option("--only", multiple=True, help="Только кадр по имени (IMG_0250 или IMG_0250.jpg); можно несколько.")
@click.option("--no-grid", is_flag=True, help="Без сетки в долях кадра.")
@click.option("--no-crops", is_flag=True, help="Без вырезов зон.")
def overlay_cmd(
    regions_csv: tuple[Path, ...],
    roots: tuple[Path, ...],
    out_dir: Path,
    only: tuple[str, ...],
    no_grid: bool,
    no_crops: bool,
) -> None:
    """Оверлеи зон из таблиц агентов (--regions) или из сайдкаров рядом с кадрами (--root)."""
    from ocr_utils_2.baseline_exclusions.frames import issue_key, issue_slug
    from ocr_utils_2.baseline_exclusions.inventory import frame_for, list_sidecars
    from ocr_utils_2.baseline_exclusions.overlay import frame_overlay
    from ocr_utils_2.baseline_exclusions.tables import load_regions
    from ocr_utils_2.baseline_exclusions.xmp import ExclusionState, read_exclusions

    if bool(regions_csv) == bool(roots):
        raise click.UsageError("нужно ровно одно из --regions и --root")
    jobs: list[tuple[Path, list[Region], str]] = []
    try:
        if regions_csv:
            for frame in load_regions(regions_csv).values():
                jobs.append((frame.path, list(frame.regions), "из regions.csv"))
        else:
            for sidecar in list_sidecars(roots):
                image = frame_for(sidecar)
                if image is None:
                    click.echo(f"orphan: {sidecar}")
                    continue
                reading = read_exclusions(image)
                if reading.state != ExclusionState.OK:
                    click.echo(f"{reading.state.value}: {sidecar} {reading.error}")
                    continue
                jobs.append((image, list(reading.regions), f"из {sidecar.name}"))
    except RegionsError as exc:
        raise click.ClickException(str(exc)) from exc
    if only:
        # Имя кадра можно дать и без расширения: «IMG_0250» и «IMG_0250.jpg».
        wanted = set(only)
        jobs = [job for job in jobs if job[0].name in wanted or job[0].stem in wanted]
        known = {j[0].name for j in jobs} | {j[0].stem for j in jobs}
        missing = sorted(wanted - known)
        if missing:
            raise click.ClickException(f"нет разметки для кадров: {', '.join(missing)}")
    count = 0
    for image, regions, title in jobs:
        name = f"{issue_slug(issue_key(image.parent))}__{image.stem}.jpg"
        for path in frame_overlay(image, regions, out_dir / name, title, not no_grid, not no_crops):
            click.echo(path)
        count += 1
    click.echo(f"оверлеев нарисовано для кадров: {count} → {out_dir}")


@main.command("compare")
@click.option("--first", "first_csv", required=True, multiple=True, type=_EXISTING_FILE, help="regions.csv первой.")
@click.option("--second", "second_csv", required=True, multiple=True, type=_EXISTING_FILE, help="regions.csv второй.")
@click.option("--names", nargs=2, default=("A", "B"), show_default=True, help="Названия разметок для легенды.")
@click.option("--out", "out_dir", required=True, type=_DIR, help="Каталог картинок и compare.csv.")
def compare_cmd(
    first_csv: tuple[Path, ...], second_csv: tuple[Path, ...], names: tuple[str, str], out_dir: Path
) -> None:
    """Две разметки одних кадров на одной картинке разными цветами; берутся кадры, которые есть в обеих."""
    from ocr_utils_2.baseline_exclusions.compare import compare_overlay
    from ocr_utils_2.baseline_exclusions.frames import issue_key, issue_slug
    from ocr_utils_2.baseline_exclusions.tables import load_regions

    try:
        first, second = load_regions(first_csv), load_regions(second_csv)
    except RegionsError as exc:
        raise click.ClickException(str(exc)) from exc
    common = [path for path in first if path in second]
    if not common:
        raise click.ClickException("общих кадров нет")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "compare.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "iou", "first", "first_found", "second", "second_found", "missed", "extra"])
        for path in common:
            out = out_dir / f"{issue_slug(issue_key(path.parent))}__{path.stem}__compare.jpg"
            r = compare_overlay(path, first[path].regions, second[path].regions, names, out)
            row = [path, f"{r.iou:.3f}", r.first, r.first_found, r.second, r.second_found]
            writer.writerow([*row, "; ".join(r.missed), "; ".join(r.extra)])
            click.echo(
                f"{path.name}: IoU {r.iou:.2f}, найдено {r.first_found}/{r.first}, лишних {len(r.extra)} → {out}"
            )


@main.command("check")
@click.option("--regions", "regions_csv", multiple=True, type=_EXISTING_FILE, help="regions.csv; можно несколько.")
@click.option("--suspects", "suspects_csv", multiple=True, type=_EXISTING_FILE, help="suspects.csv.")
@click.option("--no-hash", is_flag=True, help="Без сверки SHA-256 кадров.")
@_LOGOS
def check_cmd(regions_csv: tuple[Path, ...], suspects_csv: tuple[Path, ...], no_hash: bool, logos: bool) -> None:
    """Проверка таблиц агентов без записи: схема строк, точки полигонов, наличие и хеши кадров."""
    from ocr_utils_2.baseline_exclusions.tables import check_hashes, forbid_logos, load_regions, load_suspects

    if not regions_csv and not suspects_csv:
        raise click.UsageError("нужно --regions или --suspects")
    try:
        frames = load_regions(regions_csv) if regions_csv else {}
        if not logos:
            forbid_logos(frames.values())
        suspects = load_suspects(suspects_csv) if suspects_csv else []
    except RegionsError as exc:
        raise click.ClickException(str(exc)) from exc
    items = [(f.path, f.sha256) for f in frames.values()] + [(s.path, s.sha256) for s in suspects]
    errors = [] if no_hash else check_hashes(items)
    if errors:
        raise click.ClickException("\n".join(errors))
    regions = sum(len(f.regions) for f in frames.values())
    click.echo(f"ok: размечено кадров {len(frames)} (зон {regions}), подозрительных {len(suspects)}")


@main.command("schema")
@click.option("--out", "out_json", type=_OUT_FILE, help="Куда записать JSON (иначе — в stdout).")
def schema_cmd(out_json: Path | None) -> None:
    """JSON Schema строк suspects.csv и regions.csv, поля сайдкара, виды зон."""
    from ocr_utils_2.baseline_exclusions.model import schema

    text = json.dumps(schema(), ensure_ascii=False, indent=2)
    if out_json is None:
        click.echo(text)
    else:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(text + "\n", encoding="utf-8")
        click.echo(out_json)


@main.command("apply")
@click.option("--regions", "regions_csv", required=True, multiple=True, type=_EXISTING_FILE, help="regions.csv.")
@click.option("--log", required=True, type=_OUT_FILE, help="Журнал для undo.")
@click.option("--decider", default="", help="Кто размечал (по умолчанию — столбец decider).")
@click.option("--decided-at", type=click.DateTime(["%Y-%m-%d"]), help="Дата разметки (по умолчанию — дата таблицы).")
@click.option("--comment", default="", help="Какие модели применялись (по умолчанию — из столбца decider).")
@click.option("--dry-run", is_flag=True, help="Только показать план.")
@_LOGOS
def apply_cmd(
    regions_csv: tuple[Path, ...],
    log: Path,
    decider: str,
    decided_at: datetime | None,
    comment: str,
    dry_run: bool,
    logos: bool,
) -> None:
    """Запись сайдкаров *.baseline_exclusions.xmp (проверяет, что yandex-disk остановлен, и хеш кадра)."""
    from ocr_utils_2.baseline_exclusions.apply import Provenance, apply_regions
    from ocr_utils_2.baseline_exclusions.model import reject_session_id
    from ocr_utils_2.baseline_exclusions.tables import forbid_logos, load_regions
    from ocr_utils_2.spread_marks.apply import ApplyError, write_report

    try:
        frames = load_regions(regions_csv)
        if not logos:
            forbid_logos(frames.values())
        # Проверка до записи: иначе ошибка всплыла бы посреди партии.
        when = f"{decided_at:%Y-%m-%d}" if decided_at else ""
        origin = Provenance(reject_session_id(decider), when, reject_session_id(comment))
        report = apply_regions(frames.values(), log, origin, dry_run)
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
    from ocr_utils_2.baseline_exclusions.apply import undo
    from ocr_utils_2.spread_marks.apply import ApplyError, write_report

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
@click.option("--root", "roots", required=True, multiple=True, type=_EXISTING_DIR, help="Папка кадров.")
@click.option("--out", "out_csv", type=_OUT_FILE, help="CSV описи.")
@click.option("--no-hash", is_flag=True, help="Без сверки SHA-256 кадров.")
def status_cmd(roots: tuple[Path, ...], out_csv: Path | None, no_hash: bool) -> None:
    """Опись сайдкаров запретных зон: ok / stale / invalid / orphan."""
    from ocr_utils_2.baseline_exclusions.inventory import inventory, summary, write_inventory

    rows = inventory(roots, verify_hash=not no_hash)
    for row in rows:
        if row.state != "ok":
            click.echo(f"{row.state}: {row.sidecar} {row.error}")
    if out_csv is not None:
        write_inventory(rows, out_csv)
    click.echo(f"{summary(rows)}" + (f" → {out_csv}" if out_csv else ""))


@main.command("quota")
@click.option(
    "--engine",
    "engines",
    multiple=True,
    type=click.Choice(["claude", "codex", "agy", "all"]),
    default=("claude",),
    help="Движок; можно несколько.",
)
@click.option("--window", default="", help="Только окно 5h или weekly; без него — все.")
@click.option("--group", default="", help="Только группы моделей, чьё название содержит эту строку, например Gemini.")
@click.option("--reserve", type=click.FloatRange(0, 100), help="Код 3, если осталось не больше стольких процентов.")
def quota_cmd(engines: tuple[str, ...], window: str, group: str, reserve: float | None) -> None:
    """Остаток лимита ИИ-движка. Код 0 — можно продолжать, 3 — остаток исчерпан до --reserve, 1 — не прочитан."""
    from ocr_utils_2.baseline_exclusions.quota import READERS, QuotaError, QuotaWindow, exhausted, read_quota

    names = list(READERS) if "all" in engines else list(dict.fromkeys(engines))
    windows: list[QuotaWindow] = []
    failed = False
    for name in names:
        try:
            windows += read_quota(name, window, group)
        except QuotaError as exc:
            failed = True
            click.echo(f"ошибка: {exc}", err=True)
    for w in windows:
        click.echo(f"{w.engine} {w.window} [{w.group}]: осталось {w.left:g} %, до {w.resets or 'неизвестно'}")
    low = exhausted(windows, reserve) if reserve is not None else []
    if low:
        click.echo(f"СТОП: осталось не больше {reserve:g} %: " + ", ".join(f"{w.engine} {w.window}" for w in low))
        raise SystemExit(3)
    if failed:
        raise SystemExit(1)
