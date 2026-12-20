"""Сводки общей и зональной резкости папки разворотов."""

from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import math
from multiprocessing import get_context
from pathlib import Path

import click

from ocr_utils_2._review import init_worker, output_path
from ocr_utils_2.defocus_detection.analysis import TITLES, FocusResult, analyze_file
from ocr_utils_2.defocus_detection.zonal import AXES, DIRECTIONS
from ocr_utils_2.spread_defects.frames import FRAME_SUFFIXES


def _write_csv(path: Path, results: list[FocusResult]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "rank",
                "file",
                "score",
                "tag",
                "dom",
                "zonal_drop",
                "zonal_axis",
                *(f"zonal_drop_{axis}" for axis in DIRECTIONS),
                "zonal_sharp_band",
                "zonal_soft_band",
                "zonal_bands",
                "printed_tiles",
                "tiles",
                "width",
                "height",
                "error",
            ]
        )
        for position, row in enumerate(results, 1):
            zone = row.zonal
            writer.writerow(
                [
                    position,
                    str(row.path),
                    row.score,
                    row.tag,
                    row.score,
                    zone.drop if zone else "",
                    zone.axis if zone else "",
                    *(zone.drops.get(axis, "") if zone else "" for axis in DIRECTIONS),
                    zone.best if zone else "",
                    zone.worst if zone else "",
                    zone.n_bands if zone else "",
                    row.n_printed,
                    row.n_tiles,
                    row.width,
                    row.height,
                    row.error,
                ]
            )


def _write_retake(path: Path, results: list[FocusResult]) -> None:
    tagged = [row for row in results if row.tag]
    if path.suffix.lower() == ".csv":
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["file", "tag", "score"])
            writer.writerows((row.path, row.tag, row.score) for row in tagged)
        return
    width = max(map(len, TITLES.values()))
    lines = [f"{TITLES[row.tag]:<{width}} {row.score:8.3f}  {row.path}\n" for row in tagged]
    path.write_text("".join(lines), encoding="utf-8")


@click.command()
@click.argument("folder", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--recursive", "-r", is_flag=True)
@click.option("--tag-preset", type=click.Choice(["dom-si"]), default="dom-si", show_default=True)
@click.option("--worst-percent", type=click.FloatRange(0, 100), default=30)
@click.option("--zonal-percent", type=click.FloatRange(0, 100), default=30)
@click.option("--zonal-axis", type=click.Choice(AXES), default="all")
@click.option("--workers", "-j", type=click.IntRange(min=1), default=2)
@click.option("--csv", "csv_file", callback=output_path, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--txt-report", callback=output_path, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--retake-list", callback=output_path, type=click.Path(dir_okay=False, path_type=Path))
def main(
    folder: Path,
    recursive: bool,
    tag_preset: str,
    worst_percent: float,
    zonal_percent: float,
    zonal_axis: str,
    workers: int,
    csv_file: Path | None,
    txt_report: Path | None,
    retake_list: Path | None,
) -> None:
    """Оценивает резкость JPEG, PNG и TIFF. Доли худших влияют только на текстовую сводку."""
    files = sorted(
        path
        for path in folder.glob("**/*" if recursive else "*")
        if path.suffix.lower() in FRAME_SUFFIXES | {".png"}
        and path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(folder).parts[:-1])
    )
    if not files:
        raise click.ClickException("Нет фотографий в папке")
    with ProcessPoolExecutor(workers, mp_context=get_context("forkserver"), initializer=init_worker) as pool:
        results = list(pool.map(partial(analyze_file, axis=zonal_axis), files))
    results.sort(key=lambda row: row.score if math.isfinite(row.score) else math.inf)
    zones = sorted(((row.zonal, row.path) for row in results if row.zonal), key=lambda item: -item[0].drop)
    lines = [f"Общая резкость ({tag_preset}), всего кадров {len(results)}"]
    lines.extend(f"{row.score:.3f}  {row.path}" for row in results[: math.ceil(len(results) * worst_percent / 100)])
    lines.extend(["", f"Зональный расфокус, измерено кадров {len(zones)}"])
    lines.extend(
        f"{z.drop:+.0%}  {z.where()}  {path}" for z, path in zones[: math.ceil(len(zones) * zonal_percent / 100)]
    )
    lines.extend(["", "Кандидаты по абсолютному порогу"])
    lines.extend(f"{TITLES[row.tag]}  {row.score:.3f}  {row.path}" for row in results if row.tag)
    lines.extend(f"Ошибка чтения {row.path} — {row.error}" for row in results if row.error)
    report = "\n".join(lines) + "\n"
    click.echo(report, nl=False)
    for path in (csv_file, txt_report, retake_list):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    if csv_file:
        _write_csv(csv_file, results)
    if txt_report:
        txt_report.write_text(report, encoding="utf-8")
    if retake_list:
        _write_retake(retake_list, results)
