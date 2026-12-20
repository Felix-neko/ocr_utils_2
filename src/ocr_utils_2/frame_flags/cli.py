"""Поиск повторно снятых разворотов и отрисовка пар."""

from pathlib import Path

import click

from ocr_utils_2._review import output_path
from ocr_utils_2.frame_flags.neighbors import neighbor_scores, write_scores
from ocr_utils_2.frame_flags.sheets import pair_sheet
from ocr_utils_2.spread_defects.frames import iter_issue


@click.group()
def main() -> None:
    """Сравнение соседних кадров выпуска."""


@main.command()
@click.option("--input-dir", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--out", required=True, callback=output_path, type=click.Path(dir_okay=False, path_type=Path), help="CSV пар."
)
@click.option("--jobs", type=click.IntRange(min=1), default=4, show_default=True, help="Процессов пула.")
def neighbors(input_dir: Path, out: Path, jobs: int) -> None:
    """Похожесть кадров через 1 и 2 по порядку: кандидаты в повторную съёмку разворота."""
    paths = [frame.path for frame in iter_issue(input_dir, input_dir.parent)]
    scores = neighbor_scores(paths, jobs)
    write_scores(scores, out)
    click.echo(f"{len(scores)} пар → {out}")


@main.command("pair-sheet")
@click.argument("frame_a", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("frame_b", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--out", required=True, callback=output_path, type=click.Path(dir_okay=False, path_type=Path), help="JPEG листа."
)
@click.option(
    "--width", type=click.IntRange(min=1), default=1600, show_default=True, help="Ширина каждого кадра на листе, px."
)
def pair_sheet_cmd(frame_a: Path, frame_b: Path, out: Path, width: int) -> None:
    """Два кадра рядом крупно — решить, какая страница поднята или закрыта."""
    click.echo(pair_sheet(frame_a, frame_b, out, width))
