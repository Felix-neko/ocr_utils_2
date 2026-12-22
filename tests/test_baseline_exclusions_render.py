"""Тесты картинок для агентов: ориентация EXIF, сетка в долях кадра, контактные листы, оверлей, CLI."""

import csv
from pathlib import Path

from click.testing import CliRunner
import cv2
import numpy as np
from PIL import Image
import pytest

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.baseline_exclusions.cli import main
from ocr_utils_2.baseline_exclusions.frames import build_inventory, display_size, issue_key, list_frames
from ocr_utils_2.baseline_exclusions.model import Region, RegionKind
from ocr_utils_2.baseline_exclusions.overlay import frame_overlay
from ocr_utils_2.baseline_exclusions.render import (
    View,
    _label_stride,
    _ticks,
    grid_step,
    parse_box,
    window,
)
from ocr_utils_2.baseline_exclusions.sheets import build_sheets

_ORIENTATION = 0x0112


def _frame(path: Path, size: tuple[int, int] = (400, 300), orientation: int = 1) -> Path:
    """Кадр с тёмным квадратом в левом верхнем углу (в хранимой ориентации)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, (250, 250, 250))
    image.paste((0, 0, 0), (0, 0, size[0] // 4, size[1] // 4))
    exif = Image.Exif()
    exif[_ORIENTATION] = orientation
    image.save(path, exif=exif.tobytes())
    return path


def test_display_size_and_window_follow_exif_orientation(tmp_path: Path) -> None:
    frame = _frame(tmp_path / "IMG_0001.jpg", (400, 300), orientation=6)
    assert display_size(frame) == (300, 400)
    image, view = window(frame, max_side=400)
    assert image.shape[:2] == (400, 300)
    assert view.frame_size == (300, 400)
    # Поворот на 90° по часовой: тёмный угол из левого верхнего уходит в правый верхний.
    assert image[:20, -20:].mean() < 60
    assert image[:20, :20].mean() > 200


def test_view_maps_fractions_into_crop() -> None:
    view = View(box=(0.5, 0.25, 1.0, 0.75), scale=2.0, frame_size=(1000, 800))
    assert view.to_canvas(0.5, 0.25) == (0.0, 0.0)
    assert view.to_canvas(0.75, 0.5) == (500.0, 400.0)


@pytest.mark.parametrize(("span", "step"), [(1.0, 50), (0.2, 10), (0.05, 2)])
def test_grid_step_aims_for_about_twenty_lines(span: float, step: int) -> None:
    assert grid_step(span) == step


def test_ticks_are_exact_thousandths() -> None:
    assert _ticks(0.1, 0.3, 50) == [100, 150, 200, 250, 300]
    assert _ticks(0.0999999, 0.1500001, 25) == [100, 125, 150]


def test_label_stride_prevents_overlap() -> None:
    assert _label_stride([0, 50, 100], 40) == 1
    assert _label_stride([0, 20, 40, 60], 45) == 3


def test_parse_box_orders_and_clamps() -> None:
    assert parse_box("0.5,0.6,0.1,1.2") == (0.1, 0.6, 0.5, 1.0)
    with pytest.raises(ValueError, match="пустая"):
        parse_box("0.1,0.1,0.1,0.5")
    with pytest.raises(ValueError, match="x0,y0,x1,y1"):
        parse_box("0.1,0.1,0.5")


def test_inventory_skips_hidden_folders_and_numbers_per_issue(tmp_path: Path) -> None:
    for name in ("IMG_0001.jpg", "IMG_0002.jpg", ".removed/IMG_0003.jpg", ".hidden.jpg"):
        _frame(tmp_path / "1991" / "05" / name)
    _frame(tmp_path / "1991" / "06" / "IMG_0001.jpg")
    assert len(list_frames([tmp_path])) == 3
    records = build_inventory([tmp_path], per_sheet=1, jobs=2)
    assert [(r.issue, r.n, r.sheet) for r in records] == [
        ("1991/05", 1, "1991_05__01.jpg"),
        ("1991/05", 2, "1991_05__02.jpg"),
        ("1991/06", 1, "1991_06__01.jpg"),
    ]
    assert issue_key(tmp_path / "1991" / "05") == "1991/05"
    paths = build_sheets(records, tmp_path / "out", per_sheet=1, jobs=2)
    image = cv2.imread(str(paths[0]))
    assert image is not None
    assert max(image.shape[:2]) <= 1560


def test_overlay_draws_region_and_zone_crops(tmp_path: Path) -> None:
    frame = _frame(tmp_path / "1991" / "05" / "IMG_0001.jpg")
    region = Region(
        kind=RegionKind.CURVED_LINE, points=[(0.5, 0.5), (0.9, 0.5), (0.9, 0.9), (0.5, 0.9)], comment="круг"
    )
    paths = frame_overlay(frame, [region], tmp_path / "ov" / "IMG_0001.jpg", "проба", grid=False)
    assert [p.name for p in paths] == ["IMG_0001.jpg", "IMG_0001__zones.jpg"]
    plain = frame_overlay(frame, [], tmp_path / "ov" / "plain.jpg", grid=False, crops=False)
    pictures = [cv2.imread(str(p)) for p in (paths[0], plain[0])]
    assert pictures[0] is not None
    assert pictures[1] is not None
    drawn, empty = pictures[0].astype(int), pictures[1].astype(int)
    # Снизу у первого ещё легенда и комментарии: сравниваем только кадр под шапкой.
    body_h = drawn.shape[1] * 3 // 4
    rows = min(drawn.shape[0], empty.shape[0]) - 120
    header = 42  # одна строка шапки кеглем 22; шапки различаются числом зон
    changed = np.abs(drawn[header:rows] - empty[header:rows]).sum(axis=2) > 30
    ys, xs = np.nonzero(changed)
    width = drawn.shape[1]
    assert changed.sum() > 0.01 * width * body_h
    # Разметка — только в правой нижней четверти кадра, где полигон (с подписью над ним).
    assert xs.min() >= 0.45 * width
    assert ys.min() >= 0.4 * body_h


def test_cli_check_and_dry_run(tmp_path: Path) -> None:
    frame = _frame(tmp_path / "1991" / "05" / "IMG_0001.jpg")
    regions = tmp_path / "part.regions.csv"
    with regions.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "sha256", "kind", "points", "comment", "decider"])
        writer.writerow([frame, file_sha256(frame), "slanted_text", "0.1,0.1 0.4,0.1 0.4,0.3", "плашка", "test"])
    runner = CliRunner()
    checked = runner.invoke(main, ["check", "--regions", str(regions)])
    assert checked.exit_code == 0, checked.output
    assert "зон 1" in checked.output
    planned = runner.invoke(
        main, ["apply", "--regions", str(regions), "--log", str(tmp_path / "log.jsonl"), "--dry-run"]
    )
    assert planned.exit_code == 0, planned.output
    assert not list(frame.parent.glob("*.xmp"))
    schema = runner.invoke(main, ["schema"])
    assert '"region_columns"' in schema.output


def test_cli_overlay_only_accepts_stem_and_rejects_unknown(tmp_path: Path) -> None:
    frame = _frame(tmp_path / "1991" / "05" / "IMG_0001.jpg")
    regions = tmp_path / "part.regions.csv"
    with regions.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "sha256", "kind", "points", "comment", "decider"])
        writer.writerow([frame, file_sha256(frame), "curved_line", "0.5,0.5 0.9,0.5 0.9,0.9", "дуга", "test"])
    runner = CliRunner()
    base = ["overlay", "--regions", str(regions), "--out", str(tmp_path / "ov"), "--no-grid", "--no-crops"]
    drawn = runner.invoke(main, [*base, "--only", "IMG_0001"])
    assert drawn.exit_code == 0, drawn.output
    assert "кадров: 1" in drawn.output
    unknown = runner.invoke(main, [*base, "--only", "IMG_0002"])
    assert unknown.exit_code != 0
    assert "IMG_0002" in unknown.output
