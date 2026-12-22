"""Сличение двух разметок: доля совпадения, пропуски и лишнее, цвета на картинке."""

from __future__ import annotations

import csv
from pathlib import Path

from click.testing import CliRunner
import cv2
import numpy as np
import pytest

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.baseline_exclusions.cli import main
from ocr_utils_2.baseline_exclusions.compare import compare_overlay
from ocr_utils_2.baseline_exclusions.model import REGION_FIELDS, Region, RegionKind


def _frame(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((600, 800, 3), 255, np.uint8))
    return path


def _box(x0: float, y0: float, x1: float, y1: float, comment: str) -> Region:
    return Region(kind=RegionKind.SLANTED_LINE, points=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)], comment=comment)


def test_agreement_counts_overlap_missed_and_extra(tmp_path: Path) -> None:
    frame = _frame(tmp_path / "05" / "IMG_0001.jpg")
    first = [_box(0.1, 0.1, 0.3, 0.3, "общая"), _box(0.6, 0.1, 0.8, 0.3, "пропуск")]
    second = [_box(0.1, 0.1, 0.3, 0.3, "общая"), _box(0.6, 0.6, 0.8, 0.8, "лишняя")]
    out = tmp_path / "cmp.jpg"
    result = compare_overlay(frame, first, second, ("Opus", "Sonnet"), out)
    assert result.iou == pytest.approx(1 / 3, abs=0.02)
    assert (result.first_found, result.second_found) == (1, 1)
    assert result.missed == ("пропуск",)
    assert result.extra == ("лишняя",)
    assert out.is_file()


def test_empty_markups_agree(tmp_path: Path) -> None:
    result = compare_overlay(_frame(tmp_path / "a.jpg"), [], [], ("A", "B"), tmp_path / "cmp.jpg")
    assert result.iou == 1.0


def test_cli_compare_takes_common_frames(tmp_path: Path) -> None:
    frames = [_frame(tmp_path / "1991" / "05" / f"IMG_000{i}.jpg") for i in (1, 2)]
    tables = []
    for name, used in (("a", frames), ("b", frames[:1])):
        table = tmp_path / f"{name}.csv"
        with table.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(REGION_FIELDS)
            for frame in used:
                values = {"path": frame, "sha256": file_sha256(frame), "kind": "slanted_line", "comment": "угол"}
                values |= {"points": "0.1,0.1 0.3,0.1 0.3,0.3", "decider": "test"}
                writer.writerow([values[column] for column in REGION_FIELDS])
        tables.append(table)
    out = tmp_path / "out"
    args = ["compare", "--first", str(tables[0]), "--second", str(tables[1]), "--names", "Opus", "Sonnet"]
    result = CliRunner().invoke(main, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert len(list(out.glob("*__compare.jpg"))) == 1
    assert "IoU 1.00" in result.output
