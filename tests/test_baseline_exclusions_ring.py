"""Кольцо вместо сплошного круга и выключатель мелких логотипов."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from click.testing import CliRunner
import cv2
import numpy as np
import pytest

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.baseline_exclusions.cli import main
from ocr_utils_2.baseline_exclusions.model import REGION_FIELDS, Region, RegionKind, RegionsError
from ocr_utils_2.baseline_exclusions.ring import ring_halves

SIZE = (1000, 500)


def _circle(radius: float, count: int = 20) -> list[tuple[float, float]]:
    """Окружность радиуса ``radius`` px в центре кадра ``SIZE``, в долях."""
    angles = [2 * math.pi * i / count for i in range(count)]
    return [(0.5 + radius * math.cos(a) / SIZE[0], 0.5 + radius * math.sin(a) / SIZE[1]) for a in angles]


@pytest.mark.parametrize("count", [16, 21])
def test_ring_covers_line_and_leaves_inside_free(count: int) -> None:
    mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    for half in ring_halves(_circle(200, count), SIZE, 0.02):
        region = Region(kind=RegionKind.CURVED_LINE, points=half, comment="половина кольца")
        pixels = np.array([(x * SIZE[0], y * SIZE[1]) for x, y in region.points]).round().astype(np.int32)
        cv2.fillPoly(mask, [pixels], 1)
    for degree in range(0, 360, 3):
        cos, sin = math.cos(math.radians(degree)), math.sin(math.radians(degree))
        assert mask[round(250 + 190 * sin), round(500 + 190 * cos)] == 1, degree
        assert mask[round(250 + 170 * sin), round(500 + 170 * cos)] == 0, degree
    assert mask[250, 500] == 0


def test_ring_rejects_small_circle_and_few_points() -> None:
    with pytest.raises(RegionsError, match="целиком"):
        ring_halves(_circle(30), SIZE, 0.02)
    with pytest.raises(RegionsError, match="точек"):
        ring_halves(_circle(200, 6), SIZE, 0.02)


def _logo_table(tmp_path: Path) -> Path:
    frame = tmp_path / "IMG_0001.jpg"
    assert cv2.imwrite(str(frame), np.full((40, 60, 3), 255, np.uint8))
    table = tmp_path / "part.regions.csv"
    with table.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, REGION_FIELDS)
        writer.writeheader()
        row = {"path": frame, "sha256": file_sha256(frame), "kind": "logo", "points": "0.1,0.1 0.3,0.1 0.3,0.3"}
        writer.writerow({**row, "comment": "значок", "decider": "test"})
    return table


@pytest.mark.parametrize("command", ["check", "apply"])
def test_logos_are_off_by_default(tmp_path: Path, command: str) -> None:
    args = [command, "--regions", str(_logo_table(tmp_path))]
    if command == "apply":
        args += ["--log", str(tmp_path / "log.jsonl"), "--dry-run"]
    refused = CliRunner().invoke(main, args)
    assert refused.exit_code != 0
    assert "--logos" in refused.output
    allowed = CliRunner().invoke(main, [*args, "--logos"])
    assert allowed.exit_code == 0, allowed.output


def test_cli_ring_prints_two_polygons(tmp_path: Path) -> None:
    frame = tmp_path / "IMG_0001.jpg"
    assert cv2.imwrite(str(frame), np.full((SIZE[1], SIZE[0], 3), 255, np.uint8))
    points = " ".join(f"{x:.3f},{y:.3f}" for x, y in _circle(200))
    result = CliRunner().invoke(main, ["ring", str(frame), "--points", points])
    assert result.exit_code == 0, result.output
    assert len(result.output.strip().splitlines()) == 2
