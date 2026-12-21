"""Проверки команд стенда на небольших искусственных кадрах."""

import csv
from pathlib import Path
from random import Random
import subprocess
from unittest.mock import patch

from click.testing import CliRunner
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pytest

from ocr_utils_2.defocus_detection.analysis import FocusResult
from ocr_utils_2.defocus_detection.cli import main as focus
from ocr_utils_2.frame_flags.cli import main as pairs
from ocr_utils_2.spread_defects.cli import main as spreads
from ocr_utils_2.spread_defects.tesseract import tesseract_tsv


@pytest.fixture
def page() -> Image.Image:
    # Неодинаковые штрихи дают различимые ключевые точки и достаточно печатных участков для DOM.
    image = Image.new("L", (1200, 820), 238)
    draw = ImageDraw.Draw(image)
    rng = Random(10)
    for y in range(30, 780, 36):
        for x in range(40, 1140, 20):
            draw.rectangle((x, y, x + rng.randint(3, 13), y + rng.randint(12, 26)), fill=rng.randint(10, 55))
    return image


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_akaze_detects_retake_across_a_blank_frame(tmp_path: Path, page: Image.Image) -> None:
    issue = tmp_path / "ЭКО" / "06"
    issue.mkdir(parents=True)
    first, last = issue / "кадр_8.tif", issue / "кадр_10.tif"
    page.save(first)
    Image.new("L", page.size, 255).save(issue / "кадр_9.jpg")
    page.save(last)
    out = tmp_path / "pairs.csv"
    runner = CliRunner()
    args = ["neighbors", "--input-dir", str(issue), "--out", str(out), "--jobs", "1"]
    result = runner.invoke(pairs, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    rows = read_rows(out)
    assert len(rows) == 3
    assert [(r["frame_a"], r["frame_b"]) for r in rows if float(r["share"]) >= 0.06] == [(first.name, last.name)]
    assert max(float(r["share"]) for r in rows) > 0.95
    assert [(r["frame_a"], r["frame_b"]) for r in rows if r["same_spread"] == "1"] == [(first.name, last.name)]

    sheet = tmp_path / "pair.jpg"
    args = ["pair-sheet", str(first), str(last), "--width", "300", "--out", str(sheet)]
    result = runner.invoke(pairs, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    with Image.open(sheet) as image:
        assert image.format == "JPEG"
        assert image.width > 600


def test_focus_reports_blur_and_unreadable_file(tmp_path: Path, page: Image.Image) -> None:
    issue = tmp_path / "06"
    issue.mkdir()
    page.save(issue / "sharp.tif")
    page.filter(ImageFilter.GaussianBlur(radius=2.4)).save(issue / "soft.tif")
    (issue / "bad.jpg").write_bytes(b"bad")
    out, retakes = tmp_path / "focus.csv", tmp_path / "retake.csv"
    args = [str(tmp_path), "-r", "-j", "1", "--csv", str(out), "--retake-list", str(retakes)]
    result = CliRunner().invoke(focus, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    rows = {Path(r["file"]).name: r for r in read_rows(out)}
    assert rows["bad.jpg"]["error"]
    assert rows["soft.tif"]["tag"] == "defocus_heavy"
    assert not rows["sharp.tif"]["tag"]
    assert float(rows["soft.tif"]["dom"]) < float(rows["sharp.tif"]["dom"])
    assert [r["file"] for r in read_rows(retakes)] == [str(issue / "soft.tif")]


@pytest.mark.parametrize(
    ("score", "tag"),
    [(2.92, "defocus_medium"), (2.96, "defocus_light"), (3.0, "defocus_ultralight"), (3.04, "")],
)
def test_dom_threshold_is_strict(score: float, tag: str) -> None:
    assert FocusResult(Path("photo.jpg"), score=score).tag == tag


def test_tesseract_reads_gray_pixels_and_skips_tsv_header() -> None:
    gray = np.arange(6, dtype=np.uint8).reshape((2, 3))[:, ::-1]
    with patch("ocr_utils_2.spread_defects.tesseract.subprocess.run") as run:
        run.return_value = subprocess.CompletedProcess(["tesseract"], 0, stdout=b"head\n5\t42\n")
        assert tesseract_tsv(gray) == ["5\t42"]
    assert run.call_args.args[0] == ["tesseract", "stdin", "stdout", "--psm", "11", "-l", "rus", "tsv"]
    assert run.call_args.kwargs["input"] == b"P5\n3 2\n255\n" + gray.tobytes()


def test_features_retry_failed_input_and_reuse_success(tmp_path: Path, page: Image.Image) -> None:
    root = tmp_path / "input"
    issue = root / "06"
    issue.mkdir(parents=True)
    (issue / "2.jpg").write_bytes(b"bad")
    page.save(issue / "10.tif")
    out = tmp_path / "out"
    args = ["features", "--root", str(root), "--out-root", str(out), "--jobs", "1"]
    runner = CliRunner()
    result = runner.invoke(spreads, args, catch_exceptions=False)
    assert result.exit_code == 1
    summary = out / "features.csv"
    rows = read_rows(summary)
    assert rows[0]["error"]
    assert not rows[1]["error"]
    page.save(issue / "2.jpg")
    result = runner.invoke(spreads, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert "считать 1," in result.output
    rows = read_rows(summary)
    assert [r["key"] for r in rows] == ["06/2.jpg", "06/10.tif"]
    assert all(r["issue"] == "06" and not r["error"] for r in rows)
    assert read_rows(out / "motion" / "frames.csv") == rows


def test_motion_sheets_require_frame_rule_scores(tmp_path: Path) -> None:
    folder = tmp_path / "motion"
    folder.mkdir()
    (folder / "zone_frames.csv").write_text("key,zones\nIMG_0044.jpg,0\n")
    (folder / "zones.csv").write_text("")
    args = ["motion-zone-sheets", "--out-root", str(tmp_path)]
    result = CliRunner().invoke(spreads, args, catch_exceptions=False)
    assert result.exit_code == 1
    assert "motion-rank" in result.output

    (folder / "scores.csv").write_text(
        "key,agree_peak,mid_at_peak_rel,row,col\nIMG_0044.jpg,6.48,1.37,6,4\nIMG_0081.jpg,7.48,1.29,11,16\n"
    )
    result = CliRunner().invoke(spreads, args, catch_exceptions=False)
    assert result.exit_code == 1
    assert "motion-zones" in result.output


def test_motion_zones_require_all_maps(tmp_path: Path) -> None:
    (tmp_path / "glyphs.csv").write_text("key,issue,path,fold_x\n06/IMG_0044.jpg,06,IMG_0044.jpg,1200\n")
    result = CliRunner().invoke(spreads, ["motion-zones", "--out-root", str(tmp_path)], catch_exceptions=False)
    assert result.exit_code == 1
    assert "06/IMG_0044.jpg" in result.output
    assert "features" in result.output
    assert "pass2" in result.output
