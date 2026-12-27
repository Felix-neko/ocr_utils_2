"""Продолжение линий и дуг на графике. Контроль с известным исходным контуром."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
import pytest

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import bridges, line_art  # type: ignore[import-not-found]

Image = NDArray[np.uint8]
BOX = (5, 10, 210, 140)


def _line() -> Image:
    picture = np.full((160, 220, 3), 245, np.uint8)
    picture[33:38, 20:202] = 24
    picture[33:38, 102:110] = 245
    return picture


@pytest.mark.parametrize("vertical", [False, True])
def test_only_the_gap_and_only_by_request(vertical: bool) -> None:
    sheet = _line()
    box = BOX
    if vertical:
        sheet = sheet.swapaxes(0, 1).copy()
        box = (10, 5, 140, 210)
    before = sheet.copy()
    base, _ = line_art.repair(sheet, [box])
    (choice,) = bridges.suggest(base, [box, box])
    result, mask = line_art.repair(sheet, [box], joins=[choice.ends])
    assert np.array_equal(before, sheet)
    assert np.array_equal(mask == 191, np.any(result != base, axis=2))
    if vertical:
        result, mask = cv2.transpose(result), mask.T
    assert result[35, 20:202].max() < 128
    assert not mask[:33].any()
    assert not mask[38:].any()
    assert not mask[:, :102].any()
    assert not mask[:, 110:].any()


@pytest.mark.parametrize("radius", [24, 32, 36, 42, 55, 80])
def test_circle_follows_arc_instead_of_chord(radius: int) -> None:
    sheet = np.full((160, 220, 3), 245, np.uint8)
    center = (110, 28 + radius)
    cv2.circle(sheet, center, radius, (24,) * 3, 2, cv2.LINE_AA)
    truth = np.zeros(sheet.shape[:2], np.uint8)
    cv2.circle(truth, center, radius, 255, 1)
    sheet[:53, 98:123] = 245
    base, _ = line_art.repair(sheet, [BOX])
    (arc,) = bridges.suggest(base, [BOX])
    joined, mask = line_art.repair(sheet, [BOX], joins=[arc.ends])
    axis = (truth > 0) & (base[..., 0] >= 128)
    assert axis.sum() == 25
    assert np.count_nonzero(joined[..., 0][axis] >= 128) <= axis.sum() / 2
    distance = cv2.distanceTransform(255 - truth, cv2.DIST_L2, 5)
    assert distance[(mask == 191) & (joined[..., 0] < 128)].max() <= 3
    if radius == 32:
        assert joined[28, 110].max() < 128
        assert joined[32, 110].min() > 200


@pytest.mark.parametrize("kind", ["intact", "dashed", "offset", "crossing", "too_wide", "cut", "blank", "beside"])
def test_no_proposal_for_unsafe_pairs(kind: str) -> None:
    sheet = _line()
    box = BOX
    if kind == "intact":
        sheet[33:38, 102:110] = 24
    elif kind == "dashed":
        sheet[:] = 245
        for x in range(10, 190, 52):
            sheet[33:38, x : x + 42] = 24
    elif kind == "offset":
        sheet[33:38, 110:202] = 245
        sheet[45:50, 110:202] = 24
    elif kind == "crossing":
        sheet[33:38, 93:121] = 245
        sheet[20:100, 105:108] = 24
    elif kind == "too_wide":
        sheet[33:38, 80:140] = 245
    elif kind == "cut":
        box = (10, 20, 95, 50)
    elif kind == "blank":
        sheet[:] = 245
    elif kind == "beside":
        sheet[38:110, 105:108] = 24
    base, _ = line_art.repair(sheet, [box])
    assert not bridges.suggest(base, [box])


def test_selective_join_does_not_change_other_gaps() -> None:
    sheet = _line()
    sheet[83:88] = sheet[33:38]
    base, mask = line_art.repair(sheet, [BOX])
    one, two = bridges.suggest(base, [BOX])
    result, _ = line_art.repair(sheet, [BOX], joins=[two.ends])
    assert np.array_equal(result[:80], base[:80])
    assert result[85, 20:202].max() < 128
    with pytest.raises(ValueError, match="Нет такого"):
        bridges.apply_joins(base, mask, [one, two], [one.ends, (0, 0, 1, 1)])
    with pytest.raises(ValueError, match="повторяются"):
        bridges.apply_joins(base, mask, [one, two], [one.ends, one.ends])
    assert np.array_equal(sheet, base)


def test_cli_overlays_and_csv_replay(tmp_path: Path) -> None:
    src = tmp_path / "raw" / "example.png"
    src.parent.mkdir()
    assert cv2.imwrite(str(src), _line())
    out = tmp_path / "review"
    args = ["--box", *map(str, BOX)]
    line_art.main([str(src), str(out), *args, "--suggest"])
    review = out / src.stem
    assert (review / "линии_01.png").exists()
    preview = cv2.imread(str(review / "результат.png"))
    assert preview is not None
    assert np.array_equal(preview, _line())
    with (review / "линии.csv").open(encoding="utf-8-sig") as file:
        (item,) = csv.DictReader(file)
    ready = tmp_path / "ready"
    line_art.main([str(src), str(ready), *args, *item["аргумент"].split()])
    fixed = cv2.imread(str(ready / src.stem / "результат.png"))
    assert fixed is not None
    assert fixed[35, 20:202].max() < 128
    with pytest.raises(SystemExit):
        line_art.main([str(src), str(ready), *args, "--suggest", *item["аргумент"].split()])


def test_dashes_outside_the_selected_box_still_count() -> None:
    sheet = np.full((160, 220, 3), 245, np.uint8)
    for x in range(10, 190, 52):
        sheet[33:38, x : x + 42] = 24
    # Внутри вырезки виден один просвет между двумя длинными штрихами.
    box = (62, 12, 94, 58)
    base, _ = line_art.repair(sheet, [box])
    assert not bridges.suggest(base, [box])


def test_review_with_no_candidates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "raw" / "blank.png"
    src.parent.mkdir()
    assert cv2.imwrite(str(src), np.full_like(_line(), 245))
    out = tmp_path / "out"
    line_art.main([str(src), str(out), "--box", *map(str, BOX), "--suggest"])
    assert "пар концов нет" in capsys.readouterr().out
    assert not list((out / src.stem).glob("линии_*.png"))
    assert (out / src.stem / "линии.csv").is_file()
