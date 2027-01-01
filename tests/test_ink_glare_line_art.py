"""Локальная правка штриховой графики без сети, моделей и реальных страниц."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
import pytest

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import line_art  # type: ignore[import-not-found]

Image = NDArray[np.uint8]
BOX = (10, 10, 220, 95)
SOLID = (25, 35, 215, 35, 5)


def _drawing() -> Image:
    sheet = np.full((130, 240, 3), 245, np.uint8)
    sheet[33:38, 20:221] = 24
    sheet[33:38, 50:191] = (230, 197, 177)
    sheet[33:38, 102:110] = 245
    for x in range(20, 220, 20):
        sheet[70:73, x : x + 17] = 165
    sheet[110:115, 30:210] = 174
    return sheet


def test_faint_ink_without_changing_paper_or_dashes() -> None:
    source = _drawing()
    before = source.copy()
    result, mask = line_art.repair(source, [BOX])
    assert np.array_equal(before, source)
    assert np.array_equal(mask > 0, np.any(result != source, axis=2))
    assert set(np.unique(mask)) == {0, 127}
    assert np.all(result <= source)
    assert not mask[105:].any()
    assert not mask[source[..., 2] == 245].any()
    assert not mask[33:38, 102:110].any()
    for x in range(20, 220, 20):
        assert result[71, x : x + 17].max() < 128
        assert not mask[70:73, x + 17 : x + 20].any()
    axis = np.s_[35, 20:221, 1]
    lost_before = np.count_nonzero(source[axis] >= 128)
    lost_after = np.count_nonzero(result[axis] >= 128)
    assert lost_before == 141
    assert lost_after == 8
    assert 2 * lost_after < lost_before


@pytest.mark.parametrize("transpose", [False, True])
def test_explicit_solid_closes_only_the_verified_gap(transpose: bool) -> None:
    source = _drawing()
    box, solid = BOX, SOLID
    if transpose:
        source = source.swapaxes(0, 1).copy()
        box, solid = (10, 10, 95, 220), (35, 215, 35, 25, 5)
    auto, _ = line_art.repair(source, [box])
    result, mask = line_art.repair(source, [box], [solid])
    assert np.array_equal(mask == 255, np.any(result != auto, axis=2))
    if transpose:
        result, mask = cv2.transpose(result), mask.T
    expected = np.zeros_like(mask, bool)
    expected[33:38, 102:110] = True
    assert np.array_equal(mask == 255, expected)
    assert result[35, 20:221].max() < 128


def test_diagonal_and_parallel_neighbour() -> None:
    sheet = np.full((140, 140, 3), 248, np.uint8)
    cv2.line(sheet, (20, 20), (100, 100), (24, 24, 24), 2)
    cv2.line(sheet, (20, 32), (100, 112), (24, 24, 24), 2)
    sheet[58:63, 58:63] = 248
    result, mask = line_art.repair(sheet, [(5, 5, 125, 125)], [(100, 100, 20, 20, 3)])
    assert result[60, 60].max() < 128
    assert mask[60, 60] == 255
    assert mask[66, 60] == 0
    assert np.array_equal(result[72, 60], sheet[72, 60])


@pytest.mark.parametrize("kind", ["dashes", "blank", "long", "unanchored", "edge"])
def test_unsafe_guide_refused(kind: str) -> None:
    source = _drawing()
    solid = SOLID
    if kind == "dashes":
        solid = (22, 71, 214, 71, 3)
    elif kind == "blank":
        solid = (25, 89, 215, 89, 5)
    elif kind == "long":
        source[33:38, 96:114] = 245
    elif kind == "unanchored":
        source[33:38, 214:216] = 245
    else:
        source[36:62, 18:221] = 25
    with pytest.raises(ValueError, match="опор"):
        line_art.repair(source, [BOX], [solid])


@pytest.mark.parametrize("bad", [(0, 0, 250, 1), (-1, 0, 10, 20), (0, 0, 0, 1)])
def test_region_inside_frame(bad: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError, match="области"):
        line_art.repair(_drawing(), [bad])


def test_region_required_and_guide_inside_it() -> None:
    with pytest.raises(ValueError, match="области"):
        line_art.repair(_drawing(), [])
    with pytest.raises(ValueError, match="поля"):
        line_art.repair(_drawing(), [(30, 30, 195, 40)], [SOLID])
    with pytest.raises(ValueError, match="толщина"):
        line_art.repair(_drawing(), [BOX], [(70, 35, 73, 35, 3)])


def test_zones5_only_outside_graphics(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _drawing()
    local, _ = line_art.repair(source, [BOX])
    monkeypatch.setattr(line_art, "restore_fast", lambda image, **kwargs: (np.zeros_like(image), None))
    mixed, mask = line_art.repair(source, [BOX], zones5=True)
    assert np.array_equal(local[10:105, 10:230], mixed[10:105, 10:230])
    assert np.all(mask[105:] == 63)
    assert not mixed[105:].any()


def test_cli_saves_lossless_png_and_protects_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "input" / "frame.png"
    source.parent.mkdir()
    sheet = _drawing()
    assert cv2.imwrite(str(source), sheet)
    out = tmp_path / "output"
    args = [str(source), str(out), "--box", *map(str, BOX), "--solid", *map(str, SOLID)]
    line_art.main(args)
    run = out / source.stem
    restored = cv2.imread(str(run / "результат.png"))
    mask = cv2.imread(str(run / "маска.png"), cv2.IMREAD_GRAYSCALE)
    before = cv2.imread(str(source))
    assert restored is not None
    assert mask is not None
    assert before is not None
    assert (run / "было-стало_01.png").exists()
    assert np.array_equal(restored, line_art.repair(sheet, [BOX], [SOLID])[0])
    assert np.array_equal(mask > 0, np.any(restored != sheet, axis=2))
    assert np.array_equal(sheet, before)
    with pytest.raises(FileExistsError):
        line_art.main(args)
    with pytest.raises(ValueError, match="исходной"):
        line_art.main([str(source), str(source.parent), *args[2:]])
    monkeypatch.setattr(line_art, "LIVE", out)
    link = tmp_path / "link"
    link.symlink_to(out)
    with pytest.raises(ValueError, match="Яндекс"):
        line_art.main([str(source), str(link / "new"), *args[2:]])
