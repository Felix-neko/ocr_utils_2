"""Дуги по сохранившимся островкам краски, в том числе рядом с другим контуром."""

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
BOX = (10, 10, 220, 110)


def _arc() -> tuple[Image, list[int], Image]:
    sheet = np.full((130, 240, 3), 245, np.uint8)
    x = np.arange(14, 227)
    y = np.rint(32 + (x - 120) ** 2 / 200).astype(int)
    points = np.column_stack((x, y)).astype(np.int32)
    for offset in (0, 10):
        cv2.polylines(sheet, [points + np.array([0, offset], dtype=np.int32)], False, (25,) * 3, 2, cv2.LINE_AA)
    clean = sheet.copy()
    for start, stop in ((52, 61), (65, 81), (87, 136), (174, 178)):
        xx, yy = x[start:stop], y[start:stop]
        sheet[yy + np.arange(-4, 5)[:, None], xx] = 245
    anchors = points[[12, 39, 62, 84, 138, 158, 195]]
    return sheet, [3, *anchors.ravel().tolist()], clean


def test_chain_of_gaps_follows_curved_axis() -> None:
    sheet, guide, clean = _arc()
    old = sheet.copy()
    base, _ = line_art.repair(sheet, [BOX])
    result, mask = line_art.repair(sheet, [BOX], contours=[guide])
    lost = (clean[:, :, 0] < 128) & (base[:, :, 0] >= 128)
    assert np.count_nonzero(result[:, :, 0][lost] >= 128) < 0.25 * lost.sum()
    assert np.array_equal(mask == 223, np.any(base != result, axis=2))
    distance = cv2.distanceTransform((clean[:, :, 0] >= 128).astype(np.uint8), cv2.DIST_L2, 5)
    assert distance[(mask == 223) & (result[:, :, 0] < 128)].max() <= 1
    assert np.array_equal(old, sheet)
    assert np.array_equal(base[base[:, :, 0] < 128], result[base[:, :, 0] < 128])
    assert result[32, 120].max() < 128
    assert result[37, 120].min() > 200
    assert not mask[:10].any()
    assert np.array_equal(base[:, :45], result[:, :45])


@pytest.mark.parametrize(
    ("kind", "reason"),
    [
        ("dashes", "пунктир"),
        ("missing", "опора"),
        ("crossing", "поперечный"),
        ("beside", "постороннего"),
        ("too_long", "Расстояние"),
        ("off_box", "области"),
        ("turn", "угол"),
        ("invalid", "толщина"),
        ("repeat", "повторяются"),
        ("wide", "Толщина"),
    ],
)
def test_contour_refuses_unsafe_input(kind: str, reason: str) -> None:
    sheet = np.full((130, 240, 3), 245, np.uint8)
    sheet[43:48, 15:225] = 24
    sheet[43:48, 102:125] = 245
    guide = [4, 20, 45, 70, 45, 98, 45, 150, 45, 210, 45]
    if kind == "dashes":
        sheet[43:48, 15:225] = 24
        for x in range(42, 210, 30):
            sheet[43:48, x : x + 6] = 245
    elif kind == "missing":
        guide[5] = 114
    elif kind == "crossing":
        sheet[20:100, 110:113] = 24
    elif kind == "beside":
        sheet[47:100, 110:113] = 24
    elif kind == "wide":
        guide[0] = 10
    elif kind == "too_long":
        sheet[43:48, 76:174] = 245
        guide = [4, 20, 45, 72, 45, 180, 45, 210, 45]
    elif kind == "off_box":
        guide[1] = 11
    elif kind == "turn":
        guide[5] = 60
    elif kind == "invalid":
        guide.pop()
    with pytest.raises(ValueError, match=reason):
        line_art.repair(sheet, [BOX], contours=[guide, guide] if kind == "repeat" else [guide])


def test_cli_contour(tmp_path: Path) -> None:
    sheet, guide, _ = _arc()
    path = tmp_path / "input" / "example.png"
    path.parent.mkdir()
    assert cv2.imwrite(str(path), sheet)
    args = [str(path), str(tmp_path / "out"), "--box", *map(str, BOX), "--contour", *map(str, guide)]
    with pytest.raises(SystemExit):
        line_art.main([*args, "--suggest"])
    line_art.main(args)
    fixed = cv2.imread(str(tmp_path / "out/example/результат.png"))
    assert fixed is not None
    assert fixed[32, 120].max() < 128


def test_same_result_inside_a_larger_page() -> None:
    sheet, guide, _ = _arc()
    result, mask = line_art.repair(sheet, [BOX], contours=[guide])
    dx, dy = 1830, 817
    page = cv2.copyMakeBorder(sheet, dy, 0, dx, 0, cv2.BORDER_REPLICATE)
    x, y, w, h = BOX
    shifted = [guide[0], *(v + (dx if i % 2 == 0 else dy) for i, v in enumerate(guide[1:]))]
    restored, marks = line_art.repair(page, [(x + dx, y + dy, w, h)], contours=[shifted])
    assert np.array_equal(result, restored[dy:, dx:])
    assert np.array_equal(mask, marks[dy:, dx:])
    assert not marks[:dy].any()
    assert not marks[:, :dx].any()


def test_a_previous_repair_cannot_supply_an_anchor() -> None:
    sheet = np.full((130, 240, 3), 245, np.uint8)
    sheet[43:48, 15:225] = 24
    sheet[43:48, 102:110] = 245
    solid = (20, 45, 205, 45, 5)
    with pytest.raises(ValueError, match="опора"):
        line_art.repair(sheet, [BOX], [solid], contours=[[4, 20, 45, 105, 45, 195, 45]])
