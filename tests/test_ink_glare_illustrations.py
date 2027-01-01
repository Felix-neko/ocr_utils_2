"""Одна кривая для штрихового рисунка при частичной правке текста."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
import pytest

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import illustrations, restore_fast, restore_folder  # type: ignore[import-not-found]

Image = NDArray[np.uint8]


def _page() -> Image:
    page = np.full((1000, 1300, 3), 244, np.uint8)
    ink = (130,) * 3
    cv2.ellipse(page, (375, 370), (210, 225), 0, 0, 360, ink, 5)
    for x in range(230, 465, 12):
        cv2.line(page, (x, 310), (x + 45, 445), ink, 4)
    for x in range(260, 440, 26):
        cv2.line(page, (x, 505), (x + 13, 505), ink, 2)
    cv2.putText(page, "Caption under the drawing", (168, 623), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ink, 2)
    return page


@pytest.mark.parametrize("color_ink", [None, "edges"])
def test_one_tone_for_whole_drawing(monkeypatch: pytest.MonkeyPatch, color_ink: str | None) -> None:
    source = _page()
    original = source.copy()
    # Старая маска разрезает штриховку, захватывая и подпись.
    trial = source.copy()
    trial[:, :355][source[:, :355, 0] < 180] = 8
    weight = np.zeros(source.shape[:2], np.float32)
    weight[:, :355] = 1
    monkeypatch.setattr(restore_fast, "_mono", lambda image, coarse, guard: (trial.copy(), weight.copy()))
    result, load = restore_fast.restore_fast(source, color_ink=color_ink)
    assert np.array_equal(source, original)
    assert np.array_equal(result[603:], trial[603:])
    assert np.array_equal(load[603:], weight[603:])
    stroke = source[:603, :, 0] == 130
    levels = np.unique(result[:603, :, 0][stroke])
    assert len(levels) == 1
    assert 8 < levels[0] < 130
    assert np.all(load[:603][stroke] > 0)
    assert np.array_equal(result[:603][~stroke], source[:603][~stroke])


def test_no_change_from_isolated_contact_or_different_picture() -> None:
    page = _page()
    page[:, 650:] = page[:, :650]
    source = page.copy()
    weight = np.zeros(page.shape[:2], np.float32)
    page[365:369, 164:167] = 4
    weight[365:369, 164:167] = 1
    illustrations.finish(source, page, weight)
    assert np.array_equal(page, source)
    assert not weight.any()

    page[250:300, :650][source[250:300, :650, 0] == 130] = 0
    weight[250:300, :650] = 1
    illustrations.finish(source, page, weight)
    assert not np.array_equal(page[:, :650], source[:, :650])
    assert np.array_equal(page[:, 650:], source[:, 650:])


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_keep_caption_and_shadow_on_turned_pages(turns: int) -> None:
    source = _page()
    shadow_area = source[180:555, 155:212]
    shadow_area[shadow_area[:, :, 0] == 244] = 205
    source = np.rot90(source, turns).copy()
    (mask,) = illustrations.regions(source)
    assert not np.rot90(mask, -turns)[603:].any()
    result = source.copy()
    result[mask] = 0
    weight = mask.astype(np.float32)
    illustrations.finish(source, result, weight)
    shadow = source[:, :, 0] == 205
    assert np.array_equal(result[shadow], source[shadow])
    assert not weight[shadow].any()


@pytest.mark.parametrize("kind", ["color", "raster", "table", "text"])
def test_do_not_extend_to_other_material(kind: str) -> None:
    source = np.full((1000, 1300, 3), 247, np.uint8)
    if kind == "color":
        source = _page()
        source[source[:, :, 0] == 130] = (35, 40, 166)
    if kind == "raster":
        source[120:720:4, 150:650:4] = 45
        source[122:720:4, 152:650:4] = 45
        cv2.rectangle(source, (150, 120), (650, 720), (24,) * 3, 3)
    if kind == "table":
        for x in range(150, 651, 50):
            cv2.line(source, (x, 120), (x, 720), (55,) * 3, 3)
        for y in range(120, 721, 50):
            cv2.line(source, (150, y), (650, y), (55,) * 3, 3)
    if kind == "text":
        for y in range(170, 700, 24):
            cv2.putText(source, "print on the page", (180, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120,) * 3, 2)
    assert not list(illustrations.regions(source))


def test_do_not_reuse_previous_folder(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / ".работа").mkdir(parents=True)
    (out / ".работа" / "режим.txt").write_text("zones5")
    with pytest.raises(ValueError, match="отдельную папку"):
        restore_folder.main(tmp_path, out)
