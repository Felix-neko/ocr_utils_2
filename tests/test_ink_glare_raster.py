"""Репродукции защищены на всех стадиях, текст снаружи доступен."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
import pytest

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import line_art, raster, restore_fast  # type: ignore[import-not-found]

Image = NDArray[np.uint8]


def _spread(*, crossed: bool = True) -> Image:
    image = np.full((960, 1920, 3), 244, np.uint8)
    y, x = np.indices((576, 576))
    a = 2 * np.pi * 15 / 96
    tone = 162 + 32 * np.cos(a * (x + y))
    if crossed:
        tone += 32 * np.cos(a * (x - y))
    image[192:768, 192:768] = tone[..., None].astype(np.uint8)
    cv2.putText(image, "1940", (354, 468), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)
    return image


@pytest.mark.parametrize("portrait", [False, True])
def test_internal_text_only(portrait: bool) -> None:
    raw = _spread()
    guard = raster.detect_protection(raw.transpose(1, 0, 2) if portrait else raw)
    assert guard.mask[192:768, 192:768].all()
    assert not guard.intersects((800, 800, 230, 20))
    assert not raster.detect(_spread(crossed=False))


def test_manual_strokes_cannot_enter_raster() -> None:
    with pytest.raises(ValueError, match="растр"):
        line_art.repair(_spread(), [(350, 350, 240, 240)])


def test_late_changes_do_not_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    image = _spread()

    def touch(source: Image, result: Image, weight: NDArray[np.float32]) -> None:
        result[:] = 0
        weight[:] = 1

    monkeypatch.setattr(restore_fast.illustrations, "finish", touch)
    fixed, weight = restore_fast.restore_fast(image, color_ink="edges")
    assert np.array_equal(fixed[192:768, 192:768], image[192:768, 192:768])
    assert not weight[192:768, 192:768].any()
    assert weight[310, 1200] == 1


def test_coarse_turned_screen() -> None:
    raw = _spread()
    y, x = np.indices((576, 576))
    a = 2 * np.pi / 96
    tone = 145 + 60 * np.cos(a * (6 * x - 12 * y)) + 40 * np.cos(a * (12 * x + 6 * y))
    raw[192:768, 192:768] = tone[..., None].astype(np.uint8)
    guard = raster.detect_protection(raw)
    assert guard.mask[192:768, 192:768].all()
    assert not guard.mask[:, 960:].any()


def test_table_is_tied_to_source_and_follows_exif(tmp_path: Path) -> None:
    import csv

    from PIL import Image as PilImage

    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import raster_review

    path = tmp_path / "page.jpg"
    raw = _spread()
    exif = PilImage.Exif()
    exif[274] = 6
    PilImage.fromarray(raw).save(path, quality=98, exif=exif)
    row = raster_review.inspect(path, tmp_path)
    assert row[4] == raster.SKIP
    assert (tmp_path / str(row[-1])).exists()
    table = tmp_path / raster.TABLE

    def write(polygons: object) -> None:
        with table.open("w", newline="") as stream:
            csv.writer(stream).writerows([["sha256", "polygons"], [row[1], polygons]])

    write(row[6])
    guard = raster.from_source(raw, path, table)
    assert guard.mask[370, 420]
    write("[[[0,0],[1920,0],[1,1]]]")
    with pytest.raises(ValueError, match="контур"):
        raster.from_source(raw, path, table)
    write("[[[12,20],[60,20],[60,75],[12,75]]]")
    revised = tmp_path / "revised"
    revised.mkdir()
    overlay = raster_review.inspect(path, revised, table)
    assert overlay[6] == "[[[12,20],[60,20],[60,75],[12,75]]]"
    assert (revised / str(overlay[-1])).is_file()
    guard = raster.from_source(raw, path, table)
    rotated, (image,) = raster.orient(path, guard, raw)
    assert rotated.mask.shape == image.shape[:2] == (1920, 960)
    assert rotated.mask[12, 939]
    assert rotated.mask[60, 884]
    assert not rotated.mask[61, 884]
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="разметки"):
        raster.from_source(raw, path, table)


def test_no_targets_or_donors_in_picture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from chopped_glyphs import apply, pen  # type: ignore[import-not-found]
    from chopped_glyphs.find import Word  # type: ignore[import-not-found]
    from ink_glare import auto_samples

    raw = _spread()
    assert cv2.imwrite(str(tmp_path / "p.jpg"), raw)
    masked = Word((350, 350, 105, 40), 1.0)
    kept = Word((1100, 350, 105, 40), 1.0)
    monkeypatch.setattr(apply, "find_words", lambda a, b: ([masked, kept], 35))

    def observe(image: Image, cache: Path) -> None:
        assert np.all(image[320:550, 320:550] == 255)
        assert "raster" in cache.stem

    monkeypatch.setattr(apply, "letters_of", observe)
    page = apply.open_page("p", tmp_path, tmp_path, tmp_path)
    assert page.words == [kept]
    target = raw[350:390, 350:455]
    choice = auto_samples.propose(target, masked.box, "Я", [], guard=page.guard)
    assert choice.reason == raster.SKIP
    assert not choice.output.changed.any()
    page.words.clear()
    page.after[:] = 0
    for restored, layer, _ in (pen.restore(page, [], []), apply.restore_page(page, [], "test")):
        assert np.array_equal(restored[page.guard.mask], page.before[page.guard.mask])
        assert not layer[page.guard.mask].any()
        assert not restored[350, 1100].any()


@pytest.mark.parametrize("hybrid", [False, True])
def test_no_raster_in_reserve_or_bleed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hybrid: bool) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import residual, residual_features

    image = _spread()
    guard = raster.detect_protection(image)
    word = residual_features.Region((330, 370, 145, 35), 0.0, 0.0, True, 0, 0, 0, 0, 0.1)
    monkeypatch.setattr(residual, "read_protected", lambda *a, **kw: (image, image, 0, guard))
    monkeypatch.setattr(residual, "pages_to_process", lambda p: ["whole"])
    monkeypatch.setattr(residual, "both_regions", lambda a, b: (35, [word], [word], np.zeros(a.shape[:2])))
    monkeypatch.setattr(residual, "measure", lambda *args, **kwargs: ({"whole": [word]}, 35))

    def observe(*args: object) -> list[object]:
        before, after, boxes = args[4:7]
        assert isinstance(before, np.ndarray)
        assert isinstance(after, np.ndarray)
        assert np.all(before[guard.mask] == 255)
        assert np.all(after[guard.mask] == 255)
        assert boxes == []
        return []

    monkeypatch.setattr(residual.bleed, "report", observe)
    [(page, shown)] = residual.process((1, tmp_path / "p.jpg", tmp_path), context=True, hybrid=hybrid, bleed_rows=[])
    assert page.level == "clean"
    assert not shown


def test_mask_precedes_glare_scores_and_zone_weights() -> None:
    from ink_glare import detect, restore

    raw = _spread()
    for y in range(255, 745, 60):
        cv2.putText(raw, "Report 1910", (230, y), cv2.FONT_HERSHEY_SIMPLEX, 1.65, (110, 90, 90), 5)
    guard = raster.detect_protection(raw)
    assert guard.mask[470, 400]
    assert not restore.spot_tiles(raw, guard).any()
    assert detect.find_glare(raw, guard).severity() == 0
    _, sheet, weight = restore_fast.find_zone(raw, guard)
    assert not sheet[guard.mask].any()
    assert not weight[guard.mask].any()
    result, weight = restore.restore(raw, "zones5")
    assert np.array_equal(result[guard.mask], raw[guard.mask])
    assert not weight[guard.mask].any()


def test_scan_uses_the_same_inputs_as_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import csv

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import raster_review, scan

    folder = tmp_path / "issue"
    removed = folder / ".removed"
    removed.mkdir(parents=True)
    (removed / "gone.jpg").write_bytes(b"excluded")
    path = folder / "frame.jpeg"
    assert cv2.imwrite(str(path), _spread())
    record = raster_review.inspect(path, tmp_path)
    table = tmp_path / raster.TABLE
    with table.open("w", newline="") as f:
        csv.writer(f).writerows([["sha256", "polygons"], [record[1], record[6]]])
    out = tmp_path / "severity.csv"
    scan.main(out, [folder], table)
    with out.open(newline="") as f:
        [row] = csv.DictReader(f)
    assert row["path"] == str(path.resolve())
    assert float(row["severity"]) == 0
