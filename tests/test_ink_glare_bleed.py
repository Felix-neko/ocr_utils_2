"""Дубль печати, независимый отсмотр и локальный запрет правок."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
import pytest

pytest.importorskip("scipy")

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import (  # type: ignore[import-not-found]
        auto_samples,
        bleed,
        bleed_guard,
        raster,
        residual,
        residual_features,
        restore_folder,
    )


@pytest.mark.parametrize(("dx", "dy"), [(11, -5), (-10, 6)])
def test_second_impression_needs_verification(tmp_path: Path, dx: int, dy: int) -> None:
    ink = np.zeros((68, 235), np.uint8)
    cv2.putText(ink, "COPIES", (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 1, 4)
    ghost = np.roll(ink, (dy, dx), (0, 1))
    first = np.where(ink, 25, np.where(ghost, 182, 248)).astype(np.uint8)
    source = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
    trial = source.copy()
    trial[ghost > 0] = 5
    box = (0, 0, 235, 68)
    assert not bleed.screen(source, source, [box])
    (hit,) = bleed.screen(source, trial, [box, box])
    assert abs(hit.dx - dx) <= 1
    assert abs(hit.dy - dy) <= 1
    assert hit.reason == "дубль"
    path = tmp_path / "source.jpg"
    Image.fromarray(source).save(path)
    rows = bleed.report(tmp_path, "01", path, "whole", source, trial, [box], None)
    assert rows[0]["status"] == "проверить"
    assert (tmp_path / rows[0]["sheet"]).exists()
    table = tmp_path / bleed_guard.TABLE
    bleed.write_table(table, rows)
    with pytest.raises(ValueError, match="отсмотр"):
        bleed_guard.load(table, [path], "zones5")
    rows[0]["status"] = bleed_guard.UNSUPPORTED
    bleed.write_table(table, rows)
    assert bleed_guard.load(table, [path], "zones5")[path] == (box,)
    with pytest.raises(ValueError, match="режим"):
        bleed_guard.load(table, [path], "edges")
    rows[0]["status"] = "разрешить"
    bleed.write_table(table, rows)
    assert bleed_guard.load(table, [path], "zones5")[path] == ()
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="кадр"):
        bleed_guard.load(table, [path], "zones5")


@pytest.mark.parametrize("orientation", range(1, 9))
def test_guard_exif(orientation: int) -> None:
    raw = Image.new("L", (27, 41))
    raw.getexif()[274] = orientation
    raw.paste(255, (3, 5, 9, 18))
    corners = ImageOps.exif_transpose(raw).getbbox()
    assert corners is not None
    x, y, u, v = corners
    assert bleed_guard.raw_box((x, y, u - x, v - y), raw.size, orientation) == (3, 5, 6, 13)


def test_unrelated_faint_imprint_and_hollow_stroke() -> None:
    source = np.full((55, 240, 3), 250, np.uint8)
    trial = source.copy()
    # Просвечивающая печать не повторяет контуры лицевой стороны.
    for image, value in ((source, 197), (trial, 12)):
        cv2.putText(image, "Back", (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 1, (value,) * 3, 1)
    box = (0, 0, 240, 55)
    assert bleed.screen(source, trial, [box])[0].reason == "слабая строка"
    source[:] = trial[:] = 250
    for x in range(10, 220, 16):
        source[10:45, x : x + 7] = trial[10:45, x : x + 7] = 10
        source[10:45, x + 2 : x + 5] = 180
    assert not bleed.screen(source, trial, [box])


def test_neighbor_cannot_confirm_itself() -> None:
    small = bleed.Hit((10, 20, 50, 40), "соседний дубль", 25, 0.85, 10, -8)
    overlap = bleed.Hit((45, 20, 50, 40), "дубль", 200, 0.95, 11, -7)
    nearby = bleed.Hit((95, 20, 50, 40), "дубль", 200, 0.95, 11, -7)
    assert bleed.select([small, overlap]) == [overlap]
    assert bleed.select([small, nearby]) == [small, nearby]


def test_faint_row_needs_independent_neighbor() -> None:
    center = bleed.Hit((10, 20, 50, 40), "слабая строка", 100, 0, 0, 0)
    nearby = bleed.Hit((30, 95, 50, 40), "соседняя строка", 120, 0.1, 0, 0)
    far = bleed.Hit((600, 95, 50, 40), "соседняя строка", 120, 0.1, 0, 0)
    assert bleed.select([nearby, far]) == []
    assert bleed.select([nearby, far, center]) == [nearby, center]


def test_bleed_before_shortlist_on_kept_side(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = np.full((62, 740, 3), 250, np.uint8)
    trial = source.copy()
    path = tmp_path / "source.jpg"
    Image.fromarray(source).save(path)
    words = []
    for x in (10, 290, 565):
        cv2.putText(source, "Back", (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (190,) * 3, 1)
        cv2.putText(trial, "Back", (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (10,) * 3, 1)
        words.append(residual_features.Region((x, 10, 110, 40), 0.0, 0.0, True, 0, 0, 0, 0, 0.1))
    # Поднятая страница слева, на правой маска штампа и одно слово вне H3.
    monkeypatch.setattr(residual, "pages_to_process", lambda path: ["right"])
    monkeypatch.setattr(residual, "read_protected", lambda path, **kwargs: (source, trial, 0, raster.Protection()))
    monkeypatch.setattr(residual, "fold_line", lambda image: np.array([0, 210]))

    def mask(path: Path, *images: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], ...]:
        for image in images:
            image[:, 280:410] = 255
        return images

    monkeypatch.setattr(residual, "without_library_marks", mask)
    monkeypatch.setattr(residual, "both_regions", lambda a, b: (35, words, [], np.zeros(a.shape[:2])))
    checks: list[dict[str, str]] = []
    [(page, shown)] = residual.process((1, path, tmp_path), bleed_rows=checks)
    assert not shown
    assert page.level == "clean"
    assert [(r["side"], r["x"]) for r in checks] == [("right", "565")]


def test_protected_box_stops_both_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from chopped_glyphs import apply, pen  # type: ignore[import-not-found]
        from chopped_glyphs.find import Word  # type: ignore[import-not-found]
    source = tmp_path / "source"
    source.mkdir()
    frame = source / "f.jpg"
    Image.new("RGB", (200, 100), "white").save(frame)
    out = tmp_path / "fixed"
    for folder in ("результат", ".работа"):
        (out / folder).mkdir(parents=True)
    box = (18, 10, 60, 30)
    before = cv2.imread(str(frame))
    assert before is not None
    rows = bleed.report(out, "01", frame, "left", before, before, [box], None)
    assert rows[0]["status"] == "нет кандидатов"
    rows[0].update(status=bleed_guard.UNSUPPORTED, id="1", x="18", y="10", w="60", h="30")
    table = out / "результат" / bleed_guard.TABLE
    bleed.write_table(table, rows)
    with pytest.raises(ValueError, match="границы"):
        bleed_guard.raw_box((3, 4, 0, 1), (200, 100), 1)
    monkeypatch.setattr(restore_folder, "fixed", lambda *args: np.zeros_like(before))

    class Severity:
        def severity(self) -> float:
            return 0.0

    monkeypatch.setattr(restore_folder, "find_glare", lambda image, guard: Severity())
    name, _, _, share = restore_folder.one((frame, out, "", None, (box,)))
    assert name == "f.jpg"
    assert share == pytest.approx(91)
    partial = Word((77, 10, 25, 30), 1.0)
    adjacent = Word((78, 10, 25, 30), 1.0)
    monkeypatch.setattr(apply, "find_words", lambda a, b: ([partial, adjacent], 30))
    monkeypatch.setattr(apply, "letters_of", lambda a, cache: None)
    page = apply.open_page("f", source, out / "результат")
    assert page.words == [adjacent]
    assert page.after[20, 40].min() >= 250
    assert page.after[20, 105].max() < 5
    page.after[:] = 0
    restored, _, _ = pen.restore(page, [], [])
    layer = np.ones(restored.shape[:2], np.float32)
    assert restored[20, 40].min() == 255
    assert restored[20, 105].max() == 0
    bleed_guard.preserve(before, restored, page.protected, layer)
    assert layer[20, 40] == 0
    assert layer[20, 105] == 1
    proposal = auto_samples.propose(before[:30, :60], (5, 5, 60, 30), "Я", [], protected=page.protected)
    assert proposal.reason == bleed_guard.UNSUPPORTED
    assert not proposal.output.changed.any()
