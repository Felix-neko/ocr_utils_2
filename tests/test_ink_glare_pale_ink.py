"""Цвет бледного интервью, независимые образцы на развороте и отказ при сомнении."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image as PilImage
import pytest

from ocr_utils_2.spread_marks import Ignore, Reason, SpreadMark
from ocr_utils_2.spread_marks.xmp import write_mark

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import (  # type: ignore[import-not-found]
        bleed,
        bleed_guard,
        color_ink,
        pale_ink,
        pale_ink_check,
        pale_ink_eval,
        raster,
        restore_fast,
        restore_folder,
    )

Image = NDArray[np.uint8]


def spread(color: tuple[int, int, int] = (192, 192, 209)) -> tuple[Image, Image]:
    """Два абзаца того же кегля и чёрный текст между ними."""
    source = np.full((330, 1050, 3), 244, np.uint8)
    for y in (70, 136):
        cv2.putText(source, "ABCDEFGHIJKL", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 4)
        cv2.putText(source, "KLMNOPQRSTU", (570, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 35, 135), 4)
    cv2.putText(source, "MNOPQRSTUV", (25, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (14, 14, 14), 4)
    baseline = source.copy()
    baseline[source.min(2) < 240] = 0
    return source, baseline


def test_pale_sample_and_protection() -> None:
    src, base = spread()
    protected = np.zeros(src.shape[:2], bool)
    protected[:90, :75] = True
    result, mask, lines = pale_ink.supplement(src, base, protected, spans=[(0, 525), (525, 1050)])
    assert any(d.donor and d.donor.box[0] > 525 for d in lines)
    assert np.array_equal(result[protected], base[protected])
    assert np.array_equal(result[190:], base[190:])
    assert np.array_equal(result[~mask], base[~mask])
    patch = result[:150, 90:470]
    letters = patch[src[:150, 90:470, 0] < 210]
    assert len(letters) > 1000
    assert np.median(letters[:, 2]) > np.median(letters[:, 1]) + 35
    assert 20 < np.median(letters[:, 1]) < 120


def test_pale_no_donor_on_ignored_side() -> None:
    src, base = spread()
    result, _, lines = pale_ink.supplement(src, base, np.zeros(src.shape[:2], bool), spans=[(0, 525)])
    assert len(lines) == 2
    assert all(d.donor is None for d in lines)
    assert np.array_equal(result[:150, :525], src[:150, :525])
    assert np.array_equal(result[:, 525:], base[:, 525:])


@pytest.mark.parametrize("color", [(186, 186, 186), (205, 172, 173)])
def test_pale_neutral_and_cold(color: tuple[int, int, int]) -> None:
    src, base = spread(color)
    result, _, lines = pale_ink.supplement(src, base, np.zeros(src.shape[:2], bool), spans=[(0, 525), (525, 1050)])
    assert not lines
    assert np.array_equal(result, base)


def test_pale_dataset() -> None:
    dataset = Path(__file__).resolve().parents[1] / "research/ink_glare/pale_ink.csv"
    with dataset.open(encoding="utf-8") as file:
        labels = list(csv.DictReader(file))
    splits = {key: {r["frame"] for r in labels if r["split"] == key} for key in ("dev", "test")}
    assert not splits["dev"] & splits["test"]
    for frames in splits.values():
        assert {r["group"] for r in labels if r["frame"] in frames} == {"color", "black", "pale_color", "pale_black"}


@pytest.mark.parametrize("cached", [True, False])
def test_pale_dataset_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool) -> None:
    src, base = spread()
    original = tmp_path / "test.jpg"
    trial = tmp_path / "result.png"
    assert cv2.imwrite(str(original), src)
    if cached:
        assert cv2.imwrite(str(trial), base)
    else:
        # Даже без PNG в колонке «раньше» должна остаться версия до защиты бледных строк.
        weight = np.ones(src.shape[:2], np.float32)
        monkeypatch.setattr(pale_ink_eval, "_mono", lambda *_: (base.copy(), weight))
    (tmp_path / "вырезки").mkdir()
    result = pale_ink_eval.evaluate(
        original, trial, [{"id": "a", "x": "24", "y": "32", "w": "300", "h": "42"}], tmp_path
    )
    assert result[0]["before_new_black"] > 0
    assert result[0]["after_new_black"] == 0
    assert (tmp_path / "вырезки/a.png").is_file()


def test_pale_artificial_sample() -> None:
    src = np.full((170, 660, 3), 244, np.uint8)
    for y in (70, 155):
        cv2.putText(src, "ABCDEFGHIJKLMNOP", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 35, 135), 4)
    measure, panel = pale_ink_check.check(src, 85, 0.35)
    assert measure["change"] > 0
    assert measure["after_mae"] < measure["pale_mae"]
    assert panel.shape == (255, 660, 3)


def test_pale_invalid_span() -> None:
    src, base = spread()
    with pytest.raises(ValueError, match="Полоса"):
        pale_ink.supplement(src, base, np.zeros(src.shape[:2], bool), spans=[(-1, 500)])


@pytest.mark.parametrize("method", ["edges", "mean"])
def test_color_mode_handles_pale_text_without_dark_core(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    source, base = spread()
    src = source[:, :525].copy()
    baseline = base[:, :525].copy()
    assert not color_ink.paragraphs(src)
    weight = np.ones(src.shape[:2], np.float32)
    monkeypatch.setattr(restore_fast, "_mono", lambda *_: (baseline.copy(), weight.copy()))
    assert np.array_equal(restore_fast.restore_fast(src)[0], baseline)
    decisions: list[pale_ink.Decision] = []
    fixed, load = restore_fast.restore_fast(src, color_ink=method, decisions=decisions)
    assert len(decisions) == 2
    assert all(d.donor is None for d in decisions)
    assert np.array_equal(fixed[:160], src[:160])
    assert np.array_equal(fixed[190:], baseline[190:])
    assert not load[:160][src[:160, :, 0] == 192].any()
    assert load[190:].all()


@pytest.mark.parametrize("kind", ["lifted", "stamp", "raster", "bleed", "allowed"])
def test_donor_must_be_visible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    src, base = spread()
    path = tmp_path / "source.jpg"
    assert cv2.imwrite(str(path), src)
    skip = np.zeros(src.shape[:2], bool)
    skip[:, 525:] = True
    mask = np.zeros_like(skip)
    mask[:, :90] = True
    guard = raster.Protection(skip if kind == "raster" else None)
    boxes = ((525, 0, 525, 330),) if kind == "bleed" else ()
    if kind == "lifted":
        write_mark(path, SpreadMark(ignore=Ignore.RIGHT, reason=Reason.LIFTED_PAGE))
    if kind == "stamp":
        monkeypatch.setattr(color_ink, "_exclusion", lambda *_: skip.copy())
    monkeypatch.setattr(color_ink, "fold_line", lambda _: np.array([0, 525]))
    result, extra, lines = color_ink.pale_pass(src, base, mask, path, guard, boxes)
    assert lines
    assert any(d.donor is not None for d in lines) == (kind == "allowed")
    assert not extra[mask].any()
    assert np.array_equal(result[~extra], base[~extra])
    assert extra[95:140, :460].any()
    if kind != "allowed":
        assert not extra[skip].any()
        assert np.array_equal(result[extra], src[extra])


@pytest.mark.parametrize("orientation", range(1, 9))
def test_pale_exif_and_sloping_fold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, orientation: int) -> None:
    src, base = spread()
    path = tmp_path / "source.jpg"
    exif = PilImage.Exif()
    exif[274] = orientation
    size = (330, 1050) if orientation > 4 else (1050, 330)
    PilImage.new("RGB", size).save(path, exif=exif)
    write_mark(path, SpreadMark(ignore=Ignore.RIGHT, reason=Reason.LIFTED_PAGE))
    guard = raster.Protection()
    _, (raw, trial) = raster.orient(path, guard, src, base, inverse=True)
    monkeypatch.setattr(color_ink, "fold_line", lambda _: np.array([0.1, 352]))
    output, extra, decisions = color_ink.pale_pass(raw, trial, np.zeros(raw.shape[:2], bool), path, guard)
    assert decisions
    assert not any(d.donor for d in decisions)
    assert output.shape == raw.shape
    assert output.flags.writeable
    _, (visible, support) = raster.orient(path, guard, output, extra)
    outside = np.arange(1050) >= 352 + 0.1 * np.arange(330)[:, None]
    assert support.any()
    assert not support[outside].any()
    assert np.array_equal(visible[outside], base[outside])
    assert np.array_equal(visible[support], src[support])


def test_warm_background_does_not_count_as_red_ink() -> None:
    # Светлая часть оранжевой плашки даёт относительный оттенок и без красной печати.
    src, base = spread((125, 125, 208))
    src[(src == 244).all(2)] = (175, 175, 251)
    _, mask, decisions = pale_ink.supplement(src, base, np.zeros(src.shape[:2], bool), spans=[(0, 525)])
    assert not decisions
    assert not mask.any()


def test_color_cache_and_bleed_review_version(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    frame = source / "frame.jpg"
    src, base = spread()
    assert cv2.imwrite(str(frame), src)
    out = tmp_path / "out"
    (out / ".работа").mkdir(parents=True)
    (out / ".работа" / "режим.txt").write_text("edges-whole-art-v1-raster-v1")
    with pytest.raises(ValueError, match="отдельную папку"):
        restore_folder.main(source, out, color_ink="edges")
    rows = bleed.report(out, "01", frame, "left", src, base, [], "edges")
    table = out / bleed_guard.TABLE
    bleed.write_table(table, rows)
    assert bleed_guard.load(table, [frame], color_ink.version("edges"))[frame] == ()
    with pytest.raises(ValueError, match="режим"):
        bleed_guard.load(table, [frame], "edges")


def test_color_reaches_joined_prefix_without_crossing_gap() -> None:
    src = np.full((230, 1150, 3), 244, np.uint8)
    pale = (192, 192, 209)
    for y in (70, 136):
        cv2.putText(src, "ABCD", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (186, 186, 186), 4)
        cv2.putText(src, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", (260, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, pale, 4)
        # Первые знаки слиплись в компоненту шире 130 px, по ней нельзя оценить высоту букв.
        cv2.line(src, (265, y - 12), (485, y - 12), pale, 3)
    base = src.copy()
    base[src.min(2) < 235] = 0
    fixed, _, lines = pale_ink.supplement(src, base, np.zeros(src.shape[:2], bool), spans=[(0, 1150)])
    assert len(lines) == 2
    assert np.array_equal(fixed[:, 260:470], src[:, 260:470])
    assert np.array_equal(fixed[:, :200], base[:, :200])


def test_pale_folder_log_and_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, base = spread()
    path = tmp_path / "frame.jpg"
    assert cv2.imwrite(str(path), src, [cv2.IMWRITE_JPEG_QUALITY, 100])
    out = tmp_path / "out"
    for name in (".работа", "результат"):
        (out / name).mkdir(parents=True)
    monkeypatch.setattr(restore_fast, "_mono", lambda *_: (base.copy(), np.ones(base.shape[:2], np.float32)))
    monkeypatch.setattr(color_ink, "fold_line", lambda _: np.array([0, 525]))
    job = (path, out, "", "edges", ())
    result = restore_folder.one(job)
    log = out / ".работа/frame.jpg.csv"
    with log.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    assert any(r[5] and int(r[5]) >= 525 and int(r[9]) > 0 and r[10] == "усиление" for r in rows)
    assert restore_folder.one(job)[0] == result[0]
