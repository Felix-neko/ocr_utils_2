"""Остаточные разрывы после zones5, вывод по сторонам и слепое сравнение."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.library_marks import Mark, MarkKind, MarksError, MarksSidecar
from ocr_utils_2.library_marks.xmp import write_marks
from ocr_utils_2.spread_marks import Ignore, Layout, Reason, SpreadMark
from ocr_utils_2.spread_marks.xmp import write_mark

pytest.importorskip("scipy")

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import (  # type: ignore[import-not-found]
        color_ink,
        raster,
        residual,
        residual_cache,
        residual_compare,
        residual_features,
        residual_hybrid,
        residual_page,
        residual_report,
        scan,
    )

WORD = residual_features.Region((2, 4, 80, 20), 0.6, 0.1, True, 8, 2, 8, 0.28, 0.2)


@pytest.fixture
def stamped_frame(tmp_path: Path) -> Path:
    """Штамп справа вверху после EXIF, внутри него защищён фрагмент строки."""
    path = tmp_path / "stamp.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (80, 160), "black").save(path, exif=exif)
    outer = [(0.6, 0.1), (0.9, 0.1), (0.9, 0.5), (0.6, 0.5)]
    keep = [(0.7, 0.2), (0.8, 0.2), (0.8, 0.4), (0.7, 0.4)]
    record = MarksSidecar(
        source_file=path.name,
        source_sha256=file_sha256(path),
        source_size=path.stat().st_size,
        image_width=160,
        image_height=80,
        marks=[Mark(kind=MarkKind.LIBRARY_STAMP, points=outer, comment="печать")],
        keeps=[Mark(kind=None, points=keep, comment="строка")],
        pieces=[[outer, keep]],
    )
    write_marks(path, record)
    return path


def test_library_ink_excluded_before_ranking(stamped_frame: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_mark(stamped_frame, SpreadMark(ignore=Ignore.LEFT, reason=Reason.LIFTED_PAGE))
    digest = file_sha256(stamped_frame)
    raw = np.full((160, 80, 3), 35, np.uint8)
    monkeypatch.setattr(residual_page, "restore_fast", lambda image, **kwargs: (raw, None))
    monkeypatch.setattr(residual, "fold_line", lambda image: np.array([0, 80]))
    measured = []

    def observe(before: np.ndarray, after: np.ndarray) -> tuple[float, list[object], list[object], np.ndarray]:
        measured.append((before, after))
        return 12, [], [], np.zeros((80, 160))

    monkeypatch.setattr(residual, "both_regions", observe)
    rows = residual.process((1, stamped_frame, stamped_frame.parent))
    assert [page.side for page, _ in rows] == ["right"]
    ((before, after),) = measured
    assert before.shape == after.shape == (80, 160, 3)
    assert np.all(before[14, 105] == 255)
    assert np.all(after[14, 105] == 255)
    for y, x in [(24, 120), (24, 92), (65, 105)]:
        assert np.all(before[y, x] == 0)
        assert np.all(after[y, x] == 35)
    assert np.all(raw == 35)
    assert file_sha256(stamped_frame) == digest


def test_scan_honours_library_pieces(stamped_frame: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = scan.find_glare

    def observe(image: np.ndarray, guard: object) -> object:
        assert image.shape == (80, 160, 3)
        assert np.all(image[14, 105] == 255)
        assert np.all(image[24, 120] == 0)
        return original(image)

    monkeypatch.setattr(scan, "find_glare", observe)
    scan.one(stamped_frame)


def test_color_ignores_stamp_before_exif(stamped_frame: Path) -> None:
    # Маска XMP в координатах после поворота на 90 градусов по часовой стрелке.
    labels = np.zeros((160, 80), dtype=np.int32)
    labels[159 - 105, 14] = 1
    labels[159 - 120, 24] = 2
    labels[159 - 105, 65] = 3
    assert set(color_ink.ignored_labels(stamped_frame, labels)) == {0, 1}


def test_glare_refuses_invalid_or_stale_library_marks(stamped_frame: Path) -> None:
    stamped_frame.write_bytes(stamped_frame.read_bytes() + b"changed")
    with pytest.raises(MarksError, match="stale"):
        scan.one(stamped_frame)
    stamped_frame.with_suffix(".library_marks.xmp").write_text("<broken")
    with pytest.raises(MarksError, match="invalid"):
        scan.one(stamped_frame)


def test_facing_ends_require_an_actual_gap() -> None:
    stroke = np.zeros((20, 40), np.uint8)
    stroke[10, 4:36] = 1
    assert residual_features.endpoints(stroke, 20) == (2, 0)
    stroke[10, 18:22] = 0
    assert residual_features.endpoints(stroke, 20) == (4, 1)
    stroke[10, 13:27] = 0
    assert residual_features.endpoints(stroke, 20) == (4, 0)
    assert residual_features.endpoints(stroke * 0, 20) == (0, 0)


def test_rank_requires_faint_ink_and_downweights_sparse_pictures() -> None:
    dark = replace(WORD, faint=0.0)
    sparse = replace(WORD, density=0.05)
    outside = replace(WORD, changed=False)
    ranked = residual.rank([sparse, outside, dark, WORD], 20)
    assert [r.region for r in ranked] == [WORD, outside, sparse, dark]
    assert ranked[-1].score == 0
    assert ranked[1].c == 0
    assert residual.classify(ranked[:1], 20)[:2] == ("high", "supported")
    assert residual.classify(ranked[-1:], 20)[:2] == ("clean", "uncertain")


@pytest.mark.parametrize(
    ("scores", "level"),
    [
        ([], "clean"),
        ([0.64], "clean"),
        ([0.65], "low"),
        ([1.15], "medium"),
        ([1.95], "high"),
        ([1.2] * 4, "medium"),
        ([1.2] * 5, "high"),
    ],
)
def test_maximum_and_count(scores: list[float], level: str) -> None:
    ranked = [residual.Ranked(replace(WORD, box=(i * 500, 0, 80, 20)), 0, 1.0, score) for i, score in enumerate(scores)]
    actual, confidence, _, count = residual.classify(ranked, 20)
    assert actual == level
    assert confidence == "uncertain"
    assert count == sum(x >= 0.65 for x in scores)


def test_word_centres_follow_sloping_fold() -> None:
    line = np.array([0.1, 100])
    assert residual_features.belongs(104, 50, line, "left")
    assert not residual_features.belongs(104, 10, line, "left")
    assert residual_features.belongs(105, 50, line, "right")
    assert residual_features.belongs(0, 0, line, "whole")


def test_fold_falls_back_to_central_band(monkeypatch: pytest.MonkeyPatch) -> None:
    estimates = iter([(np.array([0.0, 15.0]), 0.0), (np.array([0.0, 18.0]), 0.0)])
    monkeypatch.setattr("ink_glare.detect.find_fold", lambda gray: next(estimates))
    line = residual_page.fold_line(np.zeros((40, 100, 3), np.uint8))
    assert line.tolist() == [0.0, 50.0]


def test_inputs_exclude_removed_and_duplicates(tmp_path: Path) -> None:
    source = tmp_path / "src"
    hidden = source / ".removed"
    hidden.mkdir(parents=True)
    (hidden / "example.jpg").touch()
    (source / "example.xmp").touch()
    path = source / "example.JPG"
    path.touch()
    assert residual.inputs([path, source], tmp_path / "out") == [path]
    with pytest.raises(ValueError, match="исходников"):
        residual.inputs([source], source / "out")
    with pytest.raises(ValueError, match="Яндекс"):
        residual.inputs([path], residual.LIVE / "out")


@pytest.mark.parametrize(
    ("flags", "mode", "limit"),
    [
        ([], "hybrid", 3),
        (["--hybrid"], "hybrid", 3),
        (["--extra-letters", "1"], "hybrid", 1),
        (["--hybrid", "--extra-letters", "2"], "hybrid", 2),
        (["--original"], "original", 3),
        (["--v2"], "v2", 3),
    ],
)
def test_search_mode(tmp_path: Path, flags: list[str], mode: str, limit: int) -> None:
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.jpg").touch()
    args = residual.parse_args([str(tmp_path / "out"), str(source), *flags])
    assert args.mode == mode
    assert args.extra_letters == limit
    assert not args.context


def test_search_requires_frames_and_empty_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "input"
    source.mkdir()
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        residual.parse_args([str(out), str(source)])
    assert "Нет кадров" in capsys.readouterr().err
    assert not out.exists()
    (source / "a.jpg").touch()
    out.mkdir()
    (out / "резерв.csv").touch()
    with pytest.raises(SystemExit):
        residual.parse_args([str(out), str(source)])
    assert "пустой каталог" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        ["--original", "--hybrid"],
        ["--hybrid", "--v2"],
        ["--v2", "--extra-letters", "3"],
        ["--original", "--extra-letters", "1"],
        ["--extra-letters", "0"],
    ],
)
def test_invalid_search_modes(flags: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        residual.parse_args(["out", "a.jpg", *flags])
    assert exc.value.code == 2


def test_default_process_shows_three_extra_words_and_keeps_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = np.full((60, 1700, 3), 255, np.uint8)
    depth = np.zeros(image.shape[:2], np.float32)
    base = [replace(WORD, box=(i * 100, 4, 80, 20)) for i in range(10)]
    extra = [replace(WORD, box=(i * 100, 4, 80, 20)) for i in range(10, 14)]
    for word in extra:
        x = word.box[0] + 8
        depth[4:12, x : x + 16] = 1
        depth[16:24, x : x + 16] = 1
    reserve = replace(WORD, box=(1550, 4, 80, 20), faint=0.0)
    monkeypatch.setattr(residual, "pages_to_process", lambda path: ["left", "right"])
    monkeypatch.setattr(residual, "read_protected", lambda path, **kwargs: (image, image, 0, raster.Protection()))
    monkeypatch.setattr(residual, "fold_line", lambda before: np.array([0, 1500]))
    monkeypatch.setattr(residual, "both_regions", lambda a, b: (20, [*base, reserve], extra, depth))
    (page, shown), (deferred, other) = residual.process((1, tmp_path / "frame.jpg", tmp_path))
    assert [r.region for r in shown] == base + extra[:3]
    assert page.sheet.startswith("контактные_листы/")
    assert deferred.level == "clean"
    assert [r.region for r in other] == [reserve]
    assert (tmp_path / "резерв/000001_right.png").is_file()


def test_contacts_show_ten_but_csv_includes_all_suspects(tmp_path: Path) -> None:
    image = np.full((50, 1300, 3), 255, np.uint8)
    words = [replace(WORD, box=(i * 100, 4, 80, 20)) for i in range(12)]
    path = tmp_path / "frame.jpg"
    good = residual.describe(tmp_path, "001", path, "left", image, image, [], 20)
    bad = residual.describe(tmp_path, "001", path, "right", image, image, residual.rank(words, 20), 20)
    residual.tables(tmp_path, [good, bad])
    with (tmp_path / "страницы.csv").open() as file:
        first, last = list(csv.DictReader(file))
    assert first["side"] == "right"
    assert first["suspects"] == "12"
    assert last["level"] == "clean"
    assert not last["sheet"]
    sheet = cv2.imread(str(tmp_path / first["sheet"]))
    assert sheet is not None
    assert sheet.shape[:2] == (45 + 10 * 126, 1590)
    with (tmp_path / "области.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    assert rows[-1]["x"] == "1100"
    assert all(r["suspect"] == "True" for r in rows)


@pytest.mark.parametrize(
    ("mark", "expected"),
    [
        (SpreadMark(ignore=Ignore.LEFT, reason=Reason.LIFTED_PAGE), ["right"]),
        (SpreadMark(layout=Layout.WHOLE, reason=Reason.CROSS_SPREAD_TABLE), ["whole"]),
        (SpreadMark(removed=True, reason=Reason.BINDING_COVER), []),
    ],
)
def test_xmp_on_blank_frame(tmp_path: Path, mark: SpreadMark, expected: list[str]) -> None:
    path = tmp_path / "scan.jpg"
    Image.new("RGB", (1024, 768), "white").save(path)
    write_mark(path, mark)
    original = path.read_bytes()
    rows = residual.process((1, path, tmp_path))
    assert [p.side for p, _ in rows] == expected
    assert all(p.level == "clean" and not shown for p, shown in rows)
    assert path.read_bytes() == original


def test_exif_applied_after_restoration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "portrait.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (32, 48), "white").save(path, exif=exif)
    source = np.zeros((48, 32, 3), np.uint8)
    source[0, 0] = 255
    monkeypatch.setattr(
        residual_page, "restore_fast", lambda raw, **kwargs: (source, None) if raw.shape == source.shape else None
    )
    before, after, _ = residual_page.read_pair(path)
    assert before.shape == after.shape == (32, 48, 3)
    assert np.all(after[0, -1] == 255)


def test_blind_order_and_misclassification(tmp_path: Path) -> None:
    (tmp_path / "reference.txt").write_text("1 h 1 4 пример\n")
    answers = tmp_path / "review.txt"
    answers.write_text("2 m 3\n")
    reference, review = residual_report.annotations(tmp_path, [2, 1])
    assert reference[1][0] == "h"
    assert review == {1: (2, 3)}
    counts = residual_report.counts([3, 3, 2, 1, 0], [1, 3, 0, 1, 2])
    assert counts["found"] == [1, 0, 2]
    assert counts["fp"] == 1
    assert counts["matrix"][3][1] == 1
    answers.write_text("1 l 2\n1 h 3\n")
    with pytest.raises(ValueError, match="Повторный"):
        residual_report.annotations(tmp_path, [2, 1])


def test_reserve_keeps_original_level_and_displays_worst_fragments(tmp_path: Path) -> None:
    image = np.full((50, 1300, 3), 255, np.uint8)
    ranked = [residual.Ranked(replace(WORD, box=(i * 100, 4, 80, 20)), 0.1, 0.0, 0.4) for i in range(10)]
    ranked.append(residual.Ranked(replace(WORD, box=(1000, 4, 80, 20)), 0.235, 0.0, 0.2))
    page, shown = residual.describe(tmp_path, "001", tmp_path / "a.jpg", "left", image, image, ranked, 20)
    assert page.level == "clean"
    assert page.suspects == 0
    assert (tmp_path / "резерв/001_left.png").is_file()
    assert len(shown) == 10
    assert shown[-1] == ranked[-1]
    residual.tables(tmp_path, [(page, shown)])
    with (tmp_path / "резерв.csv").open() as file:
        (row,) = list(csv.DictReader(file))
    assert row["rank"] == "10"
    assert row["sheet"] == page.sheet


def test_thresholds_use_only_development_truth() -> None:
    keys = [
        "severity",
        "area",
        "top",
        "post",
        "raw",
        "peak",
        "c",
        "c_max",
        "c_count",
        "d",
        "d_max",
        "d_count",
        "score",
        "score_max",
        "score_count",
    ]
    cases = [
        residual_report.Case(i, Path("sample.jpg"), "right", part, dict.fromkeys(keys, float(value)), [], 20.0)
        for i, (part, value) in enumerate([("dev", 2), ("dev", 4), ("test", 0)])
    ]
    thresholds = residual_report.learn(cases, [0, 1, 3])
    assert thresholds["c_max"] == 4
    assert residual_report.learn(cases, [0, 1, 0]) == thresholds


def test_tilt_recovers_long_word_before_rejection() -> None:
    sheet = np.full((480, 800, 3), 235, np.uint8)
    for x in range(80, 480, 24):
        y = 110 + (x - 80) // 5
        sheet[y : y + 28, x : x + 18] = 10
    before = np.minimum(sheet.astype(int) + 10, 255).astype(np.uint8)
    words, size = residual_features.find_words(before, sheet)
    assert not words
    recovered, _ = residual_features.find_words(before, sheet, tilted=True)
    (word,) = recovered
    assert word.box[3] > 3 * size
    assert word.band
    assert word.band[0] == pytest.approx(0.20, abs=0.01)
    assert word.band[2] < 1.25 * size
    _, candidates = residual_features.regions(before, sheet, tilted=True)
    assert [r.box for r in candidates] == [word.box]
    dual_size, base, tilted, _ = residual_features.both_regions(before, sheet)
    assert dual_size == size
    assert not base
    assert tilted == candidates


@pytest.mark.parametrize(
    ("bridge", "expected"), [(0.0, (1, 1, 1)), (0.26, (1, 1, 0)), (0.35, (1, 0, 0)), (0.7, (0, 0, 0))]
)
def test_multilevel_letter_gap(bridge: float, expected: tuple[int, int, int]) -> None:
    depth = np.zeros((40, 100), np.float32)
    depth[4:24, 62:78] = 0.93
    depth[12:16, 62:78] = bridge
    evidence = residual.inspect_word(depth, WORD, 20)
    assert (evidence.letters48, evidence.letters30, evidence.letters22) == expected
    if expected[0]:
        assert evidence.focus == (62, 4, 16, 20)
    candidate = residual.Ranked(WORD, 0, 0, 0.2)
    result = residual.refine([candidate], depth, 20)
    assert (result[0].score >= residual.REVIEW) == bool(expected[-1])
    single = residual.refine([candidate], depth, 20, multi=False)
    assert (single[0].score >= residual.REVIEW) == bool(expected[0])


def test_accent_and_cropped_glyph_do_not_count_as_broken() -> None:
    depth = np.zeros((60, 100), np.float32)
    depth[4:9, 10:22] = 1.0
    depth[12:32, 8:24] = 1.0
    depth[4:12, 70:85] = 1.0
    depth[16:24, 70:85] = 1.0
    region = replace(WORD, box=(2, 4, 80, 30))
    assert residual.inspect_word(depth, region, 20).letters48 == 0


def test_strong_single_word_and_letter_coordinates(tmp_path: Path) -> None:
    depth = np.zeros((60, 100), np.float32)
    region = replace(WORD, box=(2, 4, 80, 40), slope=-0.2, offset=16, height=20)
    for start in (8, 32, 56):
        for x in range(start, start + 16):
            y = 4 + 16 + round(-0.2 * x)
            depth[y : y + 8, 2 + x] = 1.0
            depth[y + 12 : y + 20, 2 + x] = 1.0
    ranked = residual.refine([residual.Ranked(region, 0, 0, 0.05)], depth, 20)
    assert residual.classify(ranked, 20)[0] == "high"
    assert ranked[0].details.focus == (10, 15, 16, 23)
    image = np.full((60, 100, 3), 255, np.uint8)
    row = residual.describe(tmp_path, "001", tmp_path / "a.jpg", "whole", image, image, ranked, 20)
    residual.tables(tmp_path, [row], hybrid=False)
    with (tmp_path / "области.csv").open() as file:
        (record,) = csv.DictReader(file)
    assert None not in record
    assert record["letters22"] == "3"
    assert record["focus_y"] == "15"


def test_recovering_small_fragments_reduce_score() -> None:
    depth = np.zeros((40, 100), np.float32)
    depth[4:24, 10:20] = 0.35
    depth[4:12, 10:20] = 1
    depth[16:24, 10:20] = 1
    candidate = residual.Ranked(WORD, 0, 0, 0.8)
    checked = residual.refine([candidate], depth, 20, letters=False)[0]
    assert checked.details.crumbs48 == 2
    assert checked.details.crumbs30 == checked.details.crumbs22 == 0
    assert checked.score < residual.REVIEW < candidate.score


def test_old_reference_and_new_reference_are_scored_separately(tmp_path: Path) -> None:
    old = tmp_path / "old"
    out = tmp_path / "new"
    old.mkdir()
    for folder in ("orig", "cache", "поиск", "blind"):
        (out / folder).mkdir(parents=True)
    name = str(tmp_path / "page.jpg")
    image = np.full((220, 400, 3), 255, np.uint8)
    assert cv2.imwrite(name, image)
    assert cv2.imwrite(str(old / "001.png"), image)
    (old / "sample.json").write_text(json.dumps([[name, "left", 0, "hp"]]))
    (old / "001.json").write_text('{"line":[0,200]}')
    (old / "001.features").write_text('{"words":[],"size":30,"base":{},"restore":0,"seconds":0}')
    (out / "hp_reference.csv").write_text("index,level,examples\n1,low,15:12:пример\n")
    (out / "orig/comparison.csv").write_text(
        f"index,path,side,part,truth,auto,checked,first_hit\n1,{name},left,hp,clean,clean,clean,0\n"
    )
    assert residual_cache.extract((old, out, 1)) == 1
    result, _, _ = residual_compare.compare((old, out, 1, 1))
    assert result["E2_focus"] == 0
    assert result["E2"] == "clean"
    assert (out / "blind/001.png").exists()
    (out / "order.json").write_text("[1]")
    (out / "predictions.json").write_text(json.dumps([result]))
    (out / "reference.txt").write_text("")
    (out / "review.txt").write_text("")
    residual_compare.evaluate(out)
    metrics = json.loads((out / "metrics.json").read_text())
    for method in ("E", "E2", "F", "F2"):
        assert metrics["hp_old"][method]["total"] == [0, 0, 0]
        assert metrics["hp_full"][method]["total"] == [1, 0, 0]
    (out / "hp_reference.csv").write_text("index,level,examples\n")
    with pytest.raises(ValueError, match="каждую сторону"):
        residual_compare.evaluate(out)


def test_location_is_not_page_recall() -> None:
    depth = np.zeros((40, 100), np.float32)
    depth[4:24, 62:78] = 0.93
    depth[12:16, 62:78] = 0.0
    ranked = residual.refine(residual.rank([WORD], 20), depth, 20)
    assert residual_compare.locate(ranked, 3, 7) == 1
    assert residual_compare.locate(ranked, 3, 7, focus=True) == 0
    assert residual_compare.locate(ranked, 70, 14, focus=True) == 1
    assert residual_compare.locate(ranked, 78, 14, focus=True) == 0


def test_hybrid_preserves_first_ten_and_moves_hidden_word_once(tmp_path: Path) -> None:
    image = np.full((50, 1600, 3), 255, np.uint8)
    base = [residual.Ranked(replace(WORD, box=(i * 100, 4, 80, 20)), 0.3, 1.0, 0.9) for i in range(15)]
    candidates = [
        replace(item, details=residual.Evidence(letters22=1, focus=(item.region.box[0] + 5, 5, 20, 18)), score=1.1)
        for item in base
    ]
    candidate = replace(candidates[1], region=replace(WORD, box=(94, 4, 81, 20)))
    result = residual.select(base, [candidate, *candidates])
    assert result.prefix == base[:10]
    assert result.added == candidates[10:13]
    assert len(result.rows) == 15
    assert len(result.scored) == 15
    page, shown = residual.describe(
        tmp_path, "001", tmp_path / "a.jpg", "whole", image, image, base, 20, selection=result
    )
    board = cv2.imread(str(tmp_path / page.sheet))
    assert board is not None
    assert np.array_equal(board[: 45 + 10 * 126], residual.contact(image, image, base[:10]))
    assert board.shape[0] == 45 + 13 * 126
    residual.tables(tmp_path, [(page, shown)], hybrid=True)
    with (tmp_path / "области.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [r["rank"] for r in rows if r["added"] == "True"] == ["11", "12", "13"]
    assert rows[-1]["on_sheet"] == "False"


def test_hybrid_new_page_and_reserve(tmp_path: Path) -> None:
    original = [residual.Ranked(replace(WORD, box=(i * 100, 4, 80, 20)), 0, 0, 0.2) for i in range(11)]
    details = residual.Evidence(letters22=1, focus=(1105, 5, 15, 12))
    extra = residual.Ranked(replace(WORD, box=(1100, 4, 80, 20)), 0, 0, 1.05, details)
    assert not residual.select(original, [replace(extra, details=residual.Evidence(letters48=1))]).rows
    assert not residual.select(original, [replace(extra, region=replace(extra.region, changed=False))]).rows
    assert residual.select(original, [extra]).rows == [extra]
    original[-1] = replace(original[-1], c=0.6)
    result = residual.select(original, [extra])
    assert result.prefix == [*original[:9], original[10]]
    assert result.rows == [*result.prefix, extra]
    image = np.full((50, 1200, 3), 255, np.uint8)
    page, _ = residual.describe(
        tmp_path, "001", tmp_path / "a.jpg", "left", image, image, original, 20, selection=result
    )
    assert page.level == "low"
    assert page.suspects == 1
    assert page.sheet.startswith("контактные_листы/")


def test_hybrid_reserve_overlap_promotes_without_duplicate() -> None:
    base = [residual.Ranked(WORD, 0.5, 0.2, 0.2)]
    letter = replace(base[0], details=residual.Evidence(letters22=1, focus=(9, 7, 10, 10)), score=1.07)
    selection = residual.select(base, [letter])
    assert not selection.added
    assert len(selection.rows) == 1
    assert residual.assessment(base, 20, selection)[0] == "low"
    assert residual.classify(base, 20)[0] == "clean"
    with pytest.raises(ValueError, match="лимит"):
        residual.select(base, [letter], limit=0)


def test_hybrid_combine_reviews_and_validate_ids(tmp_path: Path) -> None:
    assert residual_hybrid.combine("low", ["low"]) == "medium"
    assert residual_hybrid.combine("clean", ["high"]) == "high"
    assert residual_hybrid.combine("medium", ["clean"]) == "medium"
    assert residual_hybrid.combine("clean", ["low"] * 5) == "high"
    pages = [
        dict(index=1, E="low", H3="low", prefix=10, added=1),
        dict(index=2, E="clean", H3="low", prefix=0, added=1),
    ]
    (tmp_path / "order.json").write_text("[[2,1],[1,11]]")
    (tmp_path / "review.txt").write_text("cl")
    assert residual_hybrid.answers(tmp_path, pages) == {(1, 11): "low", (2, 1): "clean"}
    (tmp_path / "review.txt").write_text("l")
    with pytest.raises(ValueError, match="разметка"):
        residual_hybrid.answers(tmp_path, pages)


def test_hybrid_workload_depends_on_actual_rows_and_reference() -> None:
    base = dict(
        truth="clean",
        expanded="low",
        E="clean",
        E2="clean",
        F="clean",
        F2="clean",
        prefix=0,
        crops2=0,
        first_hit=0,
        first_hit2=0,
        reserve=0,
        reserve2=0,
    )
    for k in (1, 2, 3):
        base[f"H{k}"] = "low"
        base[f"FH{k}"] = "low"
        base[f"hit{k}"] = 1
        base[f"crops{k}h"] = k
    result = residual_hybrid.summarize([base], "expanded")
    assert result["E"]["crops"] == 0
    assert result["H1"]["crops"] == 1
    assert result["H3"]["crops"] == 3
    assert result["H3"]["added_pages"] == 1
    assert result["FH3"]["tp"] == 1
    assert residual_hybrid.summarize([base], "truth")["FH3"]["fp"] == 1
