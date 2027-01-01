"""Проверки независимого чтения, рамок, опор и сборки подтверждённых правок."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("scipy")
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import independent as ind  # type: ignore[import-not-found]
    from ink_glare import independent_review as review


def test_segment_pale_and_split() -> None:
    word = np.full((32, 63, 3), 245, dtype=np.uint8)
    word[7:26, 6:10] = 192
    word[7:26, 16:20] = 196
    word[7:26, 26:40] = 92
    word[7:26, 46:58] = 89
    word[:2, 9:17] = 0
    assert ind.segment(word, "шаг", (7, 8)) == [(13, 15, 14, 19), (33, 15, 14, 19), (53, 15, 12, 19)]
    assert ind.segment(np.full_like(word, 240), "шаг") == [None] * 3
    with pytest.raises(ValueError, match="слово"):
        ind.segment(word, "")


def test_automatic_correspondence() -> None:
    paint = np.full((38, 34, 3), 245, np.uint8)
    paint[4:34, 5:10] = paint[4:34, 24:29] = [60, 70, 100]
    paint[1, 16] = 0
    ink = ind.strength(paint)
    points = ind.landmarks(ink)
    assert 4 <= len(points) <= 9
    assert points[:, 1].min() >= 4
    sample = ink.copy()
    sample[1, 16] = 0
    sample[16:21, 5:29] = 1
    shifted = np.pad(sample, ((1, 2), (4, 7)))
    assert ind.correspondence(ink, points, shifted) is not None
    assert ind.correspondence(ink, points[:2], sample) is None
    assert ind.correspondence(ink, points, np.zeros_like(sample)) is None
    color = np.array([60, 70, 100], np.uint8)
    out, _, radius = ind.registered_open(paint, paint, [sample, shifted], color)
    assert radius is not None
    assert np.max(out[18, 12:22]) < 150
    assert np.all(paint[18, 12:22] == 245)
    assert ind.registered_open(paint, paint, [sample], color)[2] is None
    assert len(ind.landmarks(np.zeros_like(ink))) == 0


def test_bad_keys(tmp_path: Path) -> None:
    data = tmp_path / "test.tsv"
    data.write_text("1\tYES\t4\t1\n")
    with pytest.raises(ValueError, match="ответ"):
        ind.readings(data)
    data.write_text("1\tX\tok\tjoined\n")
    with pytest.raises(ValueError, match="номеров"):
        ind.verdicts(data, 2)
    data.write_text(data.read_text() * 2)
    with pytest.raises(ValueError, match="проверка"):
        ind.verdicts(data, 2)


def test_separate_votes_and_challenges(tmp_path: Path) -> None:
    words = "1\tINDIGO\t1,2,3,4,5,6\t1\n"
    (tmp_path / "first.tsv").write_text(words)
    (tmp_path / "second.tsv").write_text(words.replace("1,2", "2"))
    (tmp_path / "verdict.tsv").write_text(
        "1\tI\tok\tjoin\n2\tN\thold\tmaybe\n3\tD\treject\tbad\n4\tI\tok\ttest\n5\tI\tok\twrong\n"
    )
    src = tmp_path / "source"
    src.mkdir()
    original = np.full((6, 40, 3), 249, np.uint8)
    assert cv2.imwrite(str(src / "01.png"), original)
    manifest = []
    patches = {}
    for i in range(1, 6):
        manifest.append(dict(page="01", word=1, position=i, box=[i * 6, 0, 6, 6], control=i == 4))
        patches[f"before{i}"] = original[:, :6]
        patches[f"after{i}"] = np.zeros_like(original[:, :6])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    np.savez(tmp_path / "patches.npz", allow_pickle=False, **patches)
    result = tmp_path / "checked"
    assert review.apply(tmp_path, result) == {1: "accept", 2: "reserve", 3: "reject", 4: "control", 5: "reserve"}
    expected = original.copy()
    expected[:, 6:12] = 0
    saved = cv2.imread(str(result / "01.png"))
    source = cv2.imread(str(src / "01.png"))
    assert saved is not None
    assert source is not None
    assert np.array_equal(saved, expected)
    assert np.array_equal(source, original)
    with pytest.raises(FileExistsError):
        review.apply(tmp_path, result)
    first = ind.readings(tmp_path / "first.tsv")[1]
    answer = ind.verdicts(tmp_path / "verdict.tsv", 5)[1]
    assert not ind.confirmed(first, ind.Reading("WORD", frozenset({1}), True), 1, answer)
    assert not ind.confirmed(first, first, 1, answer, control=True)


def test_conflicting_changes() -> None:
    canvas = np.full((10, 20, 3), 200, np.uint8)
    before = canvas[:, :8].copy()
    occupied = np.zeros(canvas.shape[:2], bool)
    review.merge(canvas, occupied, (0, 0, 8, 10), before, before - 10)
    with pytest.raises(ValueError, match="Конфликт"):
        review.merge(canvas, occupied, (2, 0, 8, 10), before, before - 30)
    assert np.all(canvas[:, 8:] == 200)


def test_breve_needs_clear_gap() -> None:
    letter = np.full((30, 20, 3), 245, np.uint8)
    letter[:4, 5:14] = 0
    letter[7:, 1:4] = letter[7:, 16:19] = 0
    box = (45, 60, 20, 30)
    assert ind.body_box(letter, box, "Й") == (46, 67, 18, 23)
    assert ind.body_box(letter, box, "И") == box
    letter[4:8, 6] = 0
    assert ind.body_box(letter, box, "й") is None


def test_reconsider_weak_boundary() -> None:
    word = np.full((36, 84, 3), 245, np.uint8)
    word[4:32, 1:16] = 0
    word[5:9, 18:25] = 0
    word[4:32, 28:52] = 0
    word[4:32, 57:83] = 0
    word[11:13, 23:29] = 0
    proposed = ind.segment(word, "год", pitch_priority=True)
    assert proposed[0] is not None
    assert proposed[0][2] >= 22
    assert len(proposed) == 3


def test_pack_then_apply(tmp_path: Path) -> None:
    for name in ("first", "second"):
        (tmp_path / f"{name}.tsv").write_text("12\tлид\t1,2\t1\n")
    src = tmp_path / "source"
    src.mkdir()
    original = np.full((24, 80, 3), 255, np.uint8)
    for k in ("12", "13"):
        assert cv2.imwrite(str(src / f"{k}.png"), original)
    trial = review.Trial("12", 12, 2, (30, 1, 18, 20), False)
    patch = np.zeros((20, 18, 3), np.uint8)
    review.prepare(tmp_path, {12: (1, 0, 66, 23)}, [(trial, patch)])
    assert (tmp_path / "judge" / "01.png").exists()
    assert (tmp_path / "judge" / "context.tsv").read_text() == "1\t12\t2\n"
    with pytest.raises(FileExistsError):
        review.prepare(tmp_path, {}, [])
    (tmp_path / "verdict.tsv").write_text("1\tи\tok\tjoined\n")
    assert review.apply(tmp_path, tmp_path / "output") == {1: "accept"}
    assert (tmp_path / "output" / "13.png").read_bytes() == (src / "13.png").read_bytes()
