"""Дорисовка изрубленных букв (research/chopped_glyphs) на нарисованных буквах, без сети и tesseract."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
import pytest

# research не входит в устанавливаемый пакет. Ограничиваем путь импорта этими модулями.
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from chopped_glyphs.ask import closed  # type: ignore[import-not-found]
    from chopped_glyphs.common import LIVE, safe_output  # type: ignore[import-not-found]
    from chopped_glyphs.draw import donor_layer, ink_colour, paint  # type: ignore[import-not-found]
    from chopped_glyphs.find import find_words  # type: ignore[import-not-found]
    from chopped_glyphs.glyphs import INK, Glyph, Library  # type: ignore[import-not-found]
    from chopped_glyphs.pen import (  # type: ignore[import-not-found]
        Task,
        expected,
        fill,
        join_ends,
        parse_args,
        tied,
        vote,
        window_around,
    )
    from chopped_glyphs.study import LOST, agreed, judge_word  # type: ignore[import-not-found]
    from chopped_glyphs.views import Window  # type: ignore[import-not-found]
    from ink_glare.restore_fast import clean_tone  # type: ignore[import-not-found]

HEIGHT, WIDTH, GAP, LEFT, TOP = 30, 24, 5, 60, 50
RING = "\N{CYRILLIC SMALL LETTER O}"
STROKES = {
    "н": [((3, 3), (3, 26)), ((20, 3), (20, 26)), ((3, 14), (20, 14))],
    "п": [((3, 3), (3, 26)), ((20, 3), (20, 26)), ((3, 3), (20, 3))],
    "т": [((12, 3), (12, 26)), ((3, 3), (20, 3))],
    "и": [((3, 3), (3, 26)), ((20, 3), (20, 26)), ((3, 26), (20, 3))],
    "1": [((12, 3), (12, 26)), ((6, 9), (12, 3))],
}


def shape(char: str) -> NDArray[np.float32]:
    """Глубина краски одной буквы."""
    canvas = np.zeros((HEIGHT, WIDTH), np.uint8)
    if char == RING:
        cv2.ellipse(canvas, (12, 15), (9, 11), 0, 0, 360, 255, 4, cv2.LINE_AA)
    for a, b in STROKES.get(char, []):
        cv2.line(canvas, a, b, 255, 4, cv2.LINE_AA)
    return canvas.astype(np.float32) / np.float32(255)


def page(text: str) -> NDArray[np.float32]:
    """Глубина краски окна со словом."""
    depth = np.zeros((140, 400), np.float32)
    for k, char in enumerate(text):
        x = LEFT + k * (WIDTH + GAP)
        depth[TOP : TOP + HEIGHT, x : x + WIDTH] = shape(char)
    return depth


def box_of(text: str) -> tuple[int, int, int, int]:
    """Рамка слова."""
    return LEFT, TOP, len(text) * (WIDTH + GAP) - GAP, HEIGHT


@pytest.fixture
def library() -> Library:
    """По образцу на букву, все на одной строке."""
    glyphs = [Glyph(c, shape(c), 40 + 50 * k, 80, 0.0, 80.0) for k, c in enumerate((*STROKES, RING))]
    return Library(glyphs, float(GAP), 24.0)


def chop(depth: NDArray[np.float32], index: int) -> NDArray[np.float32]:
    """Выедает полосу в середине буквы."""
    out = depth.copy()
    x = LEFT + index * (WIDTH + GAP)
    out[TOP + 6 : TOP + 13, x : x + WIDTH] = 0
    return out


def test_chopped_letter_is_named_and_drawn(library: Library) -> None:
    clean, depth = page("нотип"), chop(page("нотип"), 2)
    judged = judge_word(library, depth, depth, box_of("нотип"), "нотип")
    assert judged is not None
    fit, letters = judged
    assert [letter.index for letter in letters if letter.gap >= LOST] == [2]
    assert letters[2].accepted
    layer = donor_layer([fit.letters[2]], depth.shape, depth)
    restored = np.maximum(depth, layer)
    assert (restored > 0.5)[clean > 0.9].all()
    assert not (layer > 0.5)[cv2.dilate(clean, np.ones((5, 5), np.uint8)) < 0.5].any()


def test_whole_word_is_not_touched(library: Library) -> None:
    depth = page("нотип")
    judged = judge_word(library, depth, depth, box_of("нотип"), "нотип")
    assert judged is not None
    fit, letters = judged
    assert all(letter.gap < LOST for letter in letters)
    assert not donor_layer(fit.letters, depth.shape, depth).any()


def test_pixels_outside_gap_stay(library: Library) -> None:
    depth = chop(page("нотип"), 2)
    judged = judge_word(library, depth, depth, box_of("нотип"), "нотип")
    assert judged is not None
    layer = donor_layer([judged[0].letters[2]], depth.shape, depth)
    paper = np.full(depth.shape, 225, np.float32)
    image = np.repeat((225 - 205 * depth)[..., None], 3, axis=2).astype(np.uint8)
    painted = paint(image, layer, paper, ink_colour(image, depth))
    x = LEFT + 2 * (WIDTH + GAP)
    around = np.ones(depth.shape, bool)
    around[TOP + 3 : TOP + 16, x - 3 : x + WIDTH + 3] = False
    assert np.array_equal(painted[around], image[around])
    assert (painted <= image).all()
    assert not np.array_equal(painted, image)


@pytest.mark.parametrize("text", ["11", "т1"])
def test_digits_are_never_drawn(library: Library, text: str) -> None:
    depth = chop(page(text), 1)
    judged = judge_word(library, depth, depth, box_of(text), text)
    assert judged is not None
    assert judged[1][1].gap >= LOST
    assert not any(letter.accepted for letter in judged[1])


def test_wrong_reading_loses_to_ink(library: Library) -> None:
    depth = chop(page("нотип"), 2)
    judged = judge_word(library, depth, depth, box_of("нотип"), "нонип")
    assert judged is not None
    assert not judged[1][2].accepted


@pytest.mark.parametrize(
    ("line", "letters", "expected"),
    [
        ("слово,", list("слово"), ("слово,", set())),
        ("слово", list("СЛОВО"), ("слово", set())),
        ("слово", list("сново"), ("слово", {1})),
        ("слово", list("слон"), None),
        ("слово", list("стадо"), None),
    ],
)
def test_two_readings(line: str, letters: list[str], expected: tuple[str, set[int]] | None) -> None:
    assert agreed(line, letters) == expected


def test_window_round_trip() -> None:
    window = Window(1200, 340, 180, 60, 7.0)
    for point in ((1200.0, 340.0), (1290.5, 371.25), (1379.0, 399.0)):
        back = window.to_frame(window.to_model(*point))
        assert back == pytest.approx(point, abs=0.1)


def test_live_disk_is_refused() -> None:
    with pytest.raises(ValueError, match="Яндекс"):
        safe_output(LIVE / "Пробное")


def test_finder_sends_chopped_word() -> None:
    """Из листа одинаковых слов на проверку уходит то, где буквы рассыпались."""
    image = np.full((900, 1200, 3), 225, np.uint8)
    word = page("нотип")[TOP - 5 : TOP + HEIGHT + 5, LEFT - 5 : LEFT + 150]
    h, w = word.shape
    places = [(80 + 70 * row, 60 + 200 * column) for row in range(10) for column in range(5)]
    for y, x in places:
        image[y : y + h, x : x + w] = np.minimum(image[y : y + h, x : x + w], (225 - 205 * word)[..., None])
    before = np.minimum(image.astype(int) + 8, 255).astype(np.uint8)
    y, x = places[22]
    left = x + 5 + 2 * (WIDTH + GAP)
    for band in (5, 13, 21, 29):
        image[y + band : y + band + 5, left : left + 2 * WIDTH] = 225
        before[y + band : y + band + 5, left : left + 2 * WIDTH] = 233
    words, _ = find_words(before, image)
    scores = {w.box: w.score for w in words}
    worst = max(scores, key=lambda b: scores[b])
    assert abs(worst[0] - x) < 12
    assert abs(worst[1] - y) < 12
    assert scores[worst] > 0.2
    assert sum(score > 0.2 for score in scores.values()) == 1


def test_pen_fills_gap_and_keeps_whole_stroke() -> None:
    line = np.zeros((40, 80), np.float32)
    line[17:23, 5:75] = 0.97
    depth = line.copy()
    depth[:, 35:45] = 0
    added = fill(line, depth)
    assert added[20, 40] > 0.9
    # Вдали от разрыва темнеет только уже имеющаяся краска: шире штрих не становится.
    outside = added * (depth <= INK)
    assert not outside[:, :28].any()
    assert not outside[:, 52:].any()
    assert not fill(line, line).any()


def test_pen_rejects_letter_out_of_place() -> None:
    task = Task("IMG", (100, 50, 100, 30), "слово", window_around([(100, 50, 100, 30)]))
    assert expected(task, 0, (0, 0, 20, 30), 100)
    assert not expected(task, 4, (0, 0, 20, 30), 100)


def test_pen_votes_letter_by_letter() -> None:
    assert vote(["под", "под", "под", "поп"]) == ("под", [0, 0, 1])
    assert not tied(["под", "под", "под", "поп"])
    assert tied(["поп", "поп", "под", "под"])
    assert vote(["поп", "поп", "под", "под", "под", "под"]) == ("под", [0, 0, 2])
    assert vote(["«Год,", "год", "", "год"]) == ("«Год,", [0, 1, 1, 1, 0])
    assert vote(["", ""]) is None


def test_pen_gap_line_must_touch_ink() -> None:
    seen = np.zeros((40, 80), bool)
    seen[18:22, 5:35] = seen[18:22, 45:75] = True
    joined = join_ends([[(37, 20), (43, 20)], [(40, 2), (44, 3)]], seen)
    assert len(joined) == 1
    assert joined[0][0].tolist() == [34, 20]
    assert joined[0][-1].tolist() == [45, 20]


def test_closed_forbids_extra_fields_everywhere() -> None:
    item = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    schema = {"type": "object", "properties": {"items": {"type": "array", "items": item}}, "required": ["items"]}

    strict = closed(schema)

    assert strict["additionalProperties"] is False
    assert strict["properties"]["items"]["items"]["additionalProperties"] is False
    assert "additionalProperties" not in item, "исходная схема не меняется"


def test_pen_uses_astra_by_default() -> None:
    given = parse_args(["--before", "a", "--after", "b", "--out", "c", "IMG_0001", "IMG_0002"])

    assert (given.models, given.readers, given.judge) == ("astra:gaps", "astra,astra", "astra")
    assert given.frames == ["IMG_0001", "IMG_0002"]


def test_faint_scrap_of_stroke_survives_curve() -> None:
    darker = np.zeros((40, 40), np.float32)
    darker[18:22, 18:22] = 0.2

    tone = clean_tone(darker, np.full_like(darker, 0.05), np.full_like(darker, 0.25))

    assert tone[20, 20] < 0.8
    assert tone[0, 0] == 1
