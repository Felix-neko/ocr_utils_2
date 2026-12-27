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
    from chopped_glyphs import ask, pen  # type: ignore[import-not-found]
    from chopped_glyphs.ask import closed, credits  # type: ignore[import-not-found]
    from chopped_glyphs.bench import split_pairs  # type: ignore[import-not-found]
    from chopped_glyphs.common import LIVE, safe_output  # type: ignore[import-not-found]
    from chopped_glyphs.draw import donor_layer, ink_colour, paint  # type: ignore[import-not-found]
    from chopped_glyphs.find import find_words  # type: ignore[import-not-found]
    from chopped_glyphs.glyphs import INK, Glyph, Library  # type: ignore[import-not-found]
    from chopped_glyphs.lines import rounded  # type: ignore[import-not-found]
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
    # Даже если модель вернула целую перекладину, её уцелевшие концы не должны потемнеть.
    assert not added[:, :28].any()
    assert not added[:, 52:].any()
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


def test_typo_never_calls_deepseek(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setattr(ask, "load_api_key", lambda: pytest.fail("Запрошен ключ DeepSeek"))
    with pytest.raises(ValueError, match="astrr"):
        ask.ask_all([], "astrr")


def test_profiles_and_variant_validation() -> None:
    base = ["--before", "a", "--after", "b", "--out", "c", "IMG_0661"]
    options = parse_args([*base, "--profile", "economy", "--models", "sol:gaps+astra:gaps", "--sheet-size", "10"])
    assert options.models == "sol:gaps+astra:gaps"
    assert options.sheet_size == 10
    assert parse_args([*base, "--profile", "astra"]).models == "astra:gaps"
    for flag, value in (("--models", "sol:gaps+terr"), ("--readers", "luna,xxx"), ("--judge", "gpt")):
        with pytest.raises(SystemExit):
            parse_args([*base, flag, value])


def test_rate_card_does_not_count_cached_tokens_twice() -> None:

    usage = {"input_tokens": 10000, "cached_input_tokens": 5000, "output_tokens": 1000, "reasoning_output_tokens": 400}
    assert credits("astra", usage) == pytest.approx(2.05)
    assert credits("terra", usage) == pytest.approx(2.05 / 8)
    assert ask.token_parts(usage) == (5000, 5000, 400, 600)
    assert ask.token_parts({"input_tokens": 22, "output_tokens": 7}) == (22, 0, 0, 7)


def test_quota_between_waves_and_offline_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:

    from ocr_utils_2.baseline_exclusions.quota import QuotaWindow

    monkeypatch.setattr(ask, "OUT", tmp_path)
    image = tmp_path / "test.png"
    image.write_bytes(b"test")
    qs = [ask.Question(image, str(n), {}, "test") for n in range(3)]
    remaining = iter([90, 88])
    calls = []

    def fake_codex(q: object, model: str, seed: int, effort: object, compact: bool) -> object:
        calls.append(q)
        key = ask.key_of(q, ask.label_of(model, effort, compact), seed)
        data: dict[str, list[int]] = {"items": []}
        ask.save_answer(tmp_path / "cache" / "codex" / f"{key}.json", data)
        return ask.Answer(data, 0.0, False)

    monkeypatch.setattr(ask, "ask_codex", fake_codex)
    monkeypatch.setattr(ask, "read_quota", lambda engine: [QuotaWindow(engine, "weekly", next(remaining))])
    control = ask.Run(log=tmp_path / "usage.jsonl", workers=2, codex_week=88)
    with pytest.raises(ask.QuotaStopError, match="88"):
        ask.ask_all(qs, "astra", run=control)
    control.finish(stopped=True)
    summary = capsys.readouterr().out
    assert "новых запросов 2" in summary
    assert "90 → 88" in summary
    assert len(calls) == 2
    monkeypatch.setattr(ask, "read_quota", lambda _: pytest.fail("запрос квоты в offline"))
    offline = ask.Run(offline=True)
    assert all(a.cached for a in ask.ask_all(qs[:2], "astra", run=offline))
    with pytest.raises(ask.QuotaStopError, match="кэше"):
        ask.ask_all(qs, "astra", run=offline)
    with pytest.raises(ask.QuotaStopError):
        ask.ask_all(qs[:1], "astra", seed=1, run=offline)
    assert len(calls) == 2


def test_replay_reads_both_formats_and_rejects_bad_json(tmp_path: Path) -> None:

    path = tmp_path / "cache.json"
    assert ask.cached_answer(path, "claude") is None
    data = {"items": [{"n": 1}]}
    ask.save_answer(path, {"structured_output": data, "total_cost_usd": 0.1})
    assert ask.cached_answer(path, "claude").usd == 0.1
    ask.save_answer(path, {"data": data, "usage": {"input_tokens": 123}})
    assert ask.cached_answer(path, "codex").usage["input_tokens"] == 123
    for invalid in ("{", "{}", "[]"):
        path.write_text(invalid)
        with pytest.raises(ValueError, match=r"cache\.json"):
            ask.cached_answer(path, "codex")


@pytest.mark.parametrize(("session", "week"), [(81, 29), (99, 27)])
def test_claude_stops_on_either_budget(session: int, week: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from ocr_utils_2.baseline_exclusions.quota import QuotaWindow

    windows = [QuotaWindow("claude", "5h", session), QuotaWindow("claude", "weekly", week)]
    monkeypatch.setattr(ask, "read_quota", lambda _: windows)
    control = ask.Run(claude_week=27, claude_session=81)
    with pytest.raises(ask.QuotaStopError):
        control.check("claude")
    windows.pop()
    with pytest.raises(ask.QuotaStopError, match="нет данных"):
        control.check("claude")


def test_cache_partitions_effort_and_prompt(tmp_path: Path) -> None:
    image = tmp_path / "test.png"
    image.write_bytes(b"test")
    q = ask.Question(image, "old", {}, "test")
    new = ask.Question(image, "new", {}, "test")
    keys = {
        ask.key_of(q, ask.label_of(model, effort, compact), 0)
        for model in ("astra", "sol")
        for effort in (ask.Effort.LOW, ask.Effort.OFF)
        for compact in (True, False)
    }
    assert len(keys) == 8
    assert ask.key_of(new, "astra:medium", 0) not in keys
    assert ask.key_of(q, "astra:medium", 1) not in keys


def test_reference_sheet_only_accepts_rounding(tmp_path: Path) -> None:

    first = tmp_path / "prior" / "read" / "test.png"
    fresh = tmp_path / "now" / "read" / "test.png"
    for p in (first, fresh):
        p.parent.mkdir(parents=True)
    pixels = np.zeros((100, 100, 3), np.uint8)
    cv2.imwrite(str(first), pixels)
    run = ask.Run(reference=tmp_path / "prior")
    for value, target in ((1, first), (2, fresh)):
        pixels[0, 0] = value
        cv2.imwrite(str(fresh), pixels)
        assert run.sheet(fresh) == target


def test_reading_selective_uses_actual_votes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:

    page_obj = pen.Page("test", None, None, [1, 2], None)
    calls = []

    def read(page: pen.Page, model: str, folder: Path, seed: int, **kwargs: object) -> list[dict[str, object]]:
        words = page.words
        calls.append((model, seed, list(words)))
        return [
            {
                "read_line": {"text": "кот" if seed == 0 else "кит"},
                "read_letters": {"letters": list("кот" if seed == 0 else "кит")},
            }
            for _ in words
        ]

    monkeypatch.setattr(pen, "read_words", read)
    monkeypatch.setattr(pen, "repeat_indices", lambda *_: [1])
    result = pen.readings_of([page_obj], tmp_path, ["terra", "terra"], "astra", selective=True)
    assert calls == [("terra", 0, [1, 2]), ("terra", 1, [2]), ("astra", 0, [2])]
    assert result == [[["кот", "кот"], ["кот", "кот", "кит", "кит", "кот", "кот"]]]


def test_pair_routes_by_task_number() -> None:

    rows = split_pairs({"items": [{"task": 2, "n": 3}, {"task": 1, "n": 5}, {"n": 2}, {"task": True, "n": 1}, None]})
    assert [[v["n"] for v in group] for group in rows] == [[5], [3]]


def test_rounded_restores_circle_from_few_points() -> None:
    angles = np.radians(np.arange(0, 361, 60))
    sparse = np.c_[100 * np.cos(angles), 100 * np.sin(angles)]

    radii = np.hypot(*np.array(rounded(sparse.tolist())).T)

    assert np.abs(radii - 100).max() < 4, "ломаная без округления отходит на 13"


def test_rounded_keeps_corner_and_straight_stroke() -> None:
    corner = np.array(rounded([[0, 0], [0, 100], [100, 100]]))

    assert np.allclose(np.minimum(corner[:, 0], 100 - corner[:, 1]), 0)
    assert rounded([[1, 2], [3, 4]]) == [[1.0, 2.0], [3.0, 4.0]]


def test_pair_and_single_round_once_without_point_limit() -> None:
    from chopped_glyphs.lines import rows_of

    points = [[1, 0], [2, 1], [2, 2], [1, 3], [0, 2], [0, 1], [1, 0]]
    data = {"items": [{"n": 1, "task": 2, "refuse": False, "lines": [points]}]}
    single = rows_of(data)
    assert split_pairs(data) == [[], single]
    assert single[0]["lines"][0] == rounded(points)
    assert single[0]["lines"][0][::6] == points


@pytest.mark.parametrize("mode", ["line", "joint"])
def test_one_query_per_sheet_and_no_synthetic_votes(mode: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from chopped_glyphs import apply
    from chopped_glyphs.find import Word

    image = np.full((150, 400, 3), 255, np.uint8)
    words = [Word((150, 20 + i * 10, 50, 20), 0.4) for i in range(6)]
    sample = pen.Page("sample", image, image, words, None)
    calls = []

    def fake(
        questions: list[ask.Question], model: str, seed: int, effort: object, **kwargs: object
    ) -> list[ask.Answer]:
        calls.append((model, seed, len(questions)))
        return [
            ask.Answer(
                {"items": [{"n": 1, "text": "кот", "sure": True}, {"n": 2, "text": "гол", "sure": False}]}, 0, False
            )
            for _ in questions
        ]

    monkeypatch.setattr(apply, "ask_all", fake)
    result = pen.readings_of([sample], tmp_path, ["sol", "terra"], "astra", reading=mode)
    assert calls == [("sol", 0, 2)]
    assert result == [[["кот"], [], [], [], [], ["кот"]]]
    assert pen.single_pass({"read_line": {"text": "к?т", "sure": True}}) == []


def test_adaptive_regroups_only_unsure_words_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chopped_glyphs import apply
    from chopped_glyphs.find import Word

    args = ["--before", "a", "--after", "b", "--out", "c", "--profile", "sol", "--reading", "adaptive", "IMG_0661"]
    options = parse_args(args)
    assert (options.readers, options.models, options.selective) == ("sol", "sol:gaps", False)
    assert "повторное чтение крупно ≈2" in pen.estimate_page(118, 5, ["sol"], options.models, "adaptive")
    image = np.full((150, 400, 3), 255, np.uint8)
    words = [Word((150, 20 + i * 10, 50, 20), 0.4) for i in range(6)]
    sample = pen.Page("sample", image, image, words, None)
    calls: list[list[Path]] = []

    def fake(
        questions: list[ask.Question], model: str, seed: int, effort: object, **kwargs: object
    ) -> list[ask.Answer]:
        assert (model, seed) == ("sol", 0)
        calls.append([q.image for q in questions])
        assert all("Match the red numbers" in q.prompt for q in questions)
        if len(calls) == 1:
            items = [{"n": i, "text": "кот", "sure": i != 3} for i in range(1, 6)]
            return [ask.Answer({"items": items}, 0, False), ask.Answer({"items": []}, 0, False)]
        return [ask.Answer({"items": [{"n": 2, "text": "дом", "sure": True}]}, 0, False)]

    monkeypatch.setattr(apply, "ask_all", fake)
    result = pen.readings_of([sample], tmp_path, ["sol"], "sol", reading="adaptive")
    assert result == [[["кот"], ["кот"], [], ["кот"], ["кот"], ["дом"]]]
    assert list(map(len, calls)) == [2, 1]
    original, retry = (cv2.imread(str(paths[0])) for paths in calls)
    assert original is not None
    assert retry is not None
    assert original.shape[1] == 50 + 260 + 64
    assert retry.shape[1] > original.shape[1]


def test_effort_overrides_do_not_cross_stages() -> None:
    options = parse_args(
        ["--before", "a", "--after", "b", "--out", "c", "--effort", "low", "--draw-effort", "medium", "IMG"]
    )
    assert options.read_effort is ask.Effort.LOW
    assert options.draw_effort is ask.Effort.OFF
    assert ask.label_of("sol", options.read_effort, False) == "sol:low"
    assert ask.label_of("astra", options.draw_effort, False) == "astra:medium"
    assert ask.label_of("sonnet", options.read_effort, False) == "sonnet:low"


def test_malformed_line_does_not_bridge_unrelated_fragments() -> None:
    from chopped_glyphs.lines import rows_of

    data = {"items": [{"n": 1, "lines": [[[1, 2], [None, 5], [6, 8]], [[1, 2], [1, 2]]]}]}
    assert rows_of(data)[0]["lines"] == []
    assert rows_of({"items": [{"n": True}, {"n": 2, "lines": 42}]}) == [{"n": 2, "lines": [], "refuse": False}]
    assert rounded([]) == []


def test_subscription_defaults_only_fill_gaps() -> None:
    for model in (*ask.CLAUDE, *ask.CODEX):
        assert pen.variant_of(model).gaps
    assert not pen.variant_of("opus:hint").gaps


def test_single_reader_is_not_repeated_by_economy_profile() -> None:
    args = ["--before", "a", "--after", "b", "--out", "c", "IMG_0661", "--profile", "economy", "--reading", "joint"]
    options = parse_args(args)
    assert options.readers == "sol"
    assert not options.selective
    for extra in (["--readers", "sol,sol"], ["--judge", "astra"], ["--selective"]):
        with pytest.raises(SystemExit):
            parse_args(args + extra)


def test_estimate_counts_joint_sheets_only_once() -> None:
    estimate = pen.estimate_page(154, 5, ["sol"], "astra:gaps", "joint")
    assert "31 запросов" in estimate
    assert "148.6 кредитов" in estimate
    assert "кредитов" not in pen.estimate_page(154, 5, ["sonnet"], "opus:gaps", "line")


def test_sol_profile_reads_once_and_draws_only_gaps() -> None:
    args = ["--before", "a", "--after", "b", "--out", "c", "IMG_0661", "--profile", "sol"]
    options = parse_args(args)
    assert (options.reading, options.readers, options.models) == ("joint", "sol", "sol:gaps")
    assert not options.selective
    assert "47.3 кредитов" in pen.estimate_page(154, 5, ["sol"], options.models, options.reading)
    vote_options = parse_args([*args, "--reading", "vote"])
    assert (vote_options.readers, vote_options.judge) == ("sol,sol", "sol")


def test_smaller_sheets_and_letter_windows() -> None:
    from chopped_glyphs.bench import reframe

    args = ["--before", "a", "--after", "b", "--out", "c", "IMG_0661", "--sheet-size", "2"]
    assert parse_args(args).sheet_size == 2
    small = Window(40, 50, 20, 30, 12)
    whole = Window(20, 40, 80, 60, 10)
    points = [[1, 200], [501, 540], [940, 275]]
    reply = {"items": [{"n": 1, "lines": [points]}, {"n": 2, "lines": [points]}]}
    rows = reframe(reply, small, whole, 3)
    assert [row["n"] for row in rows] == [3]
    original = [small.to_frame(p) for p in rounded(points)]
    merged = [whole.to_frame(p) for p in rows[0]["lines"][0]]
    assert np.allclose(original, merged)


def test_focused_question_has_one_target_and_its_own_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.full((120, 420, 3), 255, np.uint8)
    page = pen.Page("sample", image, image, [], None)
    word = (10, 25, 390, 53)
    box = (370, 44, 29, 32)
    original = Task("sample", word, "производства", pen.window_around([word]))
    monkeypatch.setattr(pen, "sample_of", lambda *_: None)
    for k, crop in enumerate((True, False)):
        target, question = pen.focused_question(page, original, 12, box, k, tmp_path, crop=crop)
        assert target.letters == [(11, original.text[-1], box)]
        assert target.window == pen.window_around([box if crop else word])
        assert ("производства" in question.prompt) == (not crop)
        assert "Restore only these letters" in question.prompt
        assert question.prompt.count("- glyph ") == 1
    assert not original.letters
    for number, area in ((0, box), (13, box), (12, (1, 1, 3, 3))):
        with pytest.raises(ValueError, match="производства"):
            pen.focused_question(page, original, number, area, 2, tmp_path, crop=True)


@pytest.mark.parametrize("models", [1, 2])
def test_comparison_keeps_both_ends_of_long_word(models: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pen, "label", lambda *_: None)
    image = np.full((120, 420, 3), 255, np.uint8)
    image[35:60, 10:17] = 0
    image[35:60, 393:400] = 0
    page = pen.Page("sample", image, image, [], None)
    box = (10, 25, 390, 53)
    task = Task("sample", box, "производства", window_around([box]))
    done = {str(i): (image, [pen.Drawn()]) for i in range(models)}
    (sheet,) = pen.sheets(page, [task], done)
    for tile in np.hsplit(sheet, 2 + 2 * models):
        assert tile[:, : tile.shape[1] // 4].min() == 0
        assert tile[:, -tile.shape[1] // 4 :].min() == 0


def test_plain_crop_uses_exact_image_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.full((120, 420, 3), 255, np.uint8)
    page = pen.Page("sample", image, image, [], None)
    word = (10, 25, 390, 53)
    original = Task("sample", word, "производства", window_around([word]))
    monkeypatch.setattr(pen, "sample_of", lambda *_: pytest.fail("Полоса-образец сместит начало координат"))
    box = (370, 44, 29, 32)
    t, q = pen.focused_question(page, original, 12, box, 0, tmp_path, crop=True, grid=False)
    assert "grid" not in q.prompt
    assert "whole picture" in q.prompt
    expected_shape = (t.window.h * t.window.scale, t.window.w * t.window.scale)
    crop = cv2.imread(str(q.image))
    assert crop is not None
    assert crop.shape[:2] == expected_shape
    assert t.window.to_frame((0, 0)) == (359.5, 35.5)
    assert t.window.to_frame((1000, 1000)) == (408.5, 83.5)


@pytest.mark.parametrize("mode", ["single_grid", "single_plain", "single_native"])
def test_single_glyph_bench_isolates_grid_and_scale(mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chopped_glyphs.bench import single_question

    image = np.full((90, 90, 3), 255, np.uint8)
    page = pen.Page("sample", image, image, [], None)
    box = (30, 20, 29, 32)
    task = Task("sample", box, RING, window_around([box]), [(0, RING, box)])
    monkeypatch.setattr(pen, "sample_of", lambda *_: pytest.fail("Лишний образец"))
    q = single_question(page, task, 0, tmp_path, mode)
    assert ("coordinate grid" in q.prompt) == (mode == "single_grid")
    size = {"single_grid": (764, 778), "single_plain": (672, 686), "single_native": (48, 49)}
    sheet = cv2.imread(str(q.image))
    assert sheet is not None
    assert sheet.shape[:2] == size[mode]
    with pytest.raises(ValueError, match="одна буква"):
        single_question(page, Task("sample", box, RING, task.window), 1, tmp_path, mode)


def test_agy_models_args_and_labels() -> None:
    base = ["--before", "a", "--after", "b", "--out", "c", "IMG_0001"]
    options = parse_args(
        [
            *base,
            "--reading",
            "joint",
            "--readers",
            "neon",
            "--models",
            "neon:gaps,helium:gaps",
            "--agy-week",
            "35",
            "--agy-session",
            "20",
        ]
    )
    assert (options.readers, options.models, options.agy_week, options.agy_session) == (
        "neon",
        "neon:gaps,helium:gaps",
        35.0,
        20.0,
    )
    assert ask.label_of("neon", ask.Effort.OFF, False) == "neon:medium"
    assert ask.label_of("neon", ask.Effort.LOW, True) == "neon:low:compact"
    assert ask.label_of("helium", ask.Effort.HIGH, False) == "helium:high"


def test_ask_agy_caches_structured_output_and_checks_gemini_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    import subprocess

    from ocr_utils_2.baseline_exclusions.quota import QuotaWindow

    monkeypatch.setattr(ask, "OUT", tmp_path)
    monkeypatch.setattr(ask, "JOURNAL", tmp_path / "journal.jsonl")
    monkeypatch.setattr(ask.shutil, "which", lambda name: "/usr/bin/agy" if name == "agy" else None)

    image = tmp_path / "sheet.png"
    image.write_bytes(b"fake-png")
    question = ask.Question(image, "Read it.", ask.items({"n": {"type": "integer"}}), "frame:pen:0")

    seen_commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_commands.append(command)
        payload = {
            "status": "SUCCESS",
            "structured_output": {"items": [{"n": 1}]},
            "duration_seconds": 3.5,
            "num_turns": 1,
            "usage": {"input_tokens": 1000, "cache_read_tokens": 200, "thinking_tokens": 50, "output_tokens": 80},
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    seen_groups: list[str] = []

    def fake_quota(engine: str, window: str = "", group: str = "") -> list[QuotaWindow]:
        assert engine == "agy"
        seen_groups.append(group)
        return [
            QuotaWindow("agy", "weekly", 50.0, "Gemini Models"),
            QuotaWindow("agy", "5h", 90.0, "Gemini Models"),
        ]

    monkeypatch.setattr(ask.subprocess, "run", fake_run)
    monkeypatch.setattr(ask, "read_quota", fake_quota)

    run = ask.Run(tmp_path / "run.jsonl", agy_week=35, agy_session=20, workers=1)
    first = ask.ask_all([question], "helium", effort=ask.Effort.OFF, run=run)
    assert first[0].data == {"items": [{"n": 1}]}
    assert not first[0].cached
    assert "--model" in seen_commands[0]
    assert seen_commands[0][seen_commands[0].index("--model") + 1] == "gemini-helium-medium"
    assert seen_groups == ["Gemini"]

    # Повторный запрос берётся из кэша без обращения к CLI и квоте.
    second = ask.ask_all([question], "helium", effort=ask.Effort.OFF, run=run)
    assert second[0].cached
    assert second[0].data == {"items": [{"n": 1}]}
    assert len(seen_commands) == 1
    run.finish()
    out = capsys.readouterr().out
    assert "helium:medium: новых запросов 1, из кэша 1" in out
    assert "вход 1000, кэш 200, рассуждения 50, выход 80" in out


def test_agy_quota_stop_on_session_or_week(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ocr_utils_2.baseline_exclusions.quota import QuotaWindow

    monkeypatch.setattr(
        ask,
        "read_quota",
        lambda engine, group="": [
            QuotaWindow("agy", "weekly", 34.0, "Gemini Models"),
            QuotaWindow("agy", "5h", 95.0, "Gemini Models"),
        ],
    )
    run = ask.Run(tmp_path / "run.jsonl", agy_week=35, agy_session=20)
    with pytest.raises(ask.QuotaStopError, match="weekly"):
        run.check("agy")
