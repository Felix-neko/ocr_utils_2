"""Два абзаца с разными красками и бликом посередине основных штрихов."""

from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("scipy")
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from ink_glare import color_ink as ci  # type: ignore[import-not-found]


@pytest.mark.parametrize("method", ["edges", "mean"])
def test_color_paragraphs(method: str) -> None:
    sheet = np.full((640, 1000, 3), 245, np.uint8)
    for y, pigment in [
        (115, (40, 25, 130)),
        (190, (40, 25, 130)),
        (330, (154, 39, 30)),
        (405, (154, 39, 30)),
        (514, (13, 13, 13)),
    ]:
        cv2.putText(sheet, "paper PRINT paper", (80, y), cv2.FONT_HERSHEY_SIMPLEX, 2, pigment, 7)
    cv2.ellipse(sheet, (850, 550), (100, 80), 0, 0, 360, (120, 145, 198), -1)
    src = sheet.copy()
    center = cv2.erode((src.min(2) < 60).astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    src[center] = np.rint(0.31 * src[center] + 0.69 * 245)
    base = src.copy()
    base[src.min(2) < 220] = 0
    groups = ci.paragraphs(src)
    done, mask = ci.apply(src, base, groups, method)
    assert np.array_equal(done[480:], base[480:])
    for s, k in [(slice(50, 210), 2), (slice(260, 445), 0)]:
        colors = done[s][center[s]]
        assert np.median(colors[:, k]) > 65
        assert np.median(colors[:, 1]) < 110
    assert np.array_equal(done[~mask], base[~mask])
    assert np.array_equal(done[src.min(2) == 245], src[src.min(2) == 245])


def test_delta_e_2000() -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import color_eval
    pair = np.array([[50, 2.6772, -79.7751], [50, 3.1571, -77.2803]])
    target = np.array([[50, 0, -82.7485]] * 2)
    assert np.allclose(color_eval.delta_e(pair, target), [2.0425, 2.8615], atol=0.0001)
    assert np.allclose(color_eval.delta_e(target, pair), color_eval.delta_e(pair, target))
    assert np.allclose(color_eval.delta_e(pair, pair), 0)


def test_empty_and_unknown() -> None:
    src = np.full((200, 300, 3), 245, np.uint8)
    base = src.copy()
    base[3, 4] = 0
    assert ci.paragraphs(src) == []
    out, support = ci.apply(src, base, [], "edges")
    assert not support.any()
    assert np.array_equal(base, out)
    with pytest.raises(ValueError, match="Неизвестный метод"):
        ci.apply(src, base, [], "other")


def test_blue_fringe_on_black_is_not_blue_print() -> None:
    sheet = np.full((145, 930, 3), 245, np.uint8)
    cv2.putText(sheet, "regular black", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (112, 52, 48), 8)
    ink = sheet[:, :, 0] < 180
    dark = cv2.erode(ink.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    sheet[dark] = (23, 3, 0)
    assert not ci.paragraphs(sheet)
    sheet[dark] = (87, 30, 5)
    assert ci.paragraphs(sheet)


def test_color_protects_only_intact_punctuation() -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import color_eval
    clean, damaged, _ = color_eval.artificial()
    line = np.s_[80:180, :1130]
    source = clean[line].copy()
    blocks = ci.paragraphs(source)
    (comma,) = blocks[0].punctuation
    base = source.copy()
    base[comma.rect][comma.letters] = 0
    restored, _ = ci.apply(source, base, blocks, "edges")
    assert np.array_equal(restored, source)
    # При блике на самой запятой не отменяем восстановление. У части буквы
    # с другим фрагментом выше по строке тоже нет оснований для защиты.
    assert not ci.paragraphs(damaged[line])[0].punctuation
    source[comma.y - 7 : comma.y - 3, comma.x + 5 : comma.x + 9] = (45, 31, 102)
    assert not ci.paragraphs(source)[0].punctuation


@pytest.mark.parametrize("method", ["edges", "mean"])
def test_other_paragraph_does_not_change_pigment(method: str) -> None:
    page = np.full((350, 720, 3), 245, np.uint8)
    for y in [75, 135]:
        cv2.putText(page, "color center", (50, y), 0, 1.7, (39, 38, 108), 7)
    mask = cv2.erode((page[:, :, 0] < 120).astype("uint8"), np.ones((5, 5), np.uint8))
    page[mask > 0] = (172, 171, 194)
    expected, _ = ci.apply(page, page, ci.paragraphs(page), method)
    assert (expected != page).any()
    for shade in [(30, 20, 198), (147, 52, 12)]:
        cv2.putText(page, "color center", (50, 280), 0, 1.7, shade, 7)
        actual, _ = ci.apply(page, page, ci.paragraphs(page), method)
        assert np.array_equal(actual[:185], expected[:185])


def test_color_cli_is_opt_in(tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import residual, restore_folder
    src = tmp_path / "src" / "test.jpg"
    src.parent.mkdir()
    assert cv2.imwrite(str(src), np.full((100, 100, 3), 250, np.uint8))
    args = [str(tmp_path / "out"), str(src)]
    assert residual.parse_args(args).color_ink is None
    assert residual.parse_args([*args, "--color-ink"]).color_ink == "edges"
    assert residual.parse_args([*args, "--color-ink", "mean"]).color_ink == "mean"
    with pytest.raises(ValueError, match="CPU"):
        restore_folder.main(tmp_path, tmp_path / "out", "torch", color_ink="edges")
    with pytest.raises(ValueError, match="отдельную папку"):
        restore_folder.main(tmp_path, tmp_path, color_ink="mean")


def test_fold_and_glossy_paper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sheet = np.full((220, 1000, 3), 245, np.uint8)
    for x in (100, 510):
        cv2.putText(sheet, "regular read", (x, 135), 0, 2, (40, 35, 120), 6)
    path = tmp_path / "scan.png"
    assert cv2.imwrite(str(path), sheet)
    monkeypatch.setattr(ci, "find_fold", lambda gray: (np.array([0, 500]), 0.0))
    blocks = ci.paragraphs(sheet, path)
    assert len(blocks) == 2
    assert all(b.x >= 500 or b.rect[1].stop <= 500 for b in blocks)
    sheet[sheet[:, :, 0] > 170] = (135, 186, 254)
    assert ci.paragraphs(sheet, path) == []


def test_compressed_control_and_topology() -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
        from ink_glare import color_eval
    clean = np.full((96, 220, 3), 245, np.uint8)
    cv2.putText(clean, "OO", (20, 74), 0, 2, (90, 43, 29), 6)
    compressed = color_eval.photo(clean)
    assert compressed.shape == clean.shape
    assert color_eval.topology(clean, compressed) == (2, 0, 0)
    damaged = np.zeros_like(clean)
    assert color_eval.topology(clean, damaged) == (2, 2, 2)


def broken_title() -> np.ndarray[tuple[int, ...], np.dtype[np.uint8]]:
    """Узкие фрагменты на одной строке, поблёкшая первая буква и целая чёрная рядом."""
    page = np.full((110, 500, 3), 248, np.uint8)
    for x in range(90, 370, 45):
        for start in (110, -70):
            cv2.ellipse(page, (x, 54), (14, 18), 0, start, start + 140, (111, 110, 141), 5)
            cv2.ellipse(page, (x, 54), (14, 18), 0, start, start + 140, (182, 183, 199), 3)
        for y in (35, 73):
            cv2.line(page, (x - 3, y), (x + 3, y), (230, 228, 237), 1)
    page[36:73, 46:52] = (186, 185, 193)
    page[24:30, 78:84] = (166, 164, 173)
    page[36:73, 381:387] = (25, 25, 25)
    page[36:73, 393:399] = (188, 188, 188)
    return page


@pytest.mark.parametrize("method", ["edges", "mean"])
def test_fragments_protected_without_sampling(method: str) -> None:
    src = broken_title()
    base = src.copy()
    base[src.min(2) < 215] = 0
    blocks = ci.paragraphs(src)
    assert len(blocks) == 1
    out, support = ci.apply(src, base, blocks, method)
    assert support[44, 48]
    assert support[27, 81]
    assert np.array_equal(out[44, 48], src[44, 48])
    assert np.array_equal(out[27, 81], src[27, 81])
    assert not support[:, 380:].any()
    assert np.array_equal(out[~support], base[~support])
    block = blocks[0]
    assert block.y > 27 or not block.letters[27 - block.y, 81 - block.x]
    assert block.x > 48 or not block.letters[44 - block.y, 48 - block.x]


def test_hairlines_on_faded_ovals() -> None:
    src = broken_title()
    base = src.copy()
    base[src.min(2) < 215] = 0
    out, mask = ci.apply(src, base, ci.paragraphs(src), "edges")
    for x in range(90, 370, 45):
        for y in (35, 73):
            strip = out[y - 2 : y + 3, x]
            assert strip[:, 1].min() < 185
            assert np.max(strip[:, 2].astype(int) - strip[:, 1]) > 12
            assert mask[y - 2 : y + 3, x].any()
        assert np.array_equal(out[54, x], src[54, x])
        assert np.array_equal(out[:, x + 22], base[:, x + 22])


def test_blank_gaps_and_other_ink_are_not_bridged() -> None:
    src = broken_title()
    for x in range(90, 370, 45):
        src[32:76, x - 2 : x + 3] = 248
    base = src.copy()
    base[src.min(2) < 215] = 0
    restored, _ = ci.apply(src, base, ci.paragraphs(src), "edges")
    for x in range(90, 370, 45):
        assert np.array_equal(restored[:, x], src[:, x])
    assert np.array_equal(restored[:, 381:], base[:, 381:])


@pytest.mark.parametrize("stroke", ["blank", "horizontal", "diagonal", "both", "blocked"])
def test_straight_hairline_needs_one_supported_direction(stroke: str) -> None:
    image = np.full((66, 100, 3), 245, np.uint8)
    anchors = np.zeros(image.shape[:2], np.uint8)
    protection = np.ones(anchors.shape, bool)
    for x in (37, 59):
        anchors[12:53, x - 3 : x + 4] = 1
    image[anchors > 0] = (140, 140, 165)
    faded = (224, 225, 230)
    if stroke in ("horizontal", "both", "blocked"):
        cv2.line(image, (41, 13), (55, 13), faded)
    if stroke in ("diagonal", "both"):
        cv2.line(image, (37, 52), (59, 12), faded, 2)
    if stroke == "blocked":
        protection[13, 48] = False
    alpha = ci.hairlines(image, anchors > 0, protection, 41)
    if stroke in ("blank", "both", "blocked"):
        assert not alpha.any()
    else:
        assert alpha[13 if stroke == "horizontal" else 32, 48] > 0.5
        assert not alpha[32 if stroke == "horizontal" else 13, 48]


def test_broad_mask_respects_library_marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = broken_title()
    path = tmp_path / "scan.png"
    assert cv2.imwrite(str(path), src)
    forbidden = np.zeros(src.shape[:2], bool)
    forbidden[35, 90] = True
    forbidden[44, 48] = True
    monkeypatch.setattr(ci, "_exclusion", lambda source, labels: forbidden)
    monkeypatch.setattr(ci, "find_fold", lambda gray: (np.array([0, 426]), 0.0))
    base = src.copy()
    base[src.min(2) < 215] = 0
    out, support = ci.apply(src, base, ci.paragraphs(src, path), "edges")
    assert not support[44, 48]
    assert np.array_equal(out[forbidden], base[forbidden])
    assert out[35, 135, 1] < 190
