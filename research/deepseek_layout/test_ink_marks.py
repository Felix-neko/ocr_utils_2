"""Тесты эксперимента 7 без сети: строки по краске, номера, запретная зона, меры."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest
from research.deepseek_layout.heldout import apply_exceptions
from research.deepseek_layout.ink_lines import InkPage, analyse_page, is_curved
from research.deepseek_layout.ink_metrics import ink_coverage, lines_cut, pack_mask, unpack_mask
from research.deepseek_layout.marks import group_lines, marked_crops, parse_marks
from research.deepseek_layout.ocr_combo import fragment_errors, normalize_text
from research.deepseek_layout.overlay_frame import FONT_PATH
from research.deepseek_layout.schema import ParseError
from research.deepseek_layout.support_audit import audit_supports, gap_ratio, letter_ink
from research.deepseek_layout.support_veto import (
    MARGIN_MM,
    LineClass,
    LineStatus,
    build_veto,
    is_vertical,
    lines_to_ask,
    shares_bend,
)
from research.deepseek_layout.text_rows import row_chains
from research.deepseek_layout.zoom_ablation import baseline_to_quad

DPI = 200.0
PAPER = (244, 238, 224)
MTS_01 = Path(__file__).parent / "dataset" / "images" / "mts_01_img0970_R.jpg"
PHRASE = "НЕВОЛЬНИЧИЙ РЫНОК"
BODY = "комплексное оборудование помещений аппаратурой"


def _sheet(width: int = 1200, height: int = 1000) -> Image.Image:
    return Image.new("RGB", (width, height), PAPER)


def _text(
    sheet: Image.Image,
    xy: tuple[int, int],
    text: str,
    size: int = 26,
    angle: float = 0.0,
    ink: tuple[int, int, int] = (25, 25, 25),
) -> None:
    font = ImageFont.truetype(FONT_PATH, size)
    box = font.getbbox(text)
    layer = Image.new("L", (int(box[2]) + 20, int(box[3]) + 20), 0)
    ImageDraw.Draw(layer).text((10, 5), text, font=font, fill=255)
    layer = layer.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    sheet.paste(Image.new("RGB", layer.size, ink), xy, layer)


def _body(sheet: Image.Image, rows: int = 8, left: int = 420, top: int = 80, angle: float = 0.0) -> None:
    for row in range(rows):
        _text(sheet, (left, top + 46 * row), BODY, angle=angle)


def _page(sheet: Image.Image) -> InkPage:
    return analyse_page(sheet, DPI)


@pytest.mark.parametrize("angle", [0, 5, 12, 20, 32, 45, -18, -40])
@pytest.mark.parametrize("ink", [(25, 25, 25), (20, 150, 215)], ids=["чёрная", "голубая"])
def test_phrase_angle_is_measured_from_ink(angle: int, ink: tuple[int, int, int]) -> None:
    sheet = _sheet()
    _text(sheet, (200, 200), PHRASE, size=34, angle=angle, ink=ink)
    lines = _page(sheet).lines
    longest = max(lines, key=lambda line: line.length)
    assert longest.angle_deg == pytest.approx(angle, abs=1.5)
    assert len(longest.glyphs) >= len(PHRASE) - 3


def test_dense_text_gives_one_line_per_row_and_no_diagonals() -> None:
    sheet = _sheet(1300, 700)
    _body(sheet, rows=10, left=60)
    lines = _page(sheet).lines
    assert len(lines) == 10
    assert all(abs(line.angle_deg) < 1.0 for line in lines)


def test_arc_is_reported_as_curved() -> None:
    sheet = _sheet()
    font = ImageFont.truetype(FONT_PATH, 34)
    for number, letter in enumerate("МАРКЕТИНГСНАБ"):
        turn = math.radians(-48 + 8 * number)
        layer = Image.new("L", (60, 60), 0)
        ImageDraw.Draw(layer).text((15, 8), letter, font=font, fill=255)
        layer = layer.rotate(-math.degrees(turn), resample=Image.Resampling.BICUBIC)
        at = (round(600 + 300 * math.sin(turn)), round(600 - 300 * math.cos(turn)))
        sheet.paste(Image.new("RGB", layer.size, (20, 20, 20)), at, layer)
    lines = _page(sheet).lines
    # Крутая дуга может распасться на части; важно, что ни одна буква не попала в «прямую» строку.
    assert sum(len(line.glyphs) for line in lines) >= 12
    assert all(is_curved(line) and line.sagitta < 0 for line in lines)


def test_words_are_not_joined_across_spine() -> None:
    sheet = _sheet()
    _text(sheet, (100, 300), "страница слева", size=30)
    _text(sheet, (390, 300), "страница справа", size=30)
    ImageDraw.Draw(sheet).rectangle((372, 0, 384, 999), fill=(30, 30, 30))
    boxes = [line.box for line in _page(sheet).lines]
    assert all(box[2] < 380 or box[0] > 376 for box in boxes)


def test_absorb_does_not_step_over_spine() -> None:
    """Регрессия mts_01: «О'КЕЙ» втянула обрывки соседней страницы, и фраза ушла в опоры."""
    sheet = _sheet()
    _text(sheet, (160, 300), "О'КЕЙ может", size=34, angle=28)  # noqa: RUF001 — кириллица намеренно
    for row in range(8):
        _text(sheet, (126, 345 + 40 * row), "ый", size=24)
    ImageDraw.Draw(sheet).rectangle((158, 0, 163, 999), fill=(30, 30, 30))
    tilted = [line for line in _page(sheet).lines if line.angle_deg > 15]
    assert tilted
    assert all(line.box[0] > 158 for line in tilted)


def test_model_word_art_class_vetoes_whole_phrase() -> None:
    sheet = _sheet()
    _body(sheet)
    _text(sheet, (40, 500), PHRASE, size=34, angle=25)
    page = _page(sheet)
    phrase = next(line for line in page.lines if line.angle_deg > 15)
    # Рамка модели недобирает правый конец — как на mts_01; зону всё равно задаёт контур строки.
    coarse = [{"type": "word_art", "bbox": [35, 560, 180, 680]}]
    veto = build_veto(page, coarse, {phrase.index: LineClass.SLANTED})
    ink = np.isin(page.labels, phrase.glyphs)
    assert veto.mask[ink].all()
    straight = [line for line in page.lines if line.index != phrase.index]
    assert all(veto.decisions[line.index].status is LineStatus.SUPPORT for line in straight)


def test_measured_slant_overrides_straight_answer() -> None:
    sheet = _sheet()
    _body(sheet)
    _text(sheet, (40, 500), PHRASE, size=34, angle=18)
    page = _page(sheet)
    phrase = next(line for line in page.lines if line.angle_deg > 10)
    assert phrase in lines_to_ask(page, [])
    assert build_veto(page, [], {phrase.index: LineClass.STRAIGHT}).decisions[phrase.index].status is LineStatus.VETO


def test_bent_column_stays_support_even_if_model_calls_it_slanted() -> None:
    sheet = _sheet()
    _body(sheet, rows=9, left=100, top=100, angle=9)
    page = _page(sheet)
    middle = page.lines[len(page.lines) // 2]
    assert shares_bend(page.lines, middle)
    veto = build_veto(page, [], {line.index: LineClass.SLANTED for line in page.lines})
    assert veto.decisions[middle.index].status is LineStatus.SUPPORT


def test_single_slanted_heading_over_straight_text_is_not_a_bend() -> None:
    sheet = _sheet()
    _body(sheet, rows=6, left=100, top=420)
    _text(sheet, (120, 150), PHRASE, size=34, angle=14)
    _text(sheet, (140, 210), PHRASE, size=34, angle=14)
    page = _page(sheet)
    tilted = [line for line in page.lines if line.angle_deg > 8]
    assert len(tilted) == 2
    assert not any(shares_bend(page.lines, line) for line in tilted)


def test_plaque_glued_to_page_frame_is_closed_whole() -> None:
    """Регрессия eg_01: плашка слиплась с тенью края листа, и конец надписи остался вне зоны."""
    sheet = _sheet()
    pen = ImageDraw.Draw(sheet)
    pen.rectangle((10, 10, 1189, 989), outline=(30, 30, 30), width=4)
    pen.rectangle((700, 630, 1189, 670), fill=(30, 60, 140))
    page = _page(sheet)
    coarse = [{"type": "word_art", "bbox": [570, 590, 800, 710]}]
    zone = build_veto(page, coarse, {}).mask
    width, height = page.size
    assert zone[round(0.65 * height), round(0.89 * width)]
    assert not zone[round(0.2 * height), round(10 / 1200 * width) + 1]


def test_straight_line_inside_coarse_box_is_kept() -> None:
    sheet = _sheet()
    _body(sheet, rows=6)
    page = _page(sheet)
    answers = {line.index: LineClass.STRAIGHT for line in page.lines}
    veto = build_veto(page, [{"type": "word_art", "bbox": [0, 0, 1000, 500]}], answers)
    assert lines_cut(page, veto.mask, np.zeros_like(veto.mask)) == (0, 6)
    assert veto.mask.any()


def test_marks_are_numbered_and_parsed() -> None:
    sheet = _sheet()
    _body(sheet, rows=5)
    page = _page(sheet)
    crops = marked_crops(sheet, page, page.lines)
    assert sorted(index for crop in crops for index in crop.numbers.values()) == [line.index for line in page.lines]
    crop = crops[0]
    answer = {"lines": [{"n": n, "text": "x", "class": "logo"} for n in crop.numbers]}
    assert set(parse_marks(json.dumps(answer), crop).values()) == {LineClass.LOGO}


def test_incomplete_marks_answer_is_rejected() -> None:
    sheet = _sheet()
    _body(sheet, rows=5)
    page = _page(sheet)
    crop = marked_crops(sheet, page, page.lines)[0]
    with pytest.raises(ParseError, match="классы только для 1"):
        parse_marks('{"lines": [{"n": 1, "class": "straight"}]}', crop)


def test_distant_lines_go_to_separate_crops() -> None:
    sheet = _sheet(1600, 2300)
    _text(sheet, (60, 60), "верхняя надпись")
    _text(sheet, (1200, 2200), "нижняя надпись")
    page = _page(sheet)
    assert len(group_lines(page.lines, page)) == 2


def test_packed_mask_round_trip_and_coverage() -> None:
    mask = np.zeros((60, 90), dtype=np.bool_)
    mask[10:33, 17:71] = True
    mask[20, 40] = False
    assert (unpack_mask(pack_mask(mask), mask.shape) == mask).all()
    half = np.zeros_like(mask)
    half[:, :44] = True
    assert ink_coverage([mask], half)[0] == pytest.approx(0.5, abs=0.01)


def test_baseline_to_quad_keeps_measured_angle() -> None:
    quad = baseline_to_quad({"start": [100, 800], "end": [900, 400], "height": 100}, 1000, 500)
    (x0, y0), (x1, y1) = quad[0], quad[1]
    assert math.degrees(math.atan2((y0 - y1) * 0.5, x1 - x0)) == pytest.approx(
        math.degrees(math.atan2(200, 800)), abs=0.3
    )


@pytest.mark.skipif(not MTS_01.is_file(), reason="картинки датасета не хранятся в git")
def test_okay_phrases_regression() -> None:
    """Все десять строк «О'КЕЙ …» на mts_01 найдены, угол каждой фразы — в пределах 3° от замера проекцией краски."""
    page = analyse_page(Image.open(MTS_01), 434.0)
    width, height = page.size
    measured = [34.0, 32.0, 33.0, 31.0, 30.0]
    tops = [(198, 340), (346, 458), (480, 580), (568, 698), (720, 820)]
    for expected, (top, bottom) in zip(measured, tops, strict=True):
        inside = [
            line
            for line in page.lines
            if line.angle_deg > 20
            and 60 * width / 1000 < line.centre[0] < 330 * width / 1000
            and top * height / 1000 < line.centre[1] < bottom * height / 1000
        ]
        longest = max(inside, key=lambda line: line.length)
        assert len(inside) >= 2
        assert longest.angle_deg == pytest.approx(expected, abs=3.0)
        # За корешком (x ~ 7 % ширины) начинается соседняя страница: её обрывки в фразу не входят.
        assert all(line.box[0] > 0.07 * width for line in inside)


def _frame_page(*, chamfer: bool, slope: float = 0.0) -> tuple[InkPage, dict[str, tuple[int, int]]]:
    """Рамка вокруг текста: правый верхний угол скошен (``chamfer``) или прямой; ``slope`` — наклон листа, градусы."""
    sheet = _sheet()
    pen = ImageDraw.Draw(sheet)
    corner = [(860, 60), (1100, 300)] if chamfer else [(1100, 60)]
    pen.line([(60, 60), *corner, (1100, 900), (60, 900), (60, 60)], fill=(20, 20, 20), width=8, joint="curve")
    _body(sheet, rows=10, left=160, top=200)
    if slope:
        sheet = sheet.rotate(slope, resample=Image.Resampling.BICUBIC, fillcolor=PAPER)
    return _page(sheet), {"верх": (400, 60), "бок": (1100, 600), "низ": (500, 900), "скос": (980, 180)}


WHOLE_FRAME = [{"type": "non_orthogonal_line", "bbox": [30, 40, 950, 930]}]


def test_only_slanted_part_of_frame_is_vetoed() -> None:
    page, spots = _frame_page(chamfer=True)
    result = build_veto(page, WHOLE_FRAME, {})
    covered = {name: bool(result.mask[y, x]) for name, (x, y) in spots.items()}
    assert covered == {"верх": False, "бок": False, "низ": False, "скос": True}
    assert lines_cut(page, result.mask, np.zeros_like(result.mask))[0] == 0


@pytest.mark.parametrize("slope", [0.0, 4.0, -9.0])
def test_rectangular_frame_is_not_vetoed_even_on_rotated_sheet(slope: float) -> None:
    page, _ = _frame_page(chamfer=False, slope=slope)
    assert not build_veto(page, WHOLE_FRAME, {}).mask.any()


def test_curve_is_vetoed_along_its_bent_part() -> None:
    sheet = _sheet()
    xs = np.arange(60, 1140)
    ys = 800 - 400 / (1 + np.exp(-(xs - 600) / 60.0))
    ImageDraw.Draw(sheet).line(list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=(20, 20, 20), width=5)
    _body(sheet, rows=4, left=60, top=60)
    page = _page(sheet)
    mask = build_veto(page, [{"type": "non_orthogonal_line", "bbox": [40, 380, 960, 820]}], {}).mask
    assert mask[round(float(ys[540])), 600]
    assert not mask[800, 120]
    assert not mask[400, 1100]


def test_dotted_curve_without_long_stroke_falls_back_to_box() -> None:
    sheet = _sheet()
    pen = ImageDraw.Draw(sheet)
    for step in range(30):
        x, y = 200 + 20 * step, 300 + 14 * step
        pen.ellipse((x, y, x + 5, y + 5), fill=(20, 20, 20))
    page = _page(sheet)
    assert build_veto(page, [{"type": "non_orthogonal_line", "bbox": [160, 290, 670, 720]}], {}).mask[500, 490]


def test_rounded_frame_unseen_by_model_still_loses_only_its_corners() -> None:
    sheet = _sheet()
    ImageDraw.Draw(sheet).rounded_rectangle((60, 60, 1100, 900), radius=90, outline=(20, 20, 20), width=6)
    _body(sheet, rows=10, left=160, top=200)
    mask = build_veto(_page(sheet), [], {}).mask
    corner = 60 + round(90 * (1 - math.sqrt(0.5)))
    assert mask[corner + 2, corner + 2]
    assert not mask[62, 600]
    assert not mask[500, 62]


def test_impure_slanted_line_in_word_art_box_is_vetoed() -> None:
    """«ИНФОРМАЦИЯ» под 76° на плашке: чистота 0.76, модель ответила ``vertical``, но рамка word art есть."""
    sheet = _sheet()
    _text(sheet, (200, 100), PHRASE, size=40, angle=76)
    page = _page(sheet)
    phrase = max(page.lines, key=lambda line: line.length)
    dirty = replace(page, lines=[replace(line, purity=0.7) for line in page.lines])
    coarse = [{"type": "word_art", "bbox": [100, 50, 500, 700]}]
    answers = {phrase.index: LineClass.VERTICAL}
    assert build_veto(dirty, coarse, answers).decisions[phrase.index].status is LineStatus.VETO
    assert build_veto(dirty, [], answers).decisions[phrase.index].status is LineStatus.UNSURE


def test_fragment_errors_counts_edits_against_best_substring() -> None:
    assert fragment_errors("забастовка", "начало забастовка конец") == 0
    assert fragment_errors("забастовка", "начало забостовк конец") == 2


def test_normalize_text_drops_markup_not_letters() -> None:
    assert normalize_text("**«Мелодия»** — 2,9;\nтёмный") == '"Мелодия"-2,9; темный'


def _glued(sheet: Image.Image, radius: int = 3) -> Image.Image:
    """Слить буквы каждого слова по горизонтали, как на газетных кадрах низкой плотности."""
    pixels = np.asarray(sheet)
    dark = np.min([np.roll(pixels, shift, axis=1) for shift in range(-radius, radius + 1)], axis=0)
    return Image.fromarray(dark)


def test_glued_words_give_rows_not_diagonals() -> None:
    """Регрессия eg_03: слипшиеся куски слов связывались с соседней строкой, и цепочка шла наискось."""
    sheet = _sheet(1300, 700)
    for row in range(14):
        _text(sheet, (60 + 9 * (row % 3), 60 + 36 * row), "вопросу и тому, какие экономические отношения", size=24)
    page = _page(_glued(sheet))
    assert len(page.lines) == 14
    assert all(abs(line.angle_deg) < 2.0 for line in page.lines)


def test_rulings_and_dashes_are_not_rows() -> None:
    sheet = _sheet()
    draw = ImageDraw.Draw(sheet)
    for row in range(4):
        draw.rectangle((100, 200 + 60 * row, 260, 209 + 60 * row), fill=(20, 20, 20))
    assert _page(sheet).lines == []


def test_heading_does_not_take_small_text_of_next_column() -> None:
    """Регрессия eg_04: длинный заголовок добирал буквы узкой колонки рядом, и бокс накрывал три её строки."""
    heading = "ПРОГРЕСС И ТРУД"
    end = 60 + 10 + round(ImageFont.truetype(FONT_PATH, 90).getbbox(heading)[2])
    sheet = _sheet(end + 400, 500)
    _text(sheet, (60, 180), heading, size=90)
    for row in range(6):
        _text(sheet, (end + 20, 130 + 36 * row), "слово и дело", size=24)
    lines = _page(sheet).lines
    assert len(lines) == 7
    assert all(line.box[2] < end + 25 or line.box[0] > end for line in lines)


def test_gap_ratio_separates_real_line_from_diagonal() -> None:
    sheet = _sheet(1300, 700)
    _body(sheet, rows=10, left=60)
    page = _page(sheet)
    ink = letter_ink(page)
    line = page.lines[5]
    cx, cy = line.centre
    turn = math.radians(40)
    half = 120.0
    step = half * np.array([math.cos(turn), -math.sin(turn)])
    diagonal = replace(
        line, axis=np.array([[cx - step[0], cy - step[1]], [cx + step[0], cy + step[1]]]), length=2 * half
    )
    assert gap_ratio(line, ink) < 0.05
    assert gap_ratio(diagonal, ink) > 0.3


def test_audit_counts_false_supports_and_covered_text() -> None:
    sheet = _sheet(1300, 700)
    _body(sheet, rows=10, left=60)
    page = _page(sheet)
    regions = [{"type": "text_block", "bbox": [0, 0, 1000, 1000]}]
    decisions = build_veto(page, regions, {}).decisions
    audit = audit_supports(page, decisions, regions)
    assert (audit.supports, audit.false_supports) == (10, ())
    assert audit.covered_ink / audit.text_ink > 0.97
    # Без половины строк накрытие обязано упасть: выбрасывание строк метрика не прощает.
    fewer = replace(page, lines=page.lines[:5])
    half = audit_supports(fewer, decisions, regions)
    assert half.covered_ink / half.text_ink < 0.6


def test_unsure_line_is_neither_support_nor_hole_in_zone() -> None:
    """Наклон измерен ненадёжно, модель надписи не видит: не опора, не запрет; но зону word art строка не открывает."""
    sheet = _sheet()
    _text(sheet, (200, 300), PHRASE, size=34, angle=30)
    page = _page(sheet)
    dirty = replace(page, lines=[replace(line, purity=0.7) for line in page.lines])
    phrase = max(dirty.lines, key=lambda line: line.length)
    x, y = (round(v) for v in phrase.centre)
    alone = build_veto(dirty, [], {phrase.index: LineClass.STRAIGHT})
    assert alone.decisions[phrase.index].status is LineStatus.UNSURE
    assert not alone.mask[y, x]
    # Рамка задевает меньше половины оси, поэтому надписью строку не делает, но накрытое ею остаётся закрытым.
    width, height = page.size
    box = [1000 * (x - 40) / width, 1000 * (y - 40) / height, 1000 * (x + 40) / width, 1000 * (y + 40) / height]
    partly = build_veto(dirty, [{"type": "word_art", "bbox": box}], {phrase.index: LineClass.STRAIGHT})
    assert partly.decisions[phrase.index].status is LineStatus.UNSURE
    assert partly.mask[y, x]


def test_curved_fragments_in_word_art_box_do_not_excuse_each_other_as_bend() -> None:
    """Регрессия mts_03: обрывки ленты «Маркетинг» наклонены одинаково, и надпись сошла за загиб листа."""
    sheet = _sheet()
    _body(sheet, rows=5, left=200, top=150, angle=8)
    page = _page(sheet)
    line = page.lines[2]
    answers = {line.index: LineClass.CURVED}
    assert build_veto(page, [], answers).decisions[line.index].status is LineStatus.SUPPORT
    inside = [{"type": "word_art", "bbox": [0, 0, 1000, 1000]}]
    assert build_veto(page, inside, answers).decisions[line.index].status is LineStatus.VETO


def _strokes(sheet: Image.Image, left: int, top: int) -> None:
    """Штриховка рисунка: ряды чёрточек с общим наклоном около 8°, из которых собираются «строки»."""
    draw = ImageDraw.Draw(sheet)
    for row in range(7):
        for step in range(26):
            x, y = left + 22 * step, top + 34 * row + round(0.14 * 22 * (26 - step))
            draw.line((x, y + 16, x + 9, y), fill=(25, 25, 25), width=4)


def test_heading_over_hatched_drawing_stays_support() -> None:
    """Регрессия eg_06: общий наклон считали по штрихам рисунка, и прямой заголовок уходил в запрет."""
    sheet = _sheet()
    _text(sheet, (200, 120), "величайшие активы за 50 лет", size=40)
    _strokes(sheet, 200, 230)
    page = _page(sheet)
    regions = [{"type": "photo", "bbox": [100, 200, 900, 640]}]
    heading = min(page.lines, key=lambda line: line.box[1])
    assert sum(abs(line.angle_deg) > 5 for line in page.lines) >= 3
    decision = build_veto(page, regions, {heading.index: LineClass.STRAIGHT}).decisions[heading.index]
    assert decision.status is LineStatus.SUPPORT
    assert abs(decision.slant) < 1.5


def test_paper_around_solved_phrase_is_not_vetoed() -> None:
    """Регрессия mts_01: просторная рамка модели закрашивалась целиком вместе с пустой бумагой."""
    sheet = _sheet()
    _text(sheet, (200, 300), PHRASE, size=34, angle=30)
    page = _page(sheet)
    regions = [{"type": "word_art", "bbox": [50, 100, 950, 900]}]
    result = build_veto(page, regions, {line.index: LineClass.SLANTED for line in page.lines})
    assert result.mask[page.ink].mean() > 0.99
    assert result.mask.mean() < 0.06


def test_drawn_sign_is_closed_but_box_is_trimmed_to_it() -> None:
    sheet = _sheet()
    ImageDraw.Draw(sheet).polygon([(500, 600), (600, 400), (650, 500), (700, 400), (800, 600)], fill=(30, 30, 30))
    page = _page(sheet)
    mask = build_veto(page, [{"type": "word_art", "bbox": [200, 200, 900, 900]}], {}).mask
    assert mask[page.ink].all()
    assert mask[420, 520]  # бумага между частями знака закрыта вместе с ним
    assert not mask[300, 300]
    assert not mask[800, 1000]


def test_margin_of_sign_does_not_cut_support_next_to_it() -> None:
    sheet = _sheet()
    ImageDraw.Draw(sheet).rectangle((200, 300, 420, 420), fill=(30, 30, 30))
    _text(sheet, (200, 415), "обычная строка под самым знаком", size=26)
    page = _page(sheet)
    line = max(page.lines, key=lambda item: item.length)
    result = build_veto(page, [{"type": "word_art", "bbox": [150, 280, 400, 425]}], {line.index: LineClass.STRAIGHT})
    assert result.decisions[line.index].status is LineStatus.SUPPORT
    inside = np.zeros(page.ink.shape, np.uint8)
    cv2.fillPoly(inside, [np.round(line.polygon).astype(np.int32)], 1)
    gap = line.box[1] - 420 * page.scale
    assert 0 < gap < page.px(MARGIN_MM)  # строка лежит внутри поля вокруг знака
    assert not result.mask[inside > 0].any()


def test_vertical_lines_are_checked_for_question() -> None:
    """Регрессия: страница с вертикальной строкой роняла выбор строк для вопроса модели."""
    sheet = _sheet()
    _text(sheet, (200, 100), PHRASE, size=26)
    _text(sheet, (100, 200), PHRASE, size=26, angle=90)
    page = _page(sheet)
    assert any(is_vertical(line) for line in page.lines)
    assert lines_to_ask(page, []) == []


def test_drop_cap_does_not_stretch_first_row() -> None:
    """Регрессия eg_19: буквица высотой в две строки растягивала бокс своей строки на следующую."""
    sheet = _sheet(1300, 500)
    _text(sheet, (60, 100), "Б", size=68)
    cap = ImageFont.truetype(FONT_PATH, 68).getbbox("Б")
    left = 70 + round(cap[2]) + 2
    _text(sheet, (left - 10, 105), "ольшое значение второго вопроса", size=26)
    _text(sheet, (left - 10, 141), "направления научной организации", size=26)
    for row in range(2, 6):
        _text(sheet, (60, 105 + 36 * row), "труда достаточно подробно изложено в учебном", size=26)
    lines = [line for line in _page(sheet).lines if len(line.glyphs) >= 8]
    assert len(lines) == 6
    # Обычная строка здесь 16–22 px: зависит от хвостов букв; с буквицей было бы 47.
    assert max(line.height for line in lines) < 26


def test_drop_cap_is_split_from_merged_letters() -> None:
    """Регрессия eg_17: «ВЫШЕЛ» собралось из трёх кусков, и правило буквицы его пропускало."""
    boxes = np.array([[208, 1876, 230, 1905], [232, 1875, 251, 1891], [252, 1876, 304, 1893]], np.float64)
    words, rows = row_chains(boxes, np.zeros((1950, 400), np.bool_))
    assert sorted(words) == sorted(rows) == [[0], [1, 2]]


def test_exception_turns_heading_into_plain_support() -> None:
    truth = {"a": [{"text": "РЕКЛАМА"}, {"text": "знак"}], "b": [{"text": "РЕКЛАМА"}]}
    fixed = apply_exceptions(truth, {"a": {"plain_support": ["РЕКЛАМА"]}})
    assert fixed == {"a": [{"text": "знак"}], "b": [{"text": "РЕКЛАМА"}]}
    assert len(truth["a"]) == 2
    with pytest.raises(ValueError, match="нет надписей"):
        apply_exceptions(truth, {"a": {"plain_support": ["опечатка"]}})


def _logo_status(sheet: Image.Image, answer: LineClass) -> LineStatus:
    page = _page(sheet)
    line = max(page.lines, key=lambda item: item.height)
    # Рамка word art вокруг надписи, как на настоящих страницах: в ней ответ модели не оспаривается загибом листа.
    x0, y0, x1, y1 = line.box
    width, height = page.size
    box = [1000 * x0 / width, 1000 * y0 / height, 1000 * x1 / width, 1000 * y1 / height]
    regions = [{"type": "word_art", "bbox": box}]
    return build_veto(page, regions, {line.index: answer}).decisions[line.index].status


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (LineClass.LOGO, LineStatus.SUPPORT),
        (LineClass.SLANTED, LineStatus.VETO),
        (LineClass.CURVED, LineStatus.VETO),
    ],
)
def test_even_logo_is_support_but_other_classes_are_not(answer: LineClass, expected: LineStatus) -> None:
    """Регрессия mts_14, eg_15: ровные «НИИМС» и «Экономическая газета» снимались из-за ответа ``logo``."""
    sheet = _sheet()
    _text(sheet, (200, 200), "НИИМС ПРЕДЛАГАЕТ", size=60)
    for row in range(4):
        _text(sheet, (200, 400 + 50 * row), BODY, size=26)
    assert _logo_status(sheet, answer) is expected


@pytest.mark.parametrize("angle", [8, -12])
def test_slanted_logo_stays_vetoed(angle: int) -> None:
    sheet = _sheet()
    _text(sheet, (200, 150), "НИИМС ПРЕДЛАГАЕТ", size=60, angle=angle)
    for row in range(4):
        _text(sheet, (200, 600 + 50 * row), BODY, size=26)
    assert _logo_status(sheet, LineClass.LOGO) is LineStatus.VETO


def test_logo_with_jumping_letters_stays_vetoed() -> None:
    sheet = _sheet()
    for number, letter in enumerate("НИИМСНИИМС"):
        _text(sheet, (200 + 55 * number, 200 + (0, 9, 3, 12)[number % 4]), letter, size=60)
    for row in range(4):
        _text(sheet, (200, 400 + 50 * row), BODY, size=26)
    assert _logo_status(sheet, LineClass.LOGO) is LineStatus.VETO
