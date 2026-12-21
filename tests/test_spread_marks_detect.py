"""Тесты отбора кандидатов spread_marks: «не резать», граничные кадры, пары, папки без .removed."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr_utils_2.spread_defects.frames import Frame
from ocr_utils_2.spread_marks.detect import (
    FrameFeatures,
    PairRow,
    candidates,
    cross_gutter_rules,
    fold_columns,
    frame_measures,
    issue_folders,
    page_rules,
    paper_rows,
    read_pairs_csv,
    write_outputs,
)

PAGE = (225, 225, 215)
INK = (40, 40, 40)


def _spread(table: bool, seed: int = 0) -> np.ndarray:
    """Синтетический разворот на тёмном сукне: две полосы текста, тень сгиба, по желанию — таблица через сгиб."""
    height, width, fold = 2000, 3000, 1500
    img = np.full((height, width, 3), 25, np.uint8)
    cv2.rectangle(img, (150, 150), (width - 150, height - 150), PAGE, -1)
    for i in range(60):
        shade = 225 - int(120 * (1 - i / 60))
        for x in (fold - i, fold + i):
            cv2.line(img, (x, 150), (x, height - 150), (shade, shade, shade - 10), 1)
    rng = np.random.default_rng(seed)
    for x0, x1 in ((250, fold - 100), (fold + 100, width - 250)):
        for y in range(250, height - 200, 28):
            x = x0
            while x < x1 - 40:
                word = int(rng.integers(15, 60))
                cv2.rectangle(img, (x, y), (min(x + word, x1), y + 12), INK, -1)
                x += word + 12
    if table:
        img[600:1500, 250 : width - 250] = PAGE
        for y in range(600, 1501, 60):
            cv2.line(img, (250, y), (width - 250, y), (30, 30, 30), 3)
    return img


def _measure(tmp_path: Path, table: bool) -> FrameFeatures:
    path = tmp_path / f"IMG_{int(table):04d}.jpg"
    cv2.imwrite(str(path), _spread(table))
    return frame_measures(Frame(path=path, issue="1990/01", index=int(table)), 0, 1)


def test_table_across_fold_is_no_split(tmp_path: Path) -> None:
    measures = _measure(tmp_path, table=True)
    found = candidates([replace(measures, position=5, count=20)], [])
    assert measures.cross_rules >= 5
    assert [c.kinds for c in found] == ["no_split"]


def test_plain_text_is_not_no_split(tmp_path: Path) -> None:
    measures = _measure(tmp_path, table=False)
    found = candidates([replace(measures, position=5, count=20)], [])
    assert measures.cross_rules == 0
    assert found == []


def test_paper_rows_find_sheet_on_dark_cloth() -> None:
    dark = np.ones((1000, 800), bool)
    dark[120:900, 50:750] = False
    assert paper_rows(dark) == (120, 899)


def test_page_edges_and_header_rule_are_not_cross_rules() -> None:
    height, width, fold = 1000, 2000, 1000
    mask = np.zeros((height, width), np.uint8)
    for y in (100, 140, 980):  # верхний обрез, линейка колонтитула, нижний обрез — через сгиб на любом развороте
        mask[y, 300:1700] = 1
    mask[500, 300:1700] = 1  # линейка таблицы в теле страницы
    fold_at = np.full(height, float(fold))
    assert cross_gutter_rules(mask, fold_at, page=(100, 990)) == 1


def test_cross_gutter_rules_counts_only_meeting_lines() -> None:
    height, width, fold = 1000, 2000, 1000
    mask = np.zeros((height, width), np.uint8)
    for y in (300, 400, 500):  # слева доходят до сгиба, справа продолжаются от него
        mask[y, 600:fold] = 1
        mask[y + 3, fold + 5 : 1500] = 1
    mask[700, 300:700] = 1  # далеко от сгиба — не в счёт
    mask[800, 600:fold] = 1  # слева есть, справа нет — не в счёт
    fold_at = np.full(height, float(fold))
    assert cross_gutter_rules(mask, fold_at) == 3


def _features(key: str, position: int, count: int, **kwargs: float) -> FrameFeatures:
    base = {
        "fold_x": 0.5,
        "dark_l": 0.2,
        "dark_r": 0.2,
        "ink_l": 0.05,
        "ink_r": 0.05,
        "sat_l": 0.1,
        "sat_r": 0.1,
        "rot_l": 0.1,
        "rot_r": 0.1,
    }
    base.update(kwargs)
    return FrameFeatures(
        key=key,
        path=f"/x/{key}",
        sha256="0" * 64,
        issue=key.rsplit("/", 1)[0],
        position=position,
        count=count,
        cross_rules=int(base.pop("cross_rules", 0)),
        page_rules=int(base.pop("page_rules", 0)),
        **base,
    )


def test_boundary_frames_selected_from_both_ends() -> None:
    measures = [_features(f"1990/01/IMG_{i:04d}.jpg", i, 10) for i in range(10)]
    found = {c.key: c.kinds for c in candidates(measures, [], boundary_k=2)}
    assert found == {
        "1990/01/IMG_0000.jpg": "boundary_first",
        "1990/01/IMG_0001.jpg": "boundary_first",
        "1990/01/IMG_0008.jpg": "boundary_last",
        "1990/01/IMG_0009.jpg": "boundary_last",
    }


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({"cross_rules": 4}, True),  # много линеек через сгиб
        ({"cross_rules": 1, "fold_cols_l": 0.8, "fold_cols_r": 0.9}, True),  # линейки столбцов у сгиба с обеих сторон
        ({"cross_rules": 1, "page_rules": 30}, True),  # повёрнутая таблица на весь разворот
        ({"cross_rules": 2, "fold_cols_l": 0.3, "fold_cols_r": 0.2}, False),  # две таблицы на одной высоте
        ({"cross_rules": 0, "fold_cols_l": 1.0, "fold_cols_r": 1.0}, False),  # без линеек через сгиб не отбираем
        ({"cross_rules": 0, "rot_l": 3.0, "rot_r": 3.0}, False),  # повёрнутые таблицы на каждой странице
    ],
)
def test_no_split_needs_one_table_across(extra: dict[str, float], expected: bool) -> None:
    measures = [_features("1990/01/IMG_0005.jpg", 5, 20, **extra)]
    found = candidates(measures, [])
    assert bool(found) is expected


def test_fold_columns_sees_rules_at_fold_only() -> None:
    height, width, fold = 1000, 2000, 1000
    vertical = np.zeros((height, width), np.uint8)
    vertical[:, fold - 30] = 1  # столбец таблицы у самого сгиба слева
    vertical[:, fold + 400] = 1  # далеко от сгиба — не в счёт
    left, right = fold_columns(vertical, np.full(height, float(fold)))
    assert left == pytest.approx(1.0)
    assert right == 0.0


def test_page_rules_counts_long_lines_in_page_body() -> None:
    horizontal = np.zeros((1000, 2000), np.uint8)
    horizontal[50, 100:1900] = 1  # обрез бумаги над телом страницы
    for y in (300, 400, 500):
        horizontal[y, 200:600] = 1
    horizontal[700, 200:220] = 1  # короткий штрих
    assert page_rules(horizontal, page=(40, 990)) == 3


def test_pairs_label_within_and_across_with_best_partner() -> None:
    a = _features("1990/01/IMG_0010.jpg", 10, 20)
    b = _features("1990/01/IMG_0011.jpg", 11, 20)
    c = _features("1990/02/IMG_0012.jpg", 10, 20)
    pairs = [
        PairRow("within", a.key, b.key, a.path, b.path, 0.3, 0.95, 0.1, 80.0, 0.9, 0.2, 0.8, 0.1),
        PairRow("across", a.key, c.key, a.path, c.path, 0.8, 0.99, 0.98, 0.5),
        PairRow("within", b.key, c.key, b.path, c.path, 0.01, 0.0, 0.0, 0.0, 0.3, 0.2, 0.1, 0.1),  # ниже порога
    ]
    found = {cand.key: cand for cand in candidates([a, b, c], pairs)}
    assert found[a.key].kinds == "pair;seam_pair"
    assert found[a.key].pair == c.key
    assert "в раннем" in found[a.key].hint
    assert found[b.key].kinds == "pair"
    assert "правая" in found[b.key].hint


def test_issue_folders_skip_hidden(tmp_path: Path) -> None:
    for rel in ("1990/01/IMG_0001.jpg", "1990/01/.removed/IMG_0000.jpg", "1990/02/IMG_0002.JPG", "1990/03/notes.txt"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert issue_folders(tmp_path) == [tmp_path / "1990/01", tmp_path / "1990/02"]


def _within(a: FrameFeatures, b: FrameFeatures, share: float, cov: float, covp: float) -> PairRow:
    return PairRow("within", a.key, b.key, a.path, b.path, share, 0.9, 0.1, 50.0, cov, 0.0, covp, 0.0)


@pytest.mark.parametrize(
    ("share", "cov", "covp", "selected"),
    [
        (0.035, 0.3, 0.27, True),  # тугой переплёт: общих точек мало, ровная страница покрыта
        (0.2, 0.3, 0.15, False),  # соседний разворот со сходной вёрсткой: общих много, но скучены
        (0.02, 0.5, 0.05, True),  # карточка на цветной обложке: путь через cov
    ],
)
def test_within_pairs_selected_by_page_coverage(share: float, cov: float, covp: float, selected: bool) -> None:
    a = _features("1990/04/IMG_0010.jpg", 10, 20)
    b = _features("1990/04/IMG_0011.jpg", 11, 20)
    found = {c.key for c in candidates([a, b], [_within(a, b, share, cov, covp)], boundary_k=1)}
    assert (a.key in found) is selected
    assert (b.key in found) is selected


def test_best_partner_is_strongest_relative_to_threshold() -> None:
    a = _features("1990/04/IMG_0010.jpg", 10, 20)
    b = _features("1990/04/IMG_0011.jpg", 11, 20)
    c = _features("1990/04/IMG_0012.jpg", 12, 20)
    pairs = [_within(a, b, 0.5, 0.3, 0.25), _within(a, c, 0.05, 0.6, 0.6)]
    found = {cand.key: cand for cand in candidates([a, b, c], pairs, boundary_k=1)}
    assert found[a.key].pair == c.key


def test_pairs_csv_round_trip_and_old_format(tmp_path: Path) -> None:
    a = _features("1990/04/IMG_0010.jpg", 10, 20)
    b = _features("1990/04/IMG_0011.jpg", 11, 20)
    row = _within(a, b, 0.035, 0.3, 0.27)
    paths = write_outputs([a, b], [row], [], tmp_path)
    assert read_pairs_csv(paths["pairs"]) == [row]
    old = tmp_path / "old_pairs.csv"
    old.write_text("kind,key_a,key_b,path_a,path_b,share,share_left,share_right,shift_px\n", encoding="utf-8")
    with pytest.raises(ValueError, match="перезапустите detect"):
        read_pairs_csv(old)
