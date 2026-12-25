"""Тесты схемы, сайдкара и таблиц библиотечных помет."""

import csv
from pathlib import Path

import pytest

from ocr_utils_2._sidecar import COMPANION_SUFFIXES, LIBRARY_MARKS_SUFFIX
from ocr_utils_2.baseline_exclusions.model import RegionsError
from ocr_utils_2.library_marks import MarksError, MarksState, erase_pieces, read_marks
from ocr_utils_2.library_marks.inventory import ORPHAN, inventory
from ocr_utils_2.library_marks.model import (
    MARK_FIELDS,
    Mark,
    MarkKind,
    MarkRow,
    MarksSidecar,
    MaskMode,
    format_piece,
    parse_piece,
    schema,
)
from ocr_utils_2.library_marks.tables import load_marks
from ocr_utils_2.library_marks.xmp import render_marks, write_marks
from ocr_utils_2.spread_marks.marks import file_sha256

SQUARE = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)]
HOLE = [(0.15, 0.15), (0.2, 0.15), (0.2, 0.2)]
POINTS = "0.1,0.1 0.3,0.1 0.3,0.3 0.1,0.3"


def _record(image: Path) -> MarksSidecar:
    return MarksSidecar(
        source_file=image.name,
        source_sha256=file_sha256(image),
        source_size=image.stat().st_size,
        image_width=100,
        image_height=80,
        decider="claude-sonnet-5-6",
        decided_at="2026-12-25",
        markup_comment="",
        marks=[Mark(kind=MarkKind.LIBRARY_STAMP, mode=MaskMode.INK, points=SQUARE, comment="штамп & подпись")],
        keeps=[Mark(kind=None, mode=MaskMode.SOLID, points=SQUARE, comment="строка")],
        pieces=[[SQUARE, HOLE]],
    )


@pytest.fixture
def frame(tmp_path: Path) -> Path:
    path = tmp_path / "IMG_0001.jpg"
    path.write_bytes(b"frame")
    return path


def _table(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    path = tmp_path / "a.marks.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, MARK_FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(frame: Path, kind: str, **extra: str) -> dict[str, str]:
    return {"path": str(frame), "sha256": file_sha256(frame), "kind": kind, **extra}


def test_sidecar_round_trip(frame: Path) -> None:
    record = _record(frame)
    path = write_marks(frame, record)
    assert path.name == "IMG_0001.library_marks.xmp"
    reading = read_marks(frame)
    assert reading.state == MarksState.OK
    assert reading.record == record
    assert erase_pieces(frame) == [[SQUARE, HOLE]]


def test_sidecar_is_a_companion_of_the_frame() -> None:
    assert LIBRARY_MARKS_SUFFIX in COMPANION_SUFFIXES


def test_missing_sidecar_means_nothing_to_erase(frame: Path) -> None:
    assert read_marks(frame).state == MarksState.MISSING
    assert erase_pieces(frame) == []


def test_changed_frame_is_stale_and_not_erased(frame: Path) -> None:
    write_marks(frame, _record(frame))
    frame.write_bytes(b"another")
    assert read_marks(frame).state == MarksState.STALE
    with pytest.raises(MarksError, match="stale"):
        erase_pieces(frame)


def test_broken_sidecar_is_invalid(frame: Path) -> None:
    write_marks(frame, _record(frame)).write_text("<x>", encoding="utf-8")
    assert read_marks(frame).state == MarksState.INVALID


def test_same_stem_neighbour_does_not_share_sidecar(frame: Path) -> None:
    write_marks(frame, _record(frame))
    other = frame.with_suffix(".png")
    other.write_bytes(b"png")
    assert read_marks(other).state == MarksState.MISSING
    assert read_marks(frame).state == MarksState.OK


def test_inventory_reports_orphans(frame: Path) -> None:
    write_marks(frame, _record(frame))
    assert [r[1] for r in inventory([frame.parent])] == ["ok"]
    frame.unlink()
    assert [r[1] for r in inventory([frame.parent])] == [ORPHAN]


def test_keywords_name_the_kinds(frame: Path) -> None:
    assert "library:kind:library-stamp" in render_marks(_record(frame)).decode()


def test_piece_text_round_trip() -> None:
    assert parse_piece(format_piece([SQUARE, HOLE])) == [SQUARE, HOLE]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"kind": "stamp", "points": POINTS, "comment": "x"}, "не из"),
        ({"kind": "pencil", "points": POINTS}, "комментарий"),
        ({"kind": "pencil", "points": "0.1,0.1 1.3,0.1 0.3,0.3", "comment": "x"}, "вне кадра"),
        ({"kind": "pencil", "points": "0.1,0.1 0.3,0.3 0.3,0.1 0.1,0.3", "comment": "x"}, "самопересекается"),
        ({"kind": "keep", "mode": "faint", "points": POINTS, "comment": "x"}, "ink или solid"),
        ({"kind": "none", "points": POINTS}, "не бывает точек"),
        ({"kind": "pencil", "mode": "blur", "points": POINTS, "comment": "x"}, "blur"),
    ],
)
def test_bad_rows_are_rejected(fields: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MarkRow.model_validate({"path": "a.jpg", "sha256": "0" * 64, **fields})


def test_load_marks_splits_marks_and_keeps(frame: Path, tmp_path: Path) -> None:
    table = _table(
        tmp_path,
        [
            _row(frame, "shelfmark", points=POINTS, comment="шифр", decider="m"),
            _row(frame, "keep", mode="solid", points=POINTS, comment="строка", decider="m"),
        ],
    )
    entry = load_marks([table])[frame]
    assert [m.kind for m in entry.marks] == [MarkKind.SHELFMARK]
    assert entry.marks[0].mode == MaskMode.INK
    assert entry.keeps[0].kind is None
    assert entry.deciders == ["m"]


def test_load_marks_accepts_clean_frame(frame: Path, tmp_path: Path) -> None:
    entry = load_marks([_table(tmp_path, [_row(frame, "none")])])[frame]
    assert entry.marks == []


@pytest.mark.parametrize("kinds", [("none", "shelfmark"), ("keep",)])
def test_contradictory_frames_are_rejected(frame: Path, tmp_path: Path, kinds: tuple[str, ...]) -> None:
    rows = [_row(frame, k) if k == "none" else _row(frame, k, points=POINTS, comment="x") for k in kinds]
    with pytest.raises(RegionsError):
        load_marks([_table(tmp_path, rows)])


def test_schema_lists_kinds_and_modes() -> None:
    described = schema()
    assert "keep" in described["kinds"]
    assert described["modes"] == ["ink", "faint", "solid"]
