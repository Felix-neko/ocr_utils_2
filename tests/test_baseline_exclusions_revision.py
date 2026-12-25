"""Выборочная правка и полнота повторной проверки разметки."""

import pytest

from ocr_utils_2.baseline_exclusions.frames import FrameRecord
from ocr_utils_2.baseline_exclusions.model import RegionRow, RegionsError
from ocr_utils_2.baseline_exclusions.revision import FrameDraft, FrameReview, revise_group


def _frames() -> list[FrameRecord]:
    return [FrameRecord("1980/01", n, "sheet", f"{n}.jpg", "a" * 64, 10, 1000, 1000) for n in (3, 10, 21, 32)]


def _draft(n: int, points: str = "", question: str = "") -> FrameDraft:
    return {
        "n": n,
        "zones": [{"kind": "curved_line" if points else "none", "points": points, "comment": "заметка"}],
        "question": question,
    }


def _checks(change: int = -1) -> list[FrameReview]:
    return [{"n": f.n, "changes": "правка" if f.n == change else "", "question": ""} for f in _frames()]


def test_full_review_can_reopen_accepted_frame() -> None:
    original = _draft(32, "0,0 1,0 0,1")

    def mark(attempt: int, pending: dict[int, str], previous: list[FrameDraft]) -> list[FrameDraft]:
        assert list(pending) == [[3, 10, 21, 32], [3, 10, 21], [32]][attempt]
        if attempt == 0:
            assert not previous
            return [original, _draft(3), _draft(21, question="наклон?"), _draft(10)]
        assert [f["n"] for f in previous] == list(pending)
        if attempt == 1:
            assert pending == {3: "правка", 10: "штамп?", 21: "наклон?"}
        else:
            assert previous == [original]
        return [_draft(n) for n in pending]

    def review(attempt: int, rows: list[RegionRow]) -> list[FrameReview]:
        assert [r.path.name for r in rows] == [f.path for f in _frames()]
        assert rows[-1].points == ("" if attempt == 2 else "0,0 1,0 0,1")
        verdicts = _checks([3, 32, 21][attempt])
        if attempt == 0:
            verdicts[1]["question"] = "штамп?"
        return verdicts

    result, checks = revise_group(_frames(), "marker", mark, review)
    assert checks[21]["changes"] == "правка"
    assert result[32] == _draft(32)


def test_local_geometry_repairs_then_review_all() -> None:
    small_ring = _draft(3, "0.5,0.5 " * 8)
    small_ring["zones"][0]["kind"] = "ring"
    crossing = _draft(21, "0,0 1,1 0,1 1,0")
    ring = _draft(10, "0.1,0.3 0.3,0.1 0.7,0.1 0.9,0.3 0.9,0.7 0.7,0.9 0.3,0.9 0.1,0.7")
    ring["zones"][0]["kind"] = "ring"

    def mark(attempt: int, pending: dict[int, str], previous: list[FrameDraft]) -> list[FrameDraft]:
        if attempt == 0:
            return [small_ring, ring, crossing, _draft(32)]
        assert attempt == 1
        assert previous == [small_ring, crossing]
        assert list(pending) == [3, 21]
        assert "слишком мал" in pending[3]
        assert "самопересекается" in pending[21]
        return [_draft(21), _draft(3)]

    def review(attempt: int, rows: list[RegionRow]) -> list[FrameReview]:
        assert attempt == 1
        assert [r.path.stem for r in rows] == ["3", "10", "10", "21", "32"]
        checks = _checks()
        checks[-1]["question"] = "помета?"
        return checks

    drafts, verdicts = revise_group(_frames(), "marker", mark, review)
    assert drafts[10] == ring
    assert verdicts[32]["question"] == "помета?"


def test_local_error_during_correction_keeps_previous_feedback() -> None:
    def mark(attempt: int, pending: dict[int, str], previous: list[FrameDraft]) -> list[FrameDraft]:
        if attempt == 0:
            return [_draft(n) for n in pending]
        assert list(pending) == [10]
        assert "правка" in pending[10]
        if attempt == 2:
            assert "нулевой площади" in pending[10]
        return [_draft(10, "0,0 0,1 0.0001,1")]

    def review(attempt: int, rows: list[RegionRow]) -> list[FrameReview]:
        assert attempt == 0
        return _checks(10)

    with pytest.raises(RegionsError, match="нулевой площади"):
        revise_group(_frames(), "marker", mark, review)


@pytest.mark.parametrize("bad_step", ["review", "mark", "duplicate"])
def test_reject_incomplete_review_and_unrequested_edits(bad_step: str) -> None:
    def mark(attempt: int, pending: dict[int, str], previous: list[FrameDraft]) -> list[FrameDraft]:
        if attempt == 0:
            return [_draft(n) for n in pending]
        return [_draft(21)] if bad_step == "mark" else [_draft(10), _draft(10)]

    def review(attempt: int, rows: list[RegionRow]) -> list[FrameReview]:
        assert attempt == 0
        return _checks(10)[:2] if bad_step == "review" else _checks(10)

    with pytest.raises(RegionsError, match="ровно кадры"):
        revise_group(_frames(), "marker", mark, review)
