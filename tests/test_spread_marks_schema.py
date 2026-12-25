"""Тесты формальной схемы отметок: pydantic-модели, словарь тегов, совпадение со справкой навыка."""

import json
from pathlib import Path

from pydantic import ValidationError
import pytest

from ocr_utils_2.spread_marks.marks import (
    DECISION_FIELDS,
    Action,
    DecisionRow,
    Ignore,
    Layout,
    Reason,
    SpreadMark,
    SpreadSidecar,
    keyword_vocabulary,
    schema_document,
    xmp_property_names,
)

FORMAT_MD = Path(__file__).resolve().parents[1] / ".agents/skills/spread-marks/references/format.md"
HASH = "ab" * 32
LAYOUTS = ((Layout.SPLIT, Ignore.LEFT), (Layout.SPLIT, Ignore.RIGHT), (Layout.WHOLE, Ignore.NONE))
TAG_EXAMPLES = ("spread:ignore-left", "spread:no-split", "spread|ignore|left", "spread|no-split")


def test_decision_row_blank_cells_mean_defaults() -> None:
    row = DecisionRow.model_validate(
        {
            "path": "/x/IMG_0001.jpg",
            "sha256": HASH.upper(),
            "action": "mark",
            "layout": "",
            "ignore": "left",
            "reason": "lifted_page",
            "pair": "",
            "note": "",
            "decider": "",
        }
    )
    assert row.layout == Layout.SPLIT
    assert row.sha256 == HASH
    mark = row.to_mark(decider="model", decided_at="2026-12-20T10:00:00+01:00")
    assert mark is not None
    assert mark.pages() == ["right"]
    assert mark.decider == "model"
    assert not mark.join_pair


@pytest.mark.parametrize(
    ("row", "field"),
    [
        ({"action": "mark", "ignore": "left", "reason": "lifted_page", "extra": "1"}, "extra"),
        ({"action": "clear", "reason": "lifted_page"}, "clear"),
        ({"action": "clear", "join_pair": "true"}, "join_pair"),
        ({"action": "mark", "layout": "whole", "reason": "cross_spread_table", "join_pair": "true"}, "join_pair"),
        ({"action": "remove", "reason": ""}, "Причина"),
        ({"action": "mark", "layout": "whole", "reason": "lifted_page"}, "Причина"),
    ],
)
def test_decision_row_rejects_bad_rows(row: dict[str, str], field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        DecisionRow.model_validate({"path": "/x/IMG_0001.jpg", "sha256": HASH, **row})


@pytest.mark.parametrize("pair", ["", " ", ".", "..", "IMG_0001.jpg", "../other.jpg", r"dir\other.jpg"])
def test_join_requires_a_different_filename_in_same_issue(pair: str) -> None:
    row = {"path": "/x/IMG_0001.jpg", "sha256": HASH, "action": "mark", "ignore": "left", "reason": "lifted_page"}
    with pytest.raises(ValidationError, match="join_pair"):
        DecisionRow.model_validate({**row, "join_pair": "true", "pair": pair})


def test_remove_decision_marks_removed_from_issue_folder() -> None:
    row = DecisionRow(
        path=Path("/x/1990/10/IMG_0653.jpg"), sha256=HASH, action=Action.REMOVE, reason=Reason.REDUNDANT_CARD_SHOT
    )
    mark = row.to_mark()
    assert mark is not None
    assert mark.removed
    assert mark.removed_from == "/x/1990/10"
    assert mark.pages() == []


def test_sidecar_roundtrip_by_xmp_names() -> None:
    mark = SpreadMark(layout=Layout.WHOLE, reason=Reason.CROSS_SPREAD_TABLE, note="таблица 5")
    record = SpreadSidecar(source_file="IMG_0172.jpg", source_sha256=HASH, source_size=10, **mark.model_dump())
    props = record.xmp_properties()
    assert set(props) <= set(xmp_property_names())
    assert props["Layout"] == "whole"
    assert props["Removed"] == "False"
    assert "PairFrame" not in props
    again = SpreadSidecar.model_validate(props)
    assert again == record
    assert again.mark() == mark


def test_vocabulary_covers_every_tag_apply_can_write() -> None:
    vocab = keyword_vocabulary()
    for removed in (True, False):
        for reason in Reason:
            for layout, ignore in LAYOUTS:
                try:
                    mark = SpreadMark(layout=layout, ignore=ignore, reason=reason, removed=removed)
                except ValidationError:
                    continue
                tags = mark.tags()
                assert set(tags.subject) <= set(vocab.subject)
                assert set(tags.hierarchical) <= set(vocab.hierarchical)


def test_schema_document_is_json_and_lists_columns() -> None:
    doc = json.loads(json.dumps(schema_document(), ensure_ascii=False))
    assert doc["decision_columns"] == list(DECISION_FIELDS)
    assert doc["sidecar"]["properties"][:4] == ["SchemaVersion", "SourceFile", "SourceSHA256", "SourceSize"]
    assert set(doc["sidecar"]["schema"]["properties"]) == set(xmp_property_names())


def test_skill_format_reference_matches_models() -> None:
    text = FORMAT_MD.read_text(encoding="utf-8")
    missing = [name for name in xmp_property_names() if f"`{name}`" not in text and name not in text]
    missing += [r.value for r in Reason if r.value not in text]
    missing += [w for w in TAG_EXAMPLES if w not in text]
    assert missing == []
