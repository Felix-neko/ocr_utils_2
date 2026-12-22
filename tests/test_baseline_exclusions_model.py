"""Тесты схемы запретных зон: полигоны, строки таблиц агентов, разбор точек, полнота описания в навыке."""

from pathlib import Path

import pytest

from ocr_utils_2.baseline_exclusions.model import (
    NONE_KIND,
    REGION_FIELDS,
    SUSPECT_FIELDS,
    ExclusionSidecar,
    Region,
    RegionKind,
    RegionRow,
    RegionsError,
    format_points,
    parse_points,
    scalar_property_names,
    schema,
    self_intersection,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = PROJECT_ROOT / ".agents" / "skills" / "baseline-exclusions"
SHA = "a" * 64
SQUARE = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.2), (0.1, 0.2)]


def test_region_accepts_simple_polygon() -> None:
    region = Region(kind=RegionKind.CURVED_LINE, points=SQUARE, comment="круг")
    assert region.tags() == ("baseline:kind:curved-line", "baseline|kind|curved_line")


@pytest.mark.parametrize(
    ("points", "message"),
    [
        ([(0.1, 0.1), (0.2, 0.2)], "at least 3"),
        ([(0.1, 0.1), (1.2, 0.1), (0.5, 0.5)], "вне кадра"),
        ([(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)], "нулевой площади"),
        ([(0.1, 0.1), (0.3, 0.3), (0.3, 0.1), (0.1, 0.3)], "самопересекается"),
    ],
    ids=["две точки", "вне кадра", "на одной прямой", "бантик"],
)
def test_region_rejects_bad_polygon(points: list[tuple[float, float]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Region(kind=RegionKind.SLANTED_LINE, points=points, comment="полоса")


def test_self_intersection_ignores_adjacent_edges() -> None:
    assert self_intersection(SQUARE) is None
    assert self_intersection([(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)]) == (0, 2)


def test_points_round_trip_with_three_digits() -> None:
    text = "0.150,0.200 0.300,0.205 0.310,0.400"
    points = parse_points(text)
    assert points == [(0.15, 0.2), (0.3, 0.205), (0.31, 0.4)]
    assert format_points(points, digits=3) == "0.15,0.2 0.3,0.205 0.31,0.4"


@pytest.mark.parametrize("text", ["0.1;0.2 0.3,0.4", "0.1,0.2 abc,0.4", "0.1,0.2 0.3"])
def test_parse_points_rejects_garbage(text: str) -> None:
    with pytest.raises(RegionsError):
        parse_points(text)


def test_region_row_uses_fractions() -> None:
    row = RegionRow(
        path=Path("/x/IMG_1.jpg"), sha256=SHA, kind="fill_edge", points="0.1,0.1 0.5,0.3 0.1,0.3", comment="край"
    )
    region = row.region()
    assert region.points[1] == (0.5, 0.3)
    assert region.kind is RegionKind.FILL_EDGE


def test_region_row_none_has_no_points() -> None:
    RegionRow(path=Path("/x/IMG_1.jpg"), sha256=SHA, kind=NONE_KIND, comment="ровный текст")
    with pytest.raises(ValueError, match="kind=none"):
        RegionRow(path=Path("/x/IMG_1.jpg"), sha256=SHA, kind=NONE_KIND, points="0.1,0.1 0.2,0.1 0.2,0.2")


def test_region_row_requires_comment_and_known_kind() -> None:
    with pytest.raises(ValueError, match="комментарий"):
        RegionRow(path=Path("/x/IMG_1.jpg"), sha256=SHA, kind="slanted_text", points="0.1,0.1 0.2,0.1 0.2,0.2")
    with pytest.raises(ValueError, match="вид"):
        RegionRow(path=Path("/x/IMG_1.jpg"), sha256=SHA, kind="wavy", points="0.1,0.1 0.2,0.1 0.2,0.2", comment="x")


def test_sidecar_keywords_are_unique_per_kind() -> None:
    region = Region(kind=RegionKind.SLANTED_LINE, points=SQUARE, comment="полоса")
    record = ExclusionSidecar(
        source_file="IMG_1.jpg",
        source_sha256=SHA,
        source_size=1,
        image_width=10,
        image_height=10,
        regions=[region, region],
    )
    flat, tree = record.keywords()
    assert flat == ["baseline:exclusion", "baseline:kind:slanted-line"]
    assert tree == ["baseline|exclusion", "baseline|kind|slanted_line"]


def test_schema_lists_columns_kinds_and_properties() -> None:
    doc = schema()
    assert doc["region_columns"] == REGION_FIELDS == ["path", "sha256", "kind", "points", "comment", "decider"]
    assert doc["suspect_columns"] == SUSPECT_FIELDS == ["path", "sha256", "reason", "note"]
    assert set(doc["region_kinds"]) == {k.value for k in RegionKind}


def test_skill_mentions_every_field_kind_and_column() -> None:
    text = "\n".join(p.read_text(encoding="utf-8") for p in SKILL_DIR.rglob("*.md"))
    words = [*scalar_property_names(), "Regions", "Kind", "Points", "Comment"]
    words += [k.value for k in RegionKind] + REGION_FIELDS + SUSPECT_FIELDS + ["hazard", "logo_only", NONE_KIND]
    missing = [w for w in words if w not in text]
    assert missing == []
