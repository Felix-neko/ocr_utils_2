"""Тесты применения решений: перенос в .removed с постфиксом, сверка хеша, проверка демона, откат, опись."""

import csv
from pathlib import Path

import pytest

from ocr_utils_2.spread_marks import SidecarError, StaleMarkError, frames_to_join, pages_to_process, read_mark
from ocr_utils_2.spread_marks.apply import (
    ApplyError,
    apply_decisions,
    load_decisions,
    removed_target,
    undo,
)
from ocr_utils_2.spread_marks.inventory import ORPHAN, inventory
from ocr_utils_2.spread_marks.marks import DECISION_FIELDS, Ignore, file_sha256
from ocr_utils_2.spread_marks.xmp import MarkState


def _stopped() -> Path | None:
    return None


def _running() -> Path | None:
    return Path("/")


@pytest.fixture
def issue(tmp_path: Path) -> Path:
    folder = tmp_path / "1990" / "10"
    folder.mkdir(parents=True)
    for n in (1, 2, 3):
        (folder / f"IMG_000{n}.jpg").write_bytes(f"frame {n}".encode())
    return folder


def _decisions(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    path = tmp_path / "decisions.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DECISION_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in DECISION_FIELDS})
    return path


def _row(frame: Path, action: str, **extra: str) -> dict[str, str]:
    return {"path": str(frame), "sha256": file_sha256(frame), "action": action, **extra}


def _lifted_pair(left: Path, right: Path, join: str = "true") -> list[dict[str, str]]:
    return [
        _row(left, "mark", ignore="right", reason="lifted_page", pair=right.name, join_pair=join),
        _row(right, "mark", ignore="left", reason="lifted_page", pair=left.name, join_pair=join),
    ]


def test_join_pair_preserves_selected_pages_and_undo_restores_both(issue: Path, tmp_path: Path) -> None:
    left, right = issue / "IMG_0003.jpg", issue / "IMG_0001.jpg"
    ordinary = load_decisions(_decisions(tmp_path, _lifted_pair(left, right, join="")))
    apply_decisions(ordinary, tmp_path / "old.jsonl", sync_root=_stopped)
    original = {p: p.read_bytes() for p in issue.glob("*.xmp")}
    assert len(original) == 2
    assert all(b"JoinPair" not in data for data in original.values())
    assert frames_to_join(left) is None

    log = tmp_path / "join.jsonl"
    joined = load_decisions(_decisions(tmp_path, _lifted_pair(left, right)))
    assert apply_decisions(joined, log, sync_root=_stopped).count("done") == 2
    for frame in (left, right):
        xmp = frame.with_suffix(".xmp").read_text()
        assert 'ocrspread:JoinPair="True"' in xmp
        assert "spread:join-pair" in xmp
        assert "spread|join-pair" in xmp
        assert frames_to_join(frame) == (left, right)
    assert pages_to_process(left) == ["left"]
    assert pages_to_process(right) == ["right"]
    assert undo(log, sync_root=_stopped).count("done") == 2
    assert {p: p.read_bytes() for p in issue.glob("*.xmp")} == original


@pytest.mark.parametrize("change", ["absent", "same_side", "different_frame", "unmarked"])
def test_join_requires_reciprocal_decisions(issue: Path, tmp_path: Path, change: str) -> None:
    rows = _lifted_pair(issue / "IMG_0001.jpg", issue / "IMG_0003.jpg")
    if change == "absent":
        rows.pop()
    elif change == "same_side":
        rows[1]["ignore"] = "right"
    elif change == "different_frame":
        rows[1]["pair"] = "IMG_0002.jpg"
    else:
        rows[1]["join_pair"] = ""
    with pytest.raises(ApplyError, match="ответная строка"):
        load_decisions(_decisions(tmp_path, rows))


@pytest.mark.parametrize("missing", [False, True])
def test_apply_skips_entire_join_if_second_frame_changed(issue: Path, tmp_path: Path, missing: bool) -> None:
    left, right = issue / "IMG_0001.jpg", issue / "IMG_0003.jpg"
    joined = load_decisions(_decisions(tmp_path, _lifted_pair(left, right)))
    if missing:
        right.unlink()
    else:
        right.write_bytes(b"reshoot")
    report = apply_decisions(joined, tmp_path / "join.jsonl", sync_root=_stopped)
    assert report.count("skipped") == 2
    assert not list(issue.glob("*.xmp"))


def test_frames_to_join_checks_partner_and_hash(issue: Path, tmp_path: Path) -> None:
    left, right = issue / "IMG_0001.jpg", issue / "IMG_0003.jpg"
    joined = load_decisions(_decisions(tmp_path, _lifted_pair(left, right)))
    apply_decisions(joined, tmp_path / "join.jsonl", sync_root=_stopped)
    right.write_bytes(b"reshoot")
    for frame in (left, right):
        with pytest.raises(StaleMarkError):
            frames_to_join(frame)
    right.with_suffix(".xmp").unlink()
    with pytest.raises(SidecarError, match="JoinPair"):
        frames_to_join(left)
    right.unlink()
    with pytest.raises(SidecarError, match="нет парного кадра"):
        frames_to_join(left)


def test_remove_mark_and_undo(issue: Path, tmp_path: Path) -> None:
    cover, spread, page = (issue / f"IMG_000{n}.jpg" for n in (1, 2, 3))
    before = {p: p.read_bytes() for p in (cover, spread, page)}
    decisions = load_decisions(
        _decisions(
            tmp_path,
            [
                _row(cover, "remove", reason="binding_cover"),
                _row(spread, "mark", ignore="left", reason="other_issue_cover", pair="IMG_0001.jpg"),
                _row(page, "mark", layout="whole", reason="cross_spread_table"),
            ],
        ),
        decider="test",
    )
    log = tmp_path / "work" / "apply_log.jsonl"
    report = apply_decisions(decisions, log, sync_root=_stopped)
    assert report.count("done") == 3
    moved = issue / ".removed" / "IMG_0001.jpg"
    assert not cover.exists()
    assert moved.read_bytes() == before[cover]
    removed_reading = read_mark(moved)
    assert removed_reading.state == MarkState.OK
    assert removed_reading.mark is not None
    assert removed_reading.mark.removed
    assert removed_reading.mark.removed_from == str(issue)
    spread_reading = read_mark(spread)
    assert spread_reading.mark is not None
    assert spread_reading.mark.ignore == Ignore.LEFT
    assert spread_reading.mark.decider == "test"

    rows = inventory(issue.parent.parent)
    assert {r.state for r in rows} == {"ok"}
    assert sorted(r.label for r in rows) == [
        "ignore-left/other_issue_cover",
        "removed/binding_cover",
        "whole/cross_spread_table",
    ]

    undone = undo(log, sync_root=_stopped)
    assert undone.count("done") == 3
    assert {p: p.read_bytes() for p in (cover, spread, page)} == before
    assert not (issue / ".removed").exists()
    assert sorted(p.name for p in issue.iterdir()) == ["IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg"]


def test_removed_name_collision_gets_postfix(issue: Path, tmp_path: Path) -> None:
    removed = issue / ".removed"
    removed.mkdir()
    (removed / "IMG_0001.jpg").write_bytes(b"old reshoot")
    (removed / "IMG_0001__2.xmp").write_text("чужой сайдкар", encoding="utf-8")
    assert removed_target(issue / "IMG_0001.jpg").name == "IMG_0001__3.jpg"
    decisions = load_decisions(_decisions(tmp_path, [_row(issue / "IMG_0001.jpg", "remove", reason="duplicate")]))
    apply_decisions(decisions, tmp_path / "log.jsonl", sync_root=_stopped)
    assert (removed / "IMG_0001.jpg").read_bytes() == b"old reshoot"
    assert (removed / "IMG_0001__3.jpg").read_bytes() == b"frame 1"
    assert (removed / "IMG_0001__3.xmp").is_file()


def test_existing_sidecar_moves_with_frame(issue: Path, tmp_path: Path) -> None:
    frame = issue / "IMG_0002.jpg"
    (issue / "IMG_0002.jpg.xmp").write_text(
        "<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>"
        "<rdf:Description rdf:about='' xmlns:xmp='http://ns.adobe.com/xap/1.0/' xmp:Rating='2'/>"
        "</rdf:RDF></x:xmpmeta>",
        encoding="utf-8",
    )
    decisions = load_decisions(_decisions(tmp_path, [_row(frame, "remove", reason="duplicate")]))
    apply_decisions(decisions, tmp_path / "log.jsonl", sync_root=_stopped)
    assert not (issue / "IMG_0002.jpg.xmp").exists()
    moved_sidecar = issue / ".removed" / "IMG_0002.xmp"
    assert "Rating" in moved_sidecar.read_text(encoding="utf-8")


def test_changed_frame_is_skipped(issue: Path, tmp_path: Path) -> None:
    frame = issue / "IMG_0002.jpg"
    decisions = load_decisions(_decisions(tmp_path, [_row(frame, "mark", ignore="right", reason="lifted_page")]))
    frame.write_bytes(b"replaced after review")
    report = apply_decisions(decisions, tmp_path / "log.jsonl", sync_root=_stopped)
    assert report.count("skipped") == 1
    assert read_mark(frame).state == MarkState.MISSING


def test_running_daemon_blocks_writes(issue: Path, tmp_path: Path) -> None:
    decisions = load_decisions(_decisions(tmp_path, [_row(issue / "IMG_0001.jpg", "remove", reason="binding_cover")]))
    with pytest.raises(ApplyError, match="yandex-disk"):
        apply_decisions(decisions, tmp_path / "log.jsonl", sync_root=_running)
    assert (issue / "IMG_0001.jpg").exists()


def test_running_daemon_elsewhere_allows_writes(issue: Path, tmp_path: Path) -> None:
    decisions = load_decisions(_decisions(tmp_path, [_row(issue / "IMG_0001.jpg", "remove", reason="binding_cover")]))
    other_root = tmp_path / "Yandex.Disk"
    other_root.mkdir()
    report = apply_decisions(decisions, tmp_path / "log.jsonl", sync_root=lambda: other_root)
    assert report.count("done") == 1
    with pytest.raises(ApplyError, match="yandex-disk"):
        undo(tmp_path / "log.jsonl", sync_root=lambda: tmp_path)
    assert undo(tmp_path / "log.jsonl", sync_root=lambda: other_root).count("done") == 1


def test_dry_run_writes_nothing(issue: Path, tmp_path: Path) -> None:
    decisions = load_decisions(_decisions(tmp_path, [_row(issue / "IMG_0001.jpg", "remove", reason="binding_cover")]))
    report = apply_decisions(decisions, tmp_path / "log.jsonl", dry_run=True, sync_root=_running)
    assert report.count("planned") == 1
    assert report.outcomes[0].dst.endswith(".removed/IMG_0001.jpg")
    assert not (issue / ".removed").exists()
    assert not (tmp_path / "log.jsonl").exists()


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"path": "relative.jpg", "sha256": "0" * 64, "action": "mark"}, "абсолютным"),
        ({"action": "mark", "sha256": "abc"}, "SHA-256"),
        ({"action": "delete"}, "действие"),
        ({"action": "mark", "ignore": "left", "reason": "cross_spread_table"}, "Причина"),
        ({"action": "remove", "reason": "lifted_page"}, "Причина"),
    ],
)
def test_bad_decisions_rejected_before_any_write(
    issue: Path, tmp_path: Path, row: dict[str, str], message: str
) -> None:
    full = {"path": str(issue / "IMG_0001.jpg"), "sha256": "0" * 64, **row}
    with pytest.raises(ApplyError, match=message):
        load_decisions(_decisions(tmp_path, [full]))


def test_duplicate_frame_in_decisions_rejected(issue: Path, tmp_path: Path) -> None:
    frame = issue / "IMG_0001.jpg"
    rows = [
        _row(frame, "remove", reason="binding_cover"),
        _row(frame, "mark", layout="whole", reason="cross_spread_table"),
    ]
    with pytest.raises(ApplyError, match="дважды"):
        load_decisions(_decisions(tmp_path, rows))


def test_inventory_reports_stale_and_orphan(issue: Path, tmp_path: Path) -> None:
    frame = issue / "IMG_0002.jpg"
    decisions = load_decisions(_decisions(tmp_path, [_row(frame, "mark", ignore="right", reason="lifted_page")]))
    apply_decisions(decisions, tmp_path / "log.jsonl", sync_root=_stopped)
    frame.write_bytes(b"replaced")
    (issue / "IMG_0099.xmp").write_text("<x/>", encoding="utf-8")
    states = {r.path.name: r.state for r in inventory(issue)}
    assert states == {"IMG_0002.jpg": "stale", "IMG_0099.xmp": ORPHAN}


def test_exclusions_sidecar_moves_with_removed_frame_and_back(issue: Path, tmp_path: Path) -> None:
    frame = issue / "IMG_0001.jpg"
    companion = issue / "IMG_0001.baseline_exclusions.xmp"
    companion.write_text("<x/>", encoding="utf-8")
    log = tmp_path / "log.jsonl"
    decisions = load_decisions(_decisions(tmp_path, [_row(frame, "remove", reason="binding_cover")]))

    apply_decisions(decisions, log, sync_root=_stopped)
    moved = issue / ".removed" / "IMG_0001.baseline_exclusions.xmp"
    assert moved.read_text(encoding="utf-8") == "<x/>"
    assert not companion.exists()

    undo(log, sync_root=_stopped)
    assert companion.read_text(encoding="utf-8") == "<x/>"
    assert not (issue / ".removed").exists()


def test_removed_target_skips_name_taken_by_exclusions_sidecar(issue: Path) -> None:
    removed = issue / ".removed"
    removed.mkdir()
    (removed / "IMG_0001.baseline_exclusions.xmp").write_text("<x/>", encoding="utf-8")
    assert removed_target(issue / "IMG_0001.jpg").name == "IMG_0001__2.jpg"


def test_exclusions_sidecar_is_not_orphan(issue: Path) -> None:
    (issue / "IMG_0002.baseline_exclusions.xmp").write_text("<x/>", encoding="utf-8")
    rows = inventory(issue.parent.parent, only_marked=True)
    assert [r for r in rows if r.state == ORPHAN] == []
