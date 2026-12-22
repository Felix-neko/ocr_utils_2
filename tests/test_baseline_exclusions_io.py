"""Тесты сайдкара запретных зон, таблиц агентов, записи с журналом и отката, описи."""

import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess

import pytest

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.baseline_exclusions import ExclusionState, exclusion_polygons, read_exclusions
from ocr_utils_2.baseline_exclusions.apply import Provenance, apply_regions, undo
from ocr_utils_2.baseline_exclusions.inventory import ORPHAN, inventory
from ocr_utils_2.baseline_exclusions.model import REGION_FIELDS, ExclusionSidecar, Region, RegionKind, RegionsError
from ocr_utils_2.baseline_exclusions.tables import load_regions
from ocr_utils_2.baseline_exclusions.xmp import (
    ExclusionError,
    render_exclusions,
    sidecar_path,
    write_exclusions,
)
from ocr_utils_2.spread_marks.apply import ApplyError

TRIANGLE = "0.100,0.100 0.500,0.100 0.300,0.400"


def _stopped() -> Path | None:
    return None


def _running() -> Path | None:
    return Path("/")


@pytest.fixture
def frame(tmp_path: Path) -> Path:
    from PIL import Image

    folder = tmp_path / "1991" / "05"
    folder.mkdir(parents=True)
    path = folder / "IMG_0250.jpg"
    Image.new("RGB", (40, 30), (250, 250, 250)).save(path)
    return path


def _record(frame: Path, comment: str = "скошенная полоса") -> ExclusionSidecar:
    region = Region(kind=RegionKind.SLANTED_LINE, points=[(0.1, 0.1), (0.5, 0.1), (0.3, 0.4)], comment=comment)
    return ExclusionSidecar(
        source_file=frame.name,
        source_sha256=file_sha256(frame),
        source_size=frame.stat().st_size,
        image_width=40,
        image_height=30,
        decider="test",
        regions=[region],
    )


def _regions_csv(tmp_path: Path, rows: list[dict[str, str]], name: str = "part.regions.csv") -> Path:
    path = tmp_path / name
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REGION_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in REGION_FIELDS})
    return path


def _row(frame: Path, kind: str = "slanted_line", points: str = TRIANGLE, comment: str = "полоса") -> dict[str, str]:
    return {"path": str(frame), "sha256": file_sha256(frame), "kind": kind, "points": points, "comment": comment}


def test_sidecar_round_trip(frame: Path) -> None:
    written = write_exclusions(frame, _record(frame, "кривая граница «заливки» & круг"))
    assert written.name == "IMG_0250.baseline_exclusions.xmp"
    reading = read_exclusions(frame)
    assert reading.state is ExclusionState.OK
    assert [r.comment for r in reading.regions] == ["кривая граница «заливки» & круг"]
    assert exclusion_polygons(frame, (400, 300))[0] == [
        pytest.approx((40.0, 30.0)),
        pytest.approx((200.0, 30.0)),
        pytest.approx((120.0, 120.0)),
    ]
    text = written.read_text(encoding="utf-8")
    assert "baseline:kind:slanted-line" in text
    assert "urn:ocr-utils-2:baseline-exclusions:1/" in text


def test_replaced_frame_makes_sidecar_stale(frame: Path) -> None:
    write_exclusions(frame, _record(frame))
    frame.write_bytes(frame.read_bytes() + b"\0")
    assert read_exclusions(frame).state is ExclusionState.STALE
    assert read_exclusions(frame).regions == []
    with pytest.raises(ExclusionError):
        exclusion_polygons(frame, (40, 30))
    assert exclusion_polygons(frame, (40, 30), strict=False) == []


def test_missing_and_broken_sidecar(frame: Path) -> None:
    assert read_exclusions(frame).state is ExclusionState.MISSING
    sidecar_path(frame).write_text("<не xml", encoding="utf-8")
    assert read_exclusions(frame).state is ExclusionState.INVALID


def test_reader_accepts_exiftool_layout(frame: Path) -> None:
    """exiftool переписывает атрибуты в элементы и кладёт структуру в rdf:Description."""
    data = render_exclusions(_record(frame)).decode("utf-8")
    scalars = ["SchemaVersion", "SourceFile", "SourceSHA256", "SourceSize", "ImageWidth", "ImageHeight", "Decider"]
    for name in scalars:
        head, _, tail = data.partition(f' ocrbx:{name}="')
        value, _, rest = tail.partition('"')
        data = head + rest
        data = data.replace("<ocrbx:Regions>", f"<ocrbx:{name}>{value}</ocrbx:{name}><ocrbx:Regions>", 1)
    data = data.replace('<rdf:li rdf:parseType="Resource">', "<rdf:li><rdf:Description>").replace(
        "</ocrbx:Comment>\n     </rdf:li>", "</ocrbx:Comment></rdf:Description></rdf:li>"
    )
    assert "</rdf:Description></rdf:li>" in data
    assert ' ocrbx:SourceFile="' not in data
    sidecar_path(frame).write_text(data, encoding="utf-8")
    reading = read_exclusions(frame)
    assert reading.state is ExclusionState.OK, reading.error
    assert reading.regions[0].comment == "скошенная полоса"


def test_ambiguous_basename_uses_full_name(frame: Path) -> None:
    frame.with_suffix(".tif").write_bytes(b"tif")
    written = write_exclusions(frame, _record(frame))
    assert written.name == "IMG_0250.jpg.baseline_exclusions.xmp"
    assert read_exclusions(frame).state is ExclusionState.OK


def test_load_regions_groups_and_reports_all_errors(frame: Path, tmp_path: Path) -> None:
    good = _regions_csv(tmp_path, [_row(frame), _row(frame, "fill_edge", comment="край")])
    frames = load_regions([good])
    assert [r.kind for r in frames[frame.resolve()].regions] == [RegionKind.SLANTED_LINE, RegionKind.FILL_EDGE]

    bad = _regions_csv(
        tmp_path,
        [_row(frame, points="0.1,0.1 0.2,0.2"), _row(frame, kind="none", points="", comment="пусто"), _row(frame)],
        "bad.regions.csv",
    )
    with pytest.raises(RegionsError) as info:
        load_regions([bad])
    assert "bad.regions.csv:2" in str(info.value)
    assert "kind=none при полигонах" in str(info.value)


def test_apply_writes_and_undo_restores(frame: Path, tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    first = load_regions([_regions_csv(tmp_path, [_row(frame)])]).values()
    report = apply_regions(first, log, sync_root=_stopped)
    assert [o.status for o in report.outcomes] == ["done"]
    assert read_exclusions(frame).state is ExclusionState.OK

    second = load_regions([_regions_csv(tmp_path, [_row(frame, kind="none", points="", comment="ничего")], "2.csv")])
    apply_regions(second.values(), log, sync_root=_stopped)
    assert read_exclusions(frame).state is ExclusionState.MISSING

    # Откат с конца: сначала возвращается сайдкар, потом удаляется созданный первым apply.
    undo(log, sync_root=_stopped)
    assert not sidecar_path(frame).exists()


def test_undo_of_clear_returns_sidecar(frame: Path, tmp_path: Path) -> None:
    write_exclusions(frame, _record(frame))
    before = sidecar_path(frame).read_text(encoding="utf-8")
    log = tmp_path / "log.jsonl"
    rows = load_regions([_regions_csv(tmp_path, [_row(frame, kind="none", points="", comment="ничего")])])
    apply_regions(rows.values(), log, sync_root=_stopped)
    assert not sidecar_path(frame).exists()
    undo(log, sync_root=_stopped)
    assert sidecar_path(frame).read_text(encoding="utf-8") == before


def test_apply_refuses_running_daemon_and_skips_changed_frame(frame: Path, tmp_path: Path) -> None:
    rows = load_regions([_regions_csv(tmp_path, [_row(frame)])])
    with pytest.raises(ApplyError):
        apply_regions(rows.values(), tmp_path / "log.jsonl", sync_root=_running)
    frame.write_bytes(frame.read_bytes() + b"\0")
    report = apply_regions(rows.values(), tmp_path / "log.jsonl", sync_root=_stopped)
    assert [o.status for o in report.outcomes] == ["skipped"]
    assert not sidecar_path(frame).exists()


def test_dry_run_writes_nothing(frame: Path, tmp_path: Path) -> None:
    rows = load_regions([_regions_csv(tmp_path, [_row(frame)])])
    report = apply_regions(rows.values(), tmp_path / "log.jsonl", dry_run=True, sync_root=_running)
    assert [o.status for o in report.outcomes] == ["planned"]
    assert not sidecar_path(frame).exists()
    assert not (tmp_path / "log.jsonl").exists()


def test_inventory_states_including_removed_and_orphan(frame: Path) -> None:
    write_exclusions(frame, _record(frame))
    removed = frame.parent / ".removed"
    removed.mkdir()
    moved = removed / "IMG_0001.jpg"
    moved.write_bytes(frame.read_bytes())
    write_exclusions(moved, _record(moved))
    (frame.parent / "IMG_9999.baseline_exclusions.xmp").write_text("<x/>", encoding="utf-8")
    (frame.parent / ".replaced").mkdir()
    (frame.parent / ".replaced" / "IMG_0002.baseline_exclusions.xmp").write_text("<x/>", encoding="utf-8")

    rows = {Path(r.sidecar).name: r for r in inventory([frame.parent.parent])}
    assert rows["IMG_0250.baseline_exclusions.xmp"].state == "ok"
    assert rows["IMG_0001.baseline_exclusions.xmp"].state == "ok"
    assert rows["IMG_9999.baseline_exclusions.xmp"].state == ORPHAN
    assert "IMG_0002.baseline_exclusions.xmp" not in rows


def test_apply_records_markup_date_and_models(frame: Path, tmp_path: Path) -> None:
    first = _regions_csv(tmp_path, [{**_row(frame), "decider": "claude-sonnet-5-6"}], "a.regions.csv")
    second = _regions_csv(tmp_path, [{**_row(frame, "curved_line"), "decider": "claude-opus-5-6"}], "b.regions.csv")
    marked = datetime(2026, 12, 20, 12).timestamp()
    os.utime(first, (marked, marked))
    os.utime(second, (marked - 86400, marked - 86400))
    apply_regions(load_regions([first, second]).values(), tmp_path / "log.jsonl", sync_root=_stopped)
    record = read_exclusions(frame).record
    assert record is not None
    assert record.decided_at.startswith("2026-12-20T12:00")
    assert record.markup_comment == "Модели разметки: claude-opus-5-6, claude-sonnet-5-6"

    origin = Provenance(decided_at="2026-12-19", comment="триаж: claude-sonnet-5-6")
    apply_regions(load_regions([first]).values(), tmp_path / "log.jsonl", origin, sync_root=_stopped)
    record = read_exclusions(frame).record
    assert record is not None
    assert (record.decided_at, record.markup_comment) == ("2026-12-19", "триаж: claude-sonnet-5-6")


@pytest.mark.parametrize(
    "leak",
    ["00000000-1111-2222-3333-444444444444", "session_01AbCdEfGh23", "https://claude.ai/code/x", "Session-ID: 5"],
)
def test_session_ids_are_rejected(frame: Path, tmp_path: Path, leak: str) -> None:
    for row in ({**_row(frame), "decider": f"claude {leak}"}, _row(frame, comment=f"полоса {leak}")):
        with pytest.raises(RegionsError, match="сесси"):
            load_regions([_regions_csv(tmp_path, [row])])
    data = _record(frame).model_dump() | {"markup_comment": leak}
    with pytest.raises(ValueError, match="сесси"):
        ExclusionSidecar.model_validate(data)


def test_silent_sync_daemon_blocks_writing(frame: Path, tmp_path: Path) -> None:
    def silent() -> Path | None:
        raise subprocess.TimeoutExpired("yandex-disk", 60)

    rows = load_regions([_regions_csv(tmp_path, [_row(frame)])])
    with pytest.raises(ApplyError, match="не ответил"):
        apply_regions(rows.values(), tmp_path / "log.jsonl", sync_root=silent)
    assert not sidecar_path(frame).exists()
