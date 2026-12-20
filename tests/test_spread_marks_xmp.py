"""Тесты XMP-отметок разворотов: формат, слияние с чужими сайдкарами, устаревание по хешу."""

from pathlib import Path

from pydantic import ValidationError
import pytest

from ocr_utils_2.spread_marks import pages_to_process, read_mark
from ocr_utils_2.spread_marks.marks import Ignore, Layout, Reason, SpreadMark
from ocr_utils_2.spread_marks.xmp import (
    MarkState,
    SidecarError,
    SidecarStyle,
    StaleMarkError,
    clear_mark,
    sidecar_path,
    write_mark,
)

IGNORE_LEFT = SpreadMark(ignore=Ignore.LEFT, reason=Reason.OTHER_ISSUE_COVER, pair="IMG_0002.jpg", note="№ 10")
WHOLE = SpreadMark(layout=Layout.WHOLE, reason=Reason.CROSS_SPREAD_TABLE)

FOREIGN_XMP = """<?xpacket begin='\ufeff' id='W5M0MpCehiHzreSzNTczkc9d'?>
<x:xmpmeta xmlns:x='adobe:ns:meta/'>
<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>
 <rdf:Description rdf:about='' xmlns:dc='http://purl.org/dc/elements/1.1/' xmlns:xmp='http://ns.adobe.com/xap/1.0/'>
  <xmp:Rating>3</xmp:Rating>
  <dc:subject><rdf:Bag><rdf:li>чужой</rdf:li></rdf:Bag></dc:subject>
 </rdf:Description>
</rdf:RDF>
</x:xmpmeta>
<?xpacket end='w'?>
"""


@pytest.fixture
def frame(tmp_path: Path) -> Path:
    path = tmp_path / "IMG_0001.jpg"
    path.write_bytes(b"\xff\xd8 not really a jpeg \xff\xd9")
    return path


def test_missing_mark_means_both_pages(frame: Path) -> None:
    assert read_mark(frame).state == MarkState.MISSING
    assert pages_to_process(frame) == ["left", "right"]


@pytest.mark.parametrize(
    ("mark", "pages"),
    [
        (IGNORE_LEFT, ["right"]),
        (SpreadMark(ignore=Ignore.RIGHT, reason=Reason.LIFTED_PAGE), ["left"]),
        (WHOLE, ["whole"]),
        (SpreadMark(removed=True, reason=Reason.BINDING_COVER), []),
    ],
)
def test_round_trip(frame: Path, mark: SpreadMark, pages: list[str]) -> None:
    write_mark(frame, mark)
    reading = read_mark(frame)
    assert reading.state == MarkState.OK
    assert reading.mark == mark
    assert pages_to_process(frame) == pages


def test_basename_style_by_default(frame: Path) -> None:
    assert write_mark(frame, WHOLE).name == "IMG_0001.xmp"


def test_fullname_style(frame: Path) -> None:
    assert write_mark(frame, WHOLE, SidecarStyle.FULLNAME).name == "IMG_0001.jpg.xmp"


def test_ambiguous_basename_falls_back_to_fullname(frame: Path) -> None:
    (frame.parent / "IMG_0001.tif").write_bytes(b"tiff")
    assert sidecar_path(frame).name == "IMG_0001.jpg.xmp"


def test_basename_sidecar_of_neighbour_is_not_ours(frame: Path) -> None:
    tif = frame.parent / "IMG_0001.tif"
    tif.write_bytes(b"tiff")
    write_mark(tif, WHOLE, SidecarStyle.BASENAME)
    (frame.parent / "IMG_0001.tif.xmp").rename(frame.parent / "IMG_0001.xmp")
    assert read_mark(frame).state != MarkState.OK
    assert read_mark(tif).state == MarkState.OK


def test_replaced_frame_makes_mark_stale(frame: Path) -> None:
    write_mark(frame, IGNORE_LEFT)
    frame.write_bytes(b"other bytes")
    reading = read_mark(frame)
    assert reading.state == MarkState.STALE
    assert reading.stored_sha256 != reading.actual_sha256
    with pytest.raises(StaleMarkError):
        pages_to_process(frame)
    assert pages_to_process(frame, strict=False) == ["left", "right"]


def test_merge_keeps_foreign_fields_and_keywords(frame: Path) -> None:
    sidecar = frame.with_suffix(".xmp")
    sidecar.write_text(FOREIGN_XMP, encoding="utf-8")
    assert read_mark(frame).state == MarkState.FOREIGN
    assert write_mark(frame, IGNORE_LEFT) == sidecar
    text = sidecar.read_text(encoding="utf-8")
    assert "xmp:Rating" in text
    assert "чужой" in text
    assert "spread:ignore-left" in text
    assert "spread|ignore|left" in text
    # Повторная запись заменяет свои слова, а не копит их.
    write_mark(frame, WHOLE)
    text = sidecar.read_text(encoding="utf-8")
    assert "spread:ignore-left" not in text
    assert text.count("spread:no-split") == 1
    assert "чужой" in text


def test_clear_keeps_foreign_and_deletes_own_only_sidecar(frame: Path, tmp_path: Path) -> None:
    sidecar = frame.with_suffix(".xmp")
    sidecar.write_text(FOREIGN_XMP, encoding="utf-8")
    write_mark(frame, IGNORE_LEFT)
    clear_mark(frame)
    text = sidecar.read_text(encoding="utf-8")
    assert "ocrspread" not in text.replace("xmlns:ocrspread", "")
    assert "чужой" in text
    other = tmp_path / "IMG_0002.jpg"
    other.write_bytes(b"x")
    own = write_mark(other, WHOLE)
    clear_mark(other)
    assert not own.exists()


def test_reads_mark_rewritten_as_elements(frame: Path) -> None:
    # exiftool при перезаписи раскладывает поля по элементам и отдельным rdf:Description.
    write_mark(frame, IGNORE_LEFT)
    sidecar = frame.with_suffix(".xmp")
    text = sidecar.read_text(encoding="utf-8")
    text = text.replace('ocrspread:Ignore="left"', "").replace(
        "</rdf:RDF>",
        "<rdf:Description rdf:about=''><ocrspread:Ignore>left</ocrspread:Ignore></rdf:Description></rdf:RDF>",
    )
    sidecar.write_text(text, encoding="utf-8")
    reading = read_mark(frame)
    assert reading.state == MarkState.OK
    assert reading.mark is not None
    assert reading.mark.ignore == Ignore.LEFT


def test_broken_sidecar_is_invalid(frame: Path) -> None:
    frame.with_suffix(".xmp").write_text("<x:xmpmeta", encoding="utf-8")
    assert read_mark(frame).state == MarkState.INVALID
    with pytest.raises(SidecarError):
        pages_to_process(frame)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layout": Layout.WHOLE, "ignore": Ignore.LEFT, "reason": Reason.CROSS_SPREAD_TABLE},
        {"reason": Reason.LIFTED_PAGE},
        {"ignore": Ignore.LEFT, "reason": Reason.CROSS_SPREAD_TABLE},
        {"removed": True, "reason": Reason.LIFTED_PAGE},
    ],
)
def test_contradictory_marks_rejected(kwargs: dict[str, object]) -> None:
    # pydantic заворачивает MarkError в ValidationError (тоже ValueError) и сохраняет текст.
    with pytest.raises(ValidationError, match=r"отметка|Причина|разворот"):
        SpreadMark(**kwargs)  # type: ignore[arg-type]
