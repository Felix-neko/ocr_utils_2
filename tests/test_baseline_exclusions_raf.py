"""RAF через встроенный JPEG и листы под вертикальные газетные полосы."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import struct

import cv2
import numpy as np
from PIL import Image
import pytest

from ocr_utils_2._sidecar import file_sha256
from ocr_utils_2.baseline_exclusions.frames import FrameRecord, build_inventory, display_size, list_frames
from ocr_utils_2.baseline_exclusions.inventory import frame_for
from ocr_utils_2.baseline_exclusions.raf import embedded_jpeg
from ocr_utils_2.baseline_exclusions.render import load_display
from ocr_utils_2.baseline_exclusions.sheets import build_sheets


def _raf(path: Path, size: tuple[int, int] = (300, 200), orientation: int = 6) -> Path:
    """Мини-RAF: заголовок Fujifilm и JPEG с тегом ориентации."""
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = BytesIO()
    Image.new("RGB", size, "white").save(buffer, "JPEG", exif=exif)
    jpeg = buffer.getvalue()
    header = b"FUJIFILMCCD-RAW ".ljust(84, b"\0") + struct.pack(">II", 148, len(jpeg))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header.ljust(148, b"\0") + jpeg + b"raw data")
    return path


def test_raf_is_listed_and_shown_in_display_orientation(tmp_path: Path) -> None:
    frame = _raf(tmp_path / "1956" / "0010_1.RAF")
    assert list_frames([tmp_path]) == [frame]
    assert display_size(frame) == (200, 300)
    assert load_display(frame).shape[:2] == (300, 200)


def test_broken_raf_is_an_error(tmp_path: Path) -> None:
    alien = tmp_path / "a.RAF"
    alien.write_bytes(b"\0" * 200)
    with pytest.raises(OSError, match="RAF"):
        embedded_jpeg(alien)
    cut = _raf(tmp_path / "b.RAF")
    cut.write_bytes(cut.read_bytes()[:300])
    with pytest.raises(OSError, match="JPEG"):
        embedded_jpeg(cut)


def test_short_sidecar_belongs_to_jpeg_next_to_raf(tmp_path: Path) -> None:
    raf = _raf(tmp_path / "A.RAF")
    short = tmp_path / "A.baseline_exclusions.xmp"
    assert frame_for(short) == raf
    jpeg = tmp_path / "A.jpg"
    assert cv2.imwrite(str(jpeg), np.zeros((4, 4, 3), np.uint8))
    assert frame_for(short) == jpeg
    assert frame_for(tmp_path / "A.RAF.baseline_exclusions.xmp") == raf


def test_portrait_frames_get_tall_cells(tmp_path: Path) -> None:
    for i in range(2):
        _raf(tmp_path / "1956" / "05" / f"{i}.RAF", (3000, 2000))
    records = build_inventory([tmp_path], per_sheet=2, jobs=1)
    assert isinstance(records[0], FrameRecord)
    assert records[0].sha256 == file_sha256(Path(records[0].path))
    (sheet,) = build_sheets(records, tmp_path / "out", per_sheet=2, jobs=1)
    with Image.open(sheet) as image:
        assert image.width == 1560
        assert 1150 < image.height < 1300
