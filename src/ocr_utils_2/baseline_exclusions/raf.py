"""Встроенный JPEG из Fujifilm RAF: по нему смотрят и размечают газетные кадры, сам RAF не проявляется.

У X100VI это картинка 4416×2944 с тем же полем зрения и тегом Orientation, что у RAF. Зоны хранятся в долях кадра,
поэтому подходят и к проявленному кадру полного размера, если его не обрезали.
"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Final

RAF_SUFFIX: Final = ".raf"
_MAGIC: Final = b"FUJIFILMCCD-RAW"
# Смещение и длина JPEG в заголовке RAF, два big-endian uint32.
_JPEG_FIELDS_AT: Final = 84
_HEADER_SIZE: Final = _JPEG_FIELDS_AT + 8


def is_raf(path: Path) -> bool:
    """RAF ли это по расширению."""
    return path.suffix.lower() == RAF_SUFFIX


def embedded_jpeg(path: Path) -> bytes:
    """Байты встроенного JPEG (с собственным EXIF, в том числе Orientation).

    Args:
        path: Файл RAF.

    Returns:
        JPEG целиком.

    Raises:
        OSError: Файл не RAF, оборван или без встроенного JPEG.
    """
    with path.open("rb") as fh:
        header = fh.read(_HEADER_SIZE)
        if len(header) < _HEADER_SIZE or not header.startswith(_MAGIC):
            raise OSError(f"не похоже на Fujifilm RAF: {path}")
        offset, length = struct.unpack_from(">II", header, _JPEG_FIELDS_AT)
        fh.seek(offset)
        data = fh.read(length)
    if len(data) != length or not data.startswith(b"\xff\xd8"):
        raise OSError(f"встроенный JPEG не читается: {path}")
    return data
