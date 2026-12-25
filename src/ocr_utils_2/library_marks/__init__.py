"""Библиотечные штампы и надписи: контуры и точные куски закраса в сайдкарах ``*.library_marks.xmp``.

Чтение (``read_marks``, ``erase_pieces``) требует только ``pydantic``. Маска, картинки и запись — extra ``review``;
сеть LaMa запускается в отдельном окружении с torch.
"""

from ocr_utils_2.library_marks.model import Mark, MarkKind, MarkRow, MarksSidecar, MaskMode, schema
from ocr_utils_2.library_marks.xmp import MarksError, MarksReading, MarksState, erase_pieces, read_marks

__all__ = [
    "Mark",
    "MarkKind",
    "MarkRow",
    "MarksError",
    "MarksReading",
    "MarksSidecar",
    "MarksState",
    "MaskMode",
    "erase_pieces",
    "read_marks",
    "schema",
]
