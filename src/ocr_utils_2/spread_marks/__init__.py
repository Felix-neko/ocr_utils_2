"""Отметки разворотов в XMP-сайдкарах: какие страницы кадра брать в работу и какие кадры убраны.

Чтение отметок (``read_mark``, ``pages_to_process``) требует только ``pydantic``. Детектор кандидатов
и листы для отсмотра требуют extra ``review``.
"""

from ocr_utils_2.spread_marks.marks import (
    Action,
    DecisionRow,
    Ignore,
    Layout,
    MarkKeywords,
    Reason,
    SpreadMark,
    SpreadSidecar,
    keyword_vocabulary,
    schema_document,
)
from ocr_utils_2.spread_marks.xmp import (
    MarkReading,
    MarkState,
    SidecarError,
    StaleMarkError,
    frames_to_join,
    pages_to_process,
    read_mark,
)

__all__ = [
    "Action",
    "DecisionRow",
    "Ignore",
    "Layout",
    "MarkKeywords",
    "MarkReading",
    "MarkState",
    "Reason",
    "SidecarError",
    "SpreadMark",
    "SpreadSidecar",
    "StaleMarkError",
    "frames_to_join",
    "keyword_vocabulary",
    "pages_to_process",
    "read_mark",
    "schema_document",
]
