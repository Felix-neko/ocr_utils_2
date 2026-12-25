"""Формальная схема разметки библиотечных помет (pydantic): вид, режим, контур, сайдкар, строки ``marks.csv``.

Помета — штамп, шифр, номер, подпись или карандаш библиотекаря. Агент обводит её контуром с запасом, а печатный текст
внутри контура — строкой ``keep``. Точные куски закраса (``Pieces``) считает ``refine`` и хранит сайдкар: тому, кто
закрашивает, исходные контуры не нужны.

Координаты — доли кадра 0…1 в **отображаемой** ориентации (EXIF Orientation учтён): ``x`` вправо, ``y`` вниз.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from ocr_utils_2.baseline_exclusions.model import (
    MIN_AREA,
    RegionsError,
    format_points,
    parse_points,
    polygon_area,
    reject_session_id,
    self_intersection,
)

SCHEMA_VERSION: Final = 1
KEEP_KIND: Final = "keep"
NONE_KIND: Final = "none"
KEYWORD_PREFIX: Final = "library:"
HIERARCHY_ROOT: Final = "library"

Ring = list[tuple[float, float]]


class MarkKind(StrEnum):
    """Что за помета."""

    LIBRARY_STAMP = "library_stamp"  # штамп с названием библиотеки
    SHELFMARK = "shelfmark"  # шифр: «П22/3055», с рамкой или без
    INVENTORY_NUMBER = "inventory_number"  # инвентарный номер, год и номер выпуска от руки
    SIGNATURE = "signature"  # подпись, инициалы, росчерк
    SERVICE_STAMP = "service_stamp"  # «Контрольный экземпляр», «Вторично», «Не обрезать»
    OFFSET = "offset"  # зеркальный отпечаток на соседней странице, просвет с оборота
    PENCIL = "pencil"  # карандаш на обложках и форзацах
    OTHER = "other"


class MaskMode(StrEnum):
    """Как из контура получается маска."""

    INK = "ink"  # по краске внутри контура
    FAINT = "faint"  # по краске, порог чуткий: бледный отпечаток, карандаш
    SOLID = "solid"  # контур целиком; у ``keep`` — внутри не трогать ничего


def _check_ring(value: Ring) -> Ring:
    outside = [p for p in value if not (0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0)]
    if outside:
        raise ValueError(f"точки вне кадра (доли 0…1): {outside[:3]}")
    crossing = self_intersection(value)
    if crossing is not None:
        raise ValueError(f"контур самопересекается: рёбра {crossing[0]} и {crossing[1]}")
    if polygon_area(value) < MIN_AREA:
        raise ValueError("контур нулевой площади")
    return value


class Mark(BaseModel):
    """Контур пометы (или ``keep`` — печати внутри неё).

    Attributes:
        kind: Вид пометы; ``None`` у ``keep``.
        mode: Режим маски.
        points: Вершины в долях кадра, без повтора первой.
        comment: Что обведено.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: MarkKind | None
    mode: MaskMode = MaskMode.INK
    points: Ring = Field(min_length=3)
    comment: str = Field(min_length=1)

    _no_session = field_validator("comment")(reject_session_id)
    _ring = field_validator("points")(_check_ring)

    @model_validator(mode="after")
    def _keep_mode(self) -> Mark:
        if self.kind is None and self.mode == MaskMode.FAINT:
            raise ValueError("режим keep — только ink или solid")
        return self


class MarksSidecar(BaseModel):
    """Поля сайдкара ``*.library_marks.xmp``; псевдонимы — имена свойств XMP (``ocrlm``).

    ``pieces`` — готовые куски закраса: у каждого первый контур внешний, остальные — дырки.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_version: int = Field(SCHEMA_VERSION, alias="SchemaVersion")
    source_file: str = Field(min_length=1, alias="SourceFile")
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", alias="SourceSHA256")
    source_size: int = Field(ge=0, alias="SourceSize")
    image_width: int = Field(gt=0, alias="ImageWidth")
    image_height: int = Field(gt=0, alias="ImageHeight")
    decider: str = Field("", alias="Decider")
    decided_at: str = Field("", alias="DecidedAt")
    markup_comment: str = Field("", alias="MarkupComment")
    marks: list[Mark] = Field(min_length=1, alias="Marks")
    keeps: list[Mark] = Field(default_factory=list, alias="Keeps")
    pieces: list[list[Ring]] = Field(min_length=1, alias="Pieces")

    _no_session = field_validator("decider", "markup_comment")(reject_session_id)

    @field_validator("marks", "keeps")
    @classmethod
    def _check_kinds(cls, value: list[Mark], info: ValidationInfo) -> list[Mark]:
        want_keep = info.field_name == "keeps"
        if any((mark.kind is None) != want_keep for mark in value):
            raise ValueError("пометы и keep перепутаны")
        return value

    def scalar_properties(self) -> dict[str, str]:
        """Скалярные свойства XMP строками."""
        return {k: str(v) for k, v in self.model_dump(by_alias=True, exclude={"marks", "keeps", "pieces"}).items()}

    def keywords(self) -> tuple[list[str], list[str]]:
        """Ключевые слова ``dc:subject`` и ``lr:hierarchicalSubject`` (виды помет без повторов)."""
        kinds = list(dict.fromkeys(m.kind.value for m in self.marks if m.kind is not None))
        flat = [f"{KEYWORD_PREFIX}mark", *(f"{KEYWORD_PREFIX}kind:{k.replace('_', '-')}" for k in kinds)]
        return flat, [f"{HIERARCHY_ROOT}|mark", *(f"{HIERARCHY_ROOT}|kind|{k}" for k in kinds)]


SCALARS: Final = tuple(
    str(f.alias) for name, f in MarksSidecar.model_fields.items() if name not in ("marks", "keeps", "pieces")
)


class MarkRow(BaseModel):
    """Строка ``marks.csv``: помета, ``keep`` или отметка «ничего нет» (``none``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    kind: str
    mode: str = ""
    points: str = ""
    comment: str = ""
    decider: str = ""

    _no_session = field_validator("comment", "decider")(reject_session_id)

    @model_validator(mode="after")
    def _check(self) -> MarkRow:
        allowed = [k.value for k in MarkKind] + [KEEP_KIND, NONE_KIND]
        if self.kind not in allowed:
            raise ValueError(f"вид «{self.kind}» не из {allowed}")
        if self.kind == NONE_KIND:
            if self.points.strip():
                raise ValueError("в строке kind=none не бывает точек")
            return self
        if not self.comment.strip():
            raise ValueError("контуру нужен комментарий: что обведено")
        self.mark()
        return self

    def mark(self) -> Mark:
        """Контур строки.

        Raises:
            RegionsError: Строка ``none`` или неверные поля.
        """
        if self.kind == NONE_KIND:
            raise RegionsError("строка kind=none без контура")
        try:
            return Mark(
                kind=None if self.kind == KEEP_KIND else MarkKind(self.kind),
                mode=MaskMode(self.mode.strip() or MaskMode.INK),
                points=parse_points(self.points),
                comment=self.comment.strip(),
            )
        except ValueError as exc:
            raise RegionsError(str(exc)) from exc


MARK_FIELDS: Final = list(MarkRow.model_fields)


def format_piece(piece: list[Ring]) -> str:
    """Кусок строкой: контуры через `` | ``, первый внешний."""
    return " | ".join(format_points(ring) for ring in piece)


def parse_piece(text: str) -> list[Ring]:
    """Разбирает строку ``format_piece``."""
    return [parse_points(ring) for ring in text.split("|")]


def schema() -> dict[str, Any]:
    """Машиночитаемая схема: строка таблицы, сайдкар, виды и режимы."""
    return {
        "mark_row": MarkRow.model_json_schema(),
        "sidecar": MarksSidecar.model_json_schema(by_alias=True),
        "columns": MARK_FIELDS,
        "kinds": [k.value for k in MarkKind] + [KEEP_KIND, NONE_KIND],
        "modes": [m.value for m in MaskMode],
        "pieces": "контуры куска через « | »: первый внешний, остальные — дырки; точки — доли кадра 0…1",
    }
