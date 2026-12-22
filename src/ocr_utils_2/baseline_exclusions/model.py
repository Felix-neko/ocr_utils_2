"""Формальная схема запретных зон (pydantic): вид зоны, полигон, сайдкар, строки таблиц агентов.

Запретная зона — полигон на кадре разворота, где нельзя брать опорные линии для распрямления по контенту:
нарочно наклонный или волнистый заголовок, скошенная полоса, кривая граница заливки, скруглённый угол рамки, круг.

Единственный источник правды о формате:

- ``RegionKind`` — вид зоны; ``Region`` — полигон в долях кадра с комментарием;
- ``ExclusionSidecar`` — всё, что лежит в ``IMG_0001.baseline_exclusions.xmp``;
- ``SuspectRow`` — строка ``suspects.csv`` (триаж по контактным листам);
- ``RegionRow`` — строка ``regions.csv`` (полигоны субагента, точки в долях кадра 0.000…1.000).

Координаты — в **отображаемой** ориентации кадра (EXIF Orientation учтён): ``x`` вправо, ``y`` вниз.
``python -m ocr_utils_2.baseline_exclusions schema`` печатает JSON Schema этих моделей.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
import re
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION: Final = 1
# Знаков после запятой у координат в таблицах и на сетке для агентов: 0.001 кадра 5600 px — 5–6 px.
AGENT_DIGITS: Final = 3
# Знаков после запятой у долей в сайдкаре: 1e-5 кадра 5600 px — пятая часть пикселя.
FRACTION_DIGITS: Final = 5
# Минимальная площадь полигона, доля кадра: меньше — опечатка в точках.
MIN_AREA: Final = 1e-6

KEYWORD_PREFIX: Final = "baseline:"
HIERARCHY_ROOT: Final = "baseline"


# Идентификаторы и ссылки на сессии ИИ-агентов: в разметку они попадать не должны.
_SESSION_ID: Final = re.compile(
    r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b|\bsession[_-]?(?:id\b|[0-9a-z]{8,})|claude\.ai/",
    re.IGNORECASE,
)


def reject_session_id(value: str) -> str:
    """Возвращает текст как есть; ``ValueError``, если в нём идентификатор сессии или ссылка на неё."""
    if _SESSION_ID.search(value):
        raise ValueError("идентификаторы и ссылки на сессии в разметку писать нельзя")
    return value


class RegionKind(StrEnum):
    """Что обведено."""

    SLANTED_TEXT = "slanted_text"  # нарочно наклонный заголовок или плашка с ним
    CURVED_TEXT = "curved_text"  # текст по дуге или волне
    SLANTED_LINE = "slanted_line"  # скошенная линия, полоса, скошенный угол рамки
    CURVED_LINE = "curved_line"  # кривая линия, круг, скруглённый угол рамки
    FILL_EDGE = "fill_edge"  # кривая или наклонная граница заливки (без линии)
    LOGO = "logo"  # мелкий логотип с косыми штрихами (размечается по решению пользователя)
    OTHER = "other"


class SuspectReason(StrEnum):
    """Почему кадр отобран триажем."""

    HAZARD = "hazard"  # есть что размечать
    LOGO_ONLY = "logo_only"  # только мелкий логотип с косыми штрихами


# Вид строки ``regions.csv`` «на кадре ничего не подтвердилось».
NONE_KIND: Final = "none"


class RegionsError(ValueError):
    """Противоречивая или неверная разметка."""


def _segments_cross(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]
) -> bool:
    """Пересекаются ли отрезки ``ab`` и ``cd`` во внутренних точках (касание концами не в счёт)."""

    def orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1, d2 = orient(c, d, a), orient(c, d, b)
    d3, d4 = orient(a, b, c), orient(a, b, d)
    return d1 * d2 < 0 and d3 * d4 < 0


def polygon_area(points: list[tuple[float, float]]) -> float:
    """Площадь многоугольника по формуле шнурков (в квадрате единиц точек).

    Args:
        points: Вершины по порядку обхода.

    Returns:
        Неотрицательная площадь.
    """
    total = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1], strict=True):
        total += x0 * y1 - x1 * y0
    return abs(total) / 2


def self_intersection(points: list[tuple[float, float]]) -> tuple[int, int] | None:
    """Первая пара пересекающихся несоседних рёбер или ``None``.

    Args:
        points: Вершины по порядку обхода.

    Returns:
        Номера рёбер ``(i, j)``; ребро ``i`` идёт от вершины ``i`` к ``i + 1``.
    """
    n = len(points)
    edges = [(points[i], points[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # первое и последнее рёбра соседние
            if _segments_cross(*edges[i], *edges[j]):
                return i, j
    return None


class Region(BaseModel):
    """Один полигон запретной зоны.

    Attributes:
        kind: Вид зоны.
        points: Вершины в долях отображаемого кадра (0…1), по порядку обхода, без повтора первой.
        comment: Что обведено, коротко («кривая граница серой заливки сверху слева»).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: RegionKind
    points: list[tuple[float, float]] = Field(min_length=3)
    comment: str = Field(min_length=1)

    _no_session = field_validator("comment")(reject_session_id)

    @field_validator("points")
    @classmethod
    def _check_points(cls, value: list[tuple[float, float]]) -> list[tuple[float, float]]:
        outside = [p for p in value if not (0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0)]
        if outside:
            raise ValueError(f"точки вне кадра (доли 0…1): {outside[:3]}")
        # Сначала самопересечение: у «бантика» площади половинок взаимно гасятся.
        crossing = self_intersection(value)
        if crossing is not None:
            raise ValueError(f"полигон самопересекается: рёбра {crossing[0]} и {crossing[1]}")
        if polygon_area(value) < MIN_AREA:
            raise ValueError("полигон нулевой площади")
        return value

    def tags(self) -> tuple[str, str]:
        """Ключевые слова вида зоны: ``baseline:kind:curved-line`` и ``baseline|kind|curved_line``."""
        return f"{KEYWORD_PREFIX}kind:{self.kind.value.replace('_', '-')}", f"{HIERARCHY_ROOT}|kind|{self.kind.value}"


def format_points(points: list[tuple[float, float]], scale: float = 1.0, digits: int = FRACTION_DIGITS) -> str:
    """Точки строкой ``x,y x,y …``.

    Args:
        points: Точки в долях.
        scale: Множитель.
        digits: Знаков после запятой.

    Returns:
        Строка без лишних нулей.
    """
    parts = []
    for x, y in points:
        sx = f"{x * scale:.{digits}f}".rstrip("0").rstrip(".")
        sy = f"{y * scale:.{digits}f}".rstrip("0").rstrip(".")
        parts.append(f"{sx},{sy}")
    return " ".join(parts)


def parse_points(text: str, scale: float = 1.0) -> list[tuple[float, float]]:
    """Разбирает ``x,y x,y …`` (разделители — пробелы или ``;``) и делит на ``scale``.

    Args:
        text: Строка точек.
        scale: Делитель.

    Returns:
        Точки в долях.

    Raises:
        RegionsError: Точка не разбирается.
    """
    points: list[tuple[float, float]] = []
    for token in text.replace(";", " ").split():
        xs, sep, ys = token.partition(",")
        try:
            if not sep:
                raise ValueError(token)
            points.append((float(xs) / scale, float(ys) / scale))
        except ValueError as exc:
            raise RegionsError(f"точка «{token}» не в виде x,y") from exc
    return points


class ExclusionSidecar(BaseModel):
    """Поля сайдкара ``*.baseline_exclusions.xmp``; ``serialization_alias`` — имена свойств XMP (``ocrbx``).

    ``decided_at`` — когда размечали (не когда записали файл), ``markup_comment`` — какие модели применялись.
    Идентификаторы сессий не пишутся: поля с ними не проходят проверку.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_version: int = Field(SCHEMA_VERSION, serialization_alias="SchemaVersion", validation_alias="SchemaVersion")
    source_file: str = Field(min_length=1, serialization_alias="SourceFile", validation_alias="SourceFile")
    source_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$", serialization_alias="SourceSHA256", validation_alias="SourceSHA256"
    )
    source_size: int = Field(ge=0, serialization_alias="SourceSize", validation_alias="SourceSize")
    image_width: int = Field(gt=0, serialization_alias="ImageWidth", validation_alias="ImageWidth")
    image_height: int = Field(gt=0, serialization_alias="ImageHeight", validation_alias="ImageHeight")
    decider: str = Field("", serialization_alias="Decider", validation_alias="Decider")
    decided_at: str = Field("", serialization_alias="DecidedAt", validation_alias="DecidedAt")
    markup_comment: str = Field("", serialization_alias="MarkupComment", validation_alias="MarkupComment")
    regions: list[Region] = Field(min_length=1, serialization_alias="Regions", validation_alias="Regions")

    _no_session = field_validator("decider", "markup_comment")(reject_session_id)

    def scalar_properties(self) -> dict[str, str]:
        """Скалярные свойства XMP (всё, кроме ``Regions``) строками."""
        dumped = self.model_dump(by_alias=True, exclude={"regions"})
        return {name: str(value) for name, value in dumped.items()}

    def keywords(self) -> tuple[list[str], list[str]]:
        """Ключевые слова: ``dc:subject`` и ``lr:hierarchicalSubject`` (виды зон без повторов)."""
        flat = [f"{KEYWORD_PREFIX}exclusion"]
        tree = [f"{HIERARCHY_ROOT}|exclusion"]
        for region in self.regions:
            word, path = region.tags()
            if word not in flat:
                flat.append(word)
                tree.append(path)
        return flat, tree


def scalar_property_names() -> list[str]:
    """Имена скалярных свойств XMP сайдкара в порядке модели."""
    return [
        str(field.serialization_alias)
        for name, field in ExclusionSidecar.model_fields.items()
        if name != "regions" and field.serialization_alias
    ]


REGION_PROPERTIES: Final = ("Kind", "Points", "Comment")


class SuspectRow(BaseModel):
    """Строка ``suspects.csv``: кадр, отобранный триажем."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reason: SuspectReason
    note: str = ""


class RegionRow(BaseModel):
    """Строка ``regions.csv``: один полигон или отметка «ничего нет» (``kind=none``).

    ``points`` — в долях отображаемого кадра (0.000…1.000), ``x,y x,y …``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    kind: str
    points: str = ""
    comment: str = ""
    decider: str = ""

    _no_session = field_validator("comment", "decider")(reject_session_id)

    @field_validator("kind")
    @classmethod
    def _check_kind(cls, value: str) -> str:
        allowed = [k.value for k in RegionKind] + [NONE_KIND]
        if value not in allowed:
            raise ValueError(f"вид «{value}» не из {allowed}")
        return value

    @model_validator(mode="after")
    def _check_region(self) -> RegionRow:
        if self.kind == NONE_KIND:
            if self.points.strip():
                raise ValueError("в строке kind=none не бывает точек")
            return self
        if not self.comment.strip():
            raise ValueError("полигону нужен комментарий: что обведено")
        self.region()  # проверка точек
        return self

    def region(self) -> Region:
        """Полигон строки (точки переведены в доли).

        Raises:
            RegionsError: Строка ``kind=none`` или неверные точки.
        """
        if self.kind == NONE_KIND:
            raise RegionsError("строка kind=none без полигона")
        try:
            return Region(
                kind=RegionKind(self.kind),
                points=parse_points(self.points),
                comment=self.comment.strip(),
            )
        except ValueError as exc:  # ValidationError — тоже ValueError
            raise RegionsError(str(exc)) from exc


SUSPECT_FIELDS: Final = list(SuspectRow.model_fields)
REGION_FIELDS: Final = list(RegionRow.model_fields)


def schema() -> dict[str, Any]:
    """Машиночитаемая схема для агентов: модели, столбцы таблиц, виды зон, свойства XMP."""
    return {
        "suspect_row": SuspectRow.model_json_schema(),
        "region_row": RegionRow.model_json_schema(),
        "sidecar": ExclusionSidecar.model_json_schema(by_alias=True),
        "suspect_columns": SUSPECT_FIELDS,
        "region_columns": REGION_FIELDS,
        "region_kinds": [k.value for k in RegionKind],
        "none_kind": NONE_KIND,
        "suspect_reasons": [r.value for r in SuspectReason],
        "xmp_properties": scalar_property_names(),
        "region_properties": list(REGION_PROPERTIES),
        "coordinates": "points — доли отображаемого кадра 0.000…1.000 (x вправо, y вниз), как подписи сетки; "
        "в regions.csv — 3 знака после точки, в сайдкаре — 5",
    }
