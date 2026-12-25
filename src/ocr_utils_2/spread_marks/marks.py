"""Формальная схема отметок разворота (pydantic): поля XMP-сайдкара, теги для просмотрщиков, строка решений.

Отметка говорит, какие страницы разворота брать в работу: обе (по умолчанию, отметки нет), одну из них или весь
разворот одной страницей (таблица или схема через сгиб). Кадры, которые не нужны целиком, переносятся в
``.removed`` и получают отметку ``removed``.

Здесь единственный источник правды о формате:

- ``SpreadMark`` — решение по кадру; ``serialization_alias`` полей — имена свойств XMP в пространстве ``ocrspread``;
- ``SpreadSidecar`` — всё, что лежит в сайдкаре: отметка плюс имя, размер и SHA-256 кадра;
- ``MarkKeywords`` и ``keyword_vocabulary()`` — теги ``dc:subject`` и ``lr:hierarchicalSubject`` (их видит XnView);
- ``DecisionRow`` — строка ``decisions.csv``, которую пишет агент и читает ``apply``.

``python -m ocr_utils_2.spread_marks schema`` печатает JSON Schema этих моделей и словарь тегов.
Левая и правая страница считаются в отображаемой ориентации кадра (с учётом EXIF Orientation).
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from ocr_utils_2._sidecar import file_sha256

__all__ = ["file_sha256"]


class Layout(StrEnum):
    """Как резать разворот."""

    SPLIT = "split"  # две страницы
    WHOLE = "whole"  # не резать: разворот — одна страница


class Ignore(StrEnum):
    """Какую страницу разворота не брать в работу."""

    NONE = "none"
    LEFT = "left"
    RIGHT = "right"


class Reason(StrEnum):
    """Коды причин отметки и переноса в ``.removed``."""

    BINDING_COVER = "binding_cover"  # обложка подшивки (не журнала)
    BINDING_ENDPAPER = "binding_endpaper"  # форзац подшивки без страниц журнала
    REDUNDANT_CARD_SHOT = "redundant_card_shot"  # кадр с неотогнутой карточкой, парный кадр показывает всё
    OTHER_ISSUE_COVER = "other_issue_cover"  # обложка чужого выпуска
    OTHER_ISSUE_PAGE = "other_issue_page"  # страница чужого выпуска
    COVERED_BY_CARD = "covered_by_card"  # страница закрыта библиотечной карточкой
    LIFTED_PAGE = "lifted_page"  # страница поднята, чтобы снять соседнюю
    DUPLICATE = "duplicate"  # тот же разворот, ничего нового
    CROSS_SPREAD_TABLE = "cross_spread_table"  # таблица через сгиб
    CROSS_SPREAD_FIGURE = "cross_spread_figure"  # рисунок или схема через сгиб


class Action(StrEnum):
    """Что сделать с кадром (столбец ``action`` в ``decisions.csv``)."""

    REMOVE = "remove"  # перенести в .removed
    MARK = "mark"  # записать отметку
    CLEAR = "clear"  # снять свою отметку


# Причины, допустимые для переноса в .removed и для отметки «не брать страницу» / «не резать».
REMOVE_REASONS = frozenset(
    {
        Reason.BINDING_COVER,
        Reason.BINDING_ENDPAPER,
        Reason.REDUNDANT_CARD_SHOT,
        Reason.OTHER_ISSUE_COVER,
        Reason.OTHER_ISSUE_PAGE,
        Reason.DUPLICATE,
    }
)
IGNORE_REASONS = frozenset(
    {
        Reason.BINDING_ENDPAPER,
        Reason.OTHER_ISSUE_COVER,
        Reason.OTHER_ISSUE_PAGE,
        Reason.COVERED_BY_CARD,
        Reason.LIFTED_PAGE,
    }
)
WHOLE_REASONS = frozenset({Reason.CROSS_SPREAD_TABLE, Reason.CROSS_SPREAD_FIGURE})

# Страницы, которые этап OCR берёт из кадра.
Page = str
LEFT_PAGE, RIGHT_PAGE, WHOLE_PAGE = "left", "right", "whole"

# Префиксы своих ключевых слов в dc:subject и lr:hierarchicalSubject — по ним свои отличаются от чужих.
KEYWORD_PREFIX = "spread:"
HIERARCHY_ROOT = "spread"
# Версия схемы полей ocrspread в сайдкаре.
SCHEMA_VERSION: Final = "1"
SHA256_PATTERN = r"^[0-9a-f]{64}$"


class MarkError(ValueError):
    """Противоречивая отметка разворота."""


def _blank_to_none(value: Any) -> Any:
    """Пустая строка из CSV или XMP — «поле не задано»."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def check_mark(
    layout: Layout, ignore: Ignore, reason: Reason | None, removed: bool, *, join_pair: bool = False, pair: str = ""
) -> None:
    """Проверяет, что поля отметки не противоречат друг другу.

    Args:
        layout: Резать ли разворот.
        ignore: Какую страницу не брать.
        reason: Код причины.
        removed: Кадр переносится в ``.removed``.
        join_pair: Соединить две выбранные страницы перед распознаванием.
        pair: Имя второго кадра в папке выпуска.

    Raises:
        MarkError: Поля противоречат друг другу или причина не подходит к действию.
    """
    if join_pair:
        if removed or ignore == Ignore.NONE or reason not in (Reason.LIFTED_PAGE, Reason.COVERED_BY_CARD):
            raise MarkError("join_pair требует выбора одной страницы в паре снимков одного разворота")
        if not pair.strip() or pair in (".", "..") or "/" in pair or "\\" in pair:
            raise MarkError("join_pair требует имени парного кадра без пути в поле pair")
    if layout == Layout.WHOLE and ignore != Ignore.NONE:
        raise MarkError("Неразрезаемый разворот не может игнорировать одну страницу")
    if removed:
        if reason not in REMOVE_REASONS:
            raise MarkError(f"Причина переноса в .removed — из {sorted(REMOVE_REASONS)}; получено {reason}")
        return
    if layout == Layout.SPLIT and ignore == Ignore.NONE:
        raise MarkError("Пустая отметка: две страницы и разрезка — это поведение без отметки")
    allowed = WHOLE_REASONS if layout == Layout.WHOLE else IGNORE_REASONS
    if reason not in allowed:
        raise MarkError(f"Причина для layout={layout}, ignore={ignore} — из {sorted(allowed)}; получено {reason}")


class MarkKeywords(BaseModel):
    """Ключевые слова отметки для просмотрщиков (XnView, digiKam, Lightroom).

    Attributes:
        subject: Плоские теги ``dc:subject``: ``spread:ignore-left``, ``spread:no-split``,
            ``spread:removed:binding-cover``, ``spread:reason:lifted-page``.
        hierarchical: Иерархические теги ``lr:hierarchicalSubject`` через ``|``: ``spread|ignore|left``.
    """

    model_config = ConfigDict(frozen=True)

    subject: list[str] = Field(description="Теги dc:subject, префикс 'spread:'")
    hierarchical: list[str] = Field(description="Теги lr:hierarchicalSubject, корень 'spread|'")


class SpreadMark(BaseModel):
    """Решение по кадру. ``serialization_alias`` полей — имена свойств XMP (пространство ``ocrspread``).

    Attributes:
        layout: Резать ли разворот.
        ignore: Какую страницу не брать (только при ``layout == split``).
        reason: Код причины (``Reason``).
        pair: Имя парного кадра того же разворота, если решение принято по паре.
        join_pair: Соединить выбранные стороны обоих кадров в один разворот перед OCR.
        note: Пояснение для человека.
        decider: Кто решил: модель агента или ``user``.
        decided_at: Время решения, ISO 8601.
        removed: Кадр перенесён в ``.removed`` и в работу не идёт.
        removed_from: Папка выпуска, откуда кадр перенесён (абсолютный путь).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", validate_by_name=True, validate_by_alias=True)

    layout: Layout = Field(
        Layout.SPLIT,
        description="split — две страницы, whole — не резать",
        validation_alias=AliasChoices("layout", "Layout"),
        serialization_alias="Layout",
    )
    ignore: Ignore = Field(
        Ignore.NONE,
        description="Страница, которую не брать в работу",
        validation_alias=AliasChoices("ignore", "Ignore"),
        serialization_alias="Ignore",
    )
    reason: Reason | None = Field(
        None, description="Код причины", validation_alias=AliasChoices("reason", "Reason"), serialization_alias="Reason"
    )
    pair: str = Field(
        "",
        description="Имя парного кадра того же разворота",
        validation_alias=AliasChoices("pair", "PairFrame"),
        serialization_alias="PairFrame",
    )
    join_pair: bool = Field(
        False,
        description="Соединить выбранные стороны этого кадра и PairFrame в один разворот перед OCR",
        validation_alias=AliasChoices("join_pair", "JoinPair"),
        serialization_alias="JoinPair",
    )
    note: str = Field(
        "",
        description="Пояснение для человека",
        validation_alias=AliasChoices("note", "Note"),
        serialization_alias="Note",
    )
    decider: str = Field(
        "",
        description="Кто решил: модель агента или 'user'",
        validation_alias=AliasChoices("decider", "Decider"),
        serialization_alias="Decider",
    )
    decided_at: str = Field(
        "",
        description="Время решения, ISO 8601",
        validation_alias=AliasChoices("decided_at", "DecidedAt"),
        serialization_alias="DecidedAt",
    )
    removed: bool = Field(
        False,
        description="Кадр перенесён в .removed",
        validation_alias=AliasChoices("removed", "Removed"),
        serialization_alias="Removed",
    )
    removed_from: str = Field(
        "",
        description="Откуда перенесён кадр",
        validation_alias=AliasChoices("removed_from", "RemovedFrom"),
        serialization_alias="RemovedFrom",
    )

    @field_validator("layout", "ignore", mode="before")
    @classmethod
    def _default_blank(cls, value: Any, info: Any) -> Any:
        """Пустое значение — значение по умолчанию."""
        if _blank_to_none(value) is None:
            return Layout.SPLIT if info.field_name == "layout" else Ignore.NONE
        return value

    @field_validator("reason", mode="before")
    @classmethod
    def _blank_reason(cls, value: Any) -> Any:
        return _blank_to_none(value)

    @model_validator(mode="after")
    def _consistent(self) -> SpreadMark:
        check_mark(self.layout, self.ignore, self.reason, self.removed, join_pair=self.join_pair, pair=self.pair)
        return self

    def pages(self) -> list[Page]:
        """Страницы кадра, которые идут в работу.

        Returns:
            ``[]`` для перенесённого кадра, ``["whole"]`` для неразрезаемого разворота, иначе оставшиеся
            из ``["left", "right"]``.
        """
        if self.removed:
            return []
        if self.layout == Layout.WHOLE:
            return [WHOLE_PAGE]
        both = [LEFT_PAGE, RIGHT_PAGE]
        return [page for page in both if page != self.ignore.value]

    def joins_with(self, source_name: str, partner: SpreadMark | None) -> bool:
        """Проверяет ответную отметку кадра, указанного в ``pair``."""
        return (
            self.join_pair
            and partner is not None
            and partner.join_pair
            and partner.pair == source_name
            and partner.ignore != self.ignore
        )

    def tags(self) -> MarkKeywords:
        """Ключевые слова отметки для просмотрщиков.

        Returns:
            ``MarkKeywords``: тег действия и тег причины.
        """
        reason = self.reason.value if self.reason else ""
        if self.removed:
            flat = [f"{KEYWORD_PREFIX}removed:{reason.replace('_', '-')}"]
            tree = [f"{HIERARCHY_ROOT}|removed|{reason}"]
        elif self.layout == Layout.WHOLE:
            flat = [f"{KEYWORD_PREFIX}no-split"]
            tree = [f"{HIERARCHY_ROOT}|no-split"]
        else:
            flat = [f"{KEYWORD_PREFIX}ignore-{self.ignore.value}"]
            tree = [f"{HIERARCHY_ROOT}|ignore|{self.ignore.value}"]
        if reason:
            flat.append(f"{KEYWORD_PREFIX}reason:{reason.replace('_', '-')}")
            tree.append(f"{HIERARCHY_ROOT}|reason|{reason}")
        if self.join_pair:
            flat.append(f"{KEYWORD_PREFIX}join-pair")
            tree.append(f"{HIERARCHY_ROOT}|join-pair")
        return MarkKeywords(subject=flat, hierarchical=tree)

    def keywords(self) -> tuple[list[str], list[str]]:
        """Пара (``dc:subject``, ``lr:hierarchicalSubject``) — то же, что ``tags()``."""
        tags = self.tags()
        return tags.subject, tags.hierarchical


class SpreadSidecar(SpreadMark):
    """Содержимое полей ``ocrspread`` в XMP-сайдкаре: отметка плюс то, к каким байтам кадра она относится.

    Attributes:
        schema_version: Версия схемы полей.
        source_file: Имя файла кадра (без папки).
        source_sha256: SHA-256 байтов кадра; не совпал — отметка устарела.
        source_size: Размер кадра, байт.
    """

    schema_version: Literal["1"] = Field(
        SCHEMA_VERSION,
        description="Версия схемы полей ocrspread",
        validation_alias=AliasChoices("schema_version", "SchemaVersion"),
        serialization_alias="SchemaVersion",
    )
    source_file: str = Field(
        description="Имя файла кадра",
        min_length=1,
        validation_alias=AliasChoices("source_file", "SourceFile"),
        serialization_alias="SourceFile",
    )
    source_sha256: str = Field(
        description="SHA-256 байтов кадра (hex)",
        pattern=SHA256_PATTERN,
        validation_alias=AliasChoices("source_sha256", "SourceSHA256"),
        serialization_alias="SourceSHA256",
    )
    source_size: int = Field(
        description="Размер кадра, байт",
        ge=0,
        validation_alias=AliasChoices("source_size", "SourceSize"),
        serialization_alias="SourceSize",
    )

    @field_validator("source_sha256", mode="before")
    @classmethod
    def _lower_hash(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    def mark(self) -> SpreadMark:
        """Только отметка, без сведений о кадре."""
        return SpreadMark(**self.model_dump(include=set(SpreadMark.model_fields)))

    def xmp_properties(self) -> dict[str, str]:
        """Свойства ``ocrspread`` для записи: имя XMP → текст; пустые поля не пишутся."""
        values = self.model_dump(mode="json", by_alias=True)
        props: dict[str, str] = {}
        for name, value in values.items():
            if name == "JoinPair" and not value:
                continue
            if isinstance(value, bool):
                props[name] = "True" if value else "False"
            elif value not in (None, ""):
                props[name] = str(value)
        return props


def xmp_property_names() -> list[str]:
    """Имена всех свойств ``ocrspread`` в порядке схемы."""
    names: list[str] = []
    for name, info in SpreadSidecar.model_fields.items():
        names.append(info.serialization_alias or name)
    order = ["SchemaVersion", "SourceFile", "SourceSHA256", "SourceSize"]
    return order + [n for n in names if n not in order]


def keyword_vocabulary() -> MarkKeywords:
    """Все теги, которые может записать ``apply``: для фильтров в просмотрщике и для проверки сайдкаров."""
    flat: list[str] = []
    tree: list[str] = []
    for reason in sorted(REMOVE_REASONS):
        tags = SpreadMark(removed=True, reason=reason).tags()
        flat.append(tags.subject[0])
        tree.append(tags.hierarchical[0])
    for side in (Ignore.LEFT, Ignore.RIGHT):
        tags = SpreadMark(ignore=side, reason=Reason.LIFTED_PAGE).tags()
        flat.append(tags.subject[0])
        tree.append(tags.hierarchical[0])
    tags = SpreadMark(layout=Layout.WHOLE, reason=Reason.CROSS_SPREAD_TABLE).tags()
    flat.append(tags.subject[0])
    tree.append(tags.hierarchical[0])
    for reason in Reason:
        flat.append(f"{KEYWORD_PREFIX}reason:{reason.value.replace('_', '-')}")
        tree.append(f"{HIERARCHY_ROOT}|reason|{reason.value}")
    flat.append(f"{KEYWORD_PREFIX}join-pair")
    tree.append(f"{HIERARCHY_ROOT}|join-pair")
    return MarkKeywords(subject=flat, hierarchical=tree)


class DecisionRow(BaseModel):
    """Строка ``decisions.csv`` (UTF-8, заголовок — имена полей в этом порядке).

    Attributes:
        path: Абсолютный путь кадра.
        sha256: SHA-256 кадра на момент отсмотра (``detect`` пишет его в ``candidates.csv``/``frames.csv``).
        action: ``remove`` — в ``.removed``; ``mark`` — отметка; ``clear`` — снять свою отметку.
        layout: ``split`` (пусто) или ``whole`` («не резать»).
        ignore: ``none`` (пусто), ``left`` или ``right``.
        reason: Код причины; для ``clear`` пусто.
        pair: Имя парного кадра того же разворота.
        note: Пояснение для человека.
        decider: Кто решил (модель агента или ``user``); пусто — берётся из ``apply --decider``.
        join_pair: Соединить выбранные стороны пары перед OCR.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    path: Path = Field(description="Абсолютный путь кадра")
    sha256: str = Field(description="SHA-256 кадра на момент отсмотра", pattern=SHA256_PATTERN)
    action: Action = Field(description="remove | mark | clear")
    layout: Layout = Field(Layout.SPLIT, description="split (пусто) | whole")
    ignore: Ignore = Field(Ignore.NONE, description="none (пусто) | left | right")
    reason: Reason | None = Field(None, description="Код причины; для clear — пусто")
    pair: str = Field("", description="Имя парного кадра")
    note: str = Field("", description="Пояснение для человека")
    decider: str = Field("", description="Кто решил: модель агента или 'user'")
    join_pair: bool = Field(False, description="Соединить стороны из двух кадров перед OCR (пусто — нет)")

    @field_validator("join_pair", mode="before")
    @classmethod
    def _blank_join(cls, value: Any) -> Any:
        return False if _blank_to_none(value) is None else value

    @field_validator("sha256", mode="before")
    @classmethod
    def _lower_hash(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("layout", "ignore", mode="before")
    @classmethod
    def _default_blank(cls, value: Any, info: Any) -> Any:
        if _blank_to_none(value) is None:
            return Layout.SPLIT if info.field_name == "layout" else Ignore.NONE
        return value

    @field_validator("reason", mode="before")
    @classmethod
    def _blank_reason(cls, value: Any) -> Any:
        return _blank_to_none(value)

    @field_validator("path")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError(f"путь кадра должен быть абсолютным: {value}")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> DecisionRow:
        if self.action == Action.CLEAR:
            if self.join_pair:
                raise MarkError("clear и join_pair несовместимы")
            if self.reason is not None or self.layout != Layout.SPLIT or self.ignore != Ignore.NONE:
                raise MarkError("clear снимает отметку: layout, ignore и reason должны быть пустыми")
            return self
        check_mark(
            self.layout,
            self.ignore,
            self.reason,
            self.action == Action.REMOVE,
            join_pair=self.join_pair,
            pair=self.pair,
        )
        if self.join_pair and self.pair == self.path.name:
            raise MarkError("join_pair требует второго кадра")
        return self

    def to_mark(self, decider: str = "", decided_at: str = "") -> SpreadMark | None:
        """Отметка, которую запишет ``apply``; для ``clear`` — ``None``.

        Args:
            decider: Кто решил, если в строке пусто.
            decided_at: Время решения.
        """
        if self.action == Action.CLEAR:
            return None
        removed = self.action == Action.REMOVE
        return SpreadMark(
            layout=self.layout,
            ignore=self.ignore,
            reason=self.reason,
            pair=self.pair,
            join_pair=self.join_pair,
            note=self.note,
            decider=self.decider or decider,
            decided_at=decided_at,
            removed=removed,
            removed_from=str(self.path.parent) if removed else "",
        )


DECISION_FIELDS = tuple(DecisionRow.model_fields)


def schema_document() -> dict[str, Any]:
    """Формальное описание формата: JSON Schema строки решений и полей сайдкара, словарь тегов.

    Returns:
        Словарь для ``json.dumps``.
    """
    return {
        "decision_row": DecisionRow.model_json_schema(),
        "decision_columns": list(DECISION_FIELDS),
        "sidecar": {
            "namespace": "urn:ocr-utils-2:spread:1/",
            "prefix": "ocrspread",
            "properties": xmp_property_names(),
            "schema": SpreadSidecar.model_json_schema(by_alias=True, mode="serialization"),
        },
        "keywords": keyword_vocabulary().model_dump(),
        "reasons": {
            "remove": sorted(r.value for r in REMOVE_REASONS),
            "ignore": sorted(r.value for r in IGNORE_REASONS),
            "whole": sorted(r.value for r in WHOLE_REASONS),
        },
    }
