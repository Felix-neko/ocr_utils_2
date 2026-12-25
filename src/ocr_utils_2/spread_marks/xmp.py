"""XMP-сайдкары отметок разворота: запись, чтение, проверка хеша кадра.

Отметка лежит в пространстве имён ``ocrspread`` рядом с кадром (``IMG_0001.xmp`` или ``IMG_0001.jpg.xmp``).
Чтобы отметку было видно в просмотрщиках (XnView, digiKam), она дублируется ключевыми словами в ``dc:subject``
и ``lr:hierarchicalSubject``. В сайдкаре хранится SHA-256 кадра: если кадр заменили, отметка считается
устаревшей и не применяется. Чужие поля и ключевые слова существующего сайдкара при записи сохраняются.
Состав и типы полей задаёт модель ``SpreadSidecar`` (``marks.py``); здесь только перевод в XML и обратно.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import io
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from ocr_utils_2._sidecar import (
    FRAME_SUFFIXES,
    atomic_write,
    basename_is_ambiguous,
    glob_escape,
    wrap_xpacket,
)
from ocr_utils_2.spread_marks.marks import (
    HIERARCHY_ROOT,
    KEYWORD_PREFIX,
    SCHEMA_VERSION,
    Ignore,
    Page,
    SpreadMark,
    SpreadSidecar,
    file_sha256,
    xmp_property_names,
)

# Общие помощники живут в ``_sidecar``; здесь они реэкспортируются для прежних импортов.
__all__ = ["FRAME_SUFFIXES", "basename_is_ambiguous", "glob_escape"]

NS_X = "adobe:ns:meta/"
NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_DC = "http://purl.org/dc/elements/1.1/"
NS_LR = "http://ns.adobe.com/lightroom/1.0/"
# Своё пространство имён: URN проекта, без чужих доменов. Конечный «/» — обычай XMP.
NS_SPREAD = "urn:ocr-utils-2:spread:1/"

_KNOWN_PREFIXES = {"x": NS_X, "rdf": NS_RDF, "dc": NS_DC, "lr": NS_LR, "ocrspread": NS_SPREAD}
# Автоматические префиксы ElementTree (ns0, ns1): их не регистрируем, чтобы не плодить мусорных имён.
_AUTO_PREFIX = re.compile(r"ns\d+")

# Поля отметки (локальные имена в ocrspread) — из модели SpreadSidecar.
_FIELDS = tuple(xmp_property_names())


class SidecarStyle(StrEnum):
    """Как называть сайдкар."""

    BASENAME = "basename"  # IMG_0001.xmp — соглашение Adobe, его читает XnView
    FULLNAME = "fullname"  # IMG_0001.jpg.xmp — соглашение digiKam и darktable


class MarkState(StrEnum):
    """Состояние отметки кадра."""

    OK = "ok"  # отметка есть и относится к этим байтам кадра
    MISSING = "missing"  # отметки нет: обе страницы, резать
    STALE = "stale"  # хеш не совпал: кадр заменили после отметки
    FOREIGN = "foreign"  # сайдкар есть, но отметки ocrspread в нём нет или она от другого файла
    INVALID = "invalid"  # сайдкар не разбирается или отметка противоречива


class SidecarError(RuntimeError):
    """Сайдкар нельзя прочитать или записать."""


class StaleMarkError(SidecarError):
    """Отметка относится к другим байтам кадра."""


@dataclass(frozen=True)
class MarkReading:
    """Результат чтения отметки кадра.

    Attributes:
        state: Состояние отметки.
        sidecar: Путь найденного сайдкара (``None`` — сайдкара нет).
        mark: Отметка (при ``ok`` и ``stale``).
        stored_sha256: Хеш кадра, записанный в сайдкаре.
        actual_sha256: Хеш кадра сейчас (считается, только если есть отметка).
        error: Текст ошибки при ``invalid``.
    """

    state: MarkState
    sidecar: Path | None = None
    mark: SpreadMark | None = None
    stored_sha256: str = ""
    actual_sha256: str = ""
    error: str = ""


def _q(ns: str, name: str) -> str:
    """Полное имя элемента или атрибута для ElementTree."""
    return f"{{{ns}}}{name}"


def sidecar_candidates(image: Path) -> list[Path]:
    """Возможные пути сайдкара кадра в порядке поиска.

    Args:
        image: Путь кадра.

    Returns:
        ``[IMG_0001.jpg.xmp, IMG_0001.xmp]`` — сначала однозначное имя.
    """
    return [image.with_name(image.name + ".xmp"), image.with_suffix(".xmp")]


def sidecar_path(image: Path, style: SidecarStyle = SidecarStyle.BASENAME) -> Path:
    """Путь, по которому писать сайдкар кадра.

    Уже существующий сайдкар кадра используется как есть, чтобы не завести второй. Имя ``IMG_0001.xmp`` при
    неоднозначности (рядом ``IMG_0001.tif``) заменяется на ``IMG_0001.jpg.xmp``.

    Args:
        image: Путь кадра.
        style: Предпочтительное имя для нового сайдкара.

    Returns:
        Путь сайдкара.
    """
    for candidate in sidecar_candidates(image):
        if candidate.is_file() and _sidecar_belongs(candidate, image):
            return candidate
    fullname, basename = sidecar_candidates(image)
    if style == SidecarStyle.FULLNAME or basename_is_ambiguous(image):
        return fullname
    return basename


def _sidecar_belongs(sidecar: Path, image: Path) -> bool:
    """Относится ли сайдкар к кадру: имя ``IMG.jpg.xmp`` однозначно, ``IMG.xmp`` — если нет чужого SourceFile."""
    if sidecar.name == image.name + ".xmp":
        return True
    try:
        root = _parse(sidecar.read_bytes())
    except SidecarError:
        return True  # испорченный сайдкар по имени — наш; пусть его покажет чтение
    source = _fields(root).get("SourceFile", "")
    return source in ("", image.name)


def _register_namespaces(data: bytes) -> None:
    """Регистрирует префиксы из файла, чтобы при записи сохранились чужие имена (``xmp:``, ``photoshop:``).

    Реестр префиксов ElementTree глобален для процесса; это граница ввода-вывода, и префиксы — только косметика.
    """
    for _event, (prefix, uri) in ET.iterparse(io.BytesIO(data), events=("start-ns",)):
        if prefix and not _AUTO_PREFIX.fullmatch(prefix) and prefix not in _KNOWN_PREFIXES:
            ET.register_namespace(prefix, uri)
    for prefix, uri in _KNOWN_PREFIXES.items():
        ET.register_namespace(prefix, uri)


def _parse(data: bytes) -> ET.Element:
    """Разбирает XMP и возвращает корень (``x:xmpmeta``, иногда сразу ``rdf:RDF``)."""
    try:
        _register_namespaces(data)
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise SidecarError(f"Сайдкар не разбирается как XML: {exc}") from exc


def _rdf(root: ET.Element) -> ET.Element:
    """Элемент ``rdf:RDF`` документа."""
    if root.tag == _q(NS_RDF, "RDF"):
        return root
    rdf = root.find(_q(NS_RDF, "RDF"))
    if rdf is None:
        raise SidecarError("Сайдкар без rdf:RDF")
    return rdf


def _fields(root: ET.Element) -> dict[str, str]:
    """Поля ocrspread из всех rdf:Description — и атрибутами, и элементами (так их переписывает exiftool)."""
    found: dict[str, str] = {}
    for desc in _rdf(root).findall(_q(NS_RDF, "Description")):
        for name in _FIELDS:
            attr = desc.get(_q(NS_SPREAD, name))
            if attr is not None:
                found[name] = attr
            elem = desc.find(_q(NS_SPREAD, name))
            if elem is not None:
                found[name] = (elem.text or "").strip()
    return found


def _sidecar_from_fields(fields: dict[str, str]) -> SpreadSidecar:
    """Отметка из полей сайдкара; ``ValueError`` (``ValidationError``) при противоречии или неизвестном коде."""
    return SpreadSidecar.model_validate(fields)


def read_mark(image: Path, verify_hash: bool = True) -> MarkReading:
    """Читает отметку кадра и сверяет хеш.

    Args:
        image: Путь кадра.
        verify_hash: Сверять ли SHA-256 кадра с записанным (чтение всего файла).

    Returns:
        ``MarkReading``. Без сайдкара — ``missing``; при несовпадении хеша — ``stale`` с отметкой внутри.
    """
    for sidecar in sidecar_candidates(image):
        if not sidecar.is_file():
            continue
        try:
            root = _parse(sidecar.read_bytes())
            fields = _fields(root)
        except SidecarError as exc:
            return MarkReading(MarkState.INVALID, sidecar, error=str(exc))
        if not fields.get("SourceSHA256"):
            if sidecar.name == image.name + ".xmp":
                return MarkReading(MarkState.FOREIGN, sidecar)
            continue
        if fields.get("SourceFile", image.name) != image.name:
            continue  # IMG_0001.xmp от соседнего IMG_0001.tif
        try:
            record = _sidecar_from_fields(fields)
        except ValueError as exc:
            return MarkReading(MarkState.INVALID, sidecar, error=str(exc), stored_sha256=fields["SourceSHA256"])
        mark = record.mark()
        stored = record.source_sha256
        if not verify_hash:
            return MarkReading(MarkState.OK, sidecar, mark, stored)
        actual = file_sha256(image)
        state = MarkState.OK if actual == stored else MarkState.STALE
        return MarkReading(state, sidecar, mark, stored, actual)
    foreign = next((p for p in sidecar_candidates(image) if p.is_file()), None)
    return MarkReading(MarkState.FOREIGN if foreign else MarkState.MISSING, foreign)


def pages_to_process(image: Path, strict: bool = True) -> list[Page]:
    """Какие страницы кадра брать в работу по отметке.

    Args:
        image: Путь кадра.
        strict: При устаревшей или испорченной отметке выбросить исключение. Иначе — вести себя, как без
            отметки (обе страницы).

    Returns:
        ``["left", "right"]`` без отметки, ``["left"]`` / ``["right"]``, ``["whole"]`` или ``[]`` для перенесённого.

    Raises:
        StaleMarkError: Кадр заменили после отметки (только при ``strict``).
        SidecarError: Сайдкар не разбирается или отметка противоречива (только при ``strict``).
    """
    reading = read_mark(image)
    if reading.state == MarkState.OK and reading.mark is not None:
        return reading.mark.pages()
    if strict and reading.state == MarkState.STALE:
        raise StaleMarkError(f"{reading.sidecar}: отметка от другого содержимого кадра {image.name}")
    if strict and reading.state == MarkState.INVALID:
        raise SidecarError(f"{reading.sidecar}: {reading.error}")
    return ["left", "right"]


def _verified_mark(image: Path) -> SpreadMark | None:
    reading = read_mark(image)
    if reading.state == MarkState.STALE:
        raise StaleMarkError(f"{image}: устаревшая отметка")
    if reading.state == MarkState.INVALID:
        raise SidecarError(f"{image}: {reading.error}")
    return reading.mark


def frames_to_join(image: Path) -> tuple[Path, Path] | None:
    """Возвращает источники левой и правой страниц общего разворота в порядке чтения.

    Вызывается для любого кадра пары. Обычная пара с поднятым листом без JoinPair
    обрабатывается постранично и даёт ``None``. Номера файлов могут идти с пропусками.

    Raises:
        StaleMarkError: Изменился один из снимков.
        SidecarError: Отметка повреждена, нет взаимной ссылки или выбраны одинаковые стороны.
    """
    mark = _verified_mark(image)
    if mark is None or not mark.join_pair:
        return None

    other = image.with_name(mark.pair)
    if not other.is_file():
        raise SidecarError(f"{image}: нет парного кадра {other.name}")
    if not mark.joins_with(image.name, _verified_mark(other)):
        raise SidecarError(f"{image} и {other}: несогласованные отметки JoinPair")
    return (image, other) if mark.ignore == Ignore.RIGHT else (other, image)


def _empty_document() -> ET.Element:
    """Пустой XMP: x:xmpmeta / rdf:RDF / rdf:Description."""
    root = ET.Element(_q(NS_X, "xmpmeta"), {_q(NS_X, "xmptk"): "ocr_utils_2 spread_marks"})
    rdf = ET.SubElement(root, _q(NS_RDF, "RDF"))
    ET.SubElement(rdf, _q(NS_RDF, "Description"), {_q(NS_RDF, "about"): ""})
    return root


def _strip_own(rdf: ET.Element) -> None:
    """Убирает свои поля и ключевые слова, чужое не трогает."""
    for desc in rdf.findall(_q(NS_RDF, "Description")):
        for key in [k for k in desc.attrib if k.startswith(f"{{{NS_SPREAD}}}")]:
            del desc.attrib[key]
        for elem in [e for e in desc if e.tag.startswith(f"{{{NS_SPREAD}}}")]:
            desc.remove(elem)
        for tag, own in ((_q(NS_DC, "subject"), KEYWORD_PREFIX), (_q(NS_LR, "hierarchicalSubject"), HIERARCHY_ROOT)):
            for prop in desc.findall(tag):
                for bag in list(prop):
                    for li in [li for li in bag if (li.text or "").startswith(own)]:
                        bag.remove(li)
                    if len(bag) == 0:
                        prop.remove(bag)
                if len(prop) == 0:
                    desc.remove(prop)
    # exiftool раскладывает пространства имён по отдельным rdf:Description; опустевшие убираем, одно оставляем.
    descriptions = rdf.findall(_q(NS_RDF, "Description"))
    for desc in descriptions[1:]:
        if len(desc) == 0 and all(k == _q(NS_RDF, "about") for k in desc.attrib):
            rdf.remove(desc)


def _add_keywords(desc: ET.Element, tag: str, words: list[str]) -> None:
    """Добавляет слова в rdf:Bag свойства ``tag`` (создаёт его при отсутствии)."""
    prop = desc.find(tag)
    if prop is None:
        prop = ET.SubElement(desc, tag)
    bag = prop.find(_q(NS_RDF, "Bag"))
    if bag is None:
        bag = ET.SubElement(prop, _q(NS_RDF, "Bag"))
    for word in words:
        ET.SubElement(bag, _q(NS_RDF, "li")).text = word


def _is_empty(rdf: ET.Element) -> bool:
    """Остались ли в документе только пустые rdf:Description."""
    for desc in rdf.findall(_q(NS_RDF, "Description")):
        extra = [k for k in desc.attrib if k != _q(NS_RDF, "about")]
        if extra or len(desc):
            return False
    return True


def _serialize(root: ET.Element) -> bytes:
    """XMP-пакет в UTF-8 с обёрткой xpacket."""
    ET.indent(root, space=" ")
    body = ET.tostring(root, encoding="unicode")
    return wrap_xpacket(body)


def render_mark(image_name: str, sha256: str, size: int, mark: SpreadMark, existing: bytes | None = None) -> bytes:
    """Готовит содержимое сайдкара с отметкой, сохраняя чужое из ``existing``.

    Args:
        image_name: Имя файла кадра.
        sha256: SHA-256 кадра.
        size: Размер кадра, байт.
        mark: Отметка.
        existing: Прежнее содержимое сайдкара или ``None``.

    Returns:
        Байты XMP-пакета.
    """
    root = _parse(existing) if existing else _empty_document()
    if not existing:
        for prefix, uri in _KNOWN_PREFIXES.items():
            ET.register_namespace(prefix, uri)
    rdf = _rdf(root)
    _strip_own(rdf)
    desc = rdf.find(_q(NS_RDF, "Description"))
    if desc is None:
        desc = ET.SubElement(rdf, _q(NS_RDF, "Description"), {_q(NS_RDF, "about"): ""})
    record = SpreadSidecar(
        schema_version=SCHEMA_VERSION,
        source_file=image_name,
        source_sha256=sha256,
        source_size=size,
        **mark.model_dump(),
    )
    for name, value in record.xmp_properties().items():
        desc.set(_q(NS_SPREAD, name), value)
    flat, tree = mark.keywords()
    _add_keywords(desc, _q(NS_DC, "subject"), flat)
    _add_keywords(desc, _q(NS_LR, "hierarchicalSubject"), tree)
    return _serialize(root)


def write_mark(
    image: Path,
    mark: SpreadMark,
    style: SidecarStyle = SidecarStyle.BASENAME,
    sha256: str | None = None,
) -> Path:
    """Записывает отметку в сайдкар кадра (атомарно, с сохранением чужих полей).

    Args:
        image: Путь кадра.
        mark: Отметка.
        style: Имя нового сайдкара.
        sha256: Уже посчитанный SHA-256 кадра (иначе считается).

    Returns:
        Путь записанного сайдкара.
    """
    path = sidecar_path(image, style)
    existing = path.read_bytes() if path.is_file() else None
    digest = sha256 or file_sha256(image)
    atomic_write(path, render_mark(image.name, digest, image.stat().st_size, mark, existing))
    return path


def clear_mark(image: Path) -> Path | None:
    """Убирает отметку ocrspread из сайдкара кадра; пустой после этого сайдкар удаляется.

    Args:
        image: Путь кадра.

    Returns:
        Путь сайдкара, если он был, иначе ``None``.
    """
    reading = read_mark(image, verify_hash=False)
    if reading.sidecar is None or reading.state == MarkState.FOREIGN:
        return None
    root = _parse(reading.sidecar.read_bytes())
    rdf = _rdf(root)
    _strip_own(rdf)
    if _is_empty(rdf):
        reading.sidecar.unlink()
    else:
        atomic_write(reading.sidecar, _serialize(root))
    return reading.sidecar
