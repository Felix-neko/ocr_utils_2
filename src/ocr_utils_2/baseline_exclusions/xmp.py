"""Сайдкар запретных зон ``IMG_0001.baseline_exclusions.xmp``: запись, чтение, сверка хеша кадра.

Файл целиком наш: при записи он собирается заново, чужих полей в нём не бывает. Читатель принимает и вид, в который
файл переписывает exiftool (скалярные свойства элементами, ``rdf:li`` с вложенным ``rdf:Description``).
Зависимости — только stdlib и pydantic, без opencv и PIL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from xml.etree import ElementTree as ET

from pydantic import ValidationError

from ocr_utils_2._sidecar import (
    EXCLUSIONS_SUFFIX,
    atomic_write,
    basename_is_ambiguous,
    companion_candidates,
    companion_path,
    file_sha256,
    wrap_xpacket,
)
from ocr_utils_2.baseline_exclusions.model import (
    REGION_PROPERTIES,
    ExclusionSidecar,
    Region,
    format_points,
    parse_points,
    scalar_property_names,
)

NS_X = "adobe:ns:meta/"
NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_DC = "http://purl.org/dc/elements/1.1/"
NS_LR = "http://ns.adobe.com/lightroom/1.0/"
# Своё пространство имён: URN проекта. Конечный «/» — обычай XMP.
NS_BX = "urn:ocr-utils-2:baseline-exclusions:1/"

_PREFIXES = {"x": NS_X, "rdf": NS_RDF, "dc": NS_DC, "lr": NS_LR, "ocrbx": NS_BX}
_SCALARS = tuple(scalar_property_names())


class ExclusionState(StrEnum):
    """Состояние разметки кадра."""

    OK = "ok"
    MISSING = "missing"  # сайдкара нет — запретных зон нет
    STALE = "stale"  # кадр заменили после разметки
    INVALID = "invalid"  # сайдкар не разбирается или противоречив


class ExclusionError(RuntimeError):
    """Сайдкар запретных зон нельзя использовать."""


@dataclass
class ExclusionReading:
    """Результат чтения сайдкара кадра.

    Attributes:
        state: Состояние.
        sidecar: Путь сайдкара, если он есть.
        record: Содержимое сайдкара (кроме ``invalid`` и ``missing``).
        actual_sha256: Хеш кадра сейчас (если сверялся).
        error: Причина ``invalid``.
    """

    state: ExclusionState
    sidecar: Path | None = None
    record: ExclusionSidecar | None = None
    actual_sha256: str = ""
    error: str = ""

    @property
    def regions(self) -> list[Region]:
        """Полигоны; пустой список, если разметки нет или её нельзя использовать."""
        if self.state != ExclusionState.OK or self.record is None:
            return []
        return list(self.record.regions)


@dataclass
class _Parsed:
    scalars: dict[str, str] = field(default_factory=dict)
    regions: list[dict[str, str]] = field(default_factory=list)


def _q(ns: str, name: str) -> str:
    return f"{{{ns}}}{name}"


def sidecar_candidates(image: Path) -> list[Path]:
    """Возможные пути сайдкара запретных зон: ``IMG_0001.jpg…``, затем ``IMG_0001…``."""
    return companion_candidates(image, EXCLUSIONS_SUFFIX)


def sidecar_path(image: Path) -> Path:
    """Путь, по которому писать сайдкар кадра (короткое имя, если оно однозначно)."""
    return companion_path(image, EXCLUSIONS_SUFFIX)


def find_sidecar(image: Path) -> Path | None:
    """Существующий сайдкар запретных зон кадра или ``None``.

    Короткое имя при соседнем одноимённом кадре другого формата берётся, только если в нём ``SourceFile`` этого
    кадра.
    """
    fullname, basename = sidecar_candidates(image)
    if fullname.is_file():
        return fullname
    if not basename.is_file():
        return None
    if not basename_is_ambiguous(image):
        return basename
    try:
        source = _read(basename.read_bytes()).scalars.get("SourceFile", "")
    except ExclusionError:
        return None
    return basename if source == image.name else None


def _text_of(node: ET.Element, name: str) -> str | None:
    """Значение свойства ``ocrbx:name`` у узла: атрибутом или дочерним элементом."""
    attr = node.get(_q(NS_BX, name))
    if attr is not None:
        return attr
    elem = node.find(_q(NS_BX, name))
    if elem is not None:
        return (elem.text or "").strip()
    return None


def _read(data: bytes) -> _Parsed:
    """Разбирает XML сайдкара в скалярные поля и сырые полигоны."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ExclusionError(f"не разбирается как XML: {exc}") from exc
    rdf = root if root.tag == _q(NS_RDF, "RDF") else root.find(_q(NS_RDF, "RDF"))
    if rdf is None:
        raise ExclusionError("нет rdf:RDF")
    parsed = _Parsed()
    for desc in rdf.findall(_q(NS_RDF, "Description")):
        for name in _SCALARS:
            value = _text_of(desc, name)
            if value is not None:
                parsed.scalars[name] = value
        for prop in desc.findall(_q(NS_BX, "Regions")):
            for container in prop:
                for li in container.findall(_q(NS_RDF, "li")):
                    # exiftool иногда кладёт структуру во вложенный rdf:Description
                    node = li.find(_q(NS_RDF, "Description"))
                    node = li if node is None else node
                    raw = {name: _text_of(node, name) or "" for name in REGION_PROPERTIES}
                    parsed.regions.append(raw)
    return parsed


def _record(parsed: _Parsed) -> ExclusionSidecar:
    """Модель сайдкара из разобранного XML; ``ValueError`` при неверных полях."""
    regions = [
        {"kind": r["Kind"], "points": parse_points(r["Points"]), "comment": r["Comment"]} for r in parsed.regions
    ]
    return ExclusionSidecar.model_validate({**parsed.scalars, "Regions": regions})


def read_exclusions(image: Path, verify_hash: bool = True) -> ExclusionReading:
    """Читает запретные зоны кадра и сверяет хеш.

    Args:
        image: Путь кадра.
        verify_hash: Сверять ли SHA-256 кадра с записанным (чтение всего файла).

    Returns:
        ``ExclusionReading``; без сайдкара — ``missing``, при другом хеше — ``stale`` с содержимым внутри.
    """
    sidecar = find_sidecar(image)
    if sidecar is None:
        return ExclusionReading(ExclusionState.MISSING)
    try:
        record = _record(_read(sidecar.read_bytes()))
    except (ExclusionError, ValueError) as exc:
        return ExclusionReading(ExclusionState.INVALID, sidecar, error=str(exc))
    if record.source_file != image.name:
        return ExclusionReading(ExclusionState.INVALID, sidecar, record, error=f"SourceFile={record.source_file}")
    if not verify_hash:
        return ExclusionReading(ExclusionState.OK, sidecar, record)
    actual = file_sha256(image)
    state = ExclusionState.OK if actual == record.source_sha256 else ExclusionState.STALE
    return ExclusionReading(state, sidecar, record, actual)


def exclusion_polygons(image: Path, size: tuple[int, int], strict: bool = True) -> list[list[tuple[float, float]]]:
    """Полигоны запретных зон кадра в пикселях изображения размера ``size``.

    Args:
        image: Путь кадра.
        size: ``(ширина, высота)`` изображения в отображаемой ориентации (уменьшенная копия — тоже).
        strict: Выбросить исключение, если разметка устарела или испорчена; иначе — пустой список.

    Returns:
        Список полигонов, точки ``(x, y)`` в пикселях.

    Raises:
        ExclusionError: Разметка ``stale`` или ``invalid`` (только при ``strict``).
    """
    reading = read_exclusions(image)
    if strict and reading.state in (ExclusionState.STALE, ExclusionState.INVALID):
        raise ExclusionError(f"{reading.sidecar}: {reading.state.value} {reading.error}".strip())
    width, height = size
    return [[(x * width, y * height) for x, y in region.points] for region in reading.regions]


def render_exclusions(record: ExclusionSidecar) -> bytes:
    """Содержимое сайдкара.

    Args:
        record: Поля сайдкара.

    Returns:
        Байты XMP-пакета.
    """
    for prefix, uri in _PREFIXES.items():
        ET.register_namespace(prefix, uri)
    root = ET.Element(_q(NS_X, "xmpmeta"), {_q(NS_X, "xmptk"): "ocr_utils_2 baseline_exclusions"})
    rdf = ET.SubElement(root, _q(NS_RDF, "RDF"))
    desc = ET.SubElement(rdf, _q(NS_RDF, "Description"), {_q(NS_RDF, "about"): ""})
    for name, value in record.scalar_properties().items():
        desc.set(_q(NS_BX, name), value)
    bag = ET.SubElement(ET.SubElement(desc, _q(NS_BX, "Regions")), _q(NS_RDF, "Bag"))
    for region in record.regions:
        li = ET.SubElement(bag, _q(NS_RDF, "li"), {_q(NS_RDF, "parseType"): "Resource"})
        ET.SubElement(li, _q(NS_BX, "Kind")).text = region.kind.value
        ET.SubElement(li, _q(NS_BX, "Points")).text = format_points(region.points)
        ET.SubElement(li, _q(NS_BX, "Comment")).text = region.comment
    flat, tree = record.keywords()
    for tag, words in ((_q(NS_DC, "subject"), flat), (_q(NS_LR, "hierarchicalSubject"), tree)):
        words_bag = ET.SubElement(ET.SubElement(desc, tag), _q(NS_RDF, "Bag"))
        for word in words:
            ET.SubElement(words_bag, _q(NS_RDF, "li")).text = word
    ET.indent(root, space=" ")
    return wrap_xpacket(ET.tostring(root, encoding="unicode"))


def write_exclusions(image: Path, record: ExclusionSidecar) -> Path:
    """Записывает сайдкар кадра атомарно (прежний заменяется целиком).

    Args:
        image: Путь кадра.
        record: Поля сайдкара; ``source_file`` должен совпадать с именем кадра.

    Returns:
        Путь записанного сайдкара.

    Raises:
        ExclusionError: ``source_file`` не совпадает с именем кадра.
    """
    if record.source_file != image.name:
        raise ExclusionError(f"SourceFile={record.source_file} — другое имя кадра: {image.name}")
    path = find_sidecar(image) or sidecar_path(image)
    atomic_write(path, render_exclusions(record))
    return path


def validate_record(data: dict[str, object]) -> ExclusionSidecar:
    """Модель сайдкара из словаря полей; ``ExclusionError`` вместо ``ValidationError``."""
    try:
        return ExclusionSidecar.model_validate(data)
    except ValidationError as exc:
        raise ExclusionError(str(exc)) from exc
