"""Сайдкар ``IMG_0001.library_marks.xmp``: запись, чтение, сверка хеша кадра. Только stdlib и pydantic."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from xml.etree import ElementTree as ET

from ocr_utils_2._sidecar import (
    LIBRARY_MARKS_SUFFIX,
    atomic_write,
    basename_is_ambiguous,
    companion_candidates,
    companion_path,
    file_sha256,
    wrap_xpacket,
)
from ocr_utils_2.baseline_exclusions.model import format_points, parse_points
from ocr_utils_2.library_marks.model import SCALARS, Mark, MarksSidecar, Ring, format_piece, parse_piece

NS_X = "adobe:ns:meta/"
NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_DC = "http://purl.org/dc/elements/1.1/"
NS_LR = "http://ns.adobe.com/lightroom/1.0/"
NS_LM = "urn:ocr-utils-2:library-marks:1/"
_PREFIXES = {"x": NS_X, "rdf": NS_RDF, "dc": NS_DC, "lr": NS_LR, "ocrlm": NS_LM}


class MarksState(StrEnum):
    """Состояние разметки кадра."""

    OK = "ok"
    MISSING = "missing"  # сайдкара нет — закрашивать нечего
    STALE = "stale"  # кадр заменили после разметки
    INVALID = "invalid"  # сайдкар не разбирается


class MarksError(RuntimeError):
    """Сайдкар библиотечных помет нельзя использовать."""


@dataclass
class MarksReading:
    """Результат чтения: состояние, путь сайдкара, содержимое, причина ``invalid``."""

    state: MarksState
    sidecar: Path | None = None
    record: MarksSidecar | None = None
    error: str = ""


def _q(ns: str, name: str) -> str:
    return f"{{{ns}}}{name}"


def sidecar_path(image: Path) -> Path:
    """Путь, по которому писать сайдкар кадра."""
    return companion_path(image, LIBRARY_MARKS_SUFFIX)


def _text(node: ET.Element, name: str) -> str | None:
    attr = node.get(_q(NS_LM, name))
    if attr is not None:
        return attr
    elem = node.find(_q(NS_LM, name))
    return None if elem is None else (elem.text or "").strip()


def _items(desc: ET.Element, name: str) -> list[ET.Element]:
    return desc.findall(f"{_q(NS_LM, name)}/*/{_q(NS_RDF, 'li')}")


def _mark(li: ET.Element) -> dict[str, object]:
    # exiftool кладёт структуру во вложенный rdf:Description
    inner = li.find(_q(NS_RDF, "Description"))
    node = li if inner is None else inner
    return {
        "kind": _text(node, "Kind") or None,
        "mode": _text(node, "Mode") or "",
        "points": parse_points(_text(node, "Points") or ""),
        "comment": _text(node, "Comment") or "",
    }


def _parse(data: bytes) -> MarksSidecar:
    """Модель из байтов сайдкара; ``ValueError``, если он испорчен."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"не разбирается как XML: {exc}") from exc
    fields: dict[str, object] = {}
    marks: list[dict[str, object]] = []
    keeps: list[dict[str, object]] = []
    pieces: list[list[Ring]] = []
    for desc in root.iter(_q(NS_RDF, "Description")):
        for name in SCALARS:
            value = _text(desc, name)
            if value is not None:
                fields[name] = value
        marks += [_mark(li) for li in _items(desc, "Marks")]
        keeps += [_mark(li) for li in _items(desc, "Keeps")]
        pieces += [parse_piece(li.text or "") for li in _items(desc, "Pieces")]
    return MarksSidecar.model_validate({**fields, "Marks": marks, "Keeps": keeps, "Pieces": pieces})


def find_sidecar(image: Path) -> Path | None:
    """Существующий сайдкар кадра. Короткое имя при одноимённом соседе берётся, только если ``SourceFile`` свой."""
    fullname, basename = companion_candidates(image, LIBRARY_MARKS_SUFFIX)
    if fullname.is_file():
        return fullname
    if not basename.is_file():
        return None
    if not basename_is_ambiguous(image):
        return basename
    try:
        return basename if _parse(basename.read_bytes()).source_file == image.name else None
    except ValueError:
        return None


def read_marks(image: Path, verify_hash: bool = True) -> MarksReading:
    """Читает разметку помет кадра.

    Args:
        image: Путь кадра.
        verify_hash: Сверять ли SHA-256 кадра с записанным.

    Returns:
        ``MarksReading``; без сайдкара — ``missing``, при другом хеше — ``stale``.
    """
    sidecar = find_sidecar(image)
    if sidecar is None:
        return MarksReading(MarksState.MISSING)
    try:
        record = _parse(sidecar.read_bytes())
    except ValueError as exc:
        return MarksReading(MarksState.INVALID, sidecar, error=str(exc))
    if record.source_file != image.name:
        return MarksReading(MarksState.INVALID, sidecar, record, f"SourceFile={record.source_file}")
    fresh = not verify_hash or file_sha256(image) == record.source_sha256
    return MarksReading(MarksState.OK if fresh else MarksState.STALE, sidecar, record)


def erase_pieces(image: Path) -> list[list[Ring]]:
    """Куски закраса кадра в долях; пустой список, если помет нет.

    Маску нужного размера даёт ``refine.pieces_mask``.

    Raises:
        MarksError: Разметка ``stale`` или ``invalid``: закрашивать по ней нельзя.
    """
    reading = read_marks(image)
    if reading.state in (MarksState.STALE, MarksState.INVALID):
        raise MarksError(f"{reading.sidecar}: {reading.state.value} {reading.error}".strip())
    return [] if reading.record is None else reading.record.pieces


def _add_marks(desc: ET.Element, name: str, marks: list[Mark]) -> None:
    bag = ET.SubElement(ET.SubElement(desc, _q(NS_LM, name)), _q(NS_RDF, "Bag"))
    for mark in marks:
        li = ET.SubElement(bag, _q(NS_RDF, "li"), {_q(NS_RDF, "parseType"): "Resource"})
        if mark.kind is not None:
            ET.SubElement(li, _q(NS_LM, "Kind")).text = mark.kind.value
        ET.SubElement(li, _q(NS_LM, "Mode")).text = mark.mode.value
        ET.SubElement(li, _q(NS_LM, "Points")).text = format_points(mark.points)
        ET.SubElement(li, _q(NS_LM, "Comment")).text = mark.comment


def _add_bag(desc: ET.Element, tag: str, values: list[str]) -> None:
    bag = ET.SubElement(ET.SubElement(desc, tag), _q(NS_RDF, "Bag"))
    for value in values:
        ET.SubElement(bag, _q(NS_RDF, "li")).text = value


def render_marks(record: MarksSidecar) -> bytes:
    """Байты XMP-пакета сайдкара."""
    for prefix, uri in _PREFIXES.items():
        ET.register_namespace(prefix, uri)
    root = ET.Element(_q(NS_X, "xmpmeta"), {_q(NS_X, "xmptk"): "ocr_utils_2 library_marks"})
    desc = ET.SubElement(ET.SubElement(root, _q(NS_RDF, "RDF")), _q(NS_RDF, "Description"), {_q(NS_RDF, "about"): ""})
    for name, value in record.scalar_properties().items():
        desc.set(_q(NS_LM, name), value)
    _add_marks(desc, "Marks", record.marks)
    if record.keeps:
        _add_marks(desc, "Keeps", record.keeps)
    _add_bag(desc, _q(NS_LM, "Pieces"), [format_piece(piece) for piece in record.pieces])
    flat, tree = record.keywords()
    _add_bag(desc, _q(NS_DC, "subject"), flat)
    _add_bag(desc, _q(NS_LR, "hierarchicalSubject"), tree)
    ET.indent(root, space=" ")
    return wrap_xpacket(ET.tostring(root, encoding="unicode"))


def write_marks(image: Path, record: MarksSidecar) -> Path:
    """Атомарно записывает сайдкар кадра, заменяя прежний.

    Raises:
        MarksError: ``source_file`` — другое имя кадра.
    """
    if record.source_file != image.name:
        raise MarksError(f"SourceFile={record.source_file} — другое имя кадра: {image.name}")
    path = find_sidecar(image) or sidecar_path(image)
    atomic_write(path, render_marks(record))
    return path
