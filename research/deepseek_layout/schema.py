"""Схемы ответов и терпимый разбор JSON (структура страницы + опционально OCR) для DeepSeek V4.1 Flash."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
import json
import re
from typing import Any

from research.deepseek_layout.cache import CacheVerdict
from research.deepseek_layout.client import ChatResponse


class RegionType(StrEnum):
    """Классы элементов контента для 2-го этапа распрямления."""

    PHOTO = "photo"
    LINE_ART = "line_art"
    CHART = "chart"
    TABLE = "table"
    TEXT_BLOCK = "text_block"
    WORD_ART = "word_art"
    NON_ORTHOGONAL_LINE = "non_orthogonal_line"


VALID_EDGES = ("top", "right", "bottom", "left")

# Алиасы на случай, если модель напишет слегка иной вариант имени класса.
_TYPE_ALIASES: dict[str, RegionType] = {
    "photo": RegionType.PHOTO,
    "photograph": RegionType.PHOTO,
    "picture": RegionType.PHOTO,
    "line_art": RegionType.LINE_ART,
    "lineart": RegionType.LINE_ART,
    "line-art": RegionType.LINE_ART,
    "drawing": RegionType.LINE_ART,
    "illustration": RegionType.LINE_ART,
    "cartoon": RegionType.LINE_ART,
    "map": RegionType.LINE_ART,
    "chart": RegionType.CHART,
    "graph": RegionType.CHART,
    "diagram": RegionType.CHART,
    "table": RegionType.TABLE,
    "text_block": RegionType.TEXT_BLOCK,
    "text": RegionType.TEXT_BLOCK,
    "textblock": RegionType.TEXT_BLOCK,
    "word_art": RegionType.WORD_ART,
    "wordart": RegionType.WORD_ART,
    "word-art": RegionType.WORD_ART,
    "stylized_text": RegionType.WORD_ART,
    "non_orthogonal_line": RegionType.NON_ORTHOGONAL_LINE,
    "curved_line": RegionType.NON_ORTHOGONAL_LINE,
    "diagonal_line": RegionType.NON_ORTHOGONAL_LINE,
    "decorative_line": RegionType.NON_ORTHOGONAL_LINE,
    "curved_frame": RegionType.NON_ORTHOGONAL_LINE,
}


class ParseError(ValueError):
    """Ответ модели не удалось разобрать как валидную структуру."""


@dataclass
class Region:
    """Один распознанный элемент структуры страницы (координаты 0..1000)."""

    type: RegionType
    bbox: list[int]  # [x_min, y_min, x_max, y_max] in 0..1000
    subtype: str = ""
    usable_as_support: bool = True
    crisp_edges: list[str] = field(default_factory=list)
    text_snippet: str = ""
    notes: str = ""
    tile_index: int | None = None
    quad: list[list[int]] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        if self.tile_index is None:
            d.pop("tile_index", None)
        if self.quad is None:
            d.pop("quad", None)
        return d


@dataclass
class LayoutResult:
    """Результат структурного разбора (и опционально OCR в совмещённом режиме)."""

    regions: list[Region] = field(default_factory=list)
    page_orientation_ok: bool = True
    content_markdown: str | None = None
    page_number: str | None = None
    running_header: str | None = None
    running_footer: str | None = None
    is_damaged: bool | None = None
    damage_description: str = ""
    notes: str = ""
    repaired_escapes: int = 0
    dropped_regions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_orientation_ok": self.page_orientation_ok,
            "regions": [r.to_dict() for r in self.regions],
            "content_markdown": self.content_markdown,
            "page_number": self.page_number,
            "running_header": self.running_header,
            "running_footer": self.running_footer,
            "is_damaged": self.is_damaged,
            "damage_description": self.damage_description,
            "notes": self.notes,
            "repaired_escapes": self.repaired_escapes,
            "dropped_regions": self.dropped_regions,
        }


_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n\s*```\s*$", re.DOTALL)
# Невалидные backslash-escape внутри JSON-строк (например \(, \_, \н или \u без 4 hex-цифр).
_BAD_ESCAPE = re.compile(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})')


def is_format_echo(text: str) -> bool:
    """Эхо response_format вида ``{"type": "json_object"}`` вместо реального ответа."""
    body = text.strip()
    return (
        len(body) < 100
        and body.startswith("{")
        and '"type"' in body
        and "regions" not in body
        and "content_markdown" not in body
    )


def evaluate_verdict(response: ChatResponse, used_json_object: bool) -> CacheVerdict:
    """Оценить качество сырого ответа API."""
    if not response.text.strip():
        return CacheVerdict.EMPTY_CONTENT
    if used_json_object and is_format_echo(response.text):
        return CacheVerdict.FORMAT_ECHO
    if response.finish_reason == "length":
        return CacheVerdict.TRUNCATED
    return CacheVerdict.OK


def _repair_escapes(text: str) -> tuple[str, int]:
    """Починить одиночные обратные слэши, ломающие ``json.loads``."""
    count = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return "\\\\"

    fixed = _BAD_ESCAPE.sub(_sub, text)
    return fixed, count


def _extract_json_object(text: str) -> tuple[dict[str, Any], int]:
    """Вытащить первый JSON-объект из текста ответа (с поддержкой ```-ограждений и починки escape)."""
    raw = text.strip()
    match = _FENCE.match(raw)
    if match:
        raw = match.group(1).strip()

    candidates: list[str] = [raw]
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        sliced = raw[start : end + 1]
        if sliced != raw:
            candidates.append(sliced)

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, 0
        except ValueError:
            pass

    for cand in candidates:
        repaired, n_rep = _repair_escapes(cand)
        if n_rep > 0:
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    return obj, n_rep
            except ValueError:
                pass

    raise ParseError(f"не удалось разобрать JSON из ответа (длина {len(text)}): {text[:240]!r}")


def _parse_bbox(
    raw_box: Any,
    coord_width: int = 1000,
    coord_height: int = 1000,
) -> list[int] | None:
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    try:
        fvals = [float(v) for v in raw_box]
    except (TypeError, ValueError):
        return None
    # Если модель вернула доли 0..1 вместо целевой шкалы, переводим.
    if all(0.0 <= v <= 1.0 for v in fvals) and any(0.0 < v < 1.0 for v in fvals):
        fvals = [fvals[0] * coord_width, fvals[1] * coord_height, fvals[2] * coord_width, fvals[3] * coord_height]
    scale_x = 1000.0 / max(1, coord_width)
    scale_y = 1000.0 / max(1, coord_height)
    x0 = round(fvals[0] * scale_x)
    y0 = round(fvals[1] * scale_y)
    x1 = round(fvals[2] * scale_x)
    y1 = round(fvals[3] * scale_y)
    x0, x1 = max(0, min(1000, min(x0, x1))), max(0, min(1000, max(x0, x1)))
    y0, y1 = max(0, min(1000, min(y0, y1))), max(0, min(1000, max(y0, y1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return [x0, y0, x1, y1]


def _parse_quad(
    raw_quad: Any,
    coord_width: int = 1000,
    coord_height: int = 1000,
) -> list[list[int]] | None:
    if not isinstance(raw_quad, list) or len(raw_quad) < 3:
        return None
    scale_x = 1000.0 / max(1, coord_width)
    scale_y = 1000.0 / max(1, coord_height)
    pts: list[list[int]] = []
    for p in raw_quad:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            return None
        try:
            fx, fy = float(p[0]), float(p[1])
        except (TypeError, ValueError):
            return None
        x = max(0, min(1000, round(fx * scale_x)))
        y = max(0, min(1000, round(fy * scale_y)))
        pts.append([x, y])
    return pts


def _parse_edges(raw_edges: Any) -> list[str]:
    if not isinstance(raw_edges, list):
        return []
    found: set[str] = set()
    for item in raw_edges:
        key = str(item or "").strip().lower()
        if key in VALID_EDGES:
            found.add(key)
    return [e for e in VALID_EDGES if e in found]


def parse_layout_response(
    text: str,
    *,
    expect_regions: bool = True,
    expect_ocr: bool = False,
    coord_width: int = 1000,
    coord_height: int = 1000,
) -> LayoutResult:
    """Разобрать ответ DeepSeek в ``LayoutResult`` (с приведением пиксельных координат к ``0..1000``)."""
    data, repaired = _extract_json_object(text)

    if expect_regions and "regions" not in data:
        raise ParseError("в JSON отсутствует поле 'regions'")
    if expect_ocr and "content_markdown" not in data:
        raise ParseError("в JSON отсутствует поле 'content_markdown'")

    regions: list[Region] = []
    dropped = 0
    for item in data.get("regions") or []:
        if not isinstance(item, dict):
            dropped += 1
            continue
        raw_type = str(item.get("type") or item.get("class") or "").strip().lower()
        reg_type = _TYPE_ALIASES.get(raw_type)
        quad = _parse_quad(item.get("quad"), coord_width=coord_width, coord_height=coord_height)
        bbox = _parse_bbox(
            item.get("bbox") if "bbox" in item else item.get("box"),
            coord_width=coord_width,
            coord_height=coord_height,
        )
        if bbox is None and quad is not None:
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
        if reg_type is None or bbox is None:
            dropped += 1
            continue
        if quad is not None and reg_type in (RegionType.WORD_ART, RegionType.NON_ORTHOGONAL_LINE):
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            bbox = [min(bbox[0], min(xs)), min(bbox[1], min(ys)), max(bbox[2], max(xs)), max(bbox[3], max(ys))]

        crisp_edges = _parse_edges(item.get("crisp_edges"))
        # Значение по умолчанию usable_as_support зависит от типа региона.
        raw_usable = item.get("usable_as_support")
        if isinstance(raw_usable, bool):
            usable = raw_usable
        elif reg_type in (RegionType.WORD_ART, RegionType.NON_ORTHOGONAL_LINE):
            usable = False
        elif reg_type in (RegionType.TEXT_BLOCK, RegionType.TABLE):
            usable = True
        else:
            usable = bool(crisp_edges)

        # Жесткий инвариант: word_art и non_orthogonal_line никогда не считаются пригодными опорами.
        if reg_type in (RegionType.WORD_ART, RegionType.NON_ORTHOGONAL_LINE):
            usable = False
            crisp_edges = []

        tile_idx_raw = item.get("tile") if "tile" in item else item.get("tile_index")
        tile_idx: int | None = None
        if tile_idx_raw is not None:
            try:
                tile_idx = int(tile_idx_raw)
            except (TypeError, ValueError):
                tile_idx = None

        regions.append(
            Region(
                type=reg_type,
                bbox=bbox,
                subtype=str(item.get("subtype") or "").strip().lower(),
                usable_as_support=usable,
                crisp_edges=crisp_edges,
                text_snippet=str(item.get("text_snippet") or item.get("text") or "").strip()[:120],
                notes=str(item.get("notes") or "").strip(),
                tile_index=tile_idx,
                quad=quad if reg_type in (RegionType.WORD_ART, RegionType.NON_ORTHOGONAL_LINE) else None,
            )
        )

    content_md = data.get("content_markdown")
    if content_md is not None and not isinstance(content_md, str):
        content_md = str(content_md)

    page_num = data.get("page_number")
    header = data.get("running_header")
    footer = data.get("running_footer")
    is_dmg = data.get("is_damaged")

    return LayoutResult(
        regions=regions,
        page_orientation_ok=bool(data.get("page_orientation_ok", True)),
        content_markdown=content_md,
        page_number=str(page_num).strip() if page_num is not None and str(page_num).strip() else None,
        running_header=str(header).strip() if header is not None and str(header).strip() else None,
        running_footer=str(footer).strip() if footer is not None and str(footer).strip() else None,
        is_damaged=bool(is_dmg) if isinstance(is_dmg, bool) else None,
        damage_description=str(data.get("damage_description") or "").strip(),
        notes=str(data.get("notes") or "").strip(),
        repaired_escapes=repaired,
        dropped_regions=dropped,
    )
