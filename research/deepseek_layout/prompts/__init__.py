"""Jinja2-шаблоны промптов для экспериментов по структурному разбору и OCR (EN + RU)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from jinja2 import Environment, FileSystemLoader, StrictUndefined

PROMPTS_DIR = Path(__file__).parent
LAYOUT_PROMPT_VERSION = 2
COMBINED_PROMPT_VERSION = 2
OCR_ONLY_PROMPT_VERSION = 1

PromptLang = Literal["en", "ru"]


@lru_cache(maxsize=1)
def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(PROMPTS_DIR)),
        undefined=StrictUndefined,
        keep_trailing_newline=False,
        trim_blocks=False,
        lstrip_blocks=False,
    )


def _localized_name(template_name: str, lang: PromptLang) -> str:
    if lang == "en":
        return template_name
    if not template_name.endswith(".md.j2"):
        raise ValueError(f"Ожидалось имя шаблона *.md.j2, получено: {template_name!r}")
    return f"{template_name[:-6]}.ru.md.j2"


def render(template_name: str, *, lang: PromptLang = "en", **variables: object) -> str:
    """Отрендерить шаблон промпта на английском (``en``) или русском (``ru``)."""
    name = _localized_name(template_name, lang)
    return _env().get_template(name).render(**variables).strip() + "\n"


def layout_prompts(
    *,
    publication: str = "",
    layout_kind: str = "",
    ntiles: int = 1,
    ncols: int = 1,
    nrows: int = 1,
    multi_tile_coord_mode: str = "single",
    prompt_version: int = LAYOUT_PROMPT_VERSION,
    lang: PromptLang = "en",
) -> tuple[str, str]:
    """Собрать (system, user) для отдельного прогона структурного разбора (0..1000)."""
    system = render(
        "layout_system.md.j2",
        lang=lang,
        multi_tile_coord_mode=multi_tile_coord_mode,
        prompt_version=prompt_version,
    )
    user = render(
        "layout_user.md.j2",
        lang=lang,
        publication=publication,
        layout_kind=layout_kind,
        ntiles=ntiles,
        ncols=ncols,
        nrows=nrows,
        multi_tile_coord_mode=multi_tile_coord_mode,
    )
    return system, user


def layout_pixel_grid_prompts(
    *,
    tile_width: int,
    tile_height: int,
    grid_step_px: int = 100,
    grid_major_px: int = 500,
    with_quad: bool = True,
    publication: str = "",
    lang: PromptLang = "en",
) -> tuple[str, str]:
    """Собрать (system, user) для разбора тайла с квадратной пиксельной сеткой (шаг 100 px)."""
    system = render(
        "layout_pixel_grid_system.md.j2",
        lang=lang,
        tile_width=tile_width,
        tile_height=tile_height,
        grid_step_px=grid_step_px,
        grid_major_px=grid_major_px,
        with_quad=with_quad,
    )
    user = render(
        "layout_pixel_grid_user.md.j2",
        lang=lang,
        tile_width=tile_width,
        tile_height=tile_height,
        grid_step_px=grid_step_px,
        with_quad=with_quad,
        publication=publication,
    )
    return system, user


def combined_prompts(
    *,
    publication: str = "",
    layout_kind: str = "",
    ntiles: int = 1,
    ncols: int = 1,
    nrows: int = 1,
    regions_first: bool = True,
    multi_tile_coord_mode: str = "single",
    lang: PromptLang = "en",
) -> tuple[str, str]:
    """Собрать (system, user) для совмещённого прогона OCR + структура страницы."""
    system = render(
        "combined_system.md.j2",
        lang=lang,
        regions_first=regions_first,
        multi_tile_coord_mode=multi_tile_coord_mode,
    )
    user = render(
        "combined_user.md.j2",
        lang=lang,
        publication=publication,
        layout_kind=layout_kind,
        ntiles=ntiles,
        ncols=ncols,
        nrows=nrows,
        multi_tile_coord_mode=multi_tile_coord_mode,
    )
    return system, user


def ocr_only_prompts(
    *,
    publication: str = "",
    ntiles: int = 1,
    ncols: int = 1,
    nrows: int = 1,
    lang: PromptLang = "en",
) -> tuple[str, str]:
    """Собрать (system, user) для контрольного чистого OCR-прогона (без regions)."""
    system = render("ocr_only_system.md.j2", lang=lang)
    user = render(
        "ocr_only_user.md.j2",
        lang=lang,
        publication=publication,
        ntiles=ntiles,
        ncols=ncols,
        nrows=nrows,
    )
    return system, user


def wordart_grid_system_prompt(*, lang: PromptLang = "en") -> str:
    """Системный промпт выделенного прохода word_art с координатной сеткой 0..1000."""
    return render("wordart_grid_system.md.j2", lang=lang)


def polygon_grid_system_prompt(*, lang: PromptLang = "en") -> str:
    """Системный промпт полигонального прохода word_art (quad) с сеткой 0..1000."""
    return render("polygon_grid_system.md.j2", lang=lang)


def zoom_refine_system_prompt(*, lang: PromptLang = "en") -> str:
    """Системный промпт зум-уточнения word_art (v6b) с сеткой 0..1000 и quad."""
    return render("zoom_refine_system.md.j2", lang=lang)


def slant_check_system_prompt(*, lang: PromptLang = "en") -> str:
    """Системный промпт проверки малого наклона после разворота 90°-текста в горизонталь."""
    return render("slant_check_system.md.j2", lang=lang)


def polygon_pixel_grid_system_prompt(
    *,
    tile_width: int,
    tile_height: int,
    grid_step_px: int = 100,
    grid_major_px: int = 500,
    lang: PromptLang = "en",
) -> str:
    """Системный промпт выделенного полигонального прохода word_art с пиксельной сеткой 100 px."""
    return render(
        "polygon_pixel_grid_system.md.j2",
        lang=lang,
        tile_width=tile_width,
        tile_height=tile_height,
        grid_step_px=grid_step_px,
        grid_major_px=grid_major_px,
    )


def zoom_refine_pixel_grid_system_prompt(
    *,
    tile_width: int,
    tile_height: int,
    grid_step_px: int = 100,
    grid_major_px: int = 500,
    lang: PromptLang = "en",
) -> str:
    """Системный промпт зум-уточнения word_art (Coarse-to-Fine Zoom) с пиксельной сеткой 100 px."""
    return render(
        "zoom_refine_pixel_grid_system.md.j2",
        lang=lang,
        tile_width=tile_width,
        tile_height=tile_height,
        grid_step_px=grid_step_px,
        grid_major_px=grid_major_px,
    )


def marks_classify_system_prompt(*, line_count: int, publication: str = "", lang: PromptLang = "en") -> str:
    """Системный промпт классификации пронумерованных строк (без координат)."""
    return render("marks_classify_system.md.j2", lang=lang, line_count=line_count, publication=publication)


def baseline_refine_system_prompt(*, lang: PromptLang = "en") -> str:
    """Системный промпт абляции зума: концы базовой линии и высота вместо четырёхугольника."""
    return render("baseline_refine_system.md.j2", lang=lang)
